// Command chat sends one prompt to a verified enclave and streams the reply.
package main

import (
	"bufio"
	"bytes"
	"context"
	"crypto/ed25519"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"os/signal"
	"strings"

	"confidential-inference/attest"
	"confidential-inference/client"
)

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	os.Exit(run(ctx, os.Args[1:], os.Stdout, os.Stderr))
}

func run(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("chat", flag.ContinueOnError)
	fs.SetOutput(stderr)
	base := fs.String("url", "https://127.0.0.1:8443", "enclave address")
	model := fs.String("model", "default", "model name sent to the engine")
	measurement := fs.String("measurement", "", "expected code measurement in hex (required)")
	minFirmware := fs.Uint("min-firmware", 0, "lowest accepted AMD SNP firmware level (default: the level AMD's bulletins ask for)")
	simulated := fs.Bool("allow-simulated", false, "accept attestation with no hardware protection (development only)")
	simRoot := fs.String("sim-root", ".dev/sim-root.pub", "public key that signs simulated attestation")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	prompt := strings.Join(fs.Args(), " ")
	if prompt == "" || *measurement == "" {
		fmt.Fprintln(stderr, `usage: chat -measurement <hex> [flags] "prompt"`)
		return 2
	}
	policy, err := buildPolicy(*measurement, *minFirmware, *simulated, *simRoot)
	if err != nil {
		fmt.Fprintln(stderr, "error:", err)
		return 2
	}
	if *simulated {
		fmt.Fprintln(stderr, "WARNING  simulated attestation: no hardware protection")
	}
	if *minFirmware != 0 {
		fmt.Fprintf(stderr, "WARNING  host firmware minimum set to %d by hand, not to AMD's published level\n", *minFirmware)
	}

	c, err := client.New(ctx, *base, policy)
	if err != nil {
		fmt.Fprintf(stderr, "REFUSED  %v. Nothing was sent.\n", err)
		return 1
	}
	fmt.Fprintln(stderr, "ok       signature, measurement, nonce, TLS key")

	if err := ask(ctx, c, *base, *model, prompt, stdout); err != nil {
		if errors.Is(err, client.ErrKeyMismatch) {
			fmt.Fprintf(stderr, "REFUSED  %v. Nothing was sent.\n", err)
		} else {
			fmt.Fprintln(stderr, "\nerror:", err)
		}
		return 1
	}
	return 0
}

func buildPolicy(measurement string, minFirmware uint, simulated bool, rootFile string) (attest.Policy, error) {
	m, err := attest.ParseMeasurement(measurement)
	if err != nil {
		return attest.Policy{}, err
	}
	if minFirmware > math.MaxUint8 {
		return attest.Policy{}, fmt.Errorf("firmware level %d is above %d", minFirmware, math.MaxUint8)
	}
	p := attest.Policy{Measurements: []attest.Measurement{m}, MinFirmware: uint8(minFirmware)}
	if !simulated {
		return p, nil
	}
	b, err := os.ReadFile(rootFile)
	if err != nil {
		return p, err
	}
	root, err := hex.DecodeString(strings.TrimSpace(string(b)))
	if err != nil || len(root) != ed25519.PublicKeySize {
		return p, fmt.Errorf("%s is not a public key", rootFile)
	}
	p.AllowSimulated, p.SimulatedRoot = true, root
	return p, nil
}

func ask(ctx context.Context, c *http.Client, base, model, prompt string, out io.Writer) error {
	body, err := json.Marshal(map[string]any{
		"model":    model,
		"stream":   true,
		"messages": []map[string]string{{"role": "user", "content": prompt}},
	})
	if err != nil {
		return err
	}
	url := strings.TrimRight(base, "/") + "/v1/chat/completions"
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	res, err := c.Do(req)
	if err != nil {
		return err
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		msg, _ := io.ReadAll(io.LimitReader(res.Body, 4096))
		return fmt.Errorf("engine returned %s: %s", res.Status, bytes.TrimSpace(msg))
	}
	return stream(res.Body, out)
}

// stream prints the text of a server-sent-event reply as it arrives. A reply
// that ends without the [DONE] marker was cut off and is an error.
func stream(r io.Reader, out io.Writer) error {
	sc := bufio.NewScanner(r)
	sc.Buffer(nil, 1<<20)
	for sc.Scan() {
		data, ok := strings.CutPrefix(sc.Text(), "data:")
		if !ok {
			continue
		}
		data = strings.TrimSpace(data)
		if data == "[DONE]" {
			_, err := fmt.Fprintln(out)
			return err
		}
		var chunk struct {
			Choices []struct {
				Delta struct {
					Content string `json:"content"`
				} `json:"delta"`
			} `json:"choices"`
			Error *struct {
				Message string `json:"message"`
			} `json:"error"`
		}
		if err := json.Unmarshal([]byte(data), &chunk); err != nil {
			return fmt.Errorf("unreadable reply: %w", err)
		}
		if chunk.Error != nil {
			return fmt.Errorf("engine error: %s", chunk.Error.Message)
		}
		for _, ch := range chunk.Choices {
			if _, err := io.WriteString(out, ch.Delta.Content); err != nil {
				return err
			}
		}
	}
	if err := sc.Err(); err != nil {
		return err
	}
	return errors.New("reply was cut off")
}
