package main

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"encoding/hex"
	"io"
	"log"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	"confidential-inference/attest"
	"confidential-inference/enclave"
)

const good = `data: {"choices":[{"delta":{"role":"assistant","content":null}}]}

data: {"choices":[{"delta":{"content":"Hel"}}]}

: keep-alive

data: {"choices":[{"delta":{"content":"lo"}}]}

data: {"choices":[]}

data: [DONE]

`

// try runs the command against an enclave whose engine sends reply.
func try(t *testing.T, status int, reply string, flags ...string) (code int, out, errs string, prompts int32) {
	t.Helper()
	pub, priv, err := ed25519.GenerateKey(nil)
	if err != nil {
		t.Fatal(err)
	}
	var n atomic.Int32
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if b, _ := io.ReadAll(r.Body); strings.Contains(string(b), "say \\\"hi\\\"") {
			n.Add(1)
		}
		w.WriteHeader(status)
		io.WriteString(w, reply)
	}))
	defer up.Close()
	m := attest.Measurement{1}
	s, err := enclave.New(attest.NewSimulator(priv, m), up.URL)
	if err != nil {
		t.Fatal(err)
	}
	ts := httptest.NewUnstartedServer(s.Handler())
	ts.TLS = s.TLSConfig()
	ts.Config.ErrorLog = log.New(io.Discard, "", 0)
	ts.StartTLS()
	defer ts.Close()

	root := filepath.Join(t.TempDir(), "root.pub")
	if err := os.WriteFile(root, []byte(hex.EncodeToString(pub)+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	args := []string{"-url", ts.URL, "-sim-root", root}
	for _, f := range flags {
		args = append(args, strings.ReplaceAll(f, "GOOD", hex.EncodeToString(m[:])))
	}
	var o, e bytes.Buffer
	code = run(context.Background(), append(args, `say "hi"`), &o, &e)
	return code, o.String(), e.String(), n.Load()
}

func TestStreamsReplyAndWarns(t *testing.T) {
	code, out, errs, prompts := try(t, 200, good, "-measurement", "GOOD", "-allow-simulated")
	if code != 0 || out != "Hello\n" || prompts != 1 {
		t.Fatalf("code %d, out %q, prompts %d, stderr %s", code, out, prompts, errs)
	}
	if !strings.Contains(errs, "WARNING") {
		t.Fatalf("no simulation warning: %s", errs)
	}
}

func TestRefusalsSendNothing(t *testing.T) {
	for name, flags := range map[string][]string{
		"simulated off by default": {"-measurement", "GOOD"},
		"wrong measurement":        {"-measurement", strings.Repeat("ab", 48), "-allow-simulated"},
	} {
		t.Run(name, func(t *testing.T) {
			code, out, errs, prompts := try(t, 200, good, flags...)
			if code == 0 || out != "" || prompts != 0 {
				t.Fatalf("code %d, out %q, prompts %d", code, out, prompts)
			}
			if !strings.Contains(errs, "REFUSED") || !strings.Contains(errs, "Nothing was sent") {
				t.Fatalf("unclear refusal: %s", errs)
			}
		})
	}
}

func TestMeasurementIsRequired(t *testing.T) {
	if code, _, _, prompts := try(t, 200, good, "-allow-simulated"); code == 0 || prompts != 0 {
		t.Fatalf("code %d, prompts %d", code, prompts)
	}
}

func TestIncompleteOrFailedReplyIsAnError(t *testing.T) {
	flags := []string{"-measurement", "GOOD", "-allow-simulated"}
	cut := good[:strings.Index(good, "data: [DONE]")]
	for name, c := range map[string]struct {
		status int
		body   string
	}{
		"stream cut off":  {200, cut},
		"engine error":    {500, "boom"},
		"error in stream": {200, "data: {\"error\":{\"message\":\"out of memory\"}}\n\ndata: [DONE]\n\n"},
		"not JSON":        {200, "data: nope\n\ndata: [DONE]\n\n"},
	} {
		t.Run(name, func(t *testing.T) {
			if code, _, errs, _ := try(t, c.status, c.body, flags...); code == 0 || errs == "" {
				t.Fatalf("code %d, stderr %q", code, errs)
			}
		})
	}
}

func TestMinimumFirmwareFlag(t *testing.T) {
	code, _, errs, _ := try(t, 200, good, "-measurement", "GOOD", "-allow-simulated", "-min-firmware", "0x18")
	if code != 0 || !strings.Contains(errs, "WARNING  host firmware") || !strings.Contains(errs, "24") {
		t.Fatalf("code %d, no warning about the changed minimum: %s", code, errs)
	}
	if _, _, errs, _ := try(t, 200, good, "-measurement", "GOOD", "-allow-simulated"); strings.Contains(errs, "firmware") {
		t.Fatalf("warned with the default minimum: %s", errs)
	}
	if code, _, _, prompts := try(t, 200, good, "-measurement", "GOOD", "-allow-simulated", "-min-firmware", "256"); code != 2 || prompts != 0 {
		t.Fatalf("out of range: code %d, prompts %d", code, prompts)
	}
}

func TestPolicyCarriesMinimumFirmware(t *testing.T) {
	p, err := buildPolicy(strings.Repeat("ab", 48), 24, false, "")
	if err != nil || p.MinFirmware != 24 || p.AllowSimulated {
		t.Fatalf("got %+v, %v", p, err)
	}
}
