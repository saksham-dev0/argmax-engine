// Command shim serves a local engine behind attested TLS.
package main

import (
	"context"
	"crypto/ed25519"
	"crypto/sha512"
	"encoding/hex"
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	"confidential-inference/attest"
	"confidential-inference/enclave"
)

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	if err := run(ctx, os.Args[1:], os.Stdout); err != nil {
		log.Fatal(err)
	}
}

func run(ctx context.Context, args []string, stdout io.Writer) error {
	flags := flag.NewFlagSet("shim", flag.ContinueOnError)
	listen := flags.String("listen", "127.0.0.1:8443", "address to serve TLS on")
	upstream := flags.String("upstream", "http://127.0.0.1:8080", "engine address (loopback only)")
	simulate := flags.Bool("simulate", false, "sign attestation in software, with no protection (development only)")
	devDir := flags.String("dev-dir", ".dev", "directory for the simulated signing key")
	printOnly := flags.Bool("print-measurement", false, "print the measurement this machine reports and exit")
	if err := flags.Parse(args); err != nil {
		return err
	}

	q, m, err := quoter(ctx, *simulate, *devDir)
	if err != nil {
		return err
	}
	if *printOnly {
		_, err := fmt.Fprintf(stdout, "%x\n", m)
		return err
	}
	s, err := enclave.New(q, *upstream)
	if err != nil {
		return err
	}
	ln, err := net.Listen("tcp", *listen)
	if err != nil {
		return err
	}
	if *simulate {
		log.Print("WARNING: simulated attestation, no hardware protection")
	}
	log.Printf("listening on https://%s, measurement %x", ln.Addr(), m)

	srv := &http.Server{Handler: s.Handler(), TLSConfig: s.TLSConfig(), ReadHeaderTimeout: 10 * time.Second}
	drained := make(chan struct{})
	stop := context.AfterFunc(ctx, func() {
		defer close(drained)
		grace, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		srv.Shutdown(grace)
	})
	err = srv.ServeTLS(ln, "", "")
	if !stop() {
		<-drained
	}
	if errors.Is(err, http.ErrServerClosed) {
		return nil
	}
	return err
}

// quoter returns the source of signed reports and the measurement it reports.
func quoter(ctx context.Context, simulate bool, devDir string) (attest.Quoter, attest.Measurement, error) {
	if _, err := os.Stat("/dev/tdx_guest"); err == nil && !simulate {
		tdx, err := attest.NewTDX(ctx)
		if err != nil {
			return nil, attest.Measurement{}, fmt.Errorf("cannot get an Intel TDX quote: %w (needs root)", err)
		}
		return tdx, tdx.Measurement(), nil
	}
	if !simulate {
		snp, err := attest.NewSNP(ctx)
		if err != nil {
			return nil, attest.Measurement{}, fmt.Errorf("cannot get an AMD SEV-SNP report: %w "+
				"(needs root inside a SEV-SNP or TDX VM, or -simulate for local development)", err)
		}
		return snp, snp.Measurement(), nil
	}
	m, err := measureSelf()
	if err != nil {
		return nil, m, err
	}
	key, err := simulatedKey(devDir)
	if err != nil {
		return nil, m, err
	}
	return attest.NewSimulator(key, m), m, nil
}

// measureSelf hashes this program's file. It stands in for the measurement
// that real hardware takes at launch. Software measuring itself proves nothing.
func measureSelf() (attest.Measurement, error) {
	path, err := os.Executable()
	if err != nil {
		return attest.Measurement{}, err
	}
	b, err := os.ReadFile(path)
	if err != nil {
		return attest.Measurement{}, err
	}
	return sha512.Sum384(b), nil
}

// simulatedKey loads the development signing key, creating it on first use.
func simulatedKey(dir string) (ed25519.PrivateKey, error) {
	path := filepath.Join(dir, "sim-root.key")
	b, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		if err := os.MkdirAll(dir, 0o700); err != nil {
			return nil, err
		}
		_, key, err := ed25519.GenerateKey(nil)
		if err != nil {
			return nil, err
		}
		if err := os.WriteFile(path, []byte(hex.EncodeToString(key.Seed())+"\n"), 0o600); err != nil {
			return nil, err
		}
		return key, writePublic(dir, key)
	}
	if err != nil {
		return nil, err
	}
	seed, err := hex.DecodeString(strings.TrimSpace(string(b)))
	if err != nil || len(seed) != ed25519.SeedSize {
		return nil, fmt.Errorf("%s is damaged; delete it to create a new one", path)
	}
	key := ed25519.NewKeyFromSeed(seed)
	return key, writePublic(dir, key)
}

func writePublic(dir string, key ed25519.PrivateKey) error {
	pub := hex.EncodeToString(key.Public().(ed25519.PublicKey))
	return os.WriteFile(filepath.Join(dir, "sim-root.pub"), []byte(pub+"\n"), 0o644)
}
