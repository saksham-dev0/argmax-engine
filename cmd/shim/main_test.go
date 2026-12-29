package main

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"confidential-inference/attest"
)

func TestRefusesToStartWithoutHardwareOrFlag(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if err := run(ctx, []string{"-listen", "127.0.0.1:0"}, &bytes.Buffer{}); err == nil {
		t.Fatal("started without attestation hardware")
	}
}

func TestPrintsItsMeasurement(t *testing.T) {
	var out bytes.Buffer
	if err := run(context.Background(), []string{"-print-measurement"}, &out); err != nil {
		t.Fatal(err)
	}
	if _, err := attest.ParseMeasurement(strings.TrimSpace(out.String())); err != nil {
		t.Fatalf("%q: %v", out.String(), err)
	}
}

func TestSimulatedKeyIsReusedAndPrivate(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "dev")
	a, err := simulatedKey(dir)
	if err != nil || len(a) != ed25519.PrivateKeySize {
		t.Fatalf("key of %d bytes, %v", len(a), err)
	}
	b, err := simulatedKey(dir)
	if err != nil || !a.Equal(b) {
		t.Fatalf("key changed on second use: %v", err)
	}
	info, err := os.Stat(filepath.Join(dir, "sim-root.key"))
	if err != nil || info.Mode().Perm() != 0o600 {
		t.Fatalf("private key file: %v, %v", info, err)
	}
	pub, err := os.ReadFile(filepath.Join(dir, "sim-root.pub"))
	if err != nil || strings.TrimSpace(string(pub)) != hex.EncodeToString(a.Public().(ed25519.PublicKey)) {
		t.Fatalf("public key file: %q, %v", pub, err)
	}
}

func TestDamagedSimulatedKeyIsAnError(t *testing.T) {
	dir := t.TempDir()
	os.WriteFile(filepath.Join(dir, "sim-root.key"), []byte("junk"), 0o600)
	if _, err := simulatedKey(dir); err == nil {
		t.Fatal("damaged key accepted")
	}
}
