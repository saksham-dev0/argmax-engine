package attest

import (
	"context"
	"crypto/ed25519"
	"encoding/hex"
	"errors"
	"strings"
	"testing"
)

var (
	goodKey   = KeyHash{1}
	goodNonce = Nonce{2}
	goodCode  = Measurement{3}
)

func newKey(t *testing.T) (ed25519.PublicKey, ed25519.PrivateKey) {
	t.Helper()
	pub, priv, err := ed25519.GenerateKey(nil)
	if err != nil {
		t.Fatal(err)
	}
	return pub, priv
}

// fixture returns a valid document and a policy that accepts it.
func fixture(t *testing.T) (Document, Policy) {
	t.Helper()
	pub, priv := newKey(t)
	doc, err := NewSimulator(priv, goodCode).Quote(context.Background(), Bind(goodKey, goodNonce))
	if err != nil {
		t.Fatal(err)
	}
	return doc, Policy{Measurements: []Measurement{goodCode}, AllowSimulated: true, SimulatedRoot: pub}
}

func TestVerifyAcceptsValidDocument(t *testing.T) {
	doc, policy := fixture(t)
	if len(doc.Report) == 0 {
		t.Fatal("simulator produced an empty report")
	}
	if err := policy.Verify(doc, goodKey, goodNonce); err != nil {
		t.Fatalf("valid document refused: %v", err)
	}
}

func TestVerifyRefuses(t *testing.T) {
	otherRoot, _ := newKey(t)
	tests := []struct {
		name   string
		mutate func(*Document, *Policy, *KeyHash, *Nonce)
		want   error
	}{
		{"simulated report without the flag", func(_ *Document, p *Policy, _ *KeyHash, _ *Nonce) { p.AllowSimulated = false }, ErrSimulated},
		{"unknown format", func(d *Document, _ *Policy, _ *KeyHash, _ *Nonce) { d.Format = "other" }, ErrFormat},
		{"empty report", func(d *Document, _ *Policy, _ *KeyHash, _ *Nonce) { d.Report = nil }, ErrFormat},
		{"trailing bytes", func(d *Document, _ *Policy, _ *KeyHash, _ *Nonce) { d.Report = append(d.Report, 0) }, ErrFormat},
		{"signer is not the trusted root", func(_ *Document, p *Policy, _ *KeyHash, _ *Nonce) { p.SimulatedRoot = otherRoot }, ErrSignature},
		{"no trusted root", func(_ *Document, p *Policy, _ *KeyHash, _ *Nonce) { p.SimulatedRoot = nil }, ErrSignature},
		{"wrong measurement", func(_ *Document, p *Policy, _ *KeyHash, _ *Nonce) { p.Measurements = []Measurement{{9}} }, ErrMeasurement},
		{"no accepted measurements", func(_ *Document, p *Policy, _ *KeyHash, _ *Nonce) { p.Measurements = nil }, ErrMeasurement},
		{"different TLS key", func(_ *Document, _ *Policy, k *KeyHash, _ *Nonce) { k[31] ^= 1 }, ErrBinding},
		{"replayed nonce", func(_ *Document, _ *Policy, _ *KeyHash, n *Nonce) { n[31] ^= 1 }, ErrBinding},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			doc, policy := fixture(t)
			key, nonce := goodKey, goodNonce
			tt.mutate(&doc, &policy, &key, &nonce)
			if err := policy.Verify(doc, key, nonce); !errors.Is(err, tt.want) {
				t.Fatalf("got %v, want %v", err, tt.want)
			}
		})
	}
}

func TestVerifyRefusesAnyFlippedReportByte(t *testing.T) {
	doc, policy := fixture(t)
	if len(doc.Report) == 0 {
		t.Fatal("simulator produced an empty report")
	}
	for i := range doc.Report {
		doc.Report[i] ^= 1
		if err := policy.Verify(doc, goodKey, goodNonce); !errors.Is(err, ErrSignature) {
			t.Fatalf("byte %d flipped: got %v, want %v", i, err, ErrSignature)
		}
		doc.Report[i] ^= 1
	}
}

func TestParseMeasurement(t *testing.T) {
	want := Measurement{0xab, 47: 0xcd}
	got, err := ParseMeasurement(hex.EncodeToString(want[:]))
	if err != nil || got != want {
		t.Fatalf("got %x, %v", got, err)
	}
	for _, bad := range []string{"", "zz", strings.Repeat("a", 94), strings.Repeat("a", 98)} {
		if _, err := ParseMeasurement(bad); err == nil {
			t.Errorf("accepted %q", bad)
		}
	}
}
