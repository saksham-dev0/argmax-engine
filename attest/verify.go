package attest

import (
	"crypto/sha256"
	"crypto/sha512"
	"crypto/x509"
	"encoding/hex"
	"fmt"
	"slices"
)

const bindLabel = "confidential-inference/bind/v1\x00"

// HashKey returns the hash of a certificate's public key.
func HashKey(cert *x509.Certificate) KeyHash {
	return sha256.Sum256(cert.RawSubjectPublicKeyInfo)
}

// Bind computes the report data for a TLS key and nonce. Every input has a
// fixed length, so two different inputs never produce the same hashed bytes.
func Bind(key KeyHash, nonce Nonce) ReportData {
	return sha512.Sum512(slices.Concat([]byte(bindLabel), key[:], nonce[:]))
}

// Verify returns nil only if doc satisfies the policy for this key and nonce.
// The key must come from the live TLS connection, never from the document.
func (p Policy) Verify(doc Document, key KeyHash, nonce Nonce) error {
	var (
		m    Measurement
		data ReportData
		err  error
	)
	switch doc.Format {
	case FormatSimulated:
		if !p.AllowSimulated {
			return ErrSimulated
		}
		m, data, err = openSimulated(p.SimulatedRoot, doc.Report)
	case FormatSNP:
		m, data, err = p.openSNP(doc.Report)
	case FormatTDX:
		m, data, err = p.openTDX(doc.Report)
	default:
		return fmt.Errorf("%w: %q", ErrFormat, doc.Format)
	}
	if err != nil {
		return err
	}
	if !slices.Contains(p.Measurements, m) {
		return fmt.Errorf("%w: server reports %x", ErrMeasurement, m)
	}
	if data != Bind(key, nonce) {
		return ErrBinding
	}
	return nil
}

// ParseMeasurement decodes a measurement from hex.
func ParseMeasurement(s string) (Measurement, error) {
	b, err := hex.DecodeString(s)
	if err != nil {
		return Measurement{}, fmt.Errorf("measurement is not hex: %w", err)
	}
	if len(b) != len(Measurement{}) {
		return Measurement{}, fmt.Errorf("measurement is %d bytes, want %d", len(b), len(Measurement{}))
	}
	return Measurement(b), nil
}
