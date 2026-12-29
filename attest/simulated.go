package attest

import (
	"context"
	"crypto/ed25519"
	"slices"
)

// FormatSimulated marks reports signed by an ordinary software key.
const FormatSimulated = "confidential-inference/simulated/v1"

const (
	simLabel    = "confidential-inference/simulated-report/v1\x00"
	simBodySize = len(Measurement{}) + len(ReportData{})
	simSize     = simBodySize + ed25519.SignatureSize
)

// Simulator signs reports in software. It provides no protection at all.
type Simulator struct {
	key         ed25519.PrivateKey
	measurement Measurement
}

// NewSimulator returns a Quoter that claims the given measurement.
func NewSimulator(key ed25519.PrivateKey, m Measurement) *Simulator {
	return &Simulator{key, m}
}

// Quote implements Quoter. The report is measurement || data || signature.
func (s *Simulator) Quote(_ context.Context, data ReportData) (Document, error) {
	body := slices.Concat(s.measurement[:], data[:])
	sig := ed25519.Sign(s.key, slices.Concat([]byte(simLabel), body))
	return Document{Format: FormatSimulated, Report: slices.Concat(body, sig)}, nil
}

// openSimulated checks the signature and returns the report's contents.
func openSimulated(root ed25519.PublicKey, report []byte) (m Measurement, data ReportData, err error) {
	if len(report) != simSize {
		return m, data, ErrFormat
	}
	body, sig := report[:simBodySize], report[simBodySize:]
	if len(root) != ed25519.PublicKeySize || !ed25519.Verify(root, slices.Concat([]byte(simLabel), body), sig) {
		return m, data, ErrSignature
	}
	copy(m[:], body)
	copy(data[:], body[len(m):])
	return m, data, nil
}
