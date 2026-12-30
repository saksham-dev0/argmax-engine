// Package attest defines attestation documents and how clients verify them.
//
// A document carries a signed report. The report states what code was loaded
// (the measurement) and 64 bytes chosen by the enclave (the report data). We
// use the report data to bind the enclave's TLS key and the client's nonce.
// AMD SEV-SNP and Intel TDX reports have fields of the same sizes.
package attest

import (
	"context"
	"crypto/ed25519"
	"errors"
	"time"

	"github.com/google/go-sev-guest/verify/trust"
	tdxtrust "github.com/google/go-tdx-guest/verify/trust"
)

// NonceSize is the length in bytes of a client nonce.
const NonceSize = 32

type (
	// Measurement identifies the loaded code. SEV-SNP and TDX both use SHA-384.
	Measurement [48]byte
	// ReportData is the caller-chosen field inside a signed report.
	ReportData [64]byte
	// KeyHash is the SHA-256 of a DER-encoded SubjectPublicKeyInfo.
	KeyHash [32]byte
	// Nonce is a fresh random value chosen by the client for one attestation.
	Nonce [NonceSize]byte
)

// Document is what an enclave serves to clients.
type Document struct {
	Format string `json:"format"`
	Report []byte `json:"report"`
}

// Quoter obtains a signed report over data from the platform.
type Quoter interface {
	Quote(ctx context.Context, data ReportData) (Document, error)
}

// Reasons a document is refused.
var (
	ErrFormat      = errors.New("unsupported or malformed attestation document")
	ErrSimulated   = errors.New("simulated attestation is not allowed")
	ErrSignature   = errors.New("attestation signature is invalid")
	ErrMeasurement = errors.New("measurement mismatch")
	ErrFirmware    = errors.New("host firmware is older than the required minimum")
	ErrGuestPolicy = errors.New("confidential VM settings are unsafe")
	ErrBinding     = errors.New("report is not bound to this TLS key and nonce")
)

// Policy says which enclaves a client accepts. The zero value accepts none.
type Policy struct {
	// Measurements lists the accepted code measurements.
	Measurements []Measurement
	// AllowSimulated accepts reports with no hardware protection. Development only.
	AllowSimulated bool
	// SimulatedRoot is the key that must have signed a simulated report.
	SimulatedRoot ed25519.PublicKey
	// MinFirmware is the lowest accepted SEV-SNP firmware security level. Zero
	// means the level AMD's bulletins ask for. Setting it lower accepts hosts
	// with published attacks against them. It has no effect on Intel hosts,
	// which must always have every fix Intel has announced.
	MinFirmware uint8

	// Tests replace AMD's roots, Intel's service and the clock. Other packages
	// cannot.
	snpRoots map[string][]*trust.AMDRootCerts
	intel    tdxtrust.HTTPSGetter
	now      time.Time
}
