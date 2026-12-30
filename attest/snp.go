package attest

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sync"

	"github.com/google/go-sev-guest/abi"
	"github.com/google/go-sev-guest/client"
	"github.com/google/go-sev-guest/kds"
	spb "github.com/google/go-sev-guest/proto/sevsnp"
	"github.com/google/go-sev-guest/validate"
	"github.com/google/go-sev-guest/verify"
	"github.com/google/go-sev-guest/verify/trust"
)

// FormatSNP marks reports signed by an AMD processor. The document's report is
// AMD's fixed-size attestation report followed by the certificate of the key
// that signed it. Clients already hold AMD's root and intermediate keys.
const FormatSNP = "confidential-inference/sev-snp/v1"

// minFirmware is the SNP firmware level that fixes CVE-2026-0462, with which a
// malicious host could forge measurements (AMD-SB-3059, November 2026). Turin
// is left out because its version numbers are laid out differently.
var minFirmware = map[string]uint8{"Milan": 0x1f, "Genoa": 0x1e}

// openSNP checks a report up to AMD's root and returns its contents.
func (p Policy) openSNP(b []byte) (m Measurement, data ReportData, err error) {
	if len(b) <= abi.ReportSize {
		return m, data, ErrFormat
	}
	report, err := abi.ReportToProto(b[:abi.ReportSize])
	if err != nil {
		return m, data, fmt.Errorf("%w: %v", ErrFormat, err)
	}
	signer, err := abi.ParseSignerInfo(report.GetSignerInfo())
	if err != nil {
		return m, data, fmt.Errorf("%w: %v", ErrFormat, err)
	}
	att := &spb.Attestation{Report: report, CertificateChain: &spb.CertificateChain{}}
	switch cert := b[abi.ReportSize:]; signer.SigningKey {
	case abi.VcekReportSigner:
		att.CertificateChain.VcekCert = cert
	case abi.VlekReportSigner:
		att.CertificateChain.VlekCert = cert
	default:
		return m, data, fmt.Errorf("%w: unknown signing key", ErrSignature)
	}
	if err := verify.SnpAttestation(att, &verify.Options{
		DisableCertFetching: true,
		TrustedRoots:        p.snpRoots, // nil means AMD's published roots
		Now:                 p.now,
	}); err != nil {
		return m, data, fmt.Errorf("%w: %v", ErrSignature, err)
	}
	if err := p.checkFirmware(report, b[abi.ReportSize:], signer.SigningKey); err != nil {
		return m, data, err
	}
	// Anything not listed here, such as debugging or migration by the host, is
	// refused. Provisional firmware is safe because checkFirmware also covers
	// the version the host could roll back to.
	mostPrivileged := 0
	if err := validate.SnpAttestation(att, &validate.Options{
		GuestPolicy:               abi.SnpPolicy{SMT: true},
		VMPL:                      &mostPrivileged,
		PermitProvisionalFirmware: true,
	}); err != nil {
		return m, data, fmt.Errorf("%w: %v", ErrGuestPolicy, err)
	}
	copy(m[:], report.GetMeasurement())
	copy(data[:], report.GetReportData())
	return m, data, nil
}

// checkFirmware refuses a host whose firmware is, was at VM launch, or could
// again become older than the minimum.
func (p Policy) checkFirmware(report *spb.Report, der []byte, key abi.ReportSigner) error {
	cert, err := trust.ParseCert(der)
	if err != nil {
		return fmt.Errorf("%w: %v", ErrSignature, err)
	}
	exts, err := kds.CertificateExtensions(cert, key)
	if err != nil {
		return fmt.Errorf("%w: %v", ErrSignature, err)
	}
	line := kds.ProductLineOfProductName(exts.ProductName)
	want, known := minFirmware[line]
	if !known {
		return fmt.Errorf("%w: no minimum is known for AMD %q processors", ErrFirmware, line)
	}
	if p.MinFirmware != 0 {
		want = p.MinFirmware
	}
	for _, v := range []struct {
		name string
		tcb  uint64
	}{
		{"runs", report.GetReportedTcb()},
		{"launched this VM on", report.GetLaunchTcb()},
		{"can roll back to", report.GetCommittedTcb()},
	} {
		if got := kds.DecomposeTCBVersion(kds.TCBVersion(v.tcb)).SnpSpl; got < want {
			return fmt.Errorf("%w: AMD %s host %s level %d, need %d", ErrFirmware, line, v.name, got, want)
		}
	}
	return nil
}

type rawQuoter interface {
	GetRawQuote(data [64]byte) ([]byte, error)
}

// SNP obtains reports from the AMD processor this program runs on.
type SNP struct {
	device      rawQuoter
	getter      trust.HTTPSGetter
	measurement Measurement

	mu   sync.Mutex
	url  string // where cert came from
	cert []byte // the chip's certificate, if the host did not supply it
}

// NewSNP opens the SEV-SNP guest device and takes a trial report, so that it
// fails at once on a machine without the hardware. It usually needs root.
func NewSNP(ctx context.Context) (*SNP, error) {
	device, err := client.GetQuoteProvider()
	if err != nil {
		return nil, err
	}
	return newSNP(ctx, device, trust.DefaultHTTPSGetter())
}

func newSNP(ctx context.Context, device rawQuoter, getter trust.HTTPSGetter) (*SNP, error) {
	s := &SNP{device: device, getter: getter}
	doc, err := s.Quote(ctx, ReportData{})
	if err != nil {
		return nil, err
	}
	report, err := abi.ReportToProto(doc.Report[:abi.ReportSize])
	if err != nil {
		return nil, err
	}
	copy(s.measurement[:], report.GetMeasurement())
	return s, nil
}

// Measurement returns the launch measurement the processor reports for this VM.
func (s *SNP) Measurement() Measurement { return s.measurement }

// Quote implements Quoter.
func (s *SNP) Quote(ctx context.Context, data ReportData) (Document, error) {
	raw, err := s.device.GetRawQuote(data)
	if err != nil {
		return Document{}, fmt.Errorf("SEV-SNP device: %w", err)
	}
	att, err := abi.ReportCertsToProto(raw)
	if err != nil {
		return Document{}, fmt.Errorf("SEV-SNP device: %w", err)
	}
	if !slices.Equal(att.GetReport().GetReportData(), data[:]) {
		return Document{}, errors.New("SEV-SNP device answered a different request")
	}
	cert, err := s.certificate(ctx, att)
	if err != nil {
		return Document{}, err
	}
	return Document{Format: FormatSNP, Report: slices.Concat(raw[:abi.ReportSize], cert)}, nil
}

// certificate returns the certificate of the key that signed the report. The
// host normally supplies it. If not, AMD's public service has it, under a name
// that changes only when the host's firmware does.
func (s *SNP) certificate(ctx context.Context, att *spb.Attestation) ([]byte, error) {
	report, chain := att.GetReport(), att.GetCertificateChain()
	signer, err := abi.ParseSignerInfo(report.GetSignerInfo())
	if err != nil {
		return nil, err
	}
	if signer.SigningKey == abi.VlekReportSigner {
		if len(chain.GetVlekCert()) == 0 {
			return nil, errors.New("the host signs with a cloud key but did not supply its certificate")
		}
		return chain.GetVlekCert(), nil
	}
	if len(chain.GetVcekCert()) != 0 {
		return chain.GetVcekCert(), nil
	}
	if report.GetCpuid1EaxFms() == 0 {
		return nil, errors.New("the host supplied no certificate and its firmware does not name the processor")
	}
	line := kds.ProductLineFromFms(report.GetCpuid1EaxFms())
	url := kds.VCEKCertURL(line, report.GetChipId(), kds.TCBVersion(report.GetReportedTcb()))

	s.mu.Lock()
	defer s.mu.Unlock()
	if s.url != url {
		cert, err := trust.GetWith(ctx, s.getter, url)
		if err != nil {
			return nil, fmt.Errorf("fetch chip certificate from AMD: %w", err)
		}
		s.url, s.cert = url, cert
	}
	return s.cert, nil
}
