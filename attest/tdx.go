package attest

import (
	"context"
	"crypto/sha512"
	"crypto/x509"
	_ "embed"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"slices"
	"strings"
	"time"

	"github.com/google/go-tdx-guest/abi"
	"github.com/google/go-tdx-guest/client"
	pb "github.com/google/go-tdx-guest/proto/tdx"
	"github.com/google/go-tdx-guest/verify"
	"github.com/google/go-tdx-guest/verify/trust"
)

// FormatTDX marks reports signed by an Intel processor. The document's report
// is Intel's quote, which includes the signing certificates.
const FormatTDX = "confidential-inference/tdx/v1"

// ErrPatchList means Intel could not be asked whether the host is up to date.
var ErrPatchList = errors.New("cannot get Intel's list of security updates")

// tdSettings is the only accepted value of a VM's attributes: memory faults
// caused by the host are fatal (bit 28), and nothing else. Debugging (bit 0)
// and migration (bit 29) by the host are therefore refused.
const tdSettings = 1 << 28

// minPatchList is the number of Intel's August 2026 update list, the first to
// include the fixes in INTEL-SA-01436. Older lists call unfixed hosts current.
const minPatchList = 22

// intelRoot is Intel's published root certificate for SGX and TDX.
//
//go:embed intel-root.pem
var intelRoot []byte

// TDXRegisters holds everything the processor measured about a VM: the
// firmware (MRTD), then the four registers the firmware and kernel extend. The
// first of those covers the virtual hardware, the second the program booted.
type TDXRegisters [5][48]byte

// Measurement combines the registers into the one value clients compare.
func (r TDXRegisters) Measurement() Measurement {
	h := sha512.New384()
	h.Write([]byte("confidential-inference/tdx-measurement/v1\x00"))
	for _, v := range r {
		h.Write(v[:])
	}
	return Measurement(h.Sum(nil))
}

func parseTDX(b []byte) (*pb.QuoteV4, error) {
	parsed, err := abi.QuoteToProto(b)
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrFormat, err)
	}
	q, ok := parsed.(*pb.QuoteV4)
	if !ok {
		return nil, fmt.Errorf("%w: quote is %T", ErrFormat, parsed)
	}
	return q, nil
}

// ReadTDX returns the registers a document claims, without checking anything.
func ReadTDX(doc Document) (TDXRegisters, error) {
	if doc.Format != FormatTDX {
		return TDXRegisters{}, fmt.Errorf("%w: %q", ErrFormat, doc.Format)
	}
	q, err := parseTDX(doc.Report)
	if err != nil {
		return TDXRegisters{}, err
	}
	return registers(q.GetTdQuoteBody())
}

func registers(body *pb.TDQuoteBody) (r TDXRegisters, err error) {
	values := slices.Concat([][]byte{body.GetMrTd()}, body.GetRtmrs())
	if len(values) != len(r) {
		return r, fmt.Errorf("%w: %d registers", ErrFormat, len(values))
	}
	for i, v := range values {
		if copy(r[i][:], v) != len(r[i]) || len(v) != len(r[i]) {
			return r, fmt.Errorf("%w: register %d is %d bytes", ErrFormat, i, len(v))
		}
	}
	return r, nil
}

// openTDX checks a quote up to Intel's root and returns its contents.
func (p Policy) openTDX(b []byte) (m Measurement, data ReportData, err error) {
	q, err := parseTDX(b)
	if err != nil {
		return m, data, err
	}
	roots := x509.NewCertPool()
	if !roots.AppendCertsFromPEM(intelRoot) {
		return m, data, errors.New("built-in Intel root certificate is damaged")
	}
	if err := verify.TdxQuote(q, &verify.Options{TrustedRoots: roots, Now: p.now}); err != nil {
		return m, data, fmt.Errorf("%w: %v", ErrSignature, err)
	}
	// The signature is good. Now ask Intel whether this processor's keys are
	// revoked and whether its microcode and TDX module have all known fixes.
	list := &patchList{source: p.intel}
	if list.source == nil {
		list.source = intelService{}
	}
	err = verify.TdxQuote(q, &verify.Options{
		TrustedRoots: roots, Now: p.now, GetCollateral: true, CheckRevocations: true, Getter: list,
	})
	switch {
	case list.err != nil:
		err = list.err
	case err != nil:
		err = fmt.Errorf("%w: %v", ErrFirmware, err)
	}
	if err := errors.Join(err, checkTD(q.GetTdQuoteBody())); err != nil {
		return m, data, err
	}
	regs, err := registers(q.GetTdQuoteBody())
	if err != nil {
		return m, data, err
	}
	copy(data[:], q.GetTdQuoteBody().GetReportData())
	return regs.Measurement(), data, nil
}

// checkTD refuses a VM whose settings let the host look inside.
func checkTD(body *pb.TDQuoteBody) error {
	a := body.GetTdAttributes()
	if len(a) != 8 {
		return fmt.Errorf("%w: attributes are %d bytes", ErrFormat, len(a))
	}
	if got := binary.LittleEndian.Uint64(a); got != tdSettings {
		return fmt.Errorf("%w: TDX attributes are %#x, want %#x", ErrGuestPolicy, got, uint64(tdSettings))
	}
	return nil
}

// patchList asks for Intel's newest update list, which by default Intel holds
// back for months to give clouds time to patch.
type patchList struct {
	source trust.HTTPSGetter
	err    error // the first failure, which the caller could not tell apart
}

// Get implements trust.HTTPSGetter.
func (l *patchList) Get(url string) (map[string][]string, []byte, error) {
	list := strings.Contains(url, "/tdx/certification/")
	if list {
		sep := "?"
		if strings.Contains(url, "?") {
			sep = "&"
		}
		url += sep + "update=early"
	}
	header, body, err := l.source.Get(url)
	if err != nil {
		err = fmt.Errorf("%w: %v", ErrPatchList, err)
	} else if list {
		err = checkListAge(body)
	}
	if err != nil && l.err == nil {
		l.err = err
	}
	return header, body, err
}

func checkListAge(body []byte) error {
	type list struct {
		Number int `json:"tcbEvaluationDataNumber"`
	}
	var v struct {
		TCBInfo         list `json:"tcbInfo"`
		EnclaveIdentity list `json:"enclaveIdentity"`
	}
	if err := json.Unmarshal(body, &v); err != nil {
		return fmt.Errorf("%w: %v", ErrPatchList, err)
	}
	if n := max(v.TCBInfo.Number, v.EnclaveIdentity.Number); n < minPatchList {
		return fmt.Errorf("%w: Intel's update list is number %d, need %d", ErrFirmware, n, minPatchList)
	}
	return nil
}

// intelService fetches from Intel. Everything it returns is signed by Intel.
type intelService struct{}

var intelHTTP = &http.Client{Timeout: 15 * time.Second}

// Get implements trust.HTTPSGetter.
func (intelService) Get(url string) (map[string][]string, []byte, error) {
	res, err := intelHTTP.Get(url)
	if err != nil {
		return nil, nil, err
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		return nil, nil, fmt.Errorf("%s: %s", url, res.Status)
	}
	body, err := io.ReadAll(io.LimitReader(res.Body, 4<<20))
	return res.Header, body, err
}

// TDX obtains quotes from the Intel processor this program runs on.
type TDX struct {
	device    rawQuoter
	registers TDXRegisters
}

// NewTDX opens the TDX guest device and takes a trial quote, so that it fails
// at once on a machine without the hardware. It usually needs root.
func NewTDX(ctx context.Context) (*TDX, error) {
	device, err := client.GetQuoteProvider()
	if err != nil {
		return nil, err
	}
	return newTDX(ctx, device)
}

func newTDX(ctx context.Context, device rawQuoter) (*TDX, error) {
	t := &TDX{device: device}
	doc, err := t.Quote(ctx, ReportData{})
	if err != nil {
		return nil, err
	}
	q, err := parseTDX(doc.Report)
	if err != nil {
		return nil, err
	}
	t.registers, err = registers(q.GetTdQuoteBody())
	return t, err
}

// Registers returns what the processor measured about this VM.
func (t *TDX) Registers() TDXRegisters { return t.registers }

// Measurement returns the registers combined into one value.
func (t *TDX) Measurement() Measurement { return t.registers.Measurement() }

// Quote implements Quoter.
func (t *TDX) Quote(_ context.Context, data ReportData) (Document, error) {
	raw, err := t.device.GetRawQuote(data)
	if err != nil {
		return Document{}, fmt.Errorf("TDX device: %w", err)
	}
	q, err := parseTDX(raw)
	if err != nil {
		return Document{}, fmt.Errorf("TDX device: %w", err)
	}
	if !slices.Equal(q.GetTdQuoteBody().GetReportData(), data[:]) {
		return Document{}, errors.New("TDX device answered a different request")
	}
	return Document{Format: FormatTDX, Report: raw}, nil
}
