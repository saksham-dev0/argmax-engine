package attest

import (
	"context"
	"crypto/sha512"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/google/go-tdx-guest/abi"
	pb "github.com/google/go-tdx-guest/proto/tdx"
)

// The quote in testdata came from a Google Cloud confidential VM on 30 December
// 2026, together with Intel's answers about that processor on the same day.
var tdxTime = time.Date(2026, 12, 30, 10, 0, 0, 0, time.UTC)

// Registers of that VM, worked out from its firmware event log and not from
// the quote.
const (
	tdxMRTD  = "8fd75eca6224a7adfb22d3c65d41cd0e8ba0e5d9a67d97f084fafa9aa2c1eff61829137cfd58e7e3cdaa7602c58912c5"
	tdxRTMR0 = "11e3a24fc7cf970c5b238a795db6dc5ff79b706575c0a6b717d39f56925dffc22c8be2eeff278f37e3a2e6f70381ff38"
	tdxRTMR1 = "e8264474692183614cc18523145bbfd5953475211aba74bbd8a7e1f04e609396a60775e20f27aba51bbc1db60a4a8c0a"
	tdxRTMR2 = "4713a81c9b66bdb4e15ff4e2524abbe20d4372982c32e4d920d582616f4ab891503ee8a375913e543dd80dd778ee1ef8"
)

// Offsets of fields in a quote: a 48-byte header, then Intel's TD report body.
const (
	quoteSigned = 48 + 584
	quoteRTMR0  = 48 + 328
	quoteData   = 48 + 520
)

var tdxKey, tdxNonce = KeyHash(slices.Repeat([]byte{1}, 32)), Nonce(slices.Repeat([]byte{2}, 32))

func tdxFile(t *testing.T, name string) []byte {
	t.Helper()
	b, err := os.ReadFile("testdata/tdx/" + name)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// intelReplay answers with what Intel's service said when the quote was taken.
type intelReplay struct {
	answers map[string]struct {
		Header map[string][]string
		Body   []byte
	}
	urls []string
	swap func(url string) string
}

func newIntelReplay(t *testing.T) *intelReplay {
	t.Helper()
	r := &intelReplay{}
	if err := json.Unmarshal(tdxFile(t, "intel.json"), &r.answers); err != nil {
		t.Fatal(err)
	}
	return r
}

func (r *intelReplay) Get(url string) (map[string][]string, []byte, error) {
	r.urls = append(r.urls, url)
	if r.swap != nil {
		url = r.swap(url)
	}
	a, ok := r.answers[url]
	if !ok {
		return nil, nil, errors.New("service is down")
	}
	return a.Header, a.Body, nil
}

func genuineTDX(t *testing.T) (Document, Policy, *intelReplay) {
	t.Helper()
	regs, err := hex.DecodeString(tdxMRTD + tdxRTMR0 + tdxRTMR1 + tdxRTMR2 + strings.Repeat("00", 48))
	if err != nil {
		t.Fatal(err)
	}
	m := Measurement(sha512.Sum384(append([]byte("confidential-inference/tdx-measurement/v1\x00"), regs...)))
	intel := newIntelReplay(t)
	return Document{FormatTDX, tdxFile(t, "quote.bin")}, Policy{Measurements: []Measurement{m}, now: tdxTime, intel: intel}, intel
}

func TestTDXAcceptsGenuinePatchedHost(t *testing.T) {
	doc, policy, _ := genuineTDX(t)
	if err := policy.Verify(doc, tdxKey, tdxNonce); err != nil {
		t.Fatalf("genuine quote refused: %v", err)
	}
}

func TestTDXRefuses(t *testing.T) {
	for _, tt := range []struct {
		name   string
		mutate func(*Document, *Policy, *KeyHash, *Nonce)
		want   error
	}{
		{"empty quote", func(d *Document, _ *Policy, _ *KeyHash, _ *Nonce) { d.Report = nil }, ErrFormat},
		{"truncated quote", func(d *Document, _ *Policy, _ *KeyHash, _ *Nonce) { d.Report = d.Report[:700] }, ErrFormat},
		{"certificates expired", func(_ *Document, p *Policy, _ *KeyHash, _ *Nonce) { p.now = tdxTime.AddDate(60, 0, 0) }, ErrSignature},
		{"wrong measurement", func(_ *Document, p *Policy, _ *KeyHash, _ *Nonce) { p.Measurements = []Measurement{{9}} }, ErrMeasurement},
		{"no accepted measurements", func(_ *Document, p *Policy, _ *KeyHash, _ *Nonce) { p.Measurements = nil }, ErrMeasurement},
		{"different TLS key", func(_ *Document, _ *Policy, k *KeyHash, _ *Nonce) { k[31] ^= 1 }, ErrBinding},
		{"replayed nonce", func(_ *Document, _ *Policy, _ *KeyHash, n *Nonce) { n[31] ^= 1 }, ErrBinding},
		{"presented as SEV-SNP", func(d *Document, _ *Policy, _ *KeyHash, _ *Nonce) { d.Format = FormatSNP }, ErrFormat},
		{"presented as simulated", func(d *Document, _ *Policy, _ *KeyHash, _ *Nonce) { d.Format = FormatSimulated }, ErrSimulated},
	} {
		t.Run(tt.name, func(t *testing.T) {
			doc, policy, _ := genuineTDX(t)
			key, nonce := tdxKey, tdxNonce
			tt.mutate(&doc, &policy, &key, &nonce)
			if err := policy.Verify(doc, key, nonce); !errors.Is(err, tt.want) {
				t.Fatalf("got %v, want %v", err, tt.want)
			}
		})
	}
}

func TestTDXRefusesAnyFlippedSignedByte(t *testing.T) {
	doc, policy, intel := genuineTDX(t)
	for i := range quoteSigned {
		doc.Report[i] ^= 1
		if err := policy.Verify(doc, tdxKey, tdxNonce); !errors.Is(err, ErrSignature) && !errors.Is(err, ErrFormat) {
			t.Fatalf("byte %#x flipped: got %v", i, err)
		}
		doc.Report[i] ^= 1
	}
	if len(intel.urls) != 0 {
		t.Fatal("asked Intel about a quote with a bad signature")
	}
}

// Every register must count, or that part of the machine could change unseen.
func TestTDXMeasurementCoversEveryRegister(t *testing.T) {
	seen := map[Measurement]int{TDXRegisters{}.Measurement(): -1}
	for i := range len(TDXRegisters{}) {
		var r TDXRegisters
		r[i][47] = 1
		m := r.Measurement()
		if j, dup := seen[m]; dup {
			t.Fatalf("registers %d and %d give the same measurement", i, j)
		}
		seen[m] = i
	}
}

// Intel's service answers from an older list unless asked for the early one.
// On 30 December 2026 the older list still passed hosts without the August 2026
// fixes (INTEL-SA-01436).
func TestTDXUsesIntelsNewestPatchList(t *testing.T) {
	doc, policy, intel := genuineTDX(t)
	if err := policy.Verify(doc, tdxKey, tdxNonce); err != nil {
		t.Fatal(err)
	}
	asked := 0
	for _, u := range intel.urls {
		if strings.Contains(u, "/tdx/") {
			asked++
			if !strings.Contains(u, "update=early") {
				t.Errorf("asked for the older list: %s", u)
			}
		}
	}
	if asked != 2 {
		t.Fatalf("%d patch lists requested, want 2: %q", asked, intel.urls)
	}

	for _, part := range []string{"/tcb?", "/qe/identity"} {
		intel.swap = func(u string) string { // answer with the older list anyway
			if strings.Contains(u, part) {
				return strings.NewReplacer("&update=early", "", "?update=early", "").Replace(u)
			}
			return u
		}
		if err := policy.Verify(doc, tdxKey, tdxNonce); !errors.Is(err, ErrFirmware) {
			t.Fatalf("older %s list: got %v, want %v", part, err, ErrFirmware)
		}
	}
}

func TestTDXRefusesOldHost(t *testing.T) {
	_, policy, _ := genuineTDX(t)
	old := Document{FormatTDX, tdxFile(t, "old-quote.bin")} // genuine, from 2023
	err := policy.Verify(old, tdxKey, tdxNonce)
	if !errors.Is(err, ErrFirmware) {
		t.Fatalf("got %v, want %v", err, ErrFirmware)
	}
	// That VM also ran with other settings. Both reasons must be reported.
	if !errors.Is(err, ErrGuestPolicy) {
		t.Fatalf("got %v, want %v as well", err, ErrGuestPolicy)
	}
}

func TestTDXRefusesWhenIntelCannotBeAsked(t *testing.T) {
	for _, part := range []string{"/tcb?", "/qe/identity", "/pckcrl?", "RootCA.der"} {
		doc, policy, intel := genuineTDX(t)
		intel.swap = func(u string) string {
			if strings.Contains(u, part) {
				return "down"
			}
			return u
		}
		if err := policy.Verify(doc, tdxKey, tdxNonce); !errors.Is(err, ErrPatchList) {
			t.Fatalf("%s: got %v, want %v", part, err, ErrPatchList)
		}
	}
}

func TestTDXRefusesUnsafeGuests(t *testing.T) {
	body := func() *pb.TDQuoteBody {
		q, err := abi.QuoteToProto(tdxFile(t, "quote.bin"))
		if err != nil {
			t.Fatal(err)
		}
		return q.(*pb.QuoteV4).GetTdQuoteBody()
	}
	if err := checkTD(body()); err != nil {
		t.Fatalf("genuine VM refused: %v", err)
	}
	for name, bit := range map[string]int{"host may debug the VM": 0, "host may migrate the VM": 29, "unknown setting": 40} {
		b := body()
		b.TdAttributes[bit/8] ^= 1 << (bit % 8)
		if err := checkTD(b); !errors.Is(err, ErrGuestPolicy) {
			t.Errorf("%s: got %v, want %v", name, err, ErrGuestPolicy)
		}
	}
	b := body()
	b.TdAttributes[3] = 0 // the host could make memory vanish without the kernel noticing
	if err := checkTD(b); !errors.Is(err, ErrGuestPolicy) {
		t.Errorf("memory faults hidden from the kernel: got %v, want %v", err, ErrGuestPolicy)
	}
}

// tdDevice answers like the guest device, reusing the genuine quote.
type tdDevice struct {
	quote []byte
	stuck bool
}

func (d tdDevice) GetRawQuote(data [64]byte) ([]byte, error) {
	q := slices.Clone(d.quote)
	if !d.stuck {
		copy(q[quoteData:], data[:])
	}
	return q, nil
}

func TestTDXQuoter(t *testing.T) {
	doc, policy, _ := genuineTDX(t)
	q, err := newTDX(context.Background(), tdDevice{quote: doc.Report})
	if err != nil {
		t.Fatal(err)
	}
	if q.Measurement() != policy.Measurements[0] {
		t.Fatalf("measurement %x", q.Measurement())
	}
	if got := fmt.Sprintf("%x", q.Registers()[0]); got != tdxMRTD {
		t.Fatalf("MRTD %s", got)
	}
	got, err := q.Quote(context.Background(), Bind(tdxKey, tdxNonce))
	if err != nil {
		t.Fatal(err)
	}
	if err := policy.Verify(got, tdxKey, tdxNonce); err != nil {
		t.Fatalf("quote refused: %v", err)
	}
	if _, err := newTDX(context.Background(), tdDevice{quote: doc.Report, stuck: true}); err == nil {
		t.Fatal("accepted a quote for a different request")
	}
}

func FuzzTDXNeverAcceptsOrPanics(f *testing.F) {
	b, err := os.ReadFile("testdata/tdx/quote.bin")
	if err != nil {
		f.Fatal(err)
	}
	f.Add(b)
	f.Add(b[:quoteRTMR0])
	f.Add([]byte{})
	f.Fuzz(func(t *testing.T, b []byte) {
		if err := (Policy{now: tdxTime, intel: &intelReplay{}}).Verify(Document{FormatTDX, b}, tdxKey, tdxNonce); err == nil {
			t.Fatal("accepted")
		}
	})
}
