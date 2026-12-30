package attest

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/google/go-sev-guest/abi"
	"github.com/google/go-sev-guest/kds"
	fake "github.com/google/go-sev-guest/testing"
	"github.com/google/go-sev-guest/verify/testdata"
	"github.com/google/go-sev-guest/verify/trust"
)

var (
	snpTime = time.Date(2026, 12, 1, 0, 0, 0, 0, time.UTC)
	chipID  = bytes.Repeat([]byte{7}, abi.ChipIDSize)
)

const milanMinimum = 0x1f // AMD-SB-3059

// Offsets of fields in a report, from AMD's SEV-SNP ABI specification.
const (
	offPolicy    = 0x08
	offVMPL      = 0x30
	offCurrent   = 0x38
	offSigner    = 0x48
	offData      = 0x50
	offCode      = 0x90
	offReported  = 0x180
	offFamily    = 0x188
	offChip      = 0x1a0
	offCommitted = 0x1e0
	offLaunch    = 0x1f0
	signedSize   = 0x2a0
)

const (
	guestSMT       = 1 << 16
	guestReserved  = 1 << 17 // must be one
	guestMigration = 1 << 18
	guestDebug     = 1 << 19
)

// chip is a fake AMD processor with its own fake AMD certificate authority.
type chip struct {
	t      *testing.T
	signer *fake.AmdSigner
	level  uint8
	edit   func(report []byte) // changes made before signing
	certs  bool                // whether the host supplies the chip's certificate
}

func tcb(t *testing.T, level uint8) uint64 {
	t.Helper()
	v, err := kds.ComposeTCBParts(kds.TCBParts{BlSpl: 4, SnpSpl: level, UcodeSpl: 222})
	if err != nil {
		t.Fatal(err)
	}
	return uint64(v)
}

func newChip(t *testing.T, product string, level uint8) *chip {
	t.Helper()
	b := &fake.AmdSignerBuilder{
		Keys: fake.DefaultAmdKeys(), ProductName: product, CSPID: "test", TCB: kds.TCBVersion(tcb(t, level)),
		ArkCreationTime: snpTime, AskCreationTime: snpTime, AsvkCreationTime: snpTime,
		VcekCreationTime: snpTime, VlekCreationTime: snpTime,
	}
	copy(b.HWID[:], chipID)
	// The builder puts level 0 in both certificates unless told otherwise.
	parts := kds.DecomposeTCBVersion(b.TCB)
	b.VcekCustom.Extensions = fake.CustomExtensions(parts, chipID, "", product)
	b.VlekCustom.Extensions = fake.CustomExtensions(parts, nil, "test", product)
	s, err := b.TestOnlyCertChain()
	if err != nil {
		t.Fatal(err)
	}
	return &chip{t: t, signer: s, level: level, certs: true}
}

func (c *chip) roots(line string) map[string][]*trust.AMDRootCerts {
	return map[string][]*trust.AMDRootCerts{line: {{
		ProductLine:  line,
		ProductCerts: &trust.ProductCerts{Ark: c.signer.Ark, Ask: c.signer.Ask, Asvk: c.signer.Asvk},
	}}}
}

// GetRawQuote plays the part of the guest device.
func (c *chip) GetRawQuote(data [64]byte) ([]byte, error) {
	raw := fake.TestRawReport(data)
	r := raw[:abi.ReportSize]
	binary.LittleEndian.PutUint64(r[offPolicy:], guestSMT|guestReserved)
	for _, off := range []int{offCurrent, offReported, offCommitted, offLaunch} {
		binary.LittleEndian.PutUint64(r[off:], tcb(c.t, c.level))
	}
	copy(r[offCode:], goodCode[:])
	copy(r[offChip:], chipID)
	if c.edit != nil {
		c.edit(r)
	}
	x, y, err := c.signer.Sign(abi.SignedComponent(r))
	if err != nil {
		return nil, err
	}
	if err := abi.SetSignature(x, y, r); err != nil {
		return nil, err
	}
	if !c.certs {
		return r, nil
	}
	table, err := c.signer.CertTableBytes()
	return slices.Concat(r, table), err
}

// document returns a report from the chip and a policy that trusts its maker.
func (c *chip) document(line string) (Document, Policy) {
	c.t.Helper()
	q, err := newSNP(context.Background(), c, nil)
	if err != nil {
		c.t.Fatal(err)
	}
	doc, err := q.Quote(context.Background(), Bind(goodKey, goodNonce))
	if err != nil {
		c.t.Fatal(err)
	}
	return doc, Policy{Measurements: []Measurement{goodCode}, snpRoots: c.roots(line), now: snpTime.Add(time.Hour)}
}

func TestSNPAcceptsPatchedHost(t *testing.T) {
	doc, policy := newChip(t, "Milan-B1", milanMinimum).document("Milan")
	if doc.Format != FormatSNP {
		t.Fatalf("format %q", doc.Format)
	}
	if err := policy.Verify(doc, goodKey, goodNonce); err != nil {
		t.Fatalf("valid report refused: %v", err)
	}
}

func TestSNPRefuses(t *testing.T) {
	tests := []struct {
		name   string
		mutate func(*Document, *Policy, *KeyHash, *Nonce)
		want   error
	}{
		{"empty report", func(d *Document, _ *Policy, _ *KeyHash, _ *Nonce) { d.Report = nil }, ErrFormat},
		{"truncated report", func(d *Document, _ *Policy, _ *KeyHash, _ *Nonce) { d.Report = d.Report[:100] }, ErrFormat},
		{"certificate missing", func(d *Document, _ *Policy, _ *KeyHash, _ *Nonce) { d.Report = d.Report[:abi.ReportSize] }, ErrFormat},
		{"certificate is junk", func(d *Document, _ *Policy, _ *KeyHash, _ *Nonce) {
			d.Report = append(d.Report[:abi.ReportSize:abi.ReportSize], "junk"...)
		}, ErrSignature},
		{"signer is not AMD", func(_ *Document, p *Policy, _ *KeyHash, _ *Nonce) { p.snpRoots = nil }, ErrSignature},
		{"certificate expired", func(_ *Document, p *Policy, _ *KeyHash, _ *Nonce) { p.now = snpTime.AddDate(60, 0, 0) }, ErrSignature},
		{"wrong measurement", func(_ *Document, p *Policy, _ *KeyHash, _ *Nonce) { p.Measurements = []Measurement{{9}} }, ErrMeasurement},
		{"no accepted measurements", func(_ *Document, p *Policy, _ *KeyHash, _ *Nonce) { p.Measurements = nil }, ErrMeasurement},
		{"different TLS key", func(_ *Document, _ *Policy, k *KeyHash, _ *Nonce) { k[31] ^= 1 }, ErrBinding},
		{"replayed nonce", func(_ *Document, _ *Policy, _ *KeyHash, n *Nonce) { n[31] ^= 1 }, ErrBinding},
		{"presented as simulated", func(d *Document, _ *Policy, _ *KeyHash, _ *Nonce) { d.Format = FormatSimulated }, ErrSimulated},
	}
	c := newChip(t, "Milan-B1", milanMinimum)
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			doc, policy := c.document("Milan")
			key, nonce := goodKey, goodNonce
			tt.mutate(&doc, &policy, &key, &nonce)
			if err := policy.Verify(doc, key, nonce); !errors.Is(err, tt.want) {
				t.Fatalf("got %v, want %v", err, tt.want)
			}
		})
	}
}

func TestSNPRefusesUnsafeGuests(t *testing.T) {
	policy := func(bits uint64) func([]byte) {
		return func(r []byte) { binary.LittleEndian.PutUint64(r[offPolicy:], guestSMT|guestReserved|bits) }
	}
	for name, edit := range map[string]func([]byte){
		"host may debug the VM":         policy(guestDebug),
		"host may migrate the VM":       policy(guestMigration),
		"report from a lower privilege": func(r []byte) { r[offVMPL] = 1 },
		"certificate for other firmware": func(r []byte) {
			binary.LittleEndian.PutUint64(r[offReported:], tcb(t, milanMinimum+1))
			binary.LittleEndian.PutUint64(r[offCurrent:], tcb(t, milanMinimum+1))
		},
		"another chip's certificate": func(r []byte) { r[offChip] ^= 1 },
	} {
		t.Run(name, func(t *testing.T) {
			c := newChip(t, "Milan-B1", milanMinimum)
			c.edit = edit
			doc, p := c.document("Milan")
			if err := p.Verify(doc, goodKey, goodNonce); !errors.Is(err, ErrGuestPolicy) {
				t.Fatalf("got %v, want %v", err, ErrGuestPolicy)
			}
		})
	}
}

func TestSNPRefusesOldFirmware(t *testing.T) {
	t.Run("whole host is old", func(t *testing.T) {
		doc, p := newChip(t, "Milan-B1", milanMinimum-1).document("Milan")
		err := p.Verify(doc, goodKey, goodNonce)
		if !errors.Is(err, ErrFirmware) || !strings.Contains(err.Error(), "30") || !strings.Contains(err.Error(), "31") {
			t.Fatalf("got %v, want %v naming both levels", err, ErrFirmware)
		}
		p.MinFirmware = milanMinimum - 1
		if err := p.Verify(doc, goodKey, goodNonce); err != nil {
			t.Fatalf("explicit lower minimum refused: %v", err)
		}
	})
	// A host can start a VM on old firmware and update later, or keep the right
	// to go back. Either way the old firmware's flaws still apply.
	for name, off := range map[string]int{"VM started on old firmware": offLaunch, "host can roll back": offCommitted} {
		t.Run(name, func(t *testing.T) {
			c := newChip(t, "Milan-B1", milanMinimum)
			c.edit = func(r []byte) { binary.LittleEndian.PutUint64(r[off:], tcb(t, milanMinimum-1)) }
			doc, p := c.document("Milan")
			if err := p.Verify(doc, goodKey, goodNonce); !errors.Is(err, ErrFirmware) {
				t.Fatalf("got %v, want %v", err, ErrFirmware)
			}
		})
	}
	// Signing keys differ per firmware level, so flawed old firmware may have
	// leaked the old level's key. That key can sign claims of new firmware.
	t.Run("signed with the old firmware's key", func(t *testing.T) {
		c := newChip(t, "Milan-B1", milanMinimum-1)
		c.edit = func(r []byte) {
			for _, off := range []int{offCurrent, offCommitted, offLaunch} {
				binary.LittleEndian.PutUint64(r[off:], tcb(t, milanMinimum))
			}
		}
		doc, p := c.document("Milan")
		if err := p.Verify(doc, goodKey, goodNonce); !errors.Is(err, ErrFirmware) {
			t.Fatalf("got %v, want %v", err, ErrFirmware)
		}
	})
	t.Run("each product has its own minimum", func(t *testing.T) {
		doc, p := newChip(t, "Genoa-B1", 0x1e).document("Genoa")
		if err := p.Verify(doc, goodKey, goodNonce); err != nil {
			t.Fatalf("patched Genoa refused: %v", err)
		}
	})
}

func TestSNPRefusesAnyFlippedSignedByte(t *testing.T) {
	doc, policy := newChip(t, "Milan-B1", milanMinimum).document("Milan")
	for i := range signedSize {
		doc.Report[i] ^= 1
		if err := policy.Verify(doc, goodKey, goodNonce); !errors.Is(err, ErrSignature) && !errors.Is(err, ErrFormat) {
			t.Fatalf("byte %#x flipped: got %v", i, err)
		}
		doc.Report[i] ^= 1
	}
}

// The library's sample came from a real AMD processor. It checks our use of
// AMD's own published roots, which the fake chip cannot do.
func TestSNPChecksGenuineReportAgainstAMD(t *testing.T) {
	genuine := func() Document {
		return Document{FormatSNP, slices.Concat(testdata.AttestationBytes[:abi.ReportSize], testdata.VcekBytes)}
	}
	at := time.Date(2023, 1, 1, 0, 0, 0, 0, time.UTC)

	// Its signature is good, so what stops it is its age, then its debug mode.
	if err := (Policy{now: at}).Verify(genuine(), goodKey, goodNonce); !errors.Is(err, ErrFirmware) {
		t.Fatalf("got %v, want %v", err, ErrFirmware)
	}
	if err := (Policy{now: at, MinFirmware: 5}).Verify(genuine(), goodKey, goodNonce); !errors.Is(err, ErrGuestPolicy) {
		t.Fatalf("got %v, want %v", err, ErrGuestPolicy)
	}
	forged := genuine()
	forged.Report[offCode] ^= 1
	if err := (Policy{now: at}).Verify(forged, goodKey, goodNonce); !errors.Is(err, ErrSignature) {
		t.Fatalf("got %v, want %v", err, ErrSignature)
	}
	other := newChip(t, "Milan-B1", milanMinimum)
	if err := (Policy{now: snpTime.Add(time.Hour), snpRoots: other.roots("Milan")}).Verify(genuine(), goodKey, goodNonce); !errors.Is(err, ErrSignature) {
		t.Fatalf("got %v, want %v", err, ErrSignature)
	}
}

// kdsStub counts requests to AMD's certificate service.
type kdsStub struct {
	cert []byte
	urls []string
}

func (k *kdsStub) Get(url string) ([]byte, error) {
	k.urls = append(k.urls, url)
	if k.cert == nil {
		return nil, errors.New("service is down")
	}
	return k.cert, nil
}

func TestSNPFetchesMissingCertificateOnce(t *testing.T) {
	c := newChip(t, "Milan-B1", milanMinimum)
	c.certs = false
	c.edit = func(r []byte) { // version 3 reports name the processor model
		r[0], r[offFamily], r[offFamily+1], r[offFamily+2] = 3, 0x19, 0x01, 0x01
	}
	amd := &kdsStub{cert: c.signer.Vcek.Raw}
	q, err := newSNP(context.Background(), c, amd)
	if err != nil {
		t.Fatal(err)
	}
	if q.Measurement() != goodCode {
		t.Fatalf("measurement %x", q.Measurement())
	}
	policy := Policy{Measurements: []Measurement{goodCode}, snpRoots: c.roots("Milan"), now: snpTime.Add(time.Hour)}
	for range 3 {
		doc, err := q.Quote(context.Background(), Bind(goodKey, goodNonce))
		if err != nil {
			t.Fatal(err)
		}
		if err := policy.Verify(doc, goodKey, goodNonce); err != nil {
			t.Fatal(err)
		}
	}
	if len(amd.urls) != 1 || !strings.HasPrefix(amd.urls[0], "https://kdsintf.amd.com/vcek/v1/Milan/0707") {
		t.Fatalf("requests to AMD: %q", amd.urls)
	}

	if _, err := newSNP(context.Background(), c, &kdsStub{}); err == nil {
		t.Fatal("started without a certificate")
	}
}

type brokenDevice struct{ reply []byte }

func (b brokenDevice) GetRawQuote([64]byte) ([]byte, error) {
	if b.reply == nil {
		return nil, errors.New("device failed")
	}
	return b.reply, nil
}

func TestSNPDeviceFaultsAreErrors(t *testing.T) {
	c := newChip(t, "Milan-B1", milanMinimum)
	stale, err := c.GetRawQuote([64]byte{0xff})
	if err != nil {
		t.Fatal(err)
	}
	for name, reply := range map[string][]byte{"device error": nil, "short reply": {1, 2, 3}, "answer to another request": stale} {
		if _, err := newSNP(context.Background(), brokenDevice{reply}, nil); err == nil {
			t.Errorf("%s: started anyway", name)
		}
	}
}

func TestSNPSignedByCloudKey(t *testing.T) {
	c := newChip(t, "Milan-B1", milanMinimum)
	if c.signer.Vlek == nil {
		t.Fatal("fake chip has no cloud key")
	}
	c.edit = func(r []byte) {
		binary.LittleEndian.PutUint32(r[offSigner:], abi.ComposeSignerInfo(abi.SignerInfo{SigningKey: abi.VlekReportSigner}))
	}
	doc, policy := c.document("Milan")
	if err := policy.Verify(doc, goodKey, goodNonce); err != nil {
		t.Fatalf("report signed by AMD's cloud key refused: %v", err)
	}
}

func FuzzSNP(f *testing.F) {
	f.Add(slices.Concat(testdata.AttestationBytes[:abi.ReportSize], testdata.VcekBytes))
	f.Add([]byte{})
	f.Fuzz(func(t *testing.T, b []byte) {
		if err := (Policy{MinFirmware: 1}).Verify(Document{FormatSNP, b}, goodKey, goodNonce); err == nil {
			t.Fatal("accepted")
		}
	})
}
