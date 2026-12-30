package measure

import (
	"bytes"
	"crypto/sha256"
	"crypto/sha512"
	"encoding/binary"
	"encoding/hex"
	"os"
	"slices"
	"testing"
)

// realGPT is the partition table event of a Google Cloud TDX VM, and gptDigest
// is what that VM's firmware measured for it.
const gptDigest = "b706cd65c20757ae95f27b9fa73ab1aee7683d99728d215bc378147ea5559ba06d6b51d9391b75e8b3a8293d3dbeca7e"

func realGPT(t *testing.T) []byte {
	t.Helper()
	b, err := os.ReadFile("testdata/gpt-event.bin")
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// realDisk rebuilds the start of that VM's disk from the event.
func realDisk(t *testing.T) []byte {
	t.Helper()
	ev := realGPT(t)
	disk := make([]byte, 34*512)
	copy(disk[512:], ev[:92])
	entries := ev[100:]
	// The event leaves out unused entries. Put them back in between.
	for i := 0; len(entries) > 0; i += 2 {
		copy(disk[2*512+i*128:], entries[:128])
		entries = entries[128:]
	}
	return disk
}

func TestPartitionTableMatchesRealFirmware(t *testing.T) {
	got, err := gptEvent(bytes.NewReader(realDisk(t)))
	if err != nil {
		t.Fatal(err)
	}
	if d := sha512.Sum384(got); hex.EncodeToString(d[:]) != gptDigest {
		t.Fatalf("digest %x, firmware measured %s", d, gptDigest)
	}
}

func TestPartitionTableRefusesBadDisks(t *testing.T) {
	for name, edit := range map[string]func([]byte) []byte{
		"empty":            func([]byte) []byte { return nil },
		"no signature":     func(d []byte) []byte { d[512] = 0; return d },
		"huge entry count": func(d []byte) []byte { binary.LittleEndian.PutUint32(d[512+80:], 1<<30); return d },
		"odd entry size":   func(d []byte) []byte { binary.LittleEndian.PutUint32(d[512+84:], 64); return d },
	} {
		if _, err := gptEvent(bytes.NewReader(edit(realDisk(t)))); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

// tinyPE is a small program file with extra bytes after its last section.
func tinyPE() []byte {
	le := binary.LittleEndian
	b := make([]byte, 0x400)
	copy(b, "MZ")
	le.PutUint32(b[0x3c:], 0x80)
	copy(b[0x80:], "PE\x00\x00")
	le.PutUint16(b[0x84:], 0x8664)   // machine
	le.PutUint16(b[0x86:], 2)        // sections
	le.PutUint16(b[0x94:], 112+16*8) // optional header size
	le.PutUint16(b[0x96:], 0x22)     // executable, 64-bit
	opt := b[0x98:]
	le.PutUint16(opt, 0x20b)
	le.PutUint32(opt[16:], 0x1000)     // entry point
	le.PutUint32(opt[32:], 0x1000)     // section alignment
	le.PutUint32(opt[36:], 0x200)      // file alignment
	le.PutUint32(opt[56:], 0x3000)     // image size
	le.PutUint32(opt[60:], 0x400)      // header size
	le.PutUint32(opt[64:], 0x12345678) // checksum, which is not hashed
	le.PutUint16(opt[68:], 10)         // EFI application
	le.PutUint32(opt[108:], 16)
	sec := opt[112+16*8:]
	for i, s := range []struct {
		name     string
		va, file uint32
	}{{".text", 0x1000, 0x400}, {".data", 0x2000, 0x600}} {
		h := sec[i*40:]
		copy(h, s.name)
		le.PutUint32(h[8:], 0x200)
		le.PutUint32(h[12:], s.va)
		le.PutUint32(h[16:], 0x200)
		le.PutUint32(h[20:], s.file)
		le.PutUint32(h[36:], 0x60000020)
	}
	b = append(b, bytes.Repeat([]byte("code"), 0x80)...)
	b = append(b, bytes.Repeat([]byte("data"), 0x80)...)
	return append(b, "trailing"...)
}

// peDigest is the SHA-256 that pesign computes for the same file.
const peDigest = "3de3c609f56331ce6bb67c6f6ccf8f89e40be2284c18dc0ce43378277a2fef08"

// Firmware hashes sections in the order they have in the file, whatever the
// order of the section table. (pesign follows the table, so it cannot check this.)
func TestProgramHashFollowsFileOrder(t *testing.T) {
	pe := tinyPE()
	const table = 0x98 + 112 + 16*8
	swapped := slices.Concat(pe[:table], pe[table+40:table+80], pe[table:table+40], pe[table+80:])
	got, err := programHash(swapped)
	if err != nil {
		t.Fatal(err)
	}
	// Written out: everything except the checksum and the signature's address.
	if want := sha256.Sum256(slices.Concat(swapped[:0xd8], swapped[0xdc:0x128], swapped[0x130:])); got != want {
		t.Fatalf("got %x, want %x", got, want)
	}
}

func programHash(pe []byte) ([32]byte, error) {
	h := sha256.New()
	err := authenticode(h, pe)
	return [32]byte(h.Sum(nil)), err
}

func TestProgramHashMatchesPesign(t *testing.T) {
	got, err := programHash(tinyPE())
	if err != nil {
		t.Fatal(err)
	}
	if hex.EncodeToString(got[:]) != peDigest {
		t.Fatalf("got %x, pesign says %s", got, peDigest)
	}
}

func TestProgramHashCoversEveryByte(t *testing.T) {
	want, err := programHash(tinyPE())
	if err != nil {
		t.Fatal(err)
	}
	for i := range tinyPE() {
		pe := tinyPE()
		pe[i] ^= 1
		got, err := programHash(pe)
		// The format itself leaves out the checksum and the signature's address.
		skipped := i >= 0xd8 && i < 0xdc || i >= 0x128 && i < 0x130
		if err == nil && got == want && !skipped {
			t.Fatalf("byte %#x is not covered", i)
		}
	}
}

// Firmware would not hash bytes between sections, so they must not exist.
func TestProgramHashRefusesGaps(t *testing.T) {
	pe := tinyPE()
	binary.LittleEndian.PutUint32(pe[0x98+112+16*8+40+20:], 0x608) // .data starts 8 bytes late
	if _, err := programHash(pe); err == nil {
		t.Fatal("accepted bytes that no section holds")
	}
}

func TestProgramHashNeverPanics(t *testing.T) {
	pe := tinyPE()
	for n := range len(pe) {
		programHash(pe[:n])
	}
	for i := range 0x400 {
		bad := slices.Clone(pe)
		bad[i] = 0xff
		programHash(bad)
	}
}

func TestImageRegisters(t *testing.T) {
	disk, pe := realDisk(t), tinyPE()
	r1, err := RTMR1(bytes.NewReader(disk), pe)
	if err != nil {
		t.Fatal(err)
	}
	pe[0x600] ^= 1
	r2, err := RTMR1(bytes.NewReader(disk), pe)
	if err != nil || r1 == r2 {
		t.Fatalf("a changed program gives the same register (%v)", err)
	}
	disk[2*512+56] ^= 1
	r3, err := RTMR1(bytes.NewReader(disk), pe)
	if err != nil || r3 == r2 {
		t.Fatalf("a changed partition gives the same register (%v)", err)
	}
}
