// Package measure works out, from the files alone, what a TDX processor will
// report about a VM that boots our image. It never needs the VM.
package measure

import (
	"bytes"
	"cmp"
	"crypto/sha512"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"slices"

	"confidential-inference/attest"
)

// Platform is what the cloud, not our image, decides: its firmware (MRTD) and
// the virtual hardware of one machine type (RTMR0).
type Platform struct{ MRTD, RTMR0 digest }

// Image returns every register of a VM on that platform that boots our disk.
// The last two stay zero, because our kernel starts without a boot loader,
// options from the firmware, or an initial RAM disk.
func Image(p Platform, disk io.ReaderAt, program []byte) (attest.TDXRegisters, error) {
	code, err := RTMR1(disk, program)
	return attest.TDXRegisters{p.MRTD, p.RTMR0, code}, err
}

type digest = [48]byte

const sector = 512

// RTMR1 returns the register that covers the booted program. The firmware
// extends it with these six events when it starts the program on disk.
func RTMR1(disk io.ReaderAt, program []byte) (digest, error) {
	table, err := gptEvent(disk)
	if err != nil {
		return digest{}, err
	}
	code := sha512.New384()
	if err := authenticode(code, program); err != nil {
		return digest{}, err
	}
	var r digest
	for _, d := range []digest{
		sha512.Sum384([]byte("Calling EFI Application from Boot Option")),
		sha512.Sum384(make([]byte, 4)), // separator
		sha512.Sum384(table),
		digest(code.Sum(nil)),
		sha512.Sum384([]byte("Exit Boot Services Invocation")),
		sha512.Sum384([]byte("Exit Boot Services Returned with Success")),
	} {
		r = sha512.Sum384(slices.Concat(r[:], d[:]))
	}
	return r, nil
}

// gptEvent returns the bytes the firmware hashes for a disk's partition table:
// the header, the number of partitions, then the partitions in use.
func gptEvent(disk io.ReaderAt) ([]byte, error) {
	const headerSize, entrySize, maxEntries = 92, 128, 128
	header := make([]byte, headerSize)
	if _, err := disk.ReadAt(header, sector); err != nil {
		return nil, fmt.Errorf("partition table: %w", err)
	}
	if !bytes.HasPrefix(header, []byte("EFI PART")) {
		return nil, errors.New("disk has no GPT partition table")
	}
	start := binary.LittleEndian.Uint64(header[72:])
	count := binary.LittleEndian.Uint32(header[80:])
	size := binary.LittleEndian.Uint32(header[84:])
	if count > maxEntries || size != entrySize || start > 1<<32 {
		return nil, errors.New("unusual GPT partition table")
	}
	entries := make([]byte, count*entrySize)
	if _, err := disk.ReadAt(entries, int64(start)*sector); err != nil {
		return nil, fmt.Errorf("partition table: %w", err)
	}
	var used [][]byte
	for e := range slices.Chunk(entries, entrySize) {
		if [16]byte(e[:16]) != [16]byte{} {
			used = append(used, e)
		}
	}
	number := binary.LittleEndian.AppendUint64(nil, uint64(len(used)))
	return slices.Concat(header, number, slices.Concat(used...)), nil
}

// authenticode writes the parts of a program that firmware hashes to identify
// it: the whole file except the checksum and any signature.
func authenticode(h io.Writer, pe []byte) error {
	bad := errors.New("not a 64-bit EFI program")
	le := binary.LittleEndian
	if len(pe) < 0x40 || !bytes.HasPrefix(pe, []byte("MZ")) {
		return bad
	}
	const coffSize, dirSecurity = 24, 112 + 4*8
	at := uint64(le.Uint32(pe[0x3c:]))
	if at+coffSize+dirSecurity+8 > uint64(len(pe)) || string(pe[at:at+4]) != "PE\x00\x00" {
		return bad
	}
	sections := uint64(le.Uint16(pe[at+6:]))
	opt := at + coffSize
	table := opt + uint64(le.Uint16(pe[at+20:]))
	if le.Uint16(pe[opt:]) != 0x20b || le.Uint32(pe[opt+108:]) <= 4 {
		return bad
	}
	checksum, security := opt+64, opt+dirSecurity
	headers := uint64(le.Uint32(pe[opt+60:]))
	signature := uint64(le.Uint32(pe[security+4:]))
	if headers < security+8 || headers > uint64(len(pe)) || table+sections*40 > headers {
		return bad
	}
	type part struct{ start, size uint64 }
	var parts []part
	for i := range sections {
		h := pe[table+i*40:]
		if p := (part{uint64(le.Uint32(h[20:])), uint64(le.Uint32(h[16:]))}); p.size != 0 {
			parts = append(parts, p)
		}
	}
	slices.SortFunc(parts, func(a, b part) int { return cmp.Compare(a.start, b.start) })

	h.Write(pe[:checksum])
	h.Write(pe[checksum+4 : security])
	h.Write(pe[security+8 : headers])
	end := headers
	for _, p := range parts {
		// Gaps and overlaps would leave bytes unhashed, or hash them twice.
		if p.start != end || p.start+p.size > uint64(len(pe)) {
			return errors.New("program has gaps between its sections")
		}
		h.Write(pe[p.start : p.start+p.size])
		end += p.size
	}
	if end+signature > uint64(len(pe)) {
		return bad
	}
	h.Write(pe[end : uint64(len(pe))-signature])
	return nil
}
