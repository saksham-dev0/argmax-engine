package main

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestReleaseSurvivesWritingAndReading(t *testing.T) {
	var r release
	for i := range r.registers() {
		*r.registers()[i] = strings.Repeat("ab", 47) + "0" + string(rune('0'+i))
	}
	path := filepath.Join(t.TempDir(), "platform.json")
	var out bytes.Buffer
	if err := r.write(&out); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, out.Bytes(), 0o600); err != nil {
		t.Fatal(err)
	}
	p, err := readPlatform(path)
	if err != nil {
		t.Fatal(err)
	}
	if p.MRTD[47] != 0 || p.RTMR0[47] != 1 || p.MRTD[0] != 0xab {
		t.Fatalf("platform %x", p)
	}
}

func TestRefusesBadInput(t *testing.T) {
	dir := t.TempDir()
	short := filepath.Join(dir, "short.json")
	os.WriteFile(short, []byte(`{"mrtd":"ab","rtmr0":"cd"}`), 0o600)
	for _, args := range [][]string{
		nil,
		{"-disk", "x"},
		{"-disk", short, "-program", short, "-platform", short},
		{"-disk", short, "-program", short, "-platform", filepath.Join(dir, "none")},
		{"-url", "http://127.0.0.1:1"},
	} {
		if err := run(context.Background(), args, &bytes.Buffer{}); err == nil {
			t.Errorf("%q: accepted", args)
		}
	}
}
