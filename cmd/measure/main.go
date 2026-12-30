// Command measure prints the measurement clients should expect.
//
//	measure -disk disk.raw -program boot.efi -platform platform.json
//
// works it out from the image files, without running them.
//
//	measure -url https://host:8443
//
// asks a running server instead, after checking that genuine, patched hardware
// signed the answer. Use it to record a platform, never to decide what to trust.
package main

import (
	"context"
	"crypto/tls"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"strings"
	"time"

	"confidential-inference/attest"
	"confidential-inference/client"
	"confidential-inference/enclave"
	"confidential-inference/measure"
)

func main() {
	log.SetFlags(0)
	if err := run(context.Background(), os.Args[1:], os.Stdout); err != nil {
		log.Fatal("measure: ", err)
	}
}

func run(ctx context.Context, args []string, stdout io.Writer) error {
	flags := flag.NewFlagSet("measure", flag.ContinueOnError)
	disk := flags.String("disk", "", "disk image")
	program := flags.String("program", "", "the program the disk boots")
	platform := flags.String("platform", "", "file with the cloud's own registers")
	url := flags.String("url", "", "read a running server instead")
	if err := flags.Parse(args); err != nil {
		return err
	}
	var (
		regs attest.TDXRegisters
		err  error
	)
	switch {
	case *url != "":
		regs, err = fromServer(ctx, *url)
	case *disk != "" && *program != "" && *platform != "":
		regs, err = fromImage(*disk, *program, *platform)
	default:
		return errors.New("need -url, or -disk with -program and -platform")
	}
	if err != nil {
		return err
	}
	return newRelease(regs).write(stdout)
}

func fromImage(disk, program, platform string) (regs attest.TDXRegisters, err error) {
	p, err := readPlatform(platform)
	if err != nil {
		return regs, err
	}
	code, err := os.ReadFile(program)
	if err != nil {
		return regs, err
	}
	f, err := os.Open(disk)
	if err != nil {
		return regs, err
	}
	defer f.Close()
	return measure.Image(p, f, code)
}

// fromServer reads the registers, then has the normal client confirm them: it
// connects only if hardware signed those registers for that connection.
func fromServer(ctx context.Context, url string) (regs attest.TDXRegisters, err error) {
	if !strings.HasPrefix(url, "https://") {
		return regs, client.ErrDestination
	}
	c := http.Client{Timeout: 30 * time.Second, Transport: &http.Transport{
		TLSClientConfig: &tls.Config{InsecureSkipVerify: true, MinVersion: tls.VersionTLS13},
	}}
	res, err := c.Get(strings.TrimRight(url, "/") + enclave.AttestationPath + "?nonce=" + strings.Repeat("00", attest.NonceSize))
	if err != nil {
		return regs, err
	}
	defer res.Body.Close()
	var doc attest.Document
	if err := json.NewDecoder(io.LimitReader(res.Body, 1<<20)).Decode(&doc); err != nil {
		return regs, fmt.Errorf("%s: %w", res.Status, err)
	}
	if regs, err = attest.ReadTDX(doc); err != nil {
		return regs, err
	}
	_, err = client.New(ctx, url, attest.Policy{Measurements: []attest.Measurement{regs.Measurement()}})
	return regs, err
}

// release is the file that lists what one image reports on one platform.
type release struct {
	Measurement string `json:"measurement"`
	MRTD        string `json:"mrtd"`
	RTMR0       string `json:"rtmr0"`
	RTMR1       string `json:"rtmr1"`
	RTMR2       string `json:"rtmr2"`
	RTMR3       string `json:"rtmr3"`
}

func (r *release) registers() []*string {
	return []*string{&r.MRTD, &r.RTMR0, &r.RTMR1, &r.RTMR2, &r.RTMR3}
}

func newRelease(regs attest.TDXRegisters) *release {
	r := &release{Measurement: fmt.Sprintf("%x", regs.Measurement())}
	for i, s := range r.registers() {
		*s = hex.EncodeToString(regs[i][:])
	}
	return r
}

func (r *release) write(w io.Writer) error {
	e := json.NewEncoder(w)
	e.SetIndent("", "  ")
	return e.Encode(r)
}

func readPlatform(path string) (p measure.Platform, err error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return p, err
	}
	var r release
	if err := json.Unmarshal(b, &r); err != nil {
		return p, fmt.Errorf("%s: %w", path, err)
	}
	mrtd, err1 := attest.ParseMeasurement(r.MRTD)
	rtmr0, err2 := attest.ParseMeasurement(r.RTMR0)
	if err := errors.Join(err1, err2); err != nil {
		return p, fmt.Errorf("%s: %w", path, err)
	}
	return measure.Platform{MRTD: mrtd, RTMR0: rtmr0}, nil
}
