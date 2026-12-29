package client

import (
	"context"
	"crypto/ed25519"
	"crypto/tls"
	"encoding/json"
	"errors"
	"io"
	"log"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"confidential-inference/attest"
	"confidential-inference/enclave"
)

const secret = "SECRET PROMPT"

// lab counts how often the prompt reaches any server under test.
type lab struct {
	t       *testing.T
	pub     ed25519.PublicKey
	priv    ed25519.PrivateKey
	code    attest.Measurement
	leaks   atomic.Int32
	reached atomic.Int32
}

func newLab(t *testing.T) *lab {
	pub, priv, err := ed25519.GenerateKey(nil)
	if err != nil {
		t.Fatal(err)
	}
	return &lab{t: t, pub: pub, priv: priv, code: attest.Measurement{1}}
}

func (l *lab) policy() attest.Policy {
	return attest.Policy{Measurements: []attest.Measurement{l.code}, AllowSimulated: true, SimulatedRoot: l.pub}
}

// record wraps a handler and counts prompts, wherever they turn up.
func (l *lab) record(n *atomic.Int32, h http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		if strings.Contains(string(b)+r.URL.String(), "SECRET") {
			n.Add(1)
		}
		h(w, r)
	}
}

func (l *lab) enclave(signer ed25519.PrivateKey, engine http.HandlerFunc) *httptest.Server {
	l.t.Helper()
	up := httptest.NewServer(l.record(&l.reached, engine))
	l.t.Cleanup(up.Close)
	s, err := enclave.New(attest.NewSimulator(signer, l.code), up.URL)
	if err != nil {
		l.t.Fatal(err)
	}
	return l.serve(s.Handler(), s.TLSConfig())
}

// attacker is a TLS server with its own, unattested key.
func (l *lab) attacker(attestation http.HandlerFunc) *httptest.Server {
	return l.serve(l.record(&l.leaks, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == enclave.AttestationPath {
			attestation(w, r)
		}
	}), nil)
}

func (l *lab) serve(h http.Handler, conf *tls.Config) *httptest.Server {
	ts := httptest.NewUnstartedServer(h)
	ts.TLS = conf
	ts.Config.ErrorLog = log.New(io.Discard, "", 0) // refused handshakes are expected
	ts.StartTLS()
	l.t.Cleanup(ts.Close)
	return ts
}

// chat does what an application does: verify, then send the prompt.
func chat(url string, p attest.Policy) (string, error) {
	c, err := New(context.Background(), url, p)
	if err != nil {
		return "", err
	}
	return send(c, url)
}

func send(c *http.Client, url string) (string, error) {
	res, err := c.Post(url+"/v1/chat/completions", "application/json", strings.NewReader(secret))
	if err != nil {
		return "", err
	}
	defer res.Body.Close()
	b, err := io.ReadAll(res.Body)
	return string(b), err
}

func ok(w http.ResponseWriter, _ *http.Request) { io.WriteString(w, "reply") }

func (l *lab) refused(err, want error) {
	l.t.Helper()
	if !errors.Is(err, want) {
		l.t.Errorf("got error %v, want %v", err, want)
	}
	if a, b := l.reached.Load(), l.leaks.Load(); a != 0 || b != 0 {
		l.t.Errorf("prompt was sent: engine %d, attacker %d", a, b)
	}
}

func TestVerifiedEnclaveReceivesPrompt(t *testing.T) {
	l := newLab(t)
	got, err := chat(l.enclave(l.priv, ok).URL, l.policy())
	if err != nil || got != "reply" || l.reached.Load() != 1 {
		t.Fatalf("got %q, %v, prompts %d", got, err, l.reached.Load())
	}
}

func TestWrongMeasurement(t *testing.T) {
	l := newLab(t)
	p := l.policy()
	p.Measurements = []attest.Measurement{{9}}
	_, err := chat(l.enclave(l.priv, ok).URL, p)
	l.refused(err, attest.ErrMeasurement)
}

func TestSimulatedWithoutFlag(t *testing.T) {
	l := newLab(t)
	p := l.policy()
	p.AllowSimulated = false
	_, err := chat(l.enclave(l.priv, ok).URL, p)
	l.refused(err, attest.ErrSimulated)
}

func TestForgedSignature(t *testing.T) {
	l := newLab(t)
	_, forger, _ := ed25519.GenerateKey(nil)
	_, err := chat(l.enclave(forger, ok).URL, l.policy())
	l.refused(err, attest.ErrSignature)
}

func TestAttackerRelaysGenuineAttestation(t *testing.T) {
	l := newLab(t)
	real := l.enclave(l.priv, ok)
	mitm := l.attacker(func(w http.ResponseWriter, r *http.Request) {
		res, err := real.Client().Get(real.URL + r.URL.String())
		if err != nil {
			t.Error(err)
			return
		}
		defer res.Body.Close()
		io.Copy(w, res.Body)
	})
	_, err := chat(mitm.URL, l.policy())
	l.refused(err, attest.ErrBinding)
}

func TestReplayedReportForSameKey(t *testing.T) {
	l := newLab(t)
	var old attest.Document
	ts := l.attacker(func(w http.ResponseWriter, _ *http.Request) { json.NewEncoder(w).Encode(old) })
	// Genuinely signed for this very TLS key, but for an earlier nonce.
	var err error
	old, err = attest.NewSimulator(l.priv, l.code).Quote(context.Background(),
		attest.Bind(attest.HashKey(ts.Certificate()), attest.Nonce{5}))
	if err != nil {
		t.Fatal(err)
	}
	_, err = chat(ts.URL, l.policy())
	l.refused(err, attest.ErrBinding)
}

func TestServerSwappedAfterVerification(t *testing.T) {
	l := newLab(t)
	real := l.enclave(l.priv, ok)
	evil := l.attacker(nil)
	var target atomic.Value
	target.Store(real.Listener.Addr().String())
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	go func() {
		for {
			a, err := ln.Accept()
			if err != nil {
				return
			}
			b, err := net.Dial("tcp", target.Load().(string))
			if err != nil {
				a.Close()
				continue
			}
			go func() { io.Copy(a, b); a.Close() }()
			go func() { io.Copy(b, a); b.Close() }()
		}
	}()
	url := "https://" + ln.Addr().String()
	c, err := New(context.Background(), url, l.policy())
	if err != nil {
		t.Fatal(err)
	}
	c.CloseIdleConnections()
	target.Store(evil.Listener.Addr().String())
	_, err = send(c, url)
	l.refused(err, ErrKeyMismatch)
}

func TestRedirectIsNotFollowed(t *testing.T) {
	l := newLab(t)
	plain := httptest.NewServer(l.record(&l.leaks, ok))
	defer plain.Close()
	ts := l.enclave(l.priv, func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, plain.URL, http.StatusTemporaryRedirect)
	})
	if _, err := chat(ts.URL, l.policy()); err == nil {
		t.Error("redirect did not produce an error")
	}
	if l.leaks.Load() != 0 {
		t.Error("prompt followed a redirect out of the enclave")
	}
}

func TestClientOnlyTalksToItsEnclave(t *testing.T) {
	l := newLab(t)
	plain := httptest.NewServer(l.record(&l.leaks, ok))
	defer plain.Close()
	ts := l.enclave(l.priv, ok)
	c, err := New(context.Background(), ts.URL, l.policy())
	if err != nil {
		t.Fatal(err)
	}
	for _, u := range []string{plain.URL, strings.Replace(ts.URL, "https:", "http:", 1)} {
		_, err := send(c, u)
		l.refused(err, ErrDestination)
	}
}

func TestPlainHTTPIsRefused(t *testing.T) {
	l := newLab(t)
	plain := httptest.NewServer(l.record(&l.leaks, ok))
	defer plain.Close()
	_, err := chat(plain.URL, l.policy())
	l.refused(err, ErrDestination)
}
