// Package client connects to an enclave, verifies it, and returns an HTTP
// client that can talk only to that verified enclave.
package client

import (
	"context"
	"crypto/rand"
	"crypto/tls"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"time"

	"confidential-inference/attest"
	"confidential-inference/enclave"
)

var (
	// ErrKeyMismatch means the server's TLS key is not the attested one.
	ErrKeyMismatch = errors.New("server TLS key is not the attested key")
	// ErrDestination means a request was not addressed to the verified enclave.
	ErrDestination = errors.New("request is not addressed to the verified enclave over https")
	// ErrRedirect means the enclave tried to send the client elsewhere.
	ErrRedirect = errors.New("enclave responded with a redirect")
)

const (
	attestTimeout   = 15 * time.Second
	maxDocumentSize = 1 << 20
)

// New verifies the enclave at baseURL against policy. The returned client
// refuses any other host and any TLS key except the attested one. If the
// enclave restarts it gets a new key, and callers must call New again.
func New(ctx context.Context, baseURL string, policy attest.Policy) (*http.Client, error) {
	base, err := url.Parse(baseURL)
	if err != nil {
		return nil, fmt.Errorf("enclave URL: %w", err)
	}
	if base.Scheme != "https" || base.Host == "" {
		return nil, ErrDestination
	}
	key, err := verify(ctx, base, policy)
	if err != nil {
		return nil, err
	}
	pinned := transport(func(cs tls.ConnectionState) error {
		if len(cs.PeerCertificates) == 0 || attest.HashKey(cs.PeerCertificates[0]) != key {
			return ErrKeyMismatch
		}
		return nil
	})
	return &http.Client{
		Transport:     &boundTransport{host: base.Host, next: pinned},
		CheckRedirect: refuseRedirect,
	}, nil
}

// verify fetches an attestation document and checks it against the key of the
// connection it arrived on. No application data is sent here.
func verify(ctx context.Context, base *url.URL, policy attest.Policy) (attest.KeyHash, error) {
	var none attest.KeyHash
	ctx, cancel := context.WithTimeout(ctx, attestTimeout)
	defer cancel()

	var nonce attest.Nonce
	rand.Read(nonce[:]) // never fails: crypto/rand aborts the program instead

	u := base.JoinPath(enclave.AttestationPath)
	u.RawQuery = "nonce=" + hex.EncodeToString(nonce[:])
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u.String(), nil)
	if err != nil {
		return none, err
	}
	tr := transport(nil)
	defer tr.CloseIdleConnections()
	res, err := (&http.Client{Transport: tr, CheckRedirect: refuseRedirect}).Do(req)
	if err != nil {
		return none, fmt.Errorf("fetch attestation: %w", err)
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		return none, fmt.Errorf("fetch attestation: server returned %s", res.Status)
	}
	var doc attest.Document
	if err := json.NewDecoder(io.LimitReader(res.Body, maxDocumentSize)).Decode(&doc); err != nil {
		return none, fmt.Errorf("%w: %v", attest.ErrFormat, err)
	}
	if res.TLS == nil || len(res.TLS.PeerCertificates) == 0 {
		return none, ErrKeyMismatch
	}
	key := attest.HashKey(res.TLS.PeerCertificates[0])
	if err := policy.Verify(doc, key, nonce); err != nil {
		return none, err
	}
	return key, nil
}

// transport skips certificate-authority checks on purpose: the attestation
// report, not a CA, says which key to trust. VerifyConnection also runs on
// resumed TLS sessions, unlike VerifyPeerCertificate.
func transport(check func(tls.ConnectionState) error) *http.Transport {
	return &http.Transport{
		Proxy:               nil,
		ForceAttemptHTTP2:   true,
		TLSHandshakeTimeout: attestTimeout,
		TLSClientConfig: &tls.Config{
			MinVersion:         tls.VersionTLS13,
			InsecureSkipVerify: true,
			VerifyConnection:   check,
		},
	}
}

func refuseRedirect(*http.Request, []*http.Request) error { return ErrRedirect }

// boundTransport refuses requests for anything but the verified enclave.
type boundTransport struct {
	host string
	next *http.Transport
}

func (t *boundTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	if r.URL.Scheme != "https" || r.URL.Host != t.host {
		if r.Body != nil {
			r.Body.Close()
		}
		return nil, ErrDestination
	}
	return t.next.RoundTrip(r)
}

// CloseIdleConnections lets http.Client.CloseIdleConnections work.
func (t *boundTransport) CloseIdleConnections() { t.next.CloseIdleConnections() }
