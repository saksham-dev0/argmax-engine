// Package enclave is the shim that runs inside the confidential VM. It ends
// TLS, serves attestation, and forwards a few API paths to a local engine.
package enclave

import (
	"crypto/tls"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"log"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"

	"confidential-inference/attest"
)

// AttestationPath is where the attestation document is served.
const AttestationPath = "/.well-known/attestation"

// Server holds the enclave's identity and HTTP handler.
type Server struct {
	cert    tls.Certificate
	handler http.Handler
}

// New creates a server with a fresh in-memory TLS key. The upstream engine
// must be http on a loopback IP address, because prompts reach it unencrypted.
func New(q attest.Quoter, upstream string) (*Server, error) {
	target, err := url.Parse(upstream)
	if err != nil {
		return nil, fmt.Errorf("upstream: %w", err)
	}
	if ip := net.ParseIP(target.Hostname()); target.Scheme != "http" || ip == nil || !ip.IsLoopback() {
		return nil, fmt.Errorf("upstream %q must be http on a loopback IP address", upstream)
	}
	cert, err := newIdentity()
	if err != nil {
		return nil, fmt.Errorf("create TLS identity: %w", err)
	}

	engine := engineProxy(target)
	mux := http.NewServeMux()
	mux.Handle("GET "+AttestationPath, attestation(q, attest.HashKey(cert.Leaf)))
	mux.Handle("GET /v1/models", engine)
	mux.Handle("POST /v1/chat/completions", engine)
	return &Server{cert: cert, handler: mux}, nil
}

// Handler returns the HTTP handler. It must be served with TLSConfig.
func (s *Server) Handler() http.Handler { return s.handler }

// TLSConfig returns the configuration that presents the attested key.
func (s *Server) TLSConfig() *tls.Config {
	return &tls.Config{Certificates: []tls.Certificate{s.cert}, MinVersion: tls.VersionTLS13}
}

func attestation(q attest.Quoter, key attest.KeyHash) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		raw, err := hex.DecodeString(r.URL.Query().Get("nonce"))
		if err != nil || len(raw) != attest.NonceSize {
			http.Error(w, fmt.Sprintf("nonce must be %d bytes of hex", attest.NonceSize), http.StatusBadRequest)
			return
		}
		doc, err := q.Quote(r.Context(), attest.Bind(key, attest.Nonce(raw)))
		if err != nil {
			log.Printf("attestation failed: %v", err)
			http.Error(w, "attestation unavailable", http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("Cache-Control", "no-store")
		json.NewEncoder(w).Encode(doc)
	}
}

// engineProxy forwards requests to the engine. It must never log request or
// response content, including query strings.
func engineProxy(target *url.URL) *httputil.ReverseProxy {
	return &httputil.ReverseProxy{
		Rewrite: func(r *httputil.ProxyRequest) {
			r.SetURL(target)
			r.Out.URL.RawQuery = ""
		},
		Transport:     &http.Transport{Proxy: nil},
		FlushInterval: -1, // send each token as soon as it arrives
		ErrorHandler: func(w http.ResponseWriter, _ *http.Request, _ error) {
			log.Print("engine request failed")
			http.Error(w, "engine unavailable", http.StatusBadGateway)
		},
	}
}
