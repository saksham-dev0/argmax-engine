package enclave

import (
	"bufio"
	"bytes"
	"crypto/ed25519"
	"encoding/hex"
	"encoding/json"
	"io"
	"log"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"confidential-inference/attest"
)

func start(t *testing.T, engine http.HandlerFunc) (*httptest.Server, attest.Policy) {
	t.Helper()
	pub, priv, err := ed25519.GenerateKey(nil)
	if err != nil {
		t.Fatal(err)
	}
	up := httptest.NewServer(engine)
	t.Cleanup(up.Close)
	m := attest.Measurement{1}
	s, err := New(attest.NewSimulator(priv, m), up.URL)
	if err != nil {
		t.Fatal(err)
	}
	ts := httptest.NewUnstartedServer(s.Handler())
	ts.TLS = s.TLSConfig()
	ts.StartTLS()
	t.Cleanup(ts.Close)
	return ts, attest.Policy{Measurements: []attest.Measurement{m}, AllowSimulated: true, SimulatedRoot: pub}
}

func do(t *testing.T, ts *httptest.Server, method, path, body string) *http.Response {
	t.Helper()
	req, err := http.NewRequest(method, ts.URL+path, strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	res, err := ts.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { res.Body.Close() })
	return res
}

func TestAttestationIsBoundToServedKeyAndNonce(t *testing.T) {
	ts, policy := start(t, nil)
	nonce := attest.Nonce{7}
	res := do(t, ts, "GET", AttestationPath+"?nonce="+hex.EncodeToString(nonce[:]), "")
	if res.StatusCode != 200 {
		t.Fatalf("status %d", res.StatusCode)
	}
	var doc attest.Document
	if err := json.NewDecoder(res.Body).Decode(&doc); err != nil {
		t.Fatal(err)
	}
	if err := policy.Verify(doc, attest.HashKey(res.TLS.PeerCertificates[0]), nonce); err != nil {
		t.Fatal(err)
	}
}

func TestAttestationRequiresFullNonce(t *testing.T) {
	ts, _ := start(t, nil)
	for _, q := range []string{"", "?nonce=", "?nonce=abcd", "?nonce=" + strings.Repeat("z", 64), "?nonce=" + strings.Repeat("a", 66)} {
		if res := do(t, ts, "GET", AttestationPath+q, ""); res.StatusCode != 400 {
			t.Errorf("%q: status %d, want 400", q, res.StatusCode)
		}
	}
}

func TestEachServerHasItsOwnKey(t *testing.T) {
	a, _ := start(t, nil)
	b, _ := start(t, nil)
	if attest.HashKey(a.Certificate()) == attest.HashKey(b.Certificate()) {
		t.Fatal("two servers share a TLS key")
	}
}

func TestOnlyAllowedPathsReachEngine(t *testing.T) {
	var got []string
	ts, _ := start(t, func(w http.ResponseWriter, r *http.Request) { got = append(got, r.Method+" "+r.URL.Path) })
	for _, r := range [][2]string{
		{"GET", "/"}, {"GET", "/slots"}, {"POST", "/completion"}, {"POST", "/v1/models"},
		{"GET", "/v1/chat/completions"}, {"POST", "/v1/chat/completions/x"},
	} {
		if res := do(t, ts, r[0], r[1], ""); res.StatusCode != 404 && res.StatusCode != 405 {
			t.Errorf("%v: status %d", r, res.StatusCode)
		}
	}
	if len(got) != 0 {
		t.Fatalf("engine received %v", got)
	}
	do(t, ts, "GET", "/v1/models", "")
	do(t, ts, "POST", "/v1/chat/completions", "{}")
	if want := "GET /v1/models,POST /v1/chat/completions"; strings.Join(got, ",") != want {
		t.Fatalf("engine received %v, want %s", got, want)
	}
}

func TestReplyStreamsBeforeEngineFinishes(t *testing.T) {
	finish := make(chan struct{})
	ts, _ := start(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, "data: one\n")
		w.(http.Flusher).Flush()
		<-finish
	})
	release := time.AfterFunc(5*time.Second, func() { close(finish) })
	res := do(t, ts, "POST", "/v1/chat/completions", "{}")
	line, _ := bufio.NewReader(res.Body).ReadString('\n')
	if !release.Stop() {
		t.Fatal("first chunk arrived only after the engine finished")
	}
	close(finish)
	if line != "data: one\n" {
		t.Fatalf("got %q", line)
	}
}

func TestPromptIsNotLoggedWhenEngineFails(t *testing.T) {
	var logs bytes.Buffer
	old := log.Writer()
	log.SetOutput(&logs)
	defer log.SetOutput(old)
	ts, _ := start(t, func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		panic(http.ErrAbortHandler)
	})
	if res := do(t, ts, "POST", "/v1/chat/completions?q=SECRET", "SECRET"); res.StatusCode != 502 {
		t.Fatalf("status %d, want 502", res.StatusCode)
	}
	if strings.Contains(logs.String(), "SECRET") {
		t.Fatalf("prompt leaked to logs: %s", logs.String())
	}
}

func TestEngineMustBeLocal(t *testing.T) {
	q := attest.NewSimulator(make(ed25519.PrivateKey, ed25519.PrivateKeySize), attest.Measurement{})
	for _, u := range []string{"", "http://example.com:8080", "http://10.0.0.1:8080", "https://127.0.0.1:1", "http://localhost.example.com", "http://localhost:8080"} {
		if _, err := New(q, u); err == nil {
			t.Errorf("accepted upstream %q", u)
		}
	}
	if _, err := New(q, "http://127.0.0.1:8080"); err != nil {
		t.Error(err)
	}
}
