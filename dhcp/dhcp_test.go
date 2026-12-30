package dhcp

import (
	"encoding/binary"
	"errors"
	"net/netip"
	"slices"
	"testing"
	"time"
)

var (
	mac    = [6]byte{0x42, 1, 10, 128, 0, 4}
	addr   = netip.MustParseAddr("10.128.0.4")
	router = netip.MustParseAddr("10.128.0.1")
	server = netip.MustParseAddr("169.254.169.254")
)

func opt(code byte, v ...byte) []byte { return append([]byte{code, byte(len(v))}, v...) }

// reply builds an IPv4 packet the way a DHCP server would.
func reply(xid uint32, kind byte, options ...[]byte) []byte {
	msg := make([]byte, 240)
	msg[0], msg[1], msg[2] = 2, 1, 6
	binary.BigEndian.PutUint32(msg[4:], xid)
	copy(msg[16:], addr.AsSlice())
	copy(msg[28:], mac[:])
	copy(msg[236:], []byte{99, 130, 83, 99})
	msg = slices.Concat(msg, opt(53, kind), opt(54, server.AsSlice()...), slices.Concat(options...), []byte{255})
	udp := make([]byte, 8)
	binary.BigEndian.PutUint16(udp[0:], 67)
	binary.BigEndian.PutUint16(udp[2:], 68)
	binary.BigEndian.PutUint16(udp[4:], uint16(8+len(msg)))
	ip := make([]byte, 20)
	ip[0], ip[9] = 0x45, 17
	binary.BigEndian.PutUint16(ip[2:], uint16(28+len(msg)))
	return slices.Concat(ip, udp, msg)
}

// network is a fake link with a DHCP server on it.
type network struct {
	t       *testing.T
	sent    []byte // message types the client sent
	queue   [][]byte
	noise   [][]byte // delivered before each real answer
	refuse  bool
	options [][]byte
	drop    int // requests lost before the server hears any
}

func (n *network) Send(p []byte) error {
	if len(p) < 28+243 || p[0] != 0x45 || p[9] != 17 || checksum(p[:20]) != 0 {
		n.t.Fatalf("malformed packet % x", p[:min(len(p), 28)])
	}
	if src, dst := binary.BigEndian.Uint16(p[20:]), binary.BigEndian.Uint16(p[22:]); src != 68 || dst != 67 {
		n.t.Fatalf("ports %d to %d", src, dst)
	}
	msg := p[28:]
	xid, kind := binary.BigEndian.Uint32(msg[4:]), msg[242]
	if n.drop > 0 {
		n.drop--
		return nil
	}
	n.sent = append(n.sent, kind)
	n.queue = append(n.queue, n.noise...)
	answer := byte(offer)
	if kind == request {
		answer = ack
		if n.refuse {
			answer = 6
		}
	}
	n.queue = append(n.queue, reply(xid, answer, n.options...))
	return nil
}

func (n *network) Receive(time.Duration) ([]byte, error) {
	if len(n.queue) == 0 {
		return nil, errors.New("timeout")
	}
	p := n.queue[0]
	n.queue = n.queue[1:]
	return p, nil
}

func TestGetsAddressAndRouter(t *testing.T) {
	n := &network{t: t, options: [][]byte{opt(3, router.AsSlice()...)}, drop: 1}
	n.noise = [][]byte{nil, {0x45}, reply(1, offer), reply(2, ack)[:100]}
	got, err := Get(n, mac)
	if err != nil {
		t.Fatal(err)
	}
	if got != (Lease{addr, router}) {
		t.Fatalf("lease %v", got)
	}
	if !slices.Equal(n.sent, []byte{discover, request}) {
		t.Fatalf("sent %v", n.sent)
	}
}

func TestRefusesUnusableLeases(t *testing.T) {
	good := opt(3, router.AsSlice()...)
	for name, n := range map[string]*network{
		"no router":           {},
		"router is loopback":  {options: [][]byte{opt(3, 127, 0, 0, 1)}},
		"router is broadcast": {options: [][]byte{opt(3, 255, 255, 255, 255)}},
		"short router":        {options: [][]byte{opt(3, 10, 128)}},
		"option overruns":     {options: [][]byte{good, {12, 200, 'x'}}},
		"server says no":      {options: [][]byte{good}, refuse: true},
	} {
		n.t = t
		if l, err := Get(n, mac); err == nil {
			t.Errorf("%s: got %v", name, l)
		}
	}
}

func TestIgnoresAnswersForOthers(t *testing.T) {
	good := reply(7, offer, opt(3, router.AsSlice()...))
	if _, _, err := parse(good, 7, mac); err != nil {
		t.Fatalf("good answer refused: %v", err)
	}
	for name, edit := range map[string]func([]byte){
		"another request":  func(p []byte) { p[28+7]++ },
		"another card":     func(p []byte) { p[28+28]++ },
		"not an answer":    func(p []byte) { p[28] = 1 },
		"not UDP":          func(p []byte) { p[9] = 6 },
		"another port":     func(p []byte) { p[23]++ },
		"not DHCP":         func(p []byte) { p[28+236]++ },
		"fragment":         func(p []byte) { p[6] = 0x20 },
		"loopback address": func(p []byte) { copy(p[28+16:], []byte{127, 0, 0, 1}) },
	} {
		p := slices.Clone(good)
		edit(p)
		if _, _, err := parse(p, 7, mac); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

func FuzzParse(f *testing.F) {
	f.Add(reply(7, offer, opt(3, router.AsSlice()...)))
	f.Fuzz(func(t *testing.T, p []byte) {
		m, _, err := parse(p, 7, mac)
		if err == nil && (!usable(m.lease.Addr) || !usable(m.lease.Router)) {
			t.Fatalf("accepted %v", m.lease)
		}
	})
}
