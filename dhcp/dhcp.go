// Package dhcp asks the network for an address. The answer comes from outside
// the confidential VM, so only two values are taken from it, the address and
// the router. A false answer can cut the VM off but not weaken it.
package dhcp

import (
	"crypto/rand"
	"encoding/binary"
	"errors"
	"net/netip"
	"slices"
	"time"
)

// Lease is what the network told us.
type Lease struct{ Addr, Router netip.Addr }

// Link sends and receives IPv4 packets on one network card.
type Link interface {
	Send(packet []byte) error
	Receive(wait time.Duration) ([]byte, error)
}

// DHCP message types.
const (
	discover = 1
	offer    = 2
	request  = 3
	ack      = 5
)

const (
	attempts = 5
	wait     = 2 * time.Second
	maxNoise = 1000 // unrelated packets tolerated per attempt
)

var errNotOurs = errors.New("not an answer to our request")

type message struct {
	kind   byte
	lease  Lease
	server [4]byte
}

// Get obtains an address for the card with the given hardware address.
func Get(link Link, mac [6]byte) (Lease, error) {
	var b [4]byte
	rand.Read(b[:])
	xid := binary.BigEndian.Uint32(b[:])

	offered, err := exchange(link, xid, mac, discover, offer, nil)
	if err != nil {
		return Lease{}, err
	}
	granted, err := exchange(link, xid, mac, request, ack, slices.Concat(
		[]byte{50, 4}, offered.lease.Addr.AsSlice(), []byte{54, 4}, offered.server[:]))
	return granted.lease, err
}

func exchange(link Link, xid uint32, mac [6]byte, send, want byte, options []byte) (message, error) {
	last := errors.New("no answer from a DHCP server")
	for range attempts {
		if err := link.Send(build(xid, mac, send, options)); err != nil {
			last = err
			continue
		}
		deadline := time.Now().Add(wait)
		for range maxNoise {
			left := time.Until(deadline)
			if left <= 0 {
				break
			}
			p, err := link.Receive(left)
			if err != nil {
				break
			}
			m, ours, err := parse(p, xid, mac)
			if err != nil {
				if ours {
					last = err
				}
				continue
			}
			if m.kind == want {
				return m, nil
			}
		}
	}
	return message{}, last
}

// build returns an IPv4 packet with a DHCP message for every server.
func build(xid uint32, mac [6]byte, kind byte, options []byte) []byte {
	be := binary.BigEndian
	msg := make([]byte, 240)
	msg[0], msg[1], msg[2] = 1, 1, 6 // request, Ethernet, address length
	be.PutUint32(msg[4:], xid)
	msg[10] = 0x80 // please answer by broadcast
	copy(msg[28:], mac[:])
	copy(msg[236:], magic[:])
	msg = slices.Concat(msg, []byte{53, 1, kind}, options, []byte{55, 1, 3, 255})

	h := make([]byte, 28)
	h[0], h[8], h[9] = 0x45, 64, 17
	be.PutUint16(h[2:], uint16(len(h)+len(msg)))
	copy(h[16:], []byte{255, 255, 255, 255})
	be.PutUint16(h[10:], checksum(h[:20]))
	be.PutUint16(h[20:], 68)
	be.PutUint16(h[22:], 67)
	be.PutUint16(h[24:], uint16(8+len(msg)))
	return append(h, msg...)
}

var magic = [4]byte{99, 130, 83, 99}

// parse reads an answer. The second result says whether it was meant for us.
func parse(p []byte, xid uint32, mac [6]byte) (m message, ours bool, err error) {
	be := binary.BigEndian
	if len(p) < 20 || p[0]>>4 != 4 || p[9] != 17 || be.Uint16(p[6:])&0x3fff != 0 {
		return m, false, errNotOurs
	}
	head := int(p[0]&15) * 4
	if head < 20 || len(p) < head+8+240 || be.Uint16(p[head+2:]) != 68 {
		return m, false, errNotOurs
	}
	size := int(be.Uint16(p[head+4:]))
	if size < 8+240 || head+size > len(p) {
		return m, false, errNotOurs
	}
	msg := p[head+8 : head+size]
	if msg[0] != 2 || be.Uint32(msg[4:]) != xid || [6]byte(msg[28:34]) != mac || [4]byte(msg[236:240]) != magic {
		return m, false, errNotOurs
	}
	m.lease.Addr = netip.AddrFrom4([4]byte(msg[16:20]))
	for o := msg[240:]; len(o) > 0 && o[0] != 255; {
		if o[0] == 0 { // padding
			o = o[1:]
			continue
		}
		if len(o) < 2 || len(o) < 2+int(o[1]) {
			return m, true, errors.New("DHCP answer is cut short")
		}
		v := o[2 : 2+int(o[1])]
		switch {
		case o[0] == 53 && len(v) == 1:
			m.kind = v[0]
		case o[0] == 54 && len(v) == 4:
			m.server = [4]byte(v)
		case o[0] == 3 && len(v) >= 4:
			m.lease.Router = netip.AddrFrom4([4]byte(v[:4]))
		}
		o = o[2+len(v):]
	}
	if m.kind != offer && m.kind != ack {
		return m, true, errors.New("DHCP server refused")
	}
	if !usable(m.lease.Addr) || !usable(m.lease.Router) {
		return m, true, errors.New("DHCP answer has no usable address and router")
	}
	return m, true, nil
}

func usable(a netip.Addr) bool { return a.Is4() && a.IsGlobalUnicast() }

func checksum(b []byte) uint16 {
	var sum uint32
	for i := 0; i+1 < len(b); i += 2 {
		sum += uint32(binary.BigEndian.Uint16(b[i:]))
	}
	for sum>>16 != 0 {
		sum = sum&0xffff + sum>>16
	}
	return ^uint16(sum)
}
