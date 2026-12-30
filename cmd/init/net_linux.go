package main

import (
	"encoding/binary"
	"fmt"
	"net"
	"net/netip"
	"slices"
	"time"

	"golang.org/x/sys/unix"

	"confidential-inference/dhcp"
)

// setUpNetwork starts the loopback device and gives the card an address.
func setUpNetwork(name string) error {
	for _, n := range []string{"lo", name} {
		if err := turnOn(n); err != nil {
			return fmt.Errorf("%s: %w", n, err)
		}
	}
	nic, err := net.InterfaceByName(name)
	if err != nil {
		return err
	}
	if len(nic.HardwareAddr) != 6 {
		return fmt.Errorf("%s has no Ethernet address", name)
	}
	link, err := openLink(nic.Index)
	if err != nil {
		return err
	}
	defer unix.Close(link.fd)
	lease, err := dhcp.Get(link, [6]byte(nic.HardwareAddr))
	if err != nil {
		return err
	}
	return configure(nic.Index, lease)
}

func turnOn(name string) error {
	fd, err := unix.Socket(unix.AF_INET, unix.SOCK_DGRAM|unix.SOCK_CLOEXEC, 0)
	if err != nil {
		return err
	}
	defer unix.Close(fd)
	req, err := unix.NewIfreq(name)
	if err != nil {
		return err
	}
	if err := unix.IoctlIfreq(fd, unix.SIOCGIFFLAGS, req); err != nil {
		return err
	}
	req.SetUint16(req.Uint16() | unix.IFF_UP)
	return unix.IoctlIfreq(fd, unix.SIOCSIFFLAGS, req)
}

// packetLink implements dhcp.Link before the card has an address.
type packetLink struct{ fd, index int }

func openLink(index int) (packetLink, error) {
	proto := int(htons(unix.ETH_P_IP))
	fd, err := unix.Socket(unix.AF_PACKET, unix.SOCK_DGRAM|unix.SOCK_CLOEXEC, proto)
	if err != nil {
		return packetLink{}, err
	}
	err = unix.Bind(fd, &unix.SockaddrLinklayer{Protocol: uint16(proto), Ifindex: index})
	return packetLink{fd, index}, err
}

func (l packetLink) Send(p []byte) error {
	to := &unix.SockaddrLinklayer{Protocol: htons(unix.ETH_P_IP), Ifindex: l.index, Halen: 6}
	copy(to.Addr[:], []byte{255, 255, 255, 255, 255, 255})
	return unix.Sendto(l.fd, p, 0, to)
}

func (l packetLink) Receive(wait time.Duration) ([]byte, error) {
	tv := unix.NsecToTimeval(max(wait, time.Millisecond).Nanoseconds())
	if err := unix.SetsockoptTimeval(l.fd, unix.SOL_SOCKET, unix.SO_RCVTIMEO, &tv); err != nil {
		return nil, err
	}
	b := make([]byte, 2048)
	n, _, err := unix.Recvfrom(l.fd, b, 0)
	return b[:max(n, 0)], err
}

// configure sets the card's address and sends all traffic to the router.
func configure(index int, l dhcp.Lease) error {
	addr := slices.Concat(
		[]byte{unix.AF_INET, 32, 0, unix.RT_SCOPE_UNIVERSE}, u32(uint32(index)),
		attr(unix.IFA_LOCAL, l.Addr), attr(unix.IFA_ADDRESS, l.Addr))
	if err := netlink(unix.RTM_NEWADDR, addr); err != nil {
		return fmt.Errorf("set address: %w", err)
	}
	route := slices.Concat(
		[]byte{unix.AF_INET, 0, 0, 0, unix.RT_TABLE_MAIN, unix.RTPROT_BOOT, unix.RT_SCOPE_UNIVERSE, unix.RTN_UNICAST},
		u32(unix.RTNH_F_ONLINK),
		attr(unix.RTA_GATEWAY, l.Router), []byte{8, 0, unix.RTA_OIF, 0}, u32(uint32(index)))
	if err := netlink(unix.RTM_NEWROUTE, route); err != nil {
		return fmt.Errorf("set route: %w", err)
	}
	return nil
}

func attr(kind byte, a netip.Addr) []byte { return append([]byte{8, 0, kind, 0}, a.AsSlice()...) }

func u32(v uint32) []byte { return binary.NativeEndian.AppendUint32(nil, v) }

func htons(v uint16) uint16 { return v<<8 | v>>8 }

// netlink sends one request to the kernel and waits for its answer.
func netlink(kind uint16, body []byte) error {
	fd, err := unix.Socket(unix.AF_NETLINK, unix.SOCK_RAW|unix.SOCK_CLOEXEC, unix.NETLINK_ROUTE)
	if err != nil {
		return err
	}
	defer unix.Close(fd)
	const flags = unix.NLM_F_REQUEST | unix.NLM_F_ACK | unix.NLM_F_CREATE | unix.NLM_F_EXCL
	msg := u32(uint32(unix.SizeofNlMsghdr + len(body)))
	msg = binary.NativeEndian.AppendUint16(msg, kind)
	msg = binary.NativeEndian.AppendUint16(msg, flags)
	msg = slices.Concat(msg, u32(1), u32(0), body)
	if err := unix.Sendto(fd, msg, 0, &unix.SockaddrNetlink{Family: unix.AF_NETLINK}); err != nil {
		return err
	}
	b := make([]byte, 4096)
	n, _, err := unix.Recvfrom(fd, b, 0)
	if err != nil {
		return err
	}
	if n < unix.SizeofNlMsghdr+4 || binary.NativeEndian.Uint16(b[4:]) != unix.NLMSG_ERROR {
		return fmt.Errorf("unexpected answer from the kernel")
	}
	if code := int32(binary.NativeEndian.Uint32(b[unix.SizeofNlMsghdr:])); code != 0 {
		return unix.Errno(-code)
	}
	return nil
}
