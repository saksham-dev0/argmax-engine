// Command init is the first and only service manager in the confidential VM. It
// prepares the machine, starts the engine and the shim, and turns the machine
// off if either stops. There is no shell and no way to log in.
package main

import (
	"fmt"
	"log"
	"os"
	"os/exec"
	"syscall"

	"golang.org/x/sys/unix"
)

const (
	engineUser = 1000
	card       = "eth0"
)

func main() {
	log.SetFlags(0)
	log.SetPrefix("init: ")
	if os.Getpid() != 1 {
		log.Fatal("this program only runs as the first process of the VM image")
	}
	log.Printf("stopping: %v", run())
	unix.Sync()
	unix.Reboot(unix.LINUX_REBOOT_CMD_POWER_OFF)
	select {} // if this process ended, the kernel would restart the machine
}

func run() error {
	const plain = unix.MS_NOSUID | unix.MS_NODEV | unix.MS_NOEXEC
	for _, m := range []struct {
		device, dir, kind string
		flags             uintptr
		data              string
	}{
		{"proc", "/proc", "proc", plain, ""},
		{"sysfs", "/sys", "sysfs", plain, ""},
		{"configfs", "/sys/kernel/config", "configfs", plain, ""},
		{"tmpfs", "/tmp", "tmpfs", plain, "mode=1777,size=256m"},
		// The kernel checks every block of this device, as it does for the
		// root file system. Both hashes are part of the measured kernel.
		{"/dev/dm-1", "/model", "erofs", plain | unix.MS_RDONLY, ""},
	} {
		if err := unix.Mount(m.device, m.dir, m.kind, m.flags, m.data); err != nil {
			return fmt.Errorf("mount %s: %w", m.dir, err)
		}
	}
	// A crash must not write memory, which holds prompts, anywhere.
	if err := unix.Setrlimit(unix.RLIMIT_CORE, &unix.Rlimit{}); err != nil {
		return err
	}
	if err := setUpNetwork(card); err != nil {
		return fmt.Errorf("network: %w", err)
	}

	engine := command("/usr/bin/python3.12", "-m", "minillm.server", "--port", "8080", "--model", "/model")
	engine.Env = []string{"PYTHONPATH=/app:/app/lib", "PYTHONDONTWRITEBYTECODE=1", "HOME=/tmp"}
	engine.SysProcAttr = &syscall.SysProcAttr{Credential: &syscall.Credential{Uid: engineUser, Gid: engineUser}}
	shim := command("/shim", "-listen", "0.0.0.0:8443")

	stopped := make(chan error, 2)
	for _, c := range []*exec.Cmd{engine, shim} {
		if err := c.Start(); err != nil {
			return err
		}
		go func() { stopped <- fmt.Errorf("%s ended: %v", c.Path, c.Wait()) }()
	}
	return <-stopped
}

func command(path string, args ...string) *exec.Cmd {
	c := exec.Command(path, args...)
	c.Env = []string{}
	c.Dir = "/"
	c.Stdout, c.Stderr = os.Stdout, os.Stderr
	return c
}
