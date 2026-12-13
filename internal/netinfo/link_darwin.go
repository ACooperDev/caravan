package netinfo

import (
	"os/exec"
)

func linkInfo(name string) (string, int) {
	kind := "unknown"
	if out, err := exec.Command("networksetup", "-listallhardwareports").Output(); err == nil {
		kind = macPortKind(string(out), name)
	}
	speed := 0
	if out, err := exec.Command("ifconfig", name).Output(); err == nil {
		speed = macMediaSpeed(string(out))
	}
	return kind, speed
}
