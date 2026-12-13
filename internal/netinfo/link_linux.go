package netinfo

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

func linkInfo(name string) (string, int) {
	base := filepath.Join("/sys/class/net", name)
	kind := "ethernet"
	if _, err := os.Stat(filepath.Join(base, "wireless")); err == nil {
		kind = "wifi"
	} else if drv, err := os.Readlink(filepath.Join(base, "device", "driver")); err == nil &&
		strings.Contains(filepath.Base(drv), "thunderbolt") {
		kind = "thunderbolt"
	}
	speed := 0
	if b, err := os.ReadFile(filepath.Join(base, "speed")); err == nil {
		if v, err := strconv.Atoi(strings.TrimSpace(string(b))); err == nil && v > 0 {
			speed = v
		}
	}
	return kind, speed
}
