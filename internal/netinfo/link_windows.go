package netinfo

import (
	"context"
	"os"
	"os/exec"
	"sync"
	"time"
)

// linkInfo asks Windows for the adapter's type and speed through
// PowerShell's Get-NetAdapter. PowerShell takes a second or more to start,
// too slow to run while the leader waits for a status: the answer is
// cached, and once it's a minute old it's refreshed in the background
// while the old one is still served. Only the very first call waits (and
// WarmLinks makes that happen when "caravan join" starts).
func linkInfo(name string) (string, int) {
	linkMu.Lock()
	c, ok := linkCache[name]
	if ok {
		if time.Since(c.at) >= time.Minute && !c.refreshing {
			c.refreshing = true
			linkCache[name] = c
			go storeLink(name)
		}
		linkMu.Unlock()
		return c.kind, c.speed
	}
	linkMu.Unlock()
	return storeLink(name)
}

// storeLink asks PowerShell and caches the answer.
func storeLink(name string) (string, int) {
	kind, speed := queryLink(name)
	linkMu.Lock()
	linkCache[name] = cachedLink{kind: kind, speed: speed, at: time.Now()}
	linkMu.Unlock()
	return kind, speed
}

func queryLink(name string) (string, int) {
	kind, speed := "unknown", 0
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	// The adapter name goes in through the environment, not the command
	// text, so no name can change what the command does.
	cmd := exec.CommandContext(ctx, "powershell", "-NoProfile", "-NonInteractive", "-Command",
		`Get-NetAdapter -IncludeHidden | Where-Object { $_.Name -eq $env:CARAVAN_ADAPTER } | `+
			`Select-Object -First 1 ReceiveLinkSpeed,PhysicalMediaType,InterfaceDescription | ConvertTo-Json`)
	cmd.Env = append(os.Environ(), "CARAVAN_ADAPTER="+name)
	if out, err := cmd.Output(); err == nil {
		kind, speed = parseNetAdapter(out)
	}
	return kind, speed
}

type cachedLink struct {
	kind       string
	speed      int
	at         time.Time
	refreshing bool
}

var (
	linkMu    sync.Mutex
	linkCache = map[string]cachedLink{}
)
