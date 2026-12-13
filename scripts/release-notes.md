## Caravan {{VERSION}}

**Update every machine** (the leader and each member) to this version:
machines with different versions of Caravan don't work together, and the
leader says which member needs updating.

| Machine | Download |
|---|---|
| Linux (x86-64) | `caravan-{{VERSION}}-linux-amd64.tar.gz` |
| macOS (Apple Silicon) | `caravan-{{VERSION}}-macos-arm64.tar.gz` |
| Windows (x86-64) | `caravan-{{VERSION}}-windows-amd64.zip` |

On Linux and macOS, download with `curl` (macOS then doesn't block the
file) and unpack, for example:

```
curl -LO https://github.com/ACooperDev/caravan/releases/download/{{VERSION}}/caravan-{{VERSION}}-macos-arm64.tar.gz
tar xzf caravan-{{VERSION}}-macos-arm64.tar.gz
./caravan version
```

Caravan isn't signed. If macOS says "Apple could not verify caravan",
allow it in System Settings → Privacy & Security → **Open Anyway** (or run
`xattr -d com.apple.quarantine ./caravan`). If Windows says "Windows
protected your PC", click **More info** → **Run anyway**.

Check a download against `SHA256SUMS` with `sha256sum -c SHA256SUMS
--ignore-missing` (macOS: `shasum -a 256 -c SHA256SUMS --ignore-missing`).
