#!/bin/sh
# Builds a release: one archive per OS, with the version in each build, and
# SHA256SUMS. Usage: scripts/release.sh v1.0.0   (output in dist/release)
set -eu
version=${1:?usage: scripts/release.sh vX.Y.Z}
case $version in v[0-9]*.[0-9]*.[0-9]*) ;; *) echo "version must look like v1.0.0" >&2; exit 1 ;; esac
cd "$(dirname "$0")/.."
out=dist/release
rm -rf "$out" && mkdir -p "$out"
flags="-s -w -X main.version=${version#v}"

build() { # os arch name archive-type
	dir=$(mktemp -d)
	CGO_ENABLED=0 GOOS=$1 GOARCH=$2 go build -trimpath -ldflags "$flags" -o "$dir/$3" ./cmd/caravan
	cp LICENSE README.md "$dir/"
	base="caravan-$version-$4-$2"
	if [ "$1" = windows ]; then
		(cd "$dir" && zip -q -X "$OLDPWD/$out/$base.zip" *)
	else
		# tar keeps the executable bit, which a bare download loses.
		tar --owner=0 --group=0 --numeric-owner -C "$dir" -czf "$out/$base.tar.gz" $(cd "$dir" && ls)
	fi
	rm -rf "$dir"
}
build linux amd64 caravan linux
build darwin arm64 caravan macos
build windows amd64 caravan.exe windows
(cd "$out" && sha256sum caravan-* > SHA256SUMS)
sed "s/{{VERSION}}/$version/g" scripts/release-notes.md > "$out/NOTES.md"
ls -l "$out"
