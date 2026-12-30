#!/usr/bin/env bash
# Builds the confidential VM image. The same inputs give the same bytes.
#
#   image/build.sh          the image to deploy
#   image/build.sh debug    the same with kernel messages on the serial port
#
# Needs Docker on an x86-64 Linux machine, about 15 GB of disk, and the network
# only to download the files listed in sources.lock. The build itself runs with
# the network off. Results are in image/out (or image/out-debug).
set -euo pipefail
cd "$(dirname "$0")/.."
variant=${1:-release}
out=image/out
[[ $variant == release ]] || out=image/out-$variant
cache=${CACHE:-$PWD/image/cache}
mkdir -p "$cache/gomod" "$out"

while read -r sum name url; do
	[[ $sum == \#* ]] && continue
	if [[ ! -e $cache/$name ]]; then
		curl -fsSL --retry 3 -o "$cache/$name.part" "$url"
		mv "$cache/$name.part" "$cache/$name"
	fi
	echo "$sum  $cache/$name"
done <image/sources.lock | sha256sum --check --quiet

tools=$(docker build -q image)
in_container() { # in_container <docker flags...> -- <command...>
	local flags=()
	while [[ $1 != -- ]]; do flags+=("$1"); shift; done
	shift
	docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/src:ro" \
		-v "$cache:/cache" -v "$PWD/$out:/out" "${flags[@]}" "$tools" "$@"
}
in_container -- bash -c 'mkdir /tmp/go && tar -xzf /cache/go.tar.gz -C /tmp &&
	cd /src && GOPATH=/tmp/gopath GOMODCACHE=/cache/gomod GOFLAGS=-modcacherw /tmp/go/bin/go mod download'
in_container --network none -- /src/image/assemble.sh "$variant"
