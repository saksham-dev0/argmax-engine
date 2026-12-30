#!/usr/bin/env bash
# Runs Milestone 3 on Google Cloud: builds our image and boots it on Intel TDX.
#
#   deploy/tdx.sh builder          create the Linux VM that builds the image
#   deploy/tdx.sh build [debug]    build the image there, copy the results here
#   deploy/tdx.sh boot [debug]     start a confidential VM from the image
#   deploy/tdx.sh platform         record this machine type's own registers
#   deploy/tdx.sh check            chat with it, expecting the published release
#   deploy/tdx.sh tamper           change single bytes and confirm nothing works
#   deploy/tdx.sh down             delete every VM, disk and image made here
#
# These cost money until "down". As a safety net, Google deletes the VMs by
# itself after MAX_HOURS, but disks and images only go with "down".
# The confidential VM has no public address. We reach it through the builder.
set -euo pipefail
cd "$(dirname "$0")/.."

ZONE=${ZONE:-us-central1-a}
MACHINE=c3-standard-4 # part of what is measured, see deploy/platforms
MAX_HOURS=${MAX_HOURS:-4}
PORT=${PORT:-18443}
PLATFORM=deploy/platforms/gcp-$MACHINE.json
RELEASE=image/out/gcp-$MACHINE.json
BUILDER=${BUILDER:-ci-build}
VM=ci-tdx

gc() { gcloud compute "$@" --zone="$ZONE" --quiet; }
on_builder() { gc ssh "$BUILDER" --command="$*"; }

create() { # create <vm> [flags...]
	local vm=$1
	shift
	gc instances create "$vm" --machine-type="$MACHINE" --maintenance-policy=TERMINATE \
		--no-service-account --no-scopes --max-run-duration="${MAX_HOURS}h" \
		--instance-termination-action=DELETE "$@"
}

builder() {
	create "$BUILDER" --image-project=ubuntu-os-cloud --image-family=ubuntu-2404-lts-amd64 \
		--boot-disk-size=50GB --boot-disk-type=pd-balanced
	for _ in $(seq 12); do
		on_builder 'cloud-init status --wait >/dev/null || true
			sudo apt-get -qq -o DPkg::Lock::Timeout=300 update &&
			sudo apt-get -qq -o DPkg::Lock::Timeout=300 install -y docker.io >/dev/null &&
			sudo usermod -aG docker $USER' && return
		sleep 5
	done
	return 1
}

# send_source <directory>: copies this repository to the builder, keeping what
# earlier builds downloaded.
send_source() {
	COPYFILE_DISABLE=1 tar -cz --no-xattrs --exclude __pycache__ --exclude .venv \
		--exclude image/cache --exclude 'image/out*' \
		go.mod go.sum attest client cmd dhcp enclave measure engine image deploy |
		on_builder "rm -rf $1 && mkdir -p $1 cache && tar -xz -C $1"
}

# run_build <directory> <variant>: survives a dropped connection.
run_build() {
	on_builder "cd $1 && CACHE=\$HOME/${CACHE_DIR:-cache} setsid nohup bash -c \
		'image/build.sh $2; echo \$? >build.status' >build.log 2>&1 </dev/null &"
	local status
	while true; do
		status=$(on_builder "cat $1/build.status 2>/dev/null" 2>/dev/null) && break
		sleep 15
	done
	on_builder "tail -n 8 $1/build.log"
	return "$status"
}

out_dir() { [[ $1 == release ]] && echo image/out || echo "image/out-$1"; }

build() {
	local variant=${1:-release} out
	out=$(out_dir "$variant")
	send_source src-"$variant"
	run_build src-"$variant" "$variant"
	mkdir -p "$out"
	# The disk itself stays on the builder. Everything needed to check it comes here.
	on_builder "cd src-$variant/$out && tar -c --exclude disk.raw ." | tar -x -C "$out"
}

# make_image <disk file on the builder> <name>: turns a disk file into something
# Google can boot, by way of a spare disk.
make_image() {
	local size
	size=$(on_builder "stat -c %s $1")
	gc disks create "$2" --size="$((size >> 30))GB" --type=pd-balanced
	gc instances attach-disk "$BUILDER" --disk="$2" --device-name="$2"
	on_builder "sudo dd if=$1 of=/dev/disk/by-id/google-$2 bs=4M oflag=direct conv=sparse status=none && sync"
	gc instances detach-disk "$BUILDER" --disk="$2"
	gcloud compute images create "$2" --quiet --source-disk="$2" --source-disk-zone="$ZONE" \
		--architecture=X86_64 --guest-os-features=UEFI_COMPATIBLE,TDX_CAPABLE,GVNIC
	gc disks delete "$2"
}

start_vm() { # start_vm <image> <vm>
	create "$2" --image="$1" --confidential-compute-type=TDX --network-interface=nic-type=GVNIC,no-address \
		--no-shielded-secure-boot --metadata=serial-port-enable=false
}

boot() {
	local variant=${1:-release}
	make_image "src-$variant/$(out_dir "$variant")/disk.raw" "$VM-$variant"
	start_vm "$VM-$variant" "$VM-$variant"
}

# reach <vm> [seconds]: opens a tunnel to the VM on PORT and waits until it
# answers. Fails with 2 if the tunnel itself is broken, which proves nothing.
reach() {
	local ip ssh
	ip=$(gc instances describe "$1" --format='value(networkInterfaces[0].networkIP)')
	ssh=$(gc ssh "$BUILDER" --dry-run --command="sleep 900" \
		--ssh-flag="-o ExitOnForwardFailure=yes" --ssh-flag="-L 127.0.0.1:$PORT:$ip:8443")
	eval "exec $ssh" >/dev/null 2>&1 </dev/null &
	tunnel=$!
	trap 'kill $tunnel 2>/dev/null || true' EXIT
	local end=$((SECONDS + ${2:-90}))
	while ((SECONDS < end)); do
		curl -skfo /dev/null --max-time 3 "https://127.0.0.1:$PORT/v1/models" && return
		sleep 1
	done
	kill -0 "$tunnel" 2>/dev/null || return 2
	return 1
}

platform() {
	go build -o bin/ ./cmd/measure
	reach "$VM-${1:-release}"
	mkdir -p "$(dirname "$PLATFORM")"
	./bin/measure -url "https://127.0.0.1:$PORT" | grep -vE '"(measurement|rtmr[123])"' |
		sed 's/\(rtmr0.*\),$/\1/' >"$PLATFORM"
	cat "$PLATFORM"
}

field() { sed -n "s/.*\"$2\": \"\([0-9a-f]*\)\".*/\1/p" "$1"; } # field <file> <name>
failed=0
pass() { echo "PASS  $1"; }
fail() { echo "FAIL  $1"; failed=1; }

check() {
	go build -o bin/ ./cmd/chat ./cmd/measure
	local want other out
	want=$(field "$RELEASE" measurement)
	echo "Measurement worked out from the image files: $want"
	if curl -sfo /dev/null "https://storage.googleapis.com/gce_tcb_integrity/ovmf_x64_csm/tdx/$(field "$RELEASE" mrtd).binarypb"; then
		pass "Google publishes the firmware measurement we expect"
	else
		fail "Google does not publish the firmware measurement we expect"
	fi
	reach "$VM-release" || fail "the confidential VM does not answer"
	if ./bin/chat -url "https://127.0.0.1:$PORT" -measurement "$want" "Say hello in one short sentence."; then
		pass "the client verified our exact image up to Intel's root and got a reply"
	else
		fail "the client refused our own image (reason above)"
		./bin/measure -url "https://127.0.0.1:$PORT" | diff "$RELEASE" - || true
	fi
	other=$(printf '%096d' 0)
	out=$(./bin/chat -url "https://127.0.0.1:$PORT" -measurement "$other" "This must not be sent." 2>&1) || true
	refused "$out" "a client that expects another release refuses this one"
	return $failed
}

refused() { # refused <output> <what>
	if [[ $1 == *"REFUSED  measurement mismatch"*"Nothing was sent."* ]]; then pass "$2"; else fail "$2: $1"; fi
}

# flip <kind>: copies the finished disk with one byte changed.
flip() {
	on_builder "python3 -I - $1 src-release/image/out/disk.raw flip-$1.raw" <<-'EOF'
		import mmap, shutil, subprocess, sys
		kind, source, target = sys.argv[1:]
		subprocess.run(["cp", "--sparse=always", source, target], check=True)
		if kind == "shim":
		    needle, step = b"/.well-known/attestation", 0
		elif kind == "config":
		    needle, step = b'"num_hidden_layers": 24', 21
		else:
		    with open("cache/model.safetensors", "rb") as f:
		        f.seek(500_000_000)
		        needle, step = f.read(64), 0
		with open(target, "r+b") as f, mmap.mmap(f.fileno(), 0) as disk:
		    at = disk.find(needle)
		    assert at > 0 and (kind == "shim" or disk.find(needle, at + 1) < 0)
		    disk[at + step] ^= 1
		    print(f"{kind}: changed byte {at + step} of the disk")
	EOF
}

# rebuild <kind>: an attacker's build. One byte differs and every hash is redone.
rebuild() {
	local dir=src-evil-$1
	send_source "$dir"
	case $1 in
	shim) on_builder "sed -i 's/listening on https/listening oN https/' $dir/cmd/shim/main.go && grep -q oN $dir/cmd/shim/main.go" ;;
	config) on_builder "sed -i 's/panic=10/panic=11/' $dir/image/assemble.sh && grep -q panic=11 $dir/image/assemble.sh" ;;
	weights) on_builder "rm -rf cache-evil && cp -al cache cache-evil && cd cache-evil && rm model.safetensors &&
		cp ../cache/model.safetensors . && printf '\\x01' | dd of=model.safetensors bs=1 seek=500000000 conv=notrunc status=none &&
		cmp -l ../cache/model.safetensors model.safetensors | wc -l | grep -qx 1 &&
		sed -i \"s/^[0-9a-f]* model.safetensors/\$(sha256sum model.safetensors | cut -d' ' -f1) model.safetensors/\" ../$dir/image/sources.lock" ;;
	esac
	if [[ $1 == weights ]]; then CACHE_DIR=cache-evil run_build "$dir" release; else run_build "$dir" release; fi
}

# try <vm> <disk file>: boots a disk and runs our real client against it. Prints
# what happened: accepted, refused, silent or broken.
try() {
	make_image "$2" "$1" >/dev/null
	start_vm "$1" "$1" >/dev/null
	local status=0 out
	reach "$1" 150 || status=$?
	case $status in
	0)
		out=$(./bin/chat -url "https://127.0.0.1:$PORT" -measurement "$(field "$RELEASE" measurement)" "Say hello." 2>&1) && echo accepted ||
			{ [[ $out == *"REFUSED  measurement mismatch"*"Nothing was sent."* ]] && echo refused || echo "broken: $out"; }
		;;
	1) echo silent ;;
	*) echo "broken: no tunnel" ;;
	esac
	gc instances delete "$1" >/dev/null
	gcloud compute images delete "$1" --quiet >/dev/null
}

# try_all <prefix> <kinds...>: tries several disks at once, each on its own port.
try_all() {
	local prefix=$1 kind n=0
	shift
	for kind in "$@"; do
		n=$((n + 1))
		(PORT=$((PORT + n)) && try "$VM-$prefix-$kind" "$prefix-$kind.raw" >"bin/$prefix-$kind.txt" 2>"bin/$prefix-$kind.log") &
	done
	wait
}

expect() { # expect <result file> <wanted> <what>
	local got
	got=$(cat "bin/$1.txt")
	if [[ $got == "$2" ]]; then pass "$3"; else fail "$3 (got: ${got:-nothing, see bin/$1.log})"; fi
}

tamper() {
	go build -o bin/ ./cmd/chat
	local kind
	# One byte changed on the finished disk. The unchanged copy is the control:
	# if it does not work, silence from the others means nothing.
	on_builder "cp --sparse=always src-release/image/out/disk.raw flip-nothing.raw"
	for kind in shim config weights; do flip "$kind"; done
	try_all flip nothing shim config weights
	expect flip-nothing accepted "nothing changed: the VM serves and the client accepts it"
	for kind in shim config weights; do
		expect "flip-$kind" silent "$kind changed on the disk: the VM never serves"
	done
	# One byte changed in the source, then everything rebuilt and rehashed.
	for kind in shim config weights; do
		rebuild "$kind"
		on_builder "mv src-evil-$kind/image/out/disk.raw evil-$kind.raw && rm -rf src-evil-$kind"
	done
	try_all evil shim config weights
	for kind in shim config weights; do
		expect "evil-$kind" refused "$kind changed and rebuilt: the VM serves and the client refuses it"
	done
	return $failed
}

# down deletes only what this script names, and fails if anything is left.
down() {
	local mine="name~'^($BUILDER|$VM)(-|\$)'" kind names left=""
	for kind in instances disks; do
		names=$(gcloud compute "$kind" list --filter="$mine AND zone:$ZONE" --format='value(name)')
		[[ -z $names ]] || gc "$kind" delete $names
	done
	names=$(gcloud compute images list --no-standard-images --filter="$mine" --format='value(name)')
	[[ -z $names ]] || gcloud compute images delete $names --quiet
	for kind in instances disks "images --no-standard-images"; do
		left+=$(gcloud compute ${kind%% *} list $([[ $kind == *" "* ]] && echo "${kind#* }") --filter="$mine" --format='value(name)')
	done
	[[ -z $left ]] || { echo "still there: $left" >&2; return 1; }
	echo "Nothing left."
}

case ${1:-} in
builder | build | boot | platform | check | tamper | down) "$@" ;;
*)
	sed -n '2,15s/^# \{0,1\}//p' "$0"
	exit 2
	;;
esac
