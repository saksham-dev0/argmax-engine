#!/usr/bin/env bash
# Runs Milestone 2 on Google Cloud: one confidential VM and one ordinary VM.
#
#   deploy/gcp.sh up      create both VMs (costs money until "down")
#   deploy/gcp.sh setup   install our engine and the shim on both
#   deploy/gcp.sh check   confirm the client accepts one and refuses the other
#   deploy/gcp.sh down    delete both VMs
#
# Nothing is opened to the internet: the client connects through SSH tunnels.
# As a safety net, Google deletes the VMs by itself after MAX_HOURS.
set -euo pipefail
cd "$(dirname "$0")/.."

ZONE=${ZONE:-us-central1-a}
MACHINE=${MACHINE:-n2d-standard-2}
MAX_HOURS=${MAX_HOURS:-4}
MIN_FIRMWARE=${MIN_FIRMWARE:-0} # 0 means the level AMD asks for
SNP=ci-snp
PLAIN=ci-plain

on() { # on <vm> <command...>
	local vm=$1
	shift
	gcloud compute ssh "$vm" --zone="$ZONE" --quiet --command="$*"
}

tunnel() { # tunnel <vm> <local port>, closes by itself after five minutes
	exec gcloud compute ssh "$1" --zone="$ZONE" --quiet --command="sleep 300" \
		--ssh-flag="-o ExitOnForwardFailure=yes" --ssh-flag="-L 127.0.0.1:$2:127.0.0.1:8443"
}

create() { # create <vm> [flags...]
	local vm=$1
	shift
	gcloud compute instances create "$vm" --zone="$ZONE" --machine-type="$MACHINE" \
		--min-cpu-platform="AMD Milan" --maintenance-policy=TERMINATE \
		--image-project=ubuntu-os-cloud --image-family=ubuntu-2404-lts-amd64 \
		--boot-disk-size=20GB --no-service-account --no-scopes \
		--max-run-duration="${MAX_HOURS}h" --instance-termination-action=DELETE "$@"
}

up() {
	create "$SNP" --confidential-compute-type=SEV_SNP
	create "$PLAIN"
}

setup_vm() { # setup_vm <vm> <shim flags>
	local vm=$1 flags=$2
	tar -cz Makefile engine/minillm engine/requirements.txt bin/linux-amd64/shim |
		on "$vm" 'mkdir -p ci && tar -xz -C ci'
	on "$vm" "set -e
		cd ci
		export DEBIAN_FRONTEND=noninteractive
		sudo apt-get -qq -o DPkg::Lock::Timeout=300 update
		sudo apt-get -qq -o DPkg::Lock::Timeout=300 install -y make python3-venv >/dev/null
		python3 -m venv engine/.venv
		engine/.venv/bin/pip install -q --index-url https://download.pytorch.org/whl/cpu \
			--extra-index-url https://pypi.org/simple -r engine/requirements.txt
		make hf-model
		sudo systemctl stop ci-engine ci-shim 2>/dev/null || true
		sudo systemctl reset-failed ci-engine ci-shim 2>/dev/null || true
		sudo systemd-run --quiet --unit=ci-engine --uid=\$(id -u) --working-directory=\$PWD/engine \
			\$PWD/engine/.venv/bin/python -m minillm.server --port 8080
		sudo modprobe sev-guest 2>/dev/null || true
		sudo systemd-run --quiet --unit=ci-shim --working-directory=\$PWD \$PWD/bin/linux-amd64/shim $flags
		for i in \$(seq 90); do
			curl -sf http://127.0.0.1:8080/v1/models >/dev/null && exit 0
			sleep 1
		done
		sudo journalctl -u ci-engine -n 20 --no-pager
		exit 1"
}

setup() {
	make shim-linux
	# One at a time, because the first login creates the SSH key. New VMs need
	# a moment before they accept logins.
	local vm
	for vm in "$SNP" "$PLAIN"; do
		for _ in $(seq 12); do
			on "$vm" 'cloud-init status --wait >/dev/null || true' && continue 2
			sleep 5
		done
		echo "cannot log in to $vm" >&2
		return 1
	done
	setup_vm "$SNP" "" &
	local first=$!
	setup_vm "$PLAIN" "-simulate"
	wait "$first"
}

check() {
	go build -o bin/ ./cmd/chat
	local failed=0 m out tunnels=()
	pass() { echo "PASS  $1"; }
	fail() { echo "FAIL  $1"; failed=1; }

	m=$(on "$SNP" 'sudo ci/bin/linux-amd64/shim -print-measurement')
	echo "The confidential VM reports measurement $m"
	if curl -sfo /dev/null "https://storage.googleapis.com/gce_tcb_integrity/ovmf_x64_csm/sevsnp/$m.binarypb"; then
		pass "Google publishes this measurement for its own VM firmware"
	else
		fail "Google does not publish this measurement"
	fi

	if out=$(on "$PLAIN" 'sudo ci/bin/linux-amd64/shim -print-measurement' 2>&1); then
		fail "the ordinary VM produced a hardware report"
	elif [[ $out == *"SEV-SNP"* ]]; then
		pass "the ordinary VM cannot produce a hardware report"
	else
		fail "the ordinary VM could not be asked: $out"
	fi

	tunnel "$SNP" 18443 &
	tunnels+=($!)
	tunnel "$PLAIN" 18444 &
	tunnels+=($!)
	trap 'kill '"${tunnels[*]}"' 2>/dev/null || true' EXIT
	for port in 18443 18444; do
		for _ in $(seq 30); do
			curl -sko /dev/null "https://127.0.0.1:$port/v1/models" && break
			sleep 1
		done
	done

	if ./bin/chat -url https://127.0.0.1:18443 -measurement "$m" -min-firmware "$MIN_FIRMWARE" "Say hello in one short sentence."; then
		pass "the client verified the confidential VM up to AMD's root and got a reply"
	else
		fail "the client refused the confidential VM (reason above)"
	fi
	if out=$(./bin/chat -url https://127.0.0.1:18444 -measurement "$m" "This must not be sent." 2>&1); then
		fail "the client accepted the ordinary VM"
	elif [[ $out == *"REFUSED  simulated attestation"* ]]; then
		echo "$out"
		pass "the client refused the same server on the ordinary VM"
	else
		fail "the ordinary VM could not be tested: $out"
	fi
	return $failed
}

down() {
	gcloud compute instances delete "$SNP" "$PLAIN" --zone="$ZONE" --quiet
}

case ${1:-} in
up | setup | check | down) "$1" ;;
*)
	sed -n '2,11s/^# \{0,1\}//p' "$0"
	exit 2
	;;
esac
