#!/usr/bin/env bash
# Runs inside the container started by build.sh, without a network.
set -euo pipefail
variant=$1
export SOURCE_DATE_EPOCH=1767225600 TZ=UTC LC_ALL=C.UTF-8
umask 022
work=/tmp/work
root=$work/root
mkdir -p "$work" "$root"
cd "$work"

# --- Our programs --------------------------------------------------------
tar -xzf /cache/go.tar.gz
export GOROOT=$work/go GOPATH=$work/gopath GOMODCACHE=/cache/gomod GOPROXY=off GOSUMDB=off GOTOOLCHAIN=local
export GOFLAGS="-trimpath -buildvcs=false -mod=readonly" GOCACHE=$work/gocache
(cd /src && $GOROOT/bin/go mod verify >/dev/null &&
	CGO_ENABLED=0 $GOROOT/bin/go build -ldflags="-s -w -buildid=" -o "$work/bin/" ./cmd/init ./cmd/shim ./cmd/measure)

# --- Root file system: starts empty, holds only what is copied here ---------
for deb in /debs/*.deb; do dpkg-deb -x "$deb" "$work/debs"; done
mkdir -p "$root"/{dev,proc,sys,tmp,model,app/lib,usr}
cp -a "$work/debs/usr/lib" "$root/usr/"
[[ ! -d $work/debs/usr/lib64 ]] || cp -a "$work/debs/usr/lib64" "$root/usr/"
for d in lib lib64; do
	[[ ! -d $work/debs/$d || -L $work/debs/$d ]] || cp -a "$work/debs/$d" "$root/usr/"
	ln -s "usr/$d" "$root/$d"
done
install -D "$work/debs/usr/bin/python3.12" "$root/usr/bin/python3.12"
for wheel in /cache/*.whl; do unzip -q "$wheel" -d "$root/app/lib"; done
rm -rf "$root"/app/lib/torch/{include,share,test} "$root"/app/lib/numpy/*/tests
# Torch refuses to load without this one program, though nothing here runs it.
find "$root/app/lib/torch/bin" -mindepth 1 ! -name torch_shm_manager -delete
cp -r /src/engine/minillm "$root/app/"
find "$root" -name __pycache__ -prune -exec rm -rf {} +
install "$work/bin/init" "$work/bin/shim" "$root/"
chmod -R u=rwX,go=rX "$root"

model=$work/model
mkdir "$model"
install -m 644 /cache/config.json /cache/tokenizer.json /cache/model.safetensors "$model/"

# --- Two read-only partitions, each followed by its hash tree ---------------
uuid() { echo "c0f1de00-0000-4000-8000-00000000000$1"; }
pack() { # pack <name> <directory> <number>: sets <name>_table
	mkfs.erofs -Enoinline_data --quiet -T "$SOURCE_DATE_EPOCH" --all-root -U "$(uuid "$3")" "$1.img" "$2" >/dev/null
	local bytes blocks hash
	bytes=$(stat -c %s "$1.img")
	blocks=$((bytes / 4096))
	((bytes % 4096 == 0)) || { echo "$1 is not a whole number of blocks" >&2; exit 1; }
	hash=$(veritysetup format --no-superblock --salt=- --hash=sha256 --data-blocks="$blocks" \
		--hash-offset="$bytes" "$1.img" "$1.img" | awk '/^Root hash:/ {print $3}')
	[[ $hash =~ ^[0-9a-f]{64}$ ]]
	# A block that does not match its hash stops the whole machine.
	printf -v "$1_table" '%s' "$1,,,ro,0 $((blocks * 8)) verity 1 /dev/nvme0n1p$3 /dev/nvme0n1p$3 4096 4096 $blocks $blocks sha256 $hash - 1 panic_on_corruption"
	echo "$1 $hash" >>"$work/hashes"
}
pack root "$root" 2
pack model "$model" 3

# --- Kernel, with the hashes and all other settings compiled in -------------
cmdline="root=/dev/dm-0 rootfstype=erofs ro init=/init panic=10 dm-mod.waitfor=/dev/nvme0n1p3 dm-mod.create=\\\"$root_table;$model_table\\\""
fragments=(/src/image/kernel.config)
if [[ $variant == debug ]]; then
	fragments+=(/src/image/debug.config)
	cmdline="console=ttyS0 $cmdline"
fi
tar -xJf /cache/linux.tar.xz
cd linux-*/
export KBUILD_BUILD_TIMESTAMP="@$SOURCE_DATE_EPOCH" KBUILD_BUILD_USER=build KBUILD_BUILD_HOST=image KBUILD_BUILD_VERSION=1
{ cat "${fragments[@]}"; echo "CONFIG_CMDLINE=\"$cmdline\""; } >"$work/fragment"
make -s allnoconfig
scripts/kconfig/merge_config.sh -m .config "$work/fragment" >/dev/null
make -s olddefconfig
grep '^CONFIG' "$work/fragment" | while read -r line; do
	grep -qxF -- "$line" .config || { echo "kernel option not applied: $line" >&2; exit 1; }
done
make -s -j"$(nproc)" bzImage
install -m 644 arch/x86/boot/bzImage "$work/boot.efi"
install -m 644 .config "$work/kernel.config"
cd "$work"

# --- Disk: boot partition with the kernel as its only file, then the two ----
mib=$((1024 * 1024))
sectors() { echo $((($(stat -c %s "$1") + mib - 1) / mib * 2048)); }
truncate -s 48M esp.img
mkfs.vfat --invariant -n BOOT esp.img >/dev/null
touch -d "@$SOURCE_DATE_EPOCH" boot.efi
mmd -i esp.img ::/EFI ::/EFI/BOOT
mcopy -m -i esp.img boot.efi ::/EFI/BOOT/BOOTX64.EFI
s1=2048
s2=$((s1 + $(sectors esp.img)))
s3=$((s2 + $(sectors root.img)))
end=$((s3 + $(sectors model.img)))
gib=$(((end + 2048 + 2097151) / 2097152))
((gib >= 10)) || gib=10 # the smallest disk Google offers; the file stays sparse
truncate -s "${gib}G" disk.raw
sfdisk --quiet disk.raw <<-EOF
	label: gpt
	label-id: $(uuid 0)
	unit: sectors
	start=$s1, size=$(sectors esp.img), type=C12A7328-F81F-11D2-BA4B-00A0C93EC93B, uuid=$(uuid 1), name=boot
	start=$s2, size=$(sectors root.img), type=0FC63DAF-8483-4772-8E79-3D69D8477DE4, uuid=$(uuid 2), name=root
	start=$s3, size=$(sectors model.img), type=0FC63DAF-8483-4772-8E79-3D69D8477DE4, uuid=$(uuid 3), name=model
EOF
put() { dd if="$1" of=disk.raw bs=1M seek=$(($2 / 2048)) conv=notrunc,sparse status=none; }
put esp.img $s1
put root.img $s2
put model.img $s3

for f in disk.raw boot.efi hashes kernel.config; do cp --sparse=always "$f" /out/; done
for p in /src/deploy/platforms/*.json; do
	[[ -e $p ]] || continue
	bin/measure -disk disk.raw -program boot.efi -platform "$p" >"/out/$(basename "$p")"
done
cd /out && sha256sum disk.raw boot.efi hashes kernel.config | tee SHA256SUMS
