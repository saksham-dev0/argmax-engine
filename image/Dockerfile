# The tools that build the image, fixed by digest and by date.
FROM ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09
ARG SNAPSHOT=20261229T000000Z
ENV DEBIAN_FRONTEND=noninteractive LC_ALL=C.UTF-8 TZ=UTC
# Certificates are needed to reach the dated package archive.
RUN apt-get -qq update && apt-get -qq install -y --no-install-recommends ca-certificates >/dev/null \
 && apt-get -qq update --snapshot $SNAPSHOT \
 && apt-get -qq install -y --no-install-recommends --allow-downgrades --snapshot $SNAPSHOT \
      build-essential bc bison flex libelf-dev zstd xz-utils unzip curl \
      cryptsetup-bin erofs-utils dosfstools mtools fdisk >/dev/null
# Packages copied into the image. Only their files are used: nothing in them is run.
RUN mkdir /debs && cd /debs && apt-get -qq download --snapshot $SNAPSHOT \
      libc6 libgcc-s1 libstdc++6 zlib1g libexpat1 libffi8 libbz2-1.0 liblzma5 libssl3t64 \
      python3.12-minimal libpython3.12-minimal libpython3.12-stdlib
