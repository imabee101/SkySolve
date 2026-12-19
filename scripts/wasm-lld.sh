#!/bin/sh
# Filters host ELF-only `-fuse-ld=mold` flag when linking wasm32-unknown-unknown via rust-lld.
set -eu
SYSROOT="$(rustc --print sysroot)"
HOST="$(rustc -vV | awk '/^host:/ {print $2}')"
LLD="${SYSROOT}/lib/rustlib/${HOST}/bin/rust-lld"
if [ ! -x "$LLD" ]; then
  LLD="rust-lld"
fi
out=""
for arg in "$@"; do
  case "$arg" in
    -fuse-ld=*) ;;
    *) set -- "$@" "$arg" ;;
  esac
  shift
done
exec "$LLD" "$@"
