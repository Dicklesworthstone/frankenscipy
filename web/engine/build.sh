#!/usr/bin/env bash
# Builds the site's engine, FrankenSciPy's crates compiled to a WASI preview1 command, into
# engine/dist/fsci-web.wasm, where src/build.ts picks it up and content-hashes it.
#
#   bash engine/build.sh                 the release engine, every chapter's ops
#   FEATURES=casp bash engine/build.sh   one chapter's ops only (while another chapter is being edited)
#   TARGET_DIR=<dir>                     cargo's target directory (seeded from engine/target by an APFS clone)
#   DIST=<dir>                           where the .wasm goes (pass the same dir to src/build.ts as ENGINE_DIST)
#   NATIVE=1                             also build the engine for this machine, into DIST/fsci-web-native,
#                                        which tools/record.py runs to compare platforms
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
toolchain="$(sed -n 's/^channel *= *"\(.*\)"/\1/p' "$repo/rust-toolchain.toml")"
# Both are made absolute here: cargo runs from a neutral directory below, where a relative path
# would name somewhere else, and the copy step would then pick up a stale engine.
absolute() { case "$1" in /*) printf '%s' "$1" ;; *) printf '%s/%s' "$PWD" "$1" ;; esac; }
target="$(absolute "${TARGET_DIR:-$here/target}")"
dist="$(absolute "${DIST:-$here/dist}")"
rustup target list --installed --toolchain "$toolchain" | grep -qx wasm32-wasip1 ||
  rustup target add wasm32-wasip1 --toolchain "$toolchain"
if [ ! -d "$target" ] && [ -d "$here/target" ]; then
  # -p keeps the modification times, without which cargo would take every clone as stale.
  cp -cRp "$here/target" "$target" 2>/dev/null || cp -Rp "$here/target" "$target"
fi
features=()
[ -z "${FEATURES:-}" ] || features=(--no-default-features --features "$FEATURES")
commit="$(git -C "$repo" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
built="$(date -u +%Y-%m-%d)"

# The wasm target is installed on this machine, not on the remote build workers, so the build
# runs locally. It is started from a neutral directory so that a build-offload hook keyed to the
# repository does not claim it, and the hook's cargo wrapper is told to stand aside.
run_cargo() {
  (cd "${TMPDIR:-/tmp}" && env RCH_CARGO_WRAPPER_BYPASS=1 RCH_REQUIRE_REMOTE=0 \
    RUSTUP_TOOLCHAIN="$toolchain" FSCI_WEB_COMMIT="$commit" FSCI_WEB_BUILT="$built" \
    cargo build --manifest-path "$here/Cargo.toml" --target-dir "$target" --release "$@" ${features[@]+"${features[@]}"})
}

run_cargo --target wasm32-wasip1
mkdir -p "$dist"
built_wasm="$target/wasm32-wasip1/release/fsci-web.wasm"
if command -v wasm-opt >/dev/null 2>&1; then
  wasm-opt -Os --enable-bulk-memory --enable-sign-ext --enable-nontrapping-float-to-int \
    --enable-mutable-globals "$built_wasm" -o "$dist/fsci-web.wasm"
else
  cp "$built_wasm" "$dist/fsci-web.wasm"
fi
printf 'fsci-web.wasm %9d bytes (%s)\n' "$(wc -c <"$dist/fsci-web.wasm")" "${FEATURES:-all chapters}"

if [ "${NATIVE:-0}" = 1 ]; then
  run_cargo
  # Copied to a new file and renamed into place: macOS kills a binary overwritten in place, because
  # the kernel keeps the old file's code signature for that inode.
  cp "$target/release/fsci-web" "$dist/fsci-web-native.new"
  mv -f "$dist/fsci-web-native.new" "$dist/fsci-web-native"
  printf 'fsci-web-native  built for %s\n' "$(uname -m)"
fi
