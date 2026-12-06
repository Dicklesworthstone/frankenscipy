#!/usr/bin/env bash
# Builds the site's two engines, FrankenSciPy's crates compiled to WASI preview1 commands, where
# src/build.ts picks them up and content-hashes them:
#   fsci-web.wasm   the hero's and the chapters' ops (src/main.rs), into DIST
#   fsci-live.wasm  the overview's live gallery (src/gallery.rs, src/live/), into LIVE_DIST
# The gallery has an engine of its own so that it never grows the one the hero needs at load.
#
#   bash engine/build.sh                 both engines, every chapter's ops and every tile's
#   FEATURES=casp bash engine/build.sh   fsci-web.wasm with one chapter's ops only (while another
#                                        chapter is being edited)
#   LIVE_FEATURES=live-heat              fsci-live.wasm with one tile's ops only (a comma list for
#                                        more); the default, `gallery`, is every tile
#   ONLY_LIVE=1                          build fsci-live.wasm alone, leaving fsci-web.wasm as it is
#   TARGET_DIR=<dir>                     cargo's target directory (seeded from engine/target by an APFS clone)
#   DIST=<dir>                           where fsci-web.wasm goes (pass the same dir to src/build.ts as ENGINE_DIST)
#   LIVE_DIST=<dir>                      where fsci-live.wasm goes, DIST when unset (pass the same dir to
#                                        src/build.ts as LIVE_DIST; fsci-web.wasm still comes from ENGINE_DIST)
#   NATIVE=1                             also build each engine for this machine: DIST/fsci-web-native,
#                                        which tools/record.py runs to compare platforms, and
#                                        LIVE_DIST/fsci-live-native, which runs a gallery op from a shell
#   FSCI_WEB_COMMIT, FSCI_WEB_BUILT      the commit and date the engines report (engine.info), by default
#                                        HEAD and today; set both to rebuild an earlier engine bit for bit
#
# One tile alone, with its own target and output so that it never collides with another build:
#   ONLY_LIVE=1 LIVE_FEATURES=live-heat TARGET_DIR=engine/target-heat LIVE_DIST=engine/dist-heat bash engine/build.sh
#   LIVE_DIST=engine/dist-heat OUT_DIR=out-heat bun src/build.ts
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
toolchain="$(sed -n 's/^channel *= *"\(.*\)"/\1/p' "$repo/rust-toolchain.toml")"
# All three are made absolute here: cargo runs from a neutral directory below, where a relative
# path would name somewhere else, and the copy step would then pick up a stale engine.
absolute() { case "$1" in /*) printf '%s' "$1" ;; *) printf '%s/%s' "$PWD" "$1" ;; esac; }
target="$(absolute "${TARGET_DIR:-$here/target}")"
dist="$(absolute "${DIST:-$here/dist}")"
live_dist="$(absolute "${LIVE_DIST:-$dist}")"
rustup target list --installed --toolchain "$toolchain" | grep -qx wasm32-wasip1 ||
  rustup target add wasm32-wasip1 --toolchain "$toolchain"
if [ ! -d "$target" ] && [ -d "$here/target" ]; then
  # -p keeps the modification times, without which cargo would take every clone as stale.
  cp -cRp "$here/target" "$target" 2>/dev/null || cp -Rp "$here/target" "$target"
fi
web=(--bin fsci-web)
[ -z "${FEATURES:-}" ] || web+=(--no-default-features --features "$FEATURES")
live=(--bin fsci-live --no-default-features --features "${LIVE_FEATURES:-gallery}")
commit="${FSCI_WEB_COMMIT:-$(git -C "$repo" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)}"
built="${FSCI_WEB_BUILT:-$(date -u +%Y-%m-%d)}"

# The wasm target is installed on this machine, not on the remote build workers, so the build
# runs locally. It is started from a neutral directory so that a build-offload hook keyed to the
# repository does not claim it, and the hook's cargo wrapper is told to stand aside.
run_cargo() {
  (cd "${TMPDIR:-/tmp}" && env RCH_CARGO_WRAPPER_BYPASS=1 RCH_REQUIRE_REMOTE=0 \
    RUSTUP_TOOLCHAIN="$toolchain" FSCI_WEB_COMMIT="$commit" FSCI_WEB_BUILT="$built" \
    cargo build --manifest-path "$here/Cargo.toml" --target-dir "$target" --release "$@")
}

# Copies a built module into place, shrunk by wasm-opt when it is installed.
place() {
  mkdir -p "$(dirname "$2")"
  if command -v wasm-opt >/dev/null 2>&1; then
    wasm-opt -Os --enable-bulk-memory --enable-sign-ext --enable-nontrapping-float-to-int \
      --enable-mutable-globals "$1" -o "$2"
  else
    cp "$1" "$2"
  fi
}

# Copied to a new file and renamed into place: macOS kills a binary overwritten in place, because
# the kernel keeps the old file's code signature for that inode.
place_native() {
  mkdir -p "$(dirname "$2")"
  cp "$1" "$2.new"
  mv -f "$2.new" "$2"
}

if [ "${ONLY_LIVE:-0}" != 1 ]; then
  run_cargo --target wasm32-wasip1 "${web[@]}"
  place "$target/wasm32-wasip1/release/fsci-web.wasm" "$dist/fsci-web.wasm"
  printf 'fsci-web.wasm  %9d bytes (%s)\n' "$(wc -c <"$dist/fsci-web.wasm")" "${FEATURES:-all chapters}"
fi
run_cargo --target wasm32-wasip1 "${live[@]}"
place "$target/wasm32-wasip1/release/fsci-live.wasm" "$live_dist/fsci-live.wasm"
printf 'fsci-live.wasm %9d bytes (%s)\n' "$(wc -c <"$live_dist/fsci-live.wasm")" "${LIVE_FEATURES:-every tile}"

if [ "${NATIVE:-0}" = 1 ]; then
  if [ "${ONLY_LIVE:-0}" != 1 ]; then
    run_cargo "${web[@]}"
    place_native "$target/release/fsci-web" "$dist/fsci-web-native"
    printf 'fsci-web-native  built for %s\n' "$(uname -m)"
  fi
  run_cargo "${live[@]}"
  place_native "$target/release/fsci-live" "$live_dist/fsci-live-native"
  printf 'fsci-live-native built for %s\n' "$(uname -m)"
fi
