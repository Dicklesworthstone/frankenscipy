#!/usr/bin/env bash
# Out-of-tree downstream consumer smoke test for FrankenSciPy.
#
# Copies tests/downstream-consumer/ into a fresh directory OUTSIDE this
# repository so Cargo does not inherit .cargo/config.toml (e.g. AVX2/FMA
# rustflags or -Z threads), rewrites path dependencies to absolute paths,
# unsets RUSTFLAGS, and compiles + runs all 21 README examples and all 18
# migration-table calls.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
SRC_CRATE="${REPO_ROOT}/tests/downstream-consumer"

if [[ ! -f "${SRC_CRATE}/Cargo.toml" ]]; then
  echo "error: missing ${SRC_CRATE}/Cargo.toml" >&2
  exit 1
fi

OUT_BASE="${FSCI_DOWNSTREAM_TMPBASE:-${TMPDIR:-/tmp}}"
OUT_DIR="$(mktemp -d "${OUT_BASE%/}/fsci-downstream-consumer.XXXXXX")"
OUT_DIR="$(cd -- "${OUT_DIR}" && pwd -P)"

case "${OUT_DIR}" in
  "${REPO_ROOT}"|"${REPO_ROOT}"/*)
    echo "error: staging directory ${OUT_DIR} must live outside ${REPO_ROOT}" >&2
    exit 1
    ;;
esac

mkdir -p "${OUT_DIR}/src"
cp "${SRC_CRATE}/src/main.rs" "${OUT_DIR}/src/main.rs"
python3 - "${SRC_CRATE}/Cargo.toml" "${OUT_DIR}/Cargo.toml" "${REPO_ROOT}/crates" <<'PY'
import pathlib, sys

src, dst, crates_dir = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
text = src.read_text(encoding="utf-8")
rewritten = text.replace('path = "../../crates/', f'path = "{crates_dir}/')
if '../../crates/' in rewritten:
    raise SystemExit("failed to rewrite all relative crate paths")
dst.write_text(rewritten, encoding="utf-8")
PY

if [[ -f "${REPO_ROOT}/Cargo.lock" ]]; then
  cp "${REPO_ROOT}/Cargo.lock" "${OUT_DIR}/Cargo.lock"
fi

unset RUSTFLAGS
unset CARGO_ENCODED_RUSTFLAGS
unset CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS
unset CARGO_TARGET_AARCH64_APPLE_DARWIN_RUSTFLAGS

echo "=== FrankenSciPy Out-of-Tree Downstream Consumer ==="
echo "repo_root  : ${REPO_ROOT}"
echo "staging_dir: ${OUT_DIR}"
echo "RUSTFLAGS  : ${RUSTFLAGS-<unset>}"
rustc -vV

# On x86_64 with default RUSTFLAGS, .cargo/config.toml's +avx2 must NOT apply.
ASSERT_NO_AVX2=0
if [[ "$(uname -m)" == "x86_64" || "$(uname -m)" == "amd64" ]]; then
  ASSERT_NO_AVX2=1
fi

(
  cd "${OUT_DIR}" || exit 1
  FSCI_ASSERT_NO_AVX2="${ASSERT_NO_AVX2}" cargo run --offline 2>/dev/null \
    || FSCI_ASSERT_NO_AVX2="${ASSERT_NO_AVX2}" cargo run
)
