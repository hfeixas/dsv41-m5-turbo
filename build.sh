#!/usr/bin/env bash
# Clones TensorFold at the pinned upstream revision, applies the M5 Ultra turbo
# patchset, and builds tensorfold-dsv41 + tf-dsv41-token-map into ./bin/.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
UPSTREAM_URL="${TENSORFOLD_REPO:-https://github.com/ashhart/TensorFold.git}"
BASE_SHA="3e4dc8924b6f2fba1441d9470ada1fa350e1b80e"
PATCH_FILE="$ROOT/patches/dsv41-m5-200toks.patch"
WORK_DIR="${WORK_DIR:-$ROOT/.build/TensorFold}"
OUT_DIR="$ROOT/bin"
ZIG_BIN="${ZIG:-zig}"

if ! command -v "$ZIG_BIN" >/dev/null 2>&1; then
  echo "error: zig 0.17.0 is required on PATH (or set ZIG=/path/to/zig)" >&2
  exit 1
fi

ZIG_VER="$("$ZIG_BIN" version)"
if [[ "$ZIG_VER" != "0.17.0"* ]]; then
  echo "warning: expected Zig 0.17.0, found $ZIG_VER" >&2
fi

mkdir -p "$(dirname "$WORK_DIR")" "$OUT_DIR"

if [[ ! -d "$WORK_DIR/.git" ]]; then
  echo "==> Initializing TensorFold checkout in $WORK_DIR"
  git init -q "$WORK_DIR"
  git -C "$WORK_DIR" remote add origin "$UPSTREAM_URL"
fi

if ! git -C "$WORK_DIR" cat-file -e "$BASE_SHA^{commit}" 2>/dev/null; then
  echo "==> Fetching TensorFold commit $BASE_SHA"
  git -C "$WORK_DIR" fetch --depth 1 origin "$BASE_SHA"
fi

echo "==> Resetting checkout to $BASE_SHA and applying patches/dsv41-m5-200toks.patch"
git -C "$WORK_DIR" checkout -q -f "$BASE_SHA"
git -C "$WORK_DIR" clean -fdx -e .zig-cache -e zig-out >/dev/null
git -C "$WORK_DIR" apply --check "$PATCH_FILE"
git -C "$WORK_DIR" apply "$PATCH_FILE"

echo "==> Building tensorfold-dsv41 and tf-dsv41-token-map (Metal 4 NAX)"
(
  cd "$WORK_DIR"
  "$ZIG_BIN" build dsv41-metal-serve dsv41-assets -Doptimize=ReleaseFast
)

cp -f "$WORK_DIR/zig-out/bin/tensorfold-dsv41" "$OUT_DIR/tensorfold-dsv41"
cp -f "$WORK_DIR/zig-out/bin/tf-dsv41-token-map" "$OUT_DIR/tf-dsv41-token-map"
if [[ "$(uname -s)" == "Darwin" ]]; then
  codesign -s - -f "$OUT_DIR/tensorfold-dsv41" "$OUT_DIR/tf-dsv41-token-map" 2>/dev/null || true
fi

echo "==> Built binaries:"
ls -lh "$OUT_DIR/tensorfold-dsv41" "$OUT_DIR/tf-dsv41-token-map"
