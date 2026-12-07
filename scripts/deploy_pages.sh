#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

echo "[1/3] Building zero-dependency SIMD128 WebAssembly engine..."
RUSTFLAGS="-C target-feature=+simd128" cargo build --release --lib --target wasm32-unknown-unknown

WASM_BIN="target/wasm32-unknown-unknown/release/gin_house.wasm"
ls -lh "$WASM_BIN"

STAGE_DIR="$(mktemp -d)"
trap 'rm -rf "$STAGE_DIR"' EXIT

echo "[2/3] Staging static GitHub Pages bundle..."
cp -R public/* "$STAGE_DIR/"
cp "$WASM_BIN" "$STAGE_DIR/gin_house.wasm"
mkdir -p "$STAGE_DIR/models"
cp models/belief_apex.bin models/belief_ensemble_2.bin models/value_apex.bin models/value_ensemble_2.bin "$STAGE_DIR/models/"
touch "$STAGE_DIR/.nojekyll"

echo "[3/3] Pushing static site to gh-pages branch..."
REMOTE_URL="$(git remote get-url origin)"
git -C "$STAGE_DIR" init -b gh-pages >/dev/null
git -C "$STAGE_DIR" add -A
git -C "$STAGE_DIR" commit -m "Deploy Tier 3 WASM static site to GitHub Pages" >/dev/null
git -C "$STAGE_DIR" push --force "$REMOTE_URL" gh-pages

echo "Done! Static bundle pushed to gh-pages."
