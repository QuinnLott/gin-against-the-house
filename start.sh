#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PORT="${PORT:-8787}"

if [ ! -x "./target/release/gin-server" ] || [ "Cargo.toml" -nt "./target/release/gin-server" ] || find src -type f -newer "./target/release/gin-server" | grep -q .; then
  echo "Building release Rust Apex engine..."
  cargo build --release --bin gin-server
fi

exec ./target/release/gin-server --port "$PORT"
