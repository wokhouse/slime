#!/bin/bash
# Compile the three original crates in scratch, never in a developer checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${TMPDIR:?set TMPDIR to a private scratch directory}"
work=$(mktemp -d "$TMPDIR/fieldplace-build.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
sha256sum --check --strict vendor/SHA256SUMS
tar -xzf vendor/bp-src.tar.gz -C "$work" --no-same-owner
crate="$work/native/host/crates/bp-placement"
cp vendor/Cargo.lock "$crate/Cargo.lock"
export CARGO_TARGET_DIR="$work/target"
cargo build --manifest-path "$crate/Cargo.toml" --release --locked -j4
RAYON_NUM_THREADS=2 cargo test --manifest-path "$crate/Cargo.toml" --release --locked -j4 -q
mkdir -p bin
install -m755 "$work/target/release/bp-placement" bin/bp-placement
sha256sum bin/bp-placement
