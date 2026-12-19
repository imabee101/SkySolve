#!/bin/sh
# Optional native staticlib build for direct C-FFI linking on macOS (`libskysolve.a` for iPhone 15 Pro arm64).
# Note: SkySolve.xcodeproj already runs out-of-the-box without Rust on macOS using the prebundled `Resources/index.html` WASM engine.
set -eu
cd "$(dirname "$0")/../.."
rustup target add aarch64-apple-ios
cargo rustc --lib --release --target aarch64-apple-ios --locked -- --crate-type=staticlib
mkdir -p ios/SkySolveCore/lib
cp target/aarch64-apple-ios/release/libskysolve.a ios/SkySolveCore/lib/libskysolve.a
echo "Built ios/SkySolveCore/lib/libskysolve.a for iPhone 15 Pro (aarch64-apple-ios)."
