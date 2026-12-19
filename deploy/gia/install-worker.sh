#!/bin/sh
set -eu
git apply --check deploy/gia/runtime.patch
git apply deploy/gia/runtime.patch
cp deploy/gia/gia.rs crates/fastwan-cli/src/gia.rs
cp deploy/gia/assets.rs crates/fastwan-cli/src/gia-assets.rs
