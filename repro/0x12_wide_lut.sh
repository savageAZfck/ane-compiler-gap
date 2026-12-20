#!/usr/bin/env bash
# 0x12 repro: wide LUT HWX from the own emitter fails aned load.
# Uses the public mil_spec examples hwx_emit and hwx_exec.
set -u

MIL_SPEC="${MIL_SPEC:-$HOME/mil_spec}"
OUT="${TMPDIR:-/tmp}/ane_gap_0x12_$$"
mkdir -p "$OUT"
trap 'rm -rf "$OUT"' EXIT

cd "$MIL_SPEC" || exit 1
cargo build --release -p mil_infer --example hwx_emit --example hwx_exec --offline >/dev/null || exit 1

for n in 64 128 256 512 768 2560 5120; do
    HWX_SIG_ANEC=1 target/release/examples/hwx_emit emit tanh "$n" "$OUT/tanh$n.macho" >/dev/null 2>&1 || {
        echo "tanh $n emit failed"
        continue
    }
    printf 'tanh %-5s ' "$n"
    HWX_SIG_ANEC=1 target/release/examples/hwx_exec "$OUT/tanh$n.macho" 0 2>&1 \
        | grep -oE 'out\[0\.\.8\] = .*|underlying=0x[0-9a-f]+' \
        | head -1
done
