#!/usr/bin/env bash
# 0x12 workaround repro: wide sigmoid goes to the host in the graph compiler.
# Needs a local mil_spec tree with the host-sigmoid route in graph.rs.
set -u

MIL_SPEC="${MIL_SPEC:-$HOME/mil_spec}"
MILC="${MILC:-$MIL_SPEC/target/release/milc}"
HERE="$(cd "$(dirname "$0")" && pwd)"
MIL="${1:-$HERE/0x12_sigmoid5120_graph.mil}"
OUT="${TMPDIR:-/tmp}/ane_gap_host_route_$$"
mkdir -p "$OUT"
trap 'rm -rf "$OUT"' EXIT

[ -x "$MILC" ] || { echo "missing milc at $MILC"; exit 1; }
"$MILC" ane run "$MIL" --emit-hwx -o "$OUT" 2>&1
