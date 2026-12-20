#!/usr/bin/env bash
# 0x12 repro: wide LUT HWX from the own emitter fails aned load.
# Widths 64 to 256 run. Widths 512 to 5120 fail with underlying=0x12.
# Uses the public mil_spec examples hwx_emit and hwx_exec.
set -u

MIL_SPEC="${MIL_SPEC:-$HOME/mil_spec}"
OUT="${TMPDIR:-/tmp}/ane_gap_0x12_$$"
mkdir -p "$OUT"
trap 'rm -rf "$OUT"' EXIT

cd "$MIL_SPEC" || exit 1
cargo build --release -p mil_infer --example hwx_emit --example hwx_exec --offline >/dev/null 2>&1 || exit 1

fail=0
for op in sigmoid tanh; do
    for n in 64 128 256 512 768 1024 5120; do
        f="$OUT/${op}${n}.macho"
        if ! HWX_SIG_ANEC=1 target/release/examples/hwx_emit emit "$op" "$n" "$f" >"$OUT/${op}${n}.emit" 2>&1; then
            echo "$op $n EMIT_FAIL"
            fail=1
            continue
        fi
        HWX_SIG_ANEC=1 target/release/examples/hwx_exec "$f" 0 >"$OUT/${op}${n}.out" 2>"$OUT/${op}${n}.err"
        rc=$?
        if [ "$n" -le 256 ]; then
            if [ "$rc" -eq 0 ] && grep -qF 'out[0..8]' "$OUT/${op}${n}.out"; then
                echo "$op $n PASS rc=0 $(grep -oE 'out\[0\.\.8\] = .*' "$OUT/${op}${n}.out" | head -1)"
            else
                echo "$op $n FAIL rc=$rc $(tail -1 "$OUT/${op}${n}.err")"
                fail=1
            fi
        else
            if [ "$rc" -eq 101 ] && grep -qF 'underlying=0x12' "$OUT/${op}${n}.err"; then
                echo "$op $n PASS rc=101 underlying=0x12"
            else
                echo "$op $n FAIL rc=$rc $(tail -1 "$OUT/${op}${n}.err")"
                fail=1
            fi
        fi
    done
done

if [ "$fail" -eq 0 ]; then
    echo "RESULT: small widths run, wide widths fail 0x12"
    exit 0
fi
echo "RESULT: unexpected result"
exit 1
