#!/usr/bin/env bash
# 13 repro: run several ANE e5 compile clients at once and look for op_create or
# e5_compiler_compile rc 13. Also reports rc 11 contention separately.
#
# Usage:
#   MILC=/path/to/milc CLIENTS=4 N=3000 ROUNDS=1 ./13_concurrent_compile.sh
#
# Exit 0: rc 13 observed.
# Exit 2: run completed without rc 13 (contention did not trigger 13).
# Exit 1: setup error.
set -u

MIL_SPEC="${MIL_SPEC:-$HOME/mil_spec}"
MILC="${MILC:-$MIL_SPEC/target/release/milc}"
CLIENTS="${CLIENTS:-4}"
N="${N:-3000}"
ROUNDS="${ROUNDS:-1}"
WORK="${WORK:-}"

[ -x "$MILC" ] || { echo "missing milc at $MILC"; exit 1; }
if [ -z "$WORK" ]; then
    WORK="$(mktemp -d "${TMPDIR:-/tmp}/ane_gap_13.XXXXXX")" || exit 1
    trap 'rm -rf "$WORK"' EXIT
else
    mkdir -p "$WORK" || exit 1
fi

gen_mil() {
    local out="$1" n="$2"
    awk -v n="$n" 'BEGIN {
        print "program(1.3)";
        print "{";
        print "    func main<ios18>(tensor<fp16, [1, 1, 1, 1024]> x, tensor<fp16, [1024, 1024]> w) {";
        print "        bool __bt = const()[val = bool(true)];";
        print "        bool __bf = const()[val = bool(false)];";
        prev = "x";
        for (i = 0; i < n; i++) {
            printf "        tensor<fp16, [1, 1, 1, 1024]> v%d = matmul(transpose_x = __bf, transpose_y = __bt, x = %s, y = w)[name = string(\"v%d\")];\n", i, prev, i;
            prev = "v" i;
        }
        printf "    } -> (%s);\n}\n", prev;
    }' > "$out"
}

for i in $(seq 1 "$CLIENTS"); do
    n=$((N - i + 1))
    [ "$n" -lt 1 ] && n=1
    gen_mil "$WORK/chain${n}.mil" "$n"
done

saw13=0
saw11=0
for round in $(seq 1 "$ROUNDS"); do
    echo "round $round: $CLIENTS clients, N=$N"
    for i in $(seq 1 "$CLIENTS"); do
        n=$((N - i + 1))
        [ "$n" -lt 1 ] && n=1
        log="$WORK/r${round}_c${i}.log"
        (
            "$MILC" ane run "$WORK/chain${n}.mil" --steps 1 > "$log" 2>&1
            echo $? > "$log.rc"
        ) &
    done
    wait

    for i in $(seq 1 "$CLIENTS"); do
        n=$((N - i + 1))
        [ "$n" -lt 1 ] && n=1
        log="$WORK/r${round}_c${i}.log"
        rc="$(cat "$log.rc" 2>/dev/null || echo 99)"
        if grep -qE 'op_create.*13|e5_compiler_compile.*13' "$log"; then
            saw13=1
            echo "OBSERVED rc 13 client $i (N=$n):"
            grep -E 'op_create.*13|e5_compiler_compile.*13' "$log" | head -3
        elif grep -qE 'op_create.*11|e5_compiler_compile.*11' "$log"; then
            saw11=1
            echo "observed rc 11 client $i (N=$n):"
            grep -E 'op_create.*11|e5_compiler_compile.*11' "$log" | head -3
        fi
        if [ "$rc" != "0" ]; then
            echo "client $i (N=$n) exit=$rc"
            tail -3 "$log"
        fi
    done
done

if [ "$saw13" -eq 1 ]; then
    echo "RESULT: op_create / e5_compiler_compile rc 13 observed"
    exit 0
fi

if [ "$saw11" -eq 1 ]; then
    echo "RESULT: no rc 13 in this run; rc 11 contention observed"
else
    echo "RESULT: no rc 13 in this run (clients=$CLIENTS, N=$N, rounds=$ROUNDS)"
fi
echo "Known field receipt: bad_apple/AGENTS.md:903-905 and bad_apple/tools/mesh14_up.sh:174-175"
exit 2
