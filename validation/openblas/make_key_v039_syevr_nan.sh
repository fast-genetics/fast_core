#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
#
# The answer key of fast_openblas::v039::syevr::dsyevr_lower_v2, from the pinned GEMMA binary
# (validation/pinned_gemma): dsyevr on matrices with NaNs and infinities, every word.
#
#   bash validation/openblas/make_key_v039_syevr_nan.sh [key file]
#
# The library does not end on many of these matrices (it loops for ever). The generator
# gives every case a time limit; when the process ends inside a case, that case's line is
# closed with "unfinished" and the generator is started again at the next case. JOBS (4)
# parts of the list run side by side; the key does not depend on it. About ten minutes.
# Needs gcc, ld, objcopy and gdb on Linux x86-64 with AVX2 and FMA.
set -uo pipefail
cd "$(dirname "$0")/../.."
OUT=${1:-crates/openblas/tests/fixtures/v039_dsyevr_nan.txt}
GEN=validation/openblas/gen_v039_syevr_nan.c
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
validation/pinned_gemma/inject.sh $GEN "$W/head" 0,0 > "$W/log" 2>&1 || { cat "$W/log"; exit 1; }
total=$(sed 's/.*; \([0-9]*\) cases.*/\1/' "$W/head")
JOBS=${JOBS:-4}
part() {   # part NUMBER FIRST LAST
    local first=$2 last
    : > "$W/out$1"
    while [ "$first" -le "$3" ]; do
        validation/pinned_gemma/inject.sh $GEN "$W/part$1" "$first,$3" > "$W/log$1" 2>&1
        [ -s "$W/part$1" ] || { cat "$W/log$1"; echo "no output from case $first on" >&2; return 1; }
        if [ -n "$(tail -c 1 "$W/part$1")" ]; then
            # the last line has no end: the library did not finish that case
            last=$(tail -n 1 "$W/part$1" | sed 's/.* id=\([0-9]*\) .*/\1/')
            why="the time limit"; grep -q SIGSEGV "$W/log$1" && why="a fault"
            { cat "$W/part$1"; echo " unfinished ($why)"; } >> "$W/out$1"
            first=$((last + 1))
        else
            cat "$W/part$1" >> "$W/out$1"
            break
        fi
    done
}
for j in $(seq 1 "$JOBS"); do
    part "$j" $(( (j - 1) * total / JOBS + 1 )) $(( j * total / JOBS )) &
done
wait
{ cat "$W/head"; for j in $(seq 1 "$JOBS"); do cat "$W/out$j"; done; } > "$OUT"
n=$(grep -c '^dsyevr_nan' "$OUT")
[ "$n" -eq "$total" ] || { echo "$n cases of $total" >&2; exit 1; }
echo "$n cases, $(grep -c 'unfinished' "$OUT") of them not finished by the library"
