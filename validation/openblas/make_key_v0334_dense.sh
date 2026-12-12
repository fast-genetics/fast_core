#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
#
# The answer key of the dense routines of fast_openblas::v0334::lapack that Armadillo calls in
# SAIGE 1.5.3 (tests/fixtures/v0334_<routine>.txt of crates/openblas), from OpenBLAS 0.3.34
# itself as the image of SAIGE 1.5.3 holds it (container/original/saige_1.5.3.def; the
# library is that of the conda-forge environment in /app/.pixi/envs/default), with the
# Haswell kernels on one thread:
#
#   bash make_key_v0334_dense.sh <directory for the key> [compiler] [library directory]
#
# ONLY names the routines (default: all). MODE=full writes every word (for
# FAST_OPENBLAS_KEY=<directory>); the default keeps outputs of more than 24 words as hashes.
set -euo pipefail
OUT=$1; CC=${2:-cc}; LIB=${3:-}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
BIN=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=Haswell
$CC -O1 "$HERE/gen_v0334_dense.c" -o "$BIN/gen_v0334_dense" ${LIB:+-L$LIB -Wl,-rpath,$LIB} -lopenblas -lm
for r in ${ONLY:-qr syrk potrf svd}; do
  "$BIN/gen_v0334_dense" "$r" ${MODE:-} > "$OUT/v0334_$r.txt"
  echo "$r: $(($(wc -l < "$OUT/v0334_$r.txt") - 1)) cases, $(wc -c < "$OUT/v0334_$r.txt") bytes; $(head -1 "$OUT/v0334_$r.txt" | cut -c3-)"
done
