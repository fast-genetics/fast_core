#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
#
# The answer key of fast_openblas::v0334::arma156::pinv (tests/fixtures/v0334_arma156_pinv.txt of
# crates/openblas), from Armadillo itself: gen_arma156_pinv.cpp compiled with the headers of
# RcppArmadillo 15.6.2 and linked to OpenBLAS 0.3.34, both as the image of SAIGE 1.5.3 holds
# them (container/original/saige_1.5.3.def; the conda-forge environment in
# /app/.pixi/envs/default), with the Haswell kernels on one thread. Armadillo is configured
# as RcppArmadillo configures it for a package (LAPACK and BLAS, no wrapper library).
#
#   bash make_key_arma156_pinv.sh <directory for the key> [C++ compiler] [environment]
#
# MODE=full writes every word (for FAST_OPENBLAS_KEY=<directory>); the default keeps results
# of more than 24 words as hashes.
set -euo pipefail
OUT=$1; CXX=${2:-g++}; ENV=${3:-/app/.pixi/envs/default}
HERE=$(cd "$(dirname "$0")" && pwd)
INC=$ENV/lib/R/library/RcppArmadillo/include
mkdir -p "$OUT"
BIN=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=Haswell
$CXX -O2 -std=c++17 -w -I"$INC" -DARMA_DONT_USE_WRAPPER -DARMA_USE_BLAS -DARMA_USE_LAPACK \
  "$HERE/gen_arma156_pinv.cpp" -o "$BIN/gen_arma156_pinv" -L"$ENV/lib" -Wl,-rpath,"$ENV/lib" -lopenblas
"$BIN/gen_arma156_pinv" ${MODE:-} > "$OUT/v0334_arma156_pinv.txt" 2> "$BIN/stderr.txt"
echo "pinv: $(($(wc -l < "$OUT/v0334_arma156_pinv.txt") - 1)) cases, $(wc -c < "$OUT/v0334_arma156_pinv.txt") bytes; $(head -1 "$OUT/v0334_arma156_pinv.txt" | cut -c3-)"
