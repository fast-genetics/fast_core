#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
#
# The answer key of the symmetric routines of fast_openblas::v0334 (dsymv, dsyr2, dsyr2k,
# dsyrk, dswap, idamax, and of the bundled LAPACK dlarfg, dsytrd, dsterf with what it calls),
# from OpenBLAS 0.3.34 itself (conda-forge build, as in the image of SAIGE 1.5.3). The
# generators are those of the key of v039 (gen_v039*.c), built here as ordinary programs
# (-DINJ_PLAIN) and linked to the shared library, run with the Haswell kernels on one thread.
#
#   bash make_key_v0334_lapack.sh <directory for the key> [compiler] [library directory]
#
# MODE=full writes every word (for FAST_OPENBLAS_KEY=<directory>); the default writes long
# outputs as a hash. PREFIX (default v0334) names the files.
set -euo pipefail
OUT=$1; CC=${2:-cc}; LIB=${3:-}; PREFIX=${PREFIX:-v0334}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
export OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=Haswell
for g in gen_v039 gen_v039_dense gen_v039_level3 gen_v039_stemr; do
  $CC -O1 -w -DINJ_PLAIN "$HERE/$g.c" -o "$OUT/$g" ${LIB:+-L$LIB -Wl,-rpath,$LIB} -lopenblas -lm
done
run() { # generator, routine, file tag, argument
  INJ_OUT="$OUT/${PREFIX}_$3.txt" INJ_ARG="$4" "$OUT/$1"
  echo "$3: $(($(wc -l < "$OUT/${PREFIX}_$3.txt") - 1)) cases, $(wc -c < "$OUT/${PREFIX}_$3.txt") bytes"
}
for r in ${BLAS:-dscal dgemv dgemvtail dgemvx dsymv dsyr2 dger dtrmm dtrmv dsyr2k}; do
  arg=$r:h; [ "${MODE:-}" = full ] && arg=$r; run gen_v039 $r $r $arg
done
for r in ${DENSE:-dlarfg dsytrd dormtr dsyevr}; do
  arg=$r:h; [ "${MODE:-}" = full ] && arg=$r; run gen_v039_dense $r $r $arg
done
for r in ${LEVEL3:-dtrsmr dtrsml dtrmml dsyrk dsyr dsyr2x dtrsv ddotx daxpyx dscalx dswap idamax}; do
  arg=$r:h; [ "${MODE:-}" = full ] && arg=$r; run gen_v039_level3 $r $r $arg
done
for r in ${STEMR:-consts dlasrt dlae2 dlapy2 dlanst dlarnv dlasq2 dlarrk dlarrc dlarra dlarrr dlaneg dlarrj dlarre dlarrb dlarrf dlar1v dlarrv dstemr_v dstemr_n dsterf idamax dlagtf dlaebz dstebz dstein}; do
  arg=$r; [ "${MODE:-}" = full ] && arg=full:$r; run gen_v039_stemr $r stemr_$r $arg
done
rm "$OUT"/gen_v039 "$OUT"/gen_v039_dense "$OUT"/gen_v039_level3 "$OUT"/gen_v039_stemr
