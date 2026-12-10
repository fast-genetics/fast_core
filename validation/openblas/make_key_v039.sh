#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# The answer key of fast_openblas::v039, from OpenBLAS 0.3.9 as the static binary of GEMMA
# 0.98.5 holds it (validation/pinned_gemma/inject.sh loads the generator into that binary,
# with the Haswell kernels and one thread). Needs gcc, ld, objcopy and gdb on Linux x86-64.
#
#   bash make_key_v039.sh <directory for the key> [full]
#
# Without "full", outputs longer than 48 words are written as a hash (the committed keys);
# with it, every word (for FAST_OPENBLAS_KEY=<directory>, which names the first word that
# differs).
set -euo pipefail
OUT=$1; MODE=${2:-}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
# the routines of gen_v039_dense.c (LAPACK); every other one is in gen_v039.c
DENSE=" dlarfg dsytrd dormtr dsyevr "
# the routines of gen_v039_level3.c
LEVEL3=" dtrsmr dtrsml dtrmml dsyrk dsyr dsyr2x dtrsv ddotx daxpyx dscalx dswap idamax "
for r in ${ONLY:-ddot daxpy dnrm2 dscal dgemv dgemvtail dgemvx dgemm dgemmbig dtrsm dsymv dsyr2 dger dtrmm dtrmv dsyr2k dlarfg dsytrd dormtr dsyevr dtrsmr dtrsml dtrmml dsyrk dsyr dsyr2x dtrsv ddotx daxpyx dscalx dswap idamax}; do
  arg=$r:h; [ "$MODE" = full ] && [ $r != dgemmbig ] && arg=$r
  gen=gen_v039.c; case "$DENSE" in *" $r "*) gen=gen_v039_dense.c;; esac
  case "$LEVEL3" in *" $r "*) gen=gen_v039_level3.c;; esac
  bash "$HERE/../pinned_gemma/inject.sh" "$HERE/$gen" "$OUT/v039_$r.txt" $arg > /dev/null
  echo "$r: $(($(wc -l < "$OUT/v039_$r.txt") - 1)) cases, $(wc -c < "$OUT/v039_$r.txt") bytes"
done
