#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# The answer key of fast_openblas::v0334, from OpenBLAS 0.3.34 itself (conda-forge build
# libopenblas 0.3.34 pthreads, as in the image docker.io/wzhou88/saige pinned in
# container/original of saige_fast). Run where that library and a C compiler are:
#
#   bash make_key_v0334.sh <directory for the key> [compiler] [library directory]
#
# Every routine is run twice, with the kernels of the Haswell core forced and with the core
# OpenBLAS picks itself; the script says whether the two agree. The key that is kept is the
# Haswell one (gzip-compressed where it is large).
set -euo pipefail
OUT=$1; CC=${2:-cc}; LIB=${3:-}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"; cd "$OUT"
$CC -O1 "$HERE/gen_v0334.c" -o gen_v0334 ${LIB:+-L$LIB -Wl,-rpath,$LIB} -lopenblas
for r in ${ONLY:-ddot sdot daxpy saxpy dnrm2 snrm2 dscal sscal dgemv dgemvtail sgemv dgemm sgemm dtrsv dtrsm dgesv sgesv dpotrf spotrf}; do
  OPENBLAS_CORETYPE=Haswell ./gen_v0334 $r > v0334_$r.txt
  ./gen_v0334 $r > native_$r.txt
  if cmp -s <(tail -n +2 v0334_$r.txt) <(tail -n +2 native_$r.txt); then same=same; else same="DIFFERENT in $(diff <(tail -n +2 v0334_$r.txt) <(tail -n +2 native_$r.txt) | grep -c '^<' || true) lines"; fi
  echo "$r: $(($(wc -l < v0334_$r.txt) - 1)) cases, $(wc -c < v0334_$r.txt) bytes; $(head -1 native_$r.txt | cut -c3-): $same"
  rm native_$r.txt
done
rm gen_v0334
