#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# The answer key of fast_superlu::v701::dgssv, from SuperLU 7.0.1 itself over OpenBLAS 0.3.34
# (the conda-forge builds libsuperlu 7.0.1 and libopenblas 0.3.34 pthreads, as in the image
# docker.io/wzhou88/saige pinned in container/original of saige_fast). Run where the two
# libraries, their headers and a C compiler are:
#
#   bash make_key.sh <directory for the key> [compiler] [include directory] [library directory]
#
# gen_dgssv.c calls dgssv as Armadillo's spsolve() does (COLAMD, pivot threshold 1, no
# equilibration, no refinement) on 418 matrices of three kinds, orders 1 to 1000, and prints
# info, perm_c, perm_r and every bit of the solution. OpenBLAS runs on one thread with the
# kernels of the Haswell core. Two files are written: dgssv_key_full.txt (everything; the
# test reads it as dgssv_key.txt of the directory FAST_SUPERLU_KEY names) and dgssv_key.txt,
# the committed fixture of crates/superlu/tests/fixtures, in which the solutions of orders
# above 64 are replaced by `h:` and the 64-bit FNV-1a hash of their words (each word as
# eight bytes, the low one first).
set -euo pipefail
OUT=$1; CC=${2:-cc}; INC=${3:-}; LIB=${4:-}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"; cd "$OUT"
$CC -O1 "$HERE/gen_dgssv.c" -o gen_dgssv ${INC:+-I$INC} ${LIB:+-L$LIB -Wl,-rpath,$LIB} -lsuperlu -lopenblas -lm
OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=Haswell ./gen_dgssv > dgssv_key_full.txt
python3 - dgssv_key_full.txt dgssv_key.txt <<'EOF'
import sys
out = open(sys.argv[2], "w")
for line in open(sys.argv[1]):
    if line.startswith("#"):
        out.write(line)
        continue
    head, pc, pr, x = line.rstrip("\n").split("|")
    n = int(dict(kv.split("=") for kv in head.split()[1:])["n"])
    if n > 64:
        h = 0xcbf29ce484222325
        for w in x.split():
            for b in int(w, 16).to_bytes(8, "little"):
                h = ((h ^ b) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
        x = " h:%016x" % h
    out.write("|".join([head, pc, pr, x]) + "\n")
EOF
rm gen_dgssv
echo "dgssv: $(($(wc -l < dgssv_key.txt) - 1)) cases, $(wc -c < dgssv_key.txt) bytes ($(wc -c < dgssv_key_full.txt) in full)"
