#!/bin/bash
# Make the answer key of crates/dcdflib. Run on the pinned platform (Ubuntu 24.04, glibc
# 2.39, x86-64, a processor with FMA, g++ 13), from this directory:
#   ./make_key.sh > ../../crates/dcdflib/tests/pchisq1_fixture.tsv
# GCTA's copy of DCDFLIB is taken from the public source of GCTA at the commit below; the
# three files are the same in the tree of release 1.95.4. DCDFLIB is in the public domain.
set -euo pipefail
COMMIT=c6bbbee59b5b4960cae1893ad4afd63ab0fba726
HERE=$(cd "$(dirname "$0")" && pwd)
W=$(mktemp -d)
trap 'rm -r "$W"' EXIT
for f in dcdflib.cpp cdflib.h ipmpar.h; do
    curl -sSfL -o "$W/$f" "https://raw.githubusercontent.com/jianyangqt/gcta/$COMMIT/main/$f"
done
(cd "$W" && sha256sum -c --quiet) <<'SUMS'
488169202cc2f3be2c2e6c178ca9a8915011185927148081f6e51b0dc7df9f55  dcdflib.cpp
07b872432e66d409223f04d07fd7c9280b9d8e342c732578b4d18def1ec4afde  cdflib.h
ca793af8a21af2fb04b0c06fbf56ff5ee24c135f621ac09437d2b5863afa6165  ipmpar.h
SUMS
g++ -O3 -DNDEBUG -w -I "$W" -o "$W/gen" "$HERE/gen.cpp" -lm
"$W/gen" "${1:-3000}"
