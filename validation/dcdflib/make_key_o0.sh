#!/bin/sh
# Makes the key of fast_dcdflib::o0: gen.cpp (the same inputs as make_key.sh) built with PWCoCo
# 1.1.1's own copy of DCDFLIB and PWCoCo's flags (-std=c++17 -fopenmp, no -O: its README build),
# in the image of PWCoCo 1.1.1 (pwcoco_fast's container/original/pwcoco_1.1.1.def; g++ 13.3,
# glibc 2.39), from this directory:
#   sh make_key_o0.sh > ../../crates/dcdflib/tests/pchisq1_o0_fixture.tsv
# PWCoCo's dcdflib.cpp, cdflib.h and ipmpar.h are GCTA's apart from line endings; PWCoCo's
# pchisq (src/helper_funcs.cpp) is GCTA's StatFunc::pchisq. Without optimisation g++ calls
# glibc's pow for pow(1.0/x, 2.0) in erfc1, where -O3 multiplies (check_pwcoco.sh).
set -e
here=$(cd "$(dirname "$0")" && pwd); tmp=$(mktemp -d)
pw=/opt/pwcoco/src
test "$(git -C $pw rev-parse HEAD)" = 357eb2fdd7eb9c6ccc426f11d4833a63c0788260
g++ -std=c++17 -fopenmp -w -I$pw/src -o "$tmp/gen" "$here/gen.cpp" -lm
"$tmp/gen" "${1:-3000}"
