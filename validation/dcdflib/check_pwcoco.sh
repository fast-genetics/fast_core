#!/bin/sh
# Does PWCoCo 1.1.1's own DCDFLIB, built with its flags (no -O), give the bits of this crate's key
# (GCTA's copy at -O3)? Run in the image of PWCoCo 1.1.1 (pwcoco_fast's
# container/original/pwcoco_1.1.1.def), from this directory:
#   sh check_pwcoco.sh       -> "lines 24826 differ 0" when every bit is the same
set -e
here=$(cd "$(dirname "$0")" && pwd); tmp=$(mktemp -d)
pw=/opt/pwcoco/src
test "$(git -C $pw rev-parse HEAD)" = 357eb2fdd7eb9c6ccc426f11d4833a63c0788260
g++ -I$pw/src -std=c++17 -fopenmp -w "$here/check_pwcoco.cpp" -o "$tmp/check"
"$tmp/check" < "$here/../../crates/dcdflib/tests/pchisq1_fixture.tsv" | tail -20
