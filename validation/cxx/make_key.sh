#!/bin/sh
# Makes the key of crates/cxx: text_key.cpp built with PWCoCo 1.1.1's flags (-std=c++17 -fopenmp,
# no -O) against the spdlog 1.8.1 (fmt 7.0.3) it bundles, in the image of PWCoCo 1.1.1
# (pwcoco_fast's container/original/pwcoco_1.1.1.def: g++ 13.3, libstdc++ of GCC 14.2, glibc 2.39):
#   sh make_key.sh ../../crates/cxx/tests
set -e
here=$(cd "$(dirname "$0")" && pwd); out=$1; tmp=$(mktemp -d)
pw=/opt/pwcoco/src
test "$(git -C $pw rev-parse HEAD)" = 357eb2fdd7eb9c6ccc426f11d4833a63c0788260
g++ -I$pw/include -std=c++17 -fopenmp -w "$here/text_key.cpp" -o "$tmp/key"
LC_ALL=C "$tmp/key" > "$tmp/all.tsv"
grep '^num' "$tmp/all.tsv" > "$out/num_fixture.tsv"
grep '^int' "$tmp/all.tsv" > "$out/int_fixture.tsv"
grep '^str' "$tmp/all.tsv" > "$out/str_fixture.tsv"
grep '^seq' "$tmp/all.tsv" > "$out/seq_fixture.tsv"
wc -l "$out"/num_fixture.tsv "$out"/int_fixture.tsv "$out"/str_fixture.tsv "$out"/seq_fixture.tsv
