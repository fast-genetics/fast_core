#!/bin/sh
# Makes the keys of fast_eigen::v340 and fast_eigen::v3390 from Eigen itself: sparse_key.cpp built
#   * against Eigen 3.4.0 with GCTA 1.95.4's release flags (-O3 -DNDEBUG -std=c++17, no -march),
#     the Eigen that cojo_fast's code follows                       -> v340_fixture.tsv
#   * against the Eigen 3.3.90 that PWCoCo 1.1.1 bundles, with PWCoCo's flags (-std=c++17 -fopenmp,
#     no -O, no -DNDEBUG: what its README build gives)              -> v3390_fixture.tsv
# Run in the image of PWCoCo 1.1.1 (pwcoco_fast's container/original/pwcoco_1.1.1.def: g++ 13.3,
# glibc 2.39, PWCoCo's source at /opt/pwcoco/src), on x86-64:
#   sh make_key_v340_v3390.sh ../../crates/eigen/tests
set -e
here=$(cd "$(dirname "$0")" && pwd); out=$1; tmp=$(mktemp -d)
git clone -q --depth 1 --branch 3.4.0 https://gitlab.com/libeigen/eigen.git "$tmp/eigen340"
test "$(git -C "$tmp/eigen340" rev-parse HEAD)" = 3147391d946bb4b6c68edd901f2add6ac1f31f8c
pw=/opt/pwcoco/src
test "$(git -C $pw rev-parse HEAD)" = 357eb2fdd7eb9c6ccc426f11d4833a63c0788260
grep -q 'EIGEN_MINOR_VERSION 90' $pw/include/Eigen/src/Core/util/Macros.h
g++ -O3 -DNDEBUG -std=c++17 -w -I"$tmp/eigen340" "$here/sparse_key.cpp" -o "$tmp/k340"
g++ -I$pw/include -std=c++17 -fopenmp -w "$here/sparse_key.cpp" -o "$tmp/k3390"
"$tmp/k340" > "$out/v340_fixture.tsv"
OMP_NUM_THREADS=1 "$tmp/k3390" > "$out/v3390_fixture.tsv"
echo "v340: $(wc -l < "$out/v340_fixture.tsv") lines; v3390: $(wc -l < "$out/v3390_fixture.tsv") lines"
# where the two versions differ, kind by kind
paste -d '\n' "$out/v340_fixture.tsv" "$out/v3390_fixture.tsv" | awk 'NR % 2 { a = $0; next } { split(a, f, "\t"); n[f[1]]++; if (a != $0) d[f[1]]++ }
  END { for (k in n) printf "%s\t%d lines\t%d differ\n", k, n[k], d[k] + 0 }' | sort
