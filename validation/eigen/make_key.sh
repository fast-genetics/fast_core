#!/bin/sh
# Builds the answer key of crates/eigen with the compiler, the flags and the Eigen that R gives
# an Rcpp package: run inside a container that has R with RcppEigen 0.3.3.9.4 (Eigen 3.3.9),
# e.g. the container of the original of hyprcoloc_fast.
#   sh make_key.sh ../../crates/eigen/tests
set -e
here=$(cd "$(dirname "$0")" && pwd); out=$1; tmp=$(mktemp -d)
inc=$(Rscript -e 'cat(system.file("include", package = "RcppEigen"))')
cxx=$(R CMD config CXX17); std=$(R CMD config CXX17STD); flags=$(R CMD config CXX17FLAGS)
Rscript -e 'stopifnot(packageVersion("RcppEigen") == "0.3.3.9.4")'
for part in redux dense; do
  $cxx $std $flags -DNDEBUG -I"$inc" "$here/$part.cpp" -o "$tmp/$part"
  "$tmp/$part" > "$out/${part}_fixture.tsv"
  echo "$part: $(wc -l < "$out/${part}_fixture.tsv") lines"
done
