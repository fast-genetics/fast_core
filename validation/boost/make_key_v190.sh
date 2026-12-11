#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
#
# Makes the answer key of fast_boost::v190 in the image of SAIGE 1.5.3
# (container/original/saige_1.5.3.def): compiles make_key_v190.cpp with the C++ compiler and
# flags of its R and the headers of its R package BH 1.90, as R compiles SAIGE's package, and
# writes beta_pdf_<processor>.tsv and cauchy_cdf.tsv into the output directory.
#   apptainer exec saige_1.5.3.sif bash validation/boost/make_key_v190.sh <output directory> <processor> [cases]
# <processor> names the kind of processor the key is made on (the beta density rests on the
# x87 instructions of the processor): the vendor with the cpuid family and model, for
# instance amd_f25m1. [cases] scales the number of random arguments (1 gives the files kept
# in the repository).
set -euo pipefail
out=${1:?output directory}; cpu=${2:?processor}; n=${3:-1}
here=$(cd "$(dirname "$0")" && pwd)
cd /app
E=/app/.pixi/envs/default
BH=$E/lib/R/library/BH/include
pixi run Rscript -e 'stopifnot(getRversion() == "4.5.2", grepl("^1[.]90[.]", as.character(packageVersion("BH"))))'
CXX=$(pixi run R CMD config CXX 2>/dev/null | tail -1)
FLAGS=$(pixi run R CMD config CXXFLAGS 2>/dev/null | tail -1)
pixi run bash -c "$CXX $FLAGS -std=gnu++17 -I$BH $here/make_key_v190.cpp -o /tmp/boost_key -lm"
mkdir -p "$out"
pixi run /tmp/boost_key beta "$n" > "$out/beta_pdf_$cpu.tsv"
pixi run /tmp/boost_key cauchy "$n" > "$out/cauchy_cdf.tsv"
wc -l "$out/beta_pdf_$cpu.tsv" "$out/cauchy_cdf.tsv"
