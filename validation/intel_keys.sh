#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
#
# The keys that rest on the processor's x87 instructions, made on an Intel processor: those of
# fast_libm::v231::x87 and fast_boost::v190 (beta_pdf, and cauchy_cdf beside it); since 0.20.0
# the native modules compare every line of the key of the processor they run on. The keys of
# intel_f6m85 and amd_f23m49 (0.20.0) were made by the same two programs, compiled in the image
# and run with the image's glibc 2.31 and libstdc++ (its loader and libraries copied beside
# them), which gives the bytes of a run in the image. Run in the image of SAIGE 1.5.3
# (container/original/saige_1.5.3.def):
#   apptainer exec saige_1.5.3.sif bash validation/intel_keys.sh <directory>
# It prints the processor's vendor, family and model, and stops there (exit status 0) on any
# processor that is not an Intel one. On an Intel processor it writes into
# <directory>/intel_f<family>m<model>/:
#   v231_x87_<processor>.tsv, beta_pdf_<processor>.tsv, cauchy_cdf.tsv   the sizes kept in the repository
#   larger/                                                               40,000 random arguments per function, 20 times the beta and Cauchy cases
#   cpuinfo.txt                                                           the model name and flags of the processor
# To compare: copy v231_x87_<processor>.tsv to crates/libm/tests/ and beta_pdf_<processor>.tsv to
# crates/boost/tests/fixtures/, then FAST_CORE_WRITE_KNOWN=<directory> cargo test --release
# -p fast_libm -p fast_boost writes the lists of known differences for them (read them before
# committing them to validation/libm/ and validation/boost/); FAST_LIBM_X87_KEY=<file> and
# FAST_BOOST_KEY=<file> describe the larger keys (see the heads of the two tests).
set -euo pipefail
out=${1:?directory}
vendor=$(awk -F': ' '/^vendor_id/ {print $2; exit}' /proc/cpuinfo)
family=$(awk -F': ' '/^cpu family/ {print $2; exit}' /proc/cpuinfo)
model=$(awk -F': ' '/^model[[:space:]]*:/ {print $2; exit}' /proc/cpuinfo)
echo "processor: $vendor, family $family, model $model"
[ "$vendor" = GenuineIntel ] || exit 0
cpu=intel_f${family}m${model}
here=$(cd "$(dirname "$0")" && pwd)
d=$out/$cpu
mkdir -p "$d/larger"
grep -m1 "^model name" /proc/cpuinfo > "$d/cpuinfo.txt"
grep -m1 "^flags" /proc/cpuinfo >> "$d/cpuinfo.txt"
cd /app
CC=$(pixi run R CMD config CC 2>/dev/null | tail -1)
pixi run bash -c "$CC -O1 -fno-builtin $here/libm/gen_v231_x87.c -o /tmp/gen_v231_x87 -lm"
pixi run /tmp/gen_v231_x87 > "$d/v231_x87_$cpu.tsv"
pixi run /tmp/gen_v231_x87 40000 > "$d/larger/v231_x87_$cpu.tsv"
bash "$here/boost/make_key_v190.sh" "$d" "$cpu" 1
bash "$here/boost/make_key_v190.sh" "$d/larger" "$cpu" 20
wc -l "$d"/*.tsv "$d"/larger/*.tsv
