#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# The answer key of fast_gsl::v26, from GSL 2.6 itself as the pinned static binary of GEMMA
# 0.98.5 holds it (with glibc 2.31 and OpenBLAS 0.3.9; validation/pinned_gemma/inject.sh
# downloads the binary, checks it and runs a generator inside it). Needs gcc, ld, objcopy,
# gdb and curl on Linux x86-64 with AVX2 and FMA.
#
#   bash make_key.sh <directory for the key> [full]
#
# Without `full` the long outputs are written as hashes: that is the key committed in
# crates/gsl/tests/fixtures. With `full` every word is written (about 150 MB); the tests read
# such a key with FAST_GSL_KEY=<directory> and then name the first word that differs and
# its input. ONLY="part ..." makes some parts only.
set -euo pipefail
OUT=$1; MODE=${2:-}
HERE=$(cd "$(dirname "$0")" && pwd)
INJECT="$HERE/../pinned_gemma/inject.sh"
mkdir -p "$OUT"
part() {  # generator, part
  local gen=$1 p=$2
  if [ -n "${ONLY:-}" ] && ! grep -qw -- "$p" <<< "$ONLY"; then return; fi
  "$INJECT" "$HERE/$gen" "$OUT/v26_$p.txt" "$p${MODE:+:full}"
  echo "$p: $(($(wc -l < "$OUT/v26_$p.txt") - 1)) cases, $(wc -c < "$OUT/v26_$p.txt") bytes"
}
for p in libm_exp libm_log libm_pow libm_log1p libm_expm1 libm_sin libm_sin_sse2; do part gen_libm.c $p; done
for p in chisq_q chisq_qinv chisq_qinv_hi fdist_q gaussian_p ugaussian_qinv \
         sf_erfc sf_lngamma sf_lngamma_sgn sf_gammastar sf_lnbeta sf_log_1plusx sf_log_1plusx_mx \
         sf_gamma_inc_q sf_gamma_inc_p sf_exprel_n_cf sf_exp_err; do part gen_cdf.c $p; done
for p in brent newton test_interval test_delta; do part gen_roots.c $p; done
for p in eigen_symm libm_hypot; do part gen_eigen.c $p; done
for p in lu lu_l3 chol chol_l3; do part gen_linalg.c $p; done
for p in blas_ddot blas_daxpy blas_dgemv blas_dgemm blas_dger blas_dsyr blas_dsyr2 blas_dsyrk; do part gen_blas.c $p; done
