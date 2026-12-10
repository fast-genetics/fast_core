#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
#
# The answer key of fast_openblas::v039::stemr, from the pinned GEMMA binary
# (validation/pinned_gemma): the committed keys, with long outputs as a hash, into
# crates/openblas/tests/fixtures, and with FULL=<directory> the keys with every word into
# that directory (for FAST_OPENBLAS_KEY=<directory>, which names the first word that differs).
#
#   bash validation/openblas/make_key_v039_stemr.sh [routine ...]
set -euo pipefail
cd "$(dirname "$0")/../.."
ALL="consts dlasrt dlae2 dlapy2 dlanst dlarnv dlasq2 dlarrk dlarrc dlarra dlarrr dlaneg dlarrj dlarre dlarrb dlarrf dlar1v dlarrv dstemr_v dstemr_n dsterf idamax dlagtf dlaebz dstebz dstein"
for r in ${@:-$ALL}; do
    if [ -n "${FULL:-}" ]; then
        mkdir -p "$FULL"
        validation/pinned_gemma/inject.sh validation/openblas/gen_v039_stemr.c "$FULL/v039_stemr_$r.txt" "full:$r"
    else
        validation/pinned_gemma/inject.sh validation/openblas/gen_v039_stemr.c "crates/openblas/tests/fixtures/v039_stemr_$r.txt" "$r"
    fi
done
