#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
#
# The answer key of fast_openblas::v039::syev (dsyev with dlartg, dlaev2, dlasr, dsteqr and dorgtr), from
# the pinned GEMMA binary (validation/pinned_gemma): the committed keys, with outputs longer
# than 48 words as a hash, into crates/openblas/tests/fixtures, and with FULL=<directory> the
# keys with every word into that directory (for FAST_OPENBLAS_KEY=<directory>, which names the
# first word that differs).
#
#   bash validation/openblas/make_key_v039_syev.sh [routine ...]
set -euo pipefail
cd "$(dirname "$0")/../.."
for r in ${@:-dlartg dlaev2 dlasr dsteqr dorgtr dsyev}; do
    if [ -n "${FULL:-}" ]; then
        mkdir -p "$FULL"
        validation/pinned_gemma/inject.sh validation/openblas/gen_v039_syev.c "$FULL/v039_$r.txt" "$r"
    else
        validation/pinned_gemma/inject.sh validation/openblas/gen_v039_syev.c "crates/openblas/tests/fixtures/v039_$r.txt" "$r:h"
    fi
    echo "$r: $(($(wc -l < "${FULL:-crates/openblas/tests/fixtures}/v039_$r.txt") - 1)) cases"
done
