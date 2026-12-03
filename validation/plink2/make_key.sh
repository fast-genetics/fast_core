#!/bin/bash
# Make the answer key of crates/plink2 with plink2 itself (the pinned build: 2.0.0-b.1.4,
# bioconda plink2=2.0.0b1.post4=hea6131b_0, x86-64).
#
#   make_key.sh bundled <dir>   the bundled key: run with <dir> = crates/plink2/tests/fixtures
#   make_key.sh large <dir>     larger panels, not bundled; compare them with
#                               cargo run --release -p fast_plink2 --example against_plink2 -- <dir>
#
# Synthetic panels (plink2 --dummy) that reach every branch: sample counts that are not
# multiples of 4 or 64, no / some / very many missing calls (1,024 or more missing calls of
# one variant take another route), variants without a single call, non-founders. For each
# panel and for --maf 0.01 and 0: the matrix of
#   plink2 --maf <m> --r-unphased square bin4 ref-based
# and the names of its variants. Needs plink2 on the PATH, or PLINK2=/path/to/plink2.
set -euo pipefail
MODE=$1; OUT=$2; mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
P=${PLINK2:-plink2}
W=$(mktemp -d); trap 'rm -r "$W"' EXIT; cd "$W"
$P --version | grep -q "v2.0.0-b.1.4" || { echo "not the pinned plink2: $($P --version)" >&2; exit 1; }
ld () {  # panel
  for maf in 0.01 0; do
    $P --bfile "$OUT/$1" --maf $maf --r-unphased square bin4 ref-based --out r --threads 2 > /dev/null
    mv r.unphased.vcor1.bin "$OUT/$1.maf$maf.bin"; mv r.unphased.vcor1.bin.vars "$OUT/$1.maf$maf.vars"
  done
}
if [ "$MODE" = bundled ]; then
  SPECS="3:40:0 3:60:0.4 5:60:0.02 63:80:0 64:80:0.01 65:120:0.05 127:100:0.3 503:120:0 1000:100:0.004 4099:60:0.3"
else
  SPECS="5:300:0.02 63:200:0 64:200:0.01 65:500:0.05 127:400:0.3 503:800:0 1000:600:0.004 2504:500:0.002 4099:400:0.3 11863:300:0.003 11863:150:0.12 20000:120:0.06"
fi
i=0
for spec in $SPECS; do
  IFS=: read -r n m miss <<< "$spec"; i=$((i+1))
  name=n${n}_m${m}_miss$miss
  $P --dummy $n $m $miss --seed $i --make-bed --out "$OUT/$name" > /dev/null
  rm "$OUT/$name.log"
  ld $name
done
# non-founders: a third of the samples get parents; plink2 then leaves them out of LD
src=n1000_m100_miss0.004; [ "$MODE" = bundled ] || src=n1000_m600_miss0.004
$P --bfile "$OUT/$src" --write-samples --out ids > /dev/null
awk 'NR>1 && NR%3==0 {print $1"\t"$2"\tper1\tper2"}' ids.id > parents.txt
$P --bfile "$OUT/$src" --update-parents parents.txt --make-bed --out "$OUT/nonfounders" > /dev/null
rm "$OUT/nonfounders.log"
ld nonfounders
