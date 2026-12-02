#!/usr/bin/env python3
"""The answer key of crates/tabix: two synthetic tables, bgzip-compressed and indexed by htslib,
and what `tabix table C:start-end` prints for 4,000 windows (the number of lines and an FNV-1a
hash of them). Run on the pinned platform with htslib 1.19 (Ubuntu 24.04's `tabix` package):

    python3 make_key.py ../../crates/tabix/tests/fixtures

The tables: 12,000 rows each over five chromosomes, positions in clusters with gaps wider than
tabix's 16 kb windows, several rows at one position, a header line. One names the chromosomes
1, 2, ..., the other chr1, chr2, ...; a query names them either way (the reader finds both)."""
import os, subprocess, sys

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
state = [0x9E3779B97F4A7C15]
def rnd():
    x = state[0]
    x ^= (x << 13) & 0xFFFFFFFFFFFFFFFF; x ^= x >> 7; x ^= (x << 17) & 0xFFFFFFFFFFFFFFFF
    state[0] = x
    return x
def fnv(data):
    h = 0xcbf29ce484222325
    for b in data:
        h ^= b; h = (h * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h

CHROMS = ["1", "2", "10", "21", "22"]
def table(prefix):
    rows = []
    for c in CHROMS:
        pos = 1 + rnd() % 5000
        for i in range(2400):
            step = rnd() % 100
            if step < 3: pos += 20000 + rnd() % 3000000        # a gap of more than one window
            elif step < 13: pos += 0                            # another row at the same position
            else: pos += 1 + rnd() % 400
            ref, alt = "ACGT"[rnd() % 4], "ACGT"[rnd() % 4]
            rows.append(f"{prefix}{c}\t{pos}\t{ref}\t{alt}\t{(rnd() % 20001 - 10000) / 1e4}\t{(rnd() % 1000 + 1) / 1e4}\t{rnd() % 100000}\tgene{rnd() % 7}")
    return "chromosome\tposition\tref\talt\tbeta\tse\tn\tphenotype\n".replace("chromosome", "#chromosome") + "\n".join(rows) + "\n"

for name, prefix in [("bare", ""), ("chr", "chr")]:
    path = os.path.join(out, f"{name}.tsv")
    with open(path, "w") as f: f.write(table(prefix))
    subprocess.run(["bgzip", "-f", path], check=True)
    subprocess.run(["tabix", "-f", "-s", "1", "-b", "2", "-e", "2", "-S", "0", "-c", "#", path + ".gz"], check=True)

NL = b"\n"
lines = ["table\tquery_chrom\tstart\tend\tlines\tfnv1a64"]
for k in range(4000):
    name = ["bare", "chr"][k % 2]
    c = CHROMS[rnd() % len(CHROMS)] if rnd() % 20 else ["3", "X", "chrUn"][rnd() % 3]
    asked = ("chr" + c) if rnd() % 2 else c          # the query names it either way
    stored = ("chr" if name == "chr" else "") + c
    kind = rnd() % 4
    if kind == 0: start = 1 + rnd() % 4000; end = start + rnd() % 3000     # at the start
    elif kind == 1: start = 1 + rnd() % 3_000_000_00 // 100; end = start + rnd() % 200_000
    elif kind == 2: start = 1 + rnd() % 50_000_000; end = start + rnd() % 5_000_000
    else: start = 1 + rnd() % 400_000_000; end = start                       # one position
    res = subprocess.run(["tabix", os.path.join(out, f"{name}.tsv.gz"), f"{stored}:{start}-{end}"], capture_output=True, check=True).stdout
    got = res.split(b"\n")[:-1] if res else []
    h = fnv(NL.join(got))
    lines.append(f"{name}\t{asked}\t{start}\t{end}\t{len(got)}\t{h:016x}")
with open(os.path.join(out, "queries.tsv"), "w") as f: f.write("\n".join(lines) + "\n")
