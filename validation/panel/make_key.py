#!/usr/bin/env python3
"""The answer key of fast_plink's panel: what PLINK 1.9 (v1.90b7.2, Ubuntu 24.04's `plink1.9`)
makes of PLINK 1 binary filesets of every kind. Run on the pinned platform:

    python3 make_key.py ../../crates/plink/tests/fixtures/panel_key

For each case (a directory with panel.bed, panel.bim, panel.fam, synthetic) the key holds, in
expected/: `load.tsv`, PLINK's exit status and, when it loads the fileset, the numbers of its
log (variants loaded, variant lines of the .bim, people, males, females, ambiguous sex,
founders, nonfounders); `error.txt`, the lines of its error message, when it stops;
`freq.tsv` (--freq: the counted allele A1, the other A2, the observed founder chromosomes);
`traw.tsv` (--recode A-transpose --keep-allele-order: the variants in the order PLINK loads
them, with chromosome code, position and alleles, and the copies of the .bim's first allele
per sample, NA when missing). Nothing of the log that
names the machine or a path is kept."""
import os, re, shutil, subprocess, sys

out = sys.argv[1]
if os.path.isdir(out): shutil.rmtree(out)
os.makedirs(out)
state = [0x2545F4914F6CDD1D]
def rnd():
    x = state[0]; x ^= (x << 13) & 0xFFFFFFFFFFFFFFFF; x ^= x >> 7; x ^= (x << 17) & 0xFFFFFFFFFFFFFFFF; state[0] = x; return x

def fam(n, kind):
    lines = []
    for i in range(n):
        child = kind == "family" and i >= 2 and rnd() % 4 == 0
        pat, mat = ("f0 s0".split()[1], "s1") if child else ("0", "0")
        if kind == "absent_parents" and i % 5 == 3: pat, mat = "nobody", "0"
        sex = str(rnd() % 3) if kind != "all_ambiguous" else "0"
        pheno = ["-9", "1", "2", "0.5"][rnd() % 4] if kind == "phenotypes" else "-9"
        lines.append(f"f0 s{i} {pat} {mat} {sex} {pheno}")
    return "\n".join(lines) + "\n"

def bed(n, m, missing=8):
    per = (n + 3) // 4
    b = bytearray([0x6c, 0x1b, 0x01])
    for _ in range(m):
        kind = rnd() % 20
        row = bytearray(per)
        for s in range(n):
            if kind == 0: code = 3                                  # no variation
            elif rnd() % 100 < missing: code = 1                    # missing call
            else: code = [0, 2, 3][rnd() % 3] if kind > 2 else [0, 0, 0, 2][rnd() % 4]
            row[s // 4] |= code << (2 * (s % 4))
        b += row
    return bytes(b)

def bim_lines(m, chroms):
    lines, pos = [], 0
    for i in range(m):
        c = i * len(chroms) // m
        if i > 0 and (i - 1) * len(chroms) // m != c: pos = 0
        pos += 1 + rnd() % 400
        lines.append(f"{chroms[c]}\trs{100 + 7 * i}\t0\t{pos}\t{['A','C','G','T','AT'][rnd() % 5]}\t{['A','C','G','T','<DEL>'][rnd() % 5]}")
    return lines

base = bim_lines(40, ["1", "2", "22"])
def text(lines, end="\n"): return "".join(l + end for l in lines)
def with_(at, line): v = list(base); v[at] = line; return v
def insert(at, line): v = list(base); v.insert(at, line); return v
five = [" ".join([t[0], t[1], t[3], t[4], t[5]]) for t in (l.split("\t") for l in base)]
cases = {
    "ordinary": text(base), "crlf": text(base, "\r\n"), "no_last_newline": text(base).rstrip("\n"), "five_columns": text(five),
    "spaces": text(["  " + l.replace("\t", " \t ") + " " for l in base]), "seven_columns": text([l + "\textra" for l in base]),
    "chr_prefix": text(["chr" + l for l in base]), "empty_line_inside": text(insert(7, "")), "comment_line": text(insert(3, "# a comment")),
    "header_line": text(insert(0, "#CHROM\tID\tCM\tPOS\tA1\tA2")), "chromosome_x": text(with_(39, "X\trsX\t0\t5\tA\tC")),
    "chromosome_0": text(insert(0, "0\trs0\t0\t5\tA\tC")), "chromosome_27": text(with_(20, "27\trsX\t0\t5\tA\tC")),
    "chromosome_name": text(with_(20, "GL000191.1\trsX\t0\t5\tA\tC")), "one_token": text(with_(20, "1")), "four_tokens": text(with_(20, "2\trsX\t0\t5")),
    "negative_position": text(with_(9, "1\trsneg\t0\t-5\tA\tC")), "position_with_letters": text(with_(9, "1\trsX\t0\t12x\tA\tC")),
    "position_not_a_number": text(with_(9, "1\trsX\t0\tabc\tA\tC")), "position_too_large": text(with_(9, "1\trsX\t0\t2147483647\tA\tC")),
    "position_with_sign": text(with_(0, "1\trsX\t0\t+1\tA\tC")), "split_chromosome": text(with_(39, "1\trsX\t0\t999999\tA\tC")),
    "positions_not_sorted": text(with_(5, "1\trsX\t0\t1\tA\tC")), "names_twice": text(with_(30, base[2].replace("1\t", "22\t", 1))),
    "long_allele": text(with_(4, "1\trsL\t0\t40\t" + "ACGT" * 2000 + "\tC")), "long_name": text(with_(4, "1\t" + "n" * 70 + "\t0\t40\tA\tC")),
    "one_line": "7 rs1 0 5 A C\n",
}
fams = {"ordinary": "plain", "family": "family", "absent_parents": "absent_parents", "phenotypes": "phenotypes", "all_ambiguous": "all_ambiguous"}

def run(d, args, prefix):
    r = subprocess.run(["plink1.9", "--bfile", os.path.join(d, "panel"), "--out", os.path.join(d, prefix)] + args, capture_output=True)
    return r.returncode

def record(name, bim, famkind="plain", bedbytes=None, n=29):
    d = os.path.join(out, name); os.makedirs(os.path.join(d, "expected"))
    m = sum(1 for l in bim.splitlines() if l.strip(" \t\r") and not l.lstrip(" \t").startswith("#"))
    open(os.path.join(d, "panel.bim"), "w", newline="").write(bim)
    open(os.path.join(d, "panel.fam"), "w").write(fam(n, famkind))
    open(os.path.join(d, "panel.bed"), "wb").write(bedbytes if bedbytes is not None else bed(n, m))
    status = run(d, ["--freq"], "f")
    log = open(os.path.join(d, "f.log")).read()
    body = log.split("workspace.\n", 1)[-1].split("\nEnd time")[0]
    nums = {}
    for pat, keys in [(r"^(\d+) (?:out of (\d+) )?variants? loaded from \.bim file\.", ["variants", "lines"]),
                      (r"^(\d+) (?:people|person) \((\d+) males?, (\d+) females?(?:, (\d+) ambiguous)?\) loaded from \.fam\.", ["people", "males", "females", "ambiguous"]),
                      (r"^Before main variant filters, (\d+) founders? and (\d+) nonfounders? present\.", ["founders", "nonfounders"])]:
        mm = re.search(pat, body, re.M)
        if mm: nums.update({k: v for k, v in zip(keys, mm.groups()) if v is not None})
    if "variants" in nums: nums.setdefault("lines", nums["variants"])
    for k in ["ambiguous"]:
        if "people" in nums: nums.setdefault(k, "0")
    with open(os.path.join(d, "expected", "load.tsv"), "w") as f:
        f.write("status\t" + str(status) + "\n" + "".join(f"{k}\t{nums[k]}\n" for k in ["variants", "lines", "people", "males", "females", "ambiguous", "founders", "nonfounders"] if k in nums))
    if status != 0:
        err = body[body.index("Error"):] if "Error" in body else body
        open(os.path.join(d, "expected", "error.txt"), "w").write(err.strip("\n") + "\n")
    else:
        frq = [l.split() for l in open(os.path.join(d, "f.frq")).read().splitlines()[1:]]
        open(os.path.join(d, "expected", "freq.tsv"), "w").write("".join(f"{r[1]}\t{r[2]}\t{r[3]}\t{r[5]}\n" for r in frq))
        if run(d, ["--recode", "A-transpose", "--keep-allele-order"], "r") == 0:
            rows = [l.split("\t") for l in open(os.path.join(d, "r.traw")).read().splitlines()[1:]]
            # CHR, SNP, POS, COUNTED, ALT, then the copies of COUNTED (the .bim's first allele) per sample
            open(os.path.join(d, "expected", "traw.tsv"), "w").write("".join("\t".join(r[0:2] + r[3:]) + "\n" for r in rows))
    for f in os.listdir(d):
        if f.startswith(("f.", "r.")): os.remove(os.path.join(d, f))
    return status

for name, bim in cases.items(): record("bim_" + name, bim)
for name, kind in fams.items(): record("fam_" + name, text(base), kind, n=33)
good_m = len(base); good = bed(29, good_m)
sample_major = bytearray(good); sample_major[2] = 0
for name, b in [("short", good[:-1]), ("without_magic", good[3:]), ("sample_major", bytes(sample_major)), ("magic_only", good[:3]), ("one_byte_long", good + b"\0")]:
    record("bed_" + name, text(base), "plain", b, n=29)
for name, n in [("one_sample", 1), ("sixty_five", 65), ("hundred_and_one", 101)]: record("size_" + name, text(base), "plain", n=n)
print(len(os.listdir(out)), "cases")
