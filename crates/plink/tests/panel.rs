// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The fast path of the panel against the plain path, which follows plink_data.c: the same
//! panel, or the same stop, from `.bim` files of every kind (ordinary ones, and those PLINK
//! passes over lines of, warns of or stops at), from missing and damaged files of a fileset,
//! and from the two bundled panels, with one and with several threads. The synthetic data are
//! made here from a fixed sequence of numbers; nothing of PLINK is needed.
//!
//! Taken from mr_fast (`crates/plink/tests/fast.rs`, commit 15666e7) with the checks of
//! clumping and of the LD matrix left out (they stay in mr_fast, with the clumping code).
use fast_plink::{Panel, Run, Stop};
use std::path::PathBuf;

const FAST: [Run; 3] = [Run { threads: 1, plain: false }, Run { threads: 3, plain: false }, Run { threads: 8, plain: false }];

/// A fixed sequence of numbers (a linear congruential generator; only its spread matters).
struct Seq(u64);
impl Seq {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn below(&mut self, n: u64) -> u64 { self.next() % n }
    fn chance(&mut self, percent: u64) -> bool { self.below(100) < percent }
}

fn dir(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A `.fam` file of `n` samples, some of them with parents, and a `.bed` file of `m` variants
/// whose genotypes follow those of the variant before them, with missing calls.
fn fam_and_bed(prefix: &str, n: usize, m: usize, seq: &mut Seq) {
    let mut fam = String::new();
    for i in 0..n {
        let child = i >= 2 && seq.chance(8);
        fam.push_str(&format!("f{i} s{i} {} {} {} -9\n", if child { "s0" } else { "0" }, if child { "s1" } else { "0" }, 1 + seq.below(2)));
    }
    std::fs::write(format!("{prefix}.fam"), fam).unwrap();
    let per = n.div_ceil(4);
    let mut bed = vec![0x6c, 0x1b, 0x01];
    let mut g: Vec<u8> = (0..n).map(|_| [0u8, 2, 3][seq.below(3) as usize]).collect();
    for _ in 0..m {
        let kind = seq.below(40);
        for x in g.iter_mut() {
            if kind == 0 { *x = 3; }                                   // no variation
            else if kind == 1 || seq.chance(12) { *x = [0u8, 2, 3, 3, 2, 1][seq.below(if kind == 2 { 6 } else { 5 }) as usize]; }
        }
        let mut bytes = vec![0u8; per];
        for (s, &x) in g.iter().enumerate() { bytes[s / 4] |= x << (2 * (s % 4)); }
        bed.extend_from_slice(&bytes);
    }
    std::fs::write(format!("{prefix}.bed"), bed).unwrap();
}

/// The lines of a `.bim` file: `m` variants on the chromosomes `chroms`, positions increasing.
fn bim_lines(m: usize, chroms: &[&str], seq: &mut Seq) -> Vec<String> {
    let mut lines = Vec::with_capacity(m);
    let mut pos = 0u64;
    for i in 0..m {
        let c = i * chroms.len() / m;
        if i > 0 && (i - 1) * chroms.len() / m != c { pos = 0; }
        pos += 1 + seq.below(400);
        lines.push(format!("{}\trs{}\t0\t{}\t{}\t{}", chroms[c], 100 + i * 7, pos, ["A", "C", "G", "T", "AT"][seq.below(5) as usize], ["A", "C", "G", "T", "<DEL>"][seq.below(5) as usize]));
    }
    lines
}

fn geno_of(p: &Panel, i: usize) -> Option<(Vec<u64>, Vec<u64>, Vec<u64>)> { p.geno(i).ok().map(|g| (g.hom1, g.het, g.hom2)) }

/// Everything a panel answers, compared.
fn same_panel(what: &str, a: &Panel, b: &Panel) {
    assert_eq!((a.len(), a.n_lines(), a.n_samples(), a.founder_ct(), a.sex_counts(), a.unsorted_bp(), a.not_ported(), a.plink_maxsnp(), a.first_duplicate()),
               (b.len(), b.n_lines(), b.n_samples(), b.founder_ct(), b.sex_counts(), b.unsorted_bp(), b.not_ported(), b.plink_maxsnp(), b.first_duplicate()), "{what}");
    assert_eq!(a.positions(), b.positions(), "{what}");
    let step = (a.len() / 3000).max(1);
    for i in 0..a.len() {
        assert_eq!((a.id(i), a.allele1(i), a.allele2(i), a.chrom(i), a.pos(i)), (b.id(i), b.allele1(i), b.allele2(i), b.chrom(i), b.pos(i)), "{what}: variant {i}");
        let (x, y) = (a.block(i), b.block(i));
        assert_eq!((x.chrom, x.start, x.end), (y.chrom, y.start, y.end), "{what}: variant {i}");
        assert_eq!((a.find(a.id(i)), a.same_name(i)), (b.find(a.id(i)), b.same_name(i)), "{what}: variant {i}");
        if i % step == 0 && a.not_ported().is_none() { assert_eq!(geno_of(a, i), geno_of(b, i), "{what}: variant {i}"); }
    }
    for absent in ["", "rs", "rs99", "nothing", "RS100", "rs100 "] { assert_eq!(a.find(absent.as_bytes()), b.find(absent.as_bytes()), "{what}: {absent}"); }
}

fn opened(prefix: &str, run: Run) -> Result<Panel, Stop> { Panel::open_with(prefix, run) }

/// The plain panel and the fast ones of a fileset: the same panel, or the same stop.
fn compare_open(what: &str, prefix: &str) -> Option<Panel> {
    let plain = Panel::open(prefix);
    for run in FAST {
        match (&plain, opened(prefix, run)) {
            (Ok(a), Ok(b)) => same_panel(&format!("{what} ({run:?})"), a, &b),
            (Err(a), Err(b)) => assert_eq!(*a, b, "{what} ({run:?})"),
            (a, b) => panic!("{what} ({run:?}): plain {:?}, fast {:?}", a.as_ref().map(|_| "a panel"), b.as_ref().map(|_| "a panel")),
        }
    }
    plain.ok()
}

#[test]
fn bim_files_of_every_kind() {
    let d = dir("fast_bim");
    let mut seq = Seq(11);
    let base = bim_lines(40, &["1", "2", "22"], &mut seq);
    let text = |lines: &[String], end: &str| lines.iter().map(|l| format!("{l}{end}")).collect::<String>();
    let with = |at: usize, line: &str| { let mut v = base.clone(); v[at] = line.to_string(); v };
    let insert = |at: usize, line: &str| { let mut v = base.clone(); v.insert(at, line.to_string()); v };
    let five: Vec<String> = base.iter().map(|l| { let t: Vec<&str> = l.split('\t').collect(); format!("{} {} {} {} {}", t[0], t[1], t[3], t[4], t[5]) }).collect();
    let mut cases: Vec<(&str, String)> = vec![
        ("ordinary", text(&base, "\n")),
        ("crlf", text(&base, "\r\n")),
        ("no last newline", text(&base, "\n").trim_end().to_string()),
        ("five columns", text(&five, "\n")),
        ("spaces", text(&base.iter().map(|l| format!("  {} ", l.replace('\t', " \t "))).collect::<Vec<_>>(), "\n")),
        ("seven columns", text(&base.iter().map(|l| format!("{l}\textra")).collect::<Vec<_>>(), "\n")),
        ("chr prefix", text(&base.iter().map(|l| format!("chr{l}")).collect::<Vec<_>>(), "\n")),
        ("empty line inside", text(&insert(7, ""), "\n")),
        ("blank line inside", text(&insert(7, " \t "), "\n")),
        ("empty lines at the end", text(&base, "\n") + "\n\n"),
        ("comment line", text(&insert(3, "# a comment"), "\n")),
        ("header line", text(&insert(0, "#CHROM\tID\tCM\tPOS\tA1\tA2"), "\n")),
        ("control character line", text(&insert(5, "\x01 1 2 3"), "\n")),
        ("chromosome X", text(&with(39, "X\trsX\t0\t5\tA\tC"), "\n")),
        ("chromosome 0", text(&insert(0, "0\trs0\t0\t5\tA\tC"), "\n")),
        ("chromosome 27", text(&with(20, "27\trsX\t0\t5\tA\tC"), "\n")),
        ("chromosome name", text(&with(20, "GL000191.1\trsX\t0\t5\tA\tC"), "\n")),
        ("one token", text(&with(20, "1"), "\n")),
        ("four tokens", text(&with(20, "2\trsX\t0\t5"), "\n")),
        ("four tokens first", text(&with(0, "1\trsX\t0\t5"), "\n")),
        ("five tokens among six", text(&with(20, "2 rsX 5 A C"), "\n")),
        ("negative position", text(&with(9, "1\trsneg\t0\t-5\tA\tC"), "\n")),
        ("position with letters", text(&with(9, "1\trsX\t0\t12x\tA\tC"), "\n")),
        ("position not a number", text(&with(9, "1\trsX\t0\tabc\tA\tC"), "\n")),
        ("position too large", text(&with(9, "1\trsX\t0\t2147483647\tA\tC"), "\n")),
        ("position with a sign", text(&with(0, "1\trsX\t0\t+1\tA\tC"), "\n")),
        ("split chromosome", text(&with(39, "1\trsX\t0\t999999\tA\tC"), "\n")),
        ("positions not sorted", text(&with(5, "1\trsX\t0\t1\tA\tC"), "\n")),
        ("names twice", text(&with(30, &base[2].replace("1\t", "22\t")), "\n")),
        ("names three times", text(&with(30, &base[31]).iter().enumerate().map(|(i, l)| if i == 33 { base[31].clone() } else { l.clone() }).collect::<Vec<_>>(), "\n")),
        ("long allele", text(&with(4, &format!("1\trsL\t0\t40\t{}\tC", "ACGT".repeat(20000))), "\n")),
        ("long name", text(&with(4, &format!("1\t{}\t0\t40\tA\tC", "n".repeat(70))), "\n")),
        ("very long name", text(&with(4, &format!("1\t{}\t0\t40\tA\tC", "n".repeat(70000))), "\n")),
        ("empty", String::new()),
        ("only empty lines", "\n\n \n".to_string()),
        ("one line", "7 rs1 0 5 A C\n".to_string()),
    ];
    // a missing position line that is too short after an error line: the first error is kept
    cases.push(("two errors", text(&with(20, "2 rsX 0 abc A C").iter().enumerate().map(|(i, l)| if i == 25 { "2 rsY".to_string() } else { l.clone() }).collect::<Vec<_>>(), "\n")));
    for (name, bim) in &cases {
        let prefix = d.join(name.replace(' ', "_")).to_str().unwrap().to_string();
        let lines = bim.lines().filter(|l| !l.trim_matches([' ', '\t']).is_empty() && !l.trim_start_matches([' ', '\t']).starts_with('#') && !l.starts_with('\x01')).count();
        fam_and_bed(&prefix, 21, lines, &mut Seq(5));
        std::fs::write(format!("{prefix}.bim"), bim).unwrap();
        // the fast loader takes the files in which every line is an ordinary one, and no other
        let ordinary = ["ordinary", "crlf", "no last newline", "five columns", "spaces", "seven columns", "chr prefix", "chromosome 0", "position with letters", "position with a sign",
                        "positions not sorted", "names twice", "names three times", "long allele", "long name", "one line"].contains(name);
        assert_eq!(opened(&prefix, FAST[1]).map(|p| p.loaded_fast()).unwrap_or(false), ordinary, "{name}");
        compare_open(name, &prefix);
    }
    // missing and wrong files of the fileset
    let prefix = d.join("files").to_str().unwrap().to_string();
    let write = |bim: bool, fam: bool, bed: Option<&[u8]>| {
        for ext in ["bim", "fam", "bed"] { let _ = std::fs::remove_file(format!("{prefix}.{ext}")); }
        fam_and_bed(&prefix, 21, 40, &mut Seq(5));
        std::fs::write(format!("{prefix}.bim"), text(&base, "\n")).unwrap();
        if !bim { std::fs::remove_file(format!("{prefix}.bim")).unwrap(); }
        if !fam { std::fs::remove_file(format!("{prefix}.fam")).unwrap(); }
        match bed { Some(b) if b.is_empty() => std::fs::remove_file(format!("{prefix}.bed")).unwrap(), Some(b) => std::fs::write(format!("{prefix}.bed"), b).unwrap(), None => {} }
    };
    let good = { write(true, true, None); std::fs::read(format!("{prefix}.bed")).unwrap() };
    let mut sample_major = good.clone();
    sample_major[2] = 0;
    for (name, bim, fam, bed) in [("no bim", false, true, None), ("no fam", true, false, None), ("no bed", true, true, Some(&[][..])), ("short bed", true, true, Some(&good[..good.len() - 1])),
                                  ("bed without its first bytes", true, true, Some(&good[3..])), ("sample-major bed", true, true, Some(&sample_major[..])), ("bed of three bytes", true, true, Some(&good[..3]))] {
        write(bim, fam, bed);
        compare_open(name, &prefix);
    }
    // a .fam file PLINK stops at
    write(true, true, None);
    std::fs::write(format!("{prefix}.fam"), "f s 0 0 1\n").unwrap();
    assert!(compare_open("short fam", &prefix).is_none());
}

/// The bundled panels (`tests/fixtures`): `clump_panel`, the synthetic panel of mr_fast's
/// answer key of clumping (120 samples, 3 chromosomes, 900 variants, missing calls), and
/// `odd_panel`, 40 of its variants under names that R reads as numbers or logical values.
#[test]
fn bundled_panels() {
    for (name, variants, samples) in [("clump_panel", 900, 120), ("odd_panel", 40, 120)] {
        let prefix = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name).join("panel");
        let plain = compare_open(name, prefix.to_str().unwrap()).unwrap_or_else(|| panic!("{name}"));
        assert_eq!((plain.len(), plain.n_samples(), plain.not_ported()), (variants, samples, None), "{name}");
        for run in FAST { assert!(opened(prefix.to_str().unwrap(), run).unwrap().loaded_fast(), "{name}"); }
    }
}
