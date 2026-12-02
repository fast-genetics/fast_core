// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The reader against htslib 1.19 (`tests/fixtures`, made by validation/tabix/make_key.py):
//! for 4,000 windows of two tables, the lines `tabix` prints, counted and hashed. Then what the
//! reader does with damaged input, which the key cannot hold: errors, never a shorter window.
use fast_tabix::{first_line, Tbi};
use std::fs::File;
use std::path::PathBuf;

fn fixture(name: &str) -> PathBuf { PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name) }
fn fnv(lines: &[Vec<u8>]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for (i, l) in lines.iter().enumerate() {
        if i > 0 { h ^= b'\n' as u64; h = h.wrapping_mul(0x100_0000_01b3); }
        for &b in l { h ^= b as u64; h = h.wrapping_mul(0x100_0000_01b3); }
    }
    h
}

#[test]
fn windows_as_tabix_prints_them() {
    let key = std::fs::read_to_string(fixture("queries.tsv")).unwrap();
    let mut tables = std::collections::HashMap::new();
    for name in ["bare", "chr"] {
        let path = fixture(&format!("{name}.tsv.gz"));
        let p = path.to_str().unwrap().to_string();
        tables.insert(name, (Tbi::load(&p).unwrap(), File::open(&path).unwrap()));
    }
    let (mut n, mut bad, mut rows) = (0, 0, 0);
    for line in key.lines().skip(1) {
        let f: Vec<&str> = line.split('\t').collect();
        let (tbi, file) = &tables[f[0]];
        let got = tbi.query(file, f[1], f[2].parse().unwrap(), f[3].parse().unwrap()).unwrap();
        let want = (f[4].parse::<usize>().unwrap(), u64::from_str_radix(f[5], 16).unwrap());
        n += 1;
        rows += got.len();
        if (got.len(), fnv(&got)) != want { bad += 1; if bad <= 10 { eprintln!("{line}: got {} lines, {:016x}", got.len(), fnv(&got)); } }
    }
    assert_eq!((n, rows), (4000, 59027));
    assert_eq!(bad, 0, "{bad} of {n} windows differ from tabix");
}

#[test]
fn query_with_and_first_line() {
    let path = fixture("bare.tsv.gz");
    let p = path.to_str().unwrap();
    let (tbi, file) = (Tbi::load(p).unwrap(), File::open(&path).unwrap());
    let all = tbi.query(&file, "1", 1, 400_000_000).unwrap();
    let kept = tbi.query_with(&file, "chr1", 1, 400_000_000, |l| l.ends_with(b"\tgene3")).unwrap();
    assert_eq!(kept, all.iter().filter(|l| l.ends_with(b"\tgene3")).cloned().collect::<Vec<_>>());
    assert!(!kept.is_empty());
    assert_eq!(first_line(p).unwrap(), "#chromosome\tposition\tref\talt\tbeta\tse\tn\tphenotype");
}

/// A copy of the fixture table, changed by `damage`, with the fixture's index; the error of a
/// query over the whole of chromosome 22 (the last one, so that the reader reaches the end).
fn damaged(name: &str, damage: &dyn Fn(Vec<u8>) -> Vec<u8>, index_of: &str) -> String {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("tabix_damage");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("{name}.tsv.gz"));
    std::fs::write(&path, damage(std::fs::read(fixture("bare.tsv.gz")).unwrap())).unwrap();
    std::fs::copy(fixture(&format!("{index_of}.tsv.gz.tbi")), dir.join(format!("{name}.tsv.gz.tbi"))).unwrap();
    let p = path.to_str().unwrap();
    let tbi = Tbi::load(p).unwrap();
    tbi.query(&File::open(&path).unwrap(), "22", 1, 400_000_000).map(|v| format!("{} lines", v.len())).unwrap_or_else(|e| e)
}

#[test]
fn damaged_tables_are_errors() {
    // cut off: without the end-of-file block, then in the middle of a block
    assert!(damaged("no_eof", &|b| b[..b.len() - 28].to_vec(), "bare").contains("truncated"));
    assert!(damaged("half_block", &|b| b[..b.len() - 2000].to_vec(), "bare").contains("truncated"));
    // the index of the other table
    let e = damaged("other_index", &|b| b, "chr");
    assert!(e.contains("does not belong") || e.contains("0 lines"), "{e}");
    // a damaged block: its compressed bytes overwritten
    let e = damaged("bad_block", &|mut b| { let n = b.len(); for x in &mut b[n - 3000..n - 2900] { *x ^= 0x5a; } b }, "bare");
    assert!(e.contains("damaged") || e.contains("decompressing"), "{e}");
    // the whole table, undamaged
    assert!(damaged("intact", &|b| b, "bare").ends_with(" lines"));
}
