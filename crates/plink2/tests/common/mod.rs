// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! Compare one fileset with plink2's files `<prefix>.maf<m>.bin` and `.vars` (shared by the
//! test and by examples/against_plink2.rs).
use fast_plink2::{simd::Level, Genotypes};

/// The founders' genotypes and the variant names of a fileset.
pub fn load(prefix: &str) -> (Genotypes, Vec<String>) {
    let fam = std::fs::read_to_string(format!("{prefix}.fam")).unwrap();
    let rows: Vec<Vec<&str>> = fam.lines().filter(|l| !l.trim().is_empty()).map(|l| l.split_whitespace().collect()).collect();
    let founders: Vec<usize> = (0..rows.len()).filter(|&i| rows[i][2] == "0" && rows[i][3] == "0").collect();
    let bim = std::fs::read_to_string(format!("{prefix}.bim")).unwrap();
    let ids: Vec<String> = bim.lines().filter(|l| !l.trim().is_empty()).map(|l| l.split_whitespace().nth(1).unwrap().to_string()).collect();
    let bed = std::fs::read(format!("{prefix}.bed")).unwrap();
    assert_eq!(bed[..3], [0x6c, 0x1b, 0x01]);
    let geno = if founders.len() == rows.len() { Genotypes::new(bed[3..].to_vec(), ids.len(), rows.len()) }
               else { Genotypes::founders(&bed[3..], ids.len(), rows.len(), &founders) };
    (geno, ids)
}

/// Returns (comparisons made, what differs).
pub fn compare(prefix: &str) -> (usize, Vec<String>) {
    let (geno, ids) = load(prefix);
    let (mut n, mut bad) = (0, Vec::new());
    for maf in ["0.01", "0"] {
        let want = std::fs::read(format!("{prefix}.maf{maf}.bin")).unwrap();
        let vars = std::fs::read_to_string(format!("{prefix}.maf{maf}.vars")).unwrap();
        let keep: Vec<usize> = (0..ids.len()).filter(|&i| geno.passes_maf(i, maf.parse().unwrap())).collect();
        n += 1;
        if keep.iter().map(|&i| ids[i].as_str()).collect::<Vec<_>>() != vars.lines().collect::<Vec<_>>() {
            bad.push(format!("{prefix} --maf {maf}: other variants kept"));
            continue;
        }
        for level in [Level::Baseline, Level::Avx2, Level::Avx512] {
            let got: Vec<u8> = geno.ld_matrix_at(&keep, level).iter().flat_map(|x| x.to_bits().to_le_bytes()).collect();
            n += 1;
            if got != want { bad.push(format!("{prefix} --maf {maf}, {level:?}: matrix differs")); }
        }
    }
    (n, bad)
}
