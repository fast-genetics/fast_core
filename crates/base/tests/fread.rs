// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! data.table's fread against itself (tests/fixtures/fread_double.tsv, made by
//! validation/fread/make_key.R with data.table 1.14.10 and 1.18.6.1 on the pinned platform):
//! every bit of the double each version reads from each text, which is read whole.
use fast_base::fread::{parse_double_regular, Version};

#[test]
fn as_fread_reads_them() {
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/fread_double.tsv")).unwrap();
    let (mut n, mut bad, mut apart) = (0, 0, 0);
    for line in text.lines().skip(1) {
        let f: Vec<&str> = line.split('\t').collect();
        let want = [u64::from_str_radix(f[1], 16).unwrap(), u64::from_str_radix(f[2], 16).unwrap()];
        if want[0] != want[1] { apart += 1; }
        for (k, v) in [Version::V1_14_10, Version::V1_18_6_1].into_iter().enumerate() {
            let got = parse_double_regular(f[0].as_bytes(), b'.', v);
            match got {
                Some((x, used)) if used == f[0].len() && x.to_bits() == want[k] => {}
                _ => { bad += 1; if bad <= 10 { eprintln!("{} ({v:?}): want {:016x}, got {:?}", f[0], want[k], got.map(|(x, u)| (format!("{:016x}", x.to_bits()), u))); } }
            }
        }
        n += 1;
    }
    eprintln!("{n} texts, {apart} of them read differently by the two versions");
    assert_eq!((n, apart), (8300, 300));
    assert_eq!(bad, 0, "{bad} results differ from fread");
}
