// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! data.table's fread against itself (tests/fixtures/fread_double.tsv, made by
//! validation/fread/make_key.R with data.table 1.14.10 and 1.18.6.1 on the pinned platform):
//! every bit of the double each version reads from each text, which is read whole. And
//! fread(header = FALSE, colClasses = "character") of files of one name per line
//! (tests/fixtures/fread_ids.tsv, made by validation/fread/make_key_ids.R with 1.18.6.1).
use fast_base::fread::{one_character_column, parse_double_regular, ColumnError, Version};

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

/// The text of make_key_ids.R: `\\`, `\n`, `\r`, `\t` for a backslash, a line feed, a carriage
/// return and a tab.
fn unescape(t: &str) -> Vec<u8> {
    let (b, mut out, mut k) = (t.as_bytes(), Vec::new(), 0);
    while k < b.len() {
        if b[k] == b'\\' && k + 1 < b.len() {
            out.push(match b[k + 1] { b'n' => b'\n', b'r' => b'\r', b't' => b'\t', b'\\' => b'\\', c => panic!("escape {c}") });
            k += 2;
        } else { out.push(b[k]); k += 1; }
    }
    out
}

#[test]
fn files_of_names_as_fread_reads_them() {
    let text = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/fread_ids.tsv")).unwrap();
    let text = String::from_utf8(text).unwrap();
    let (mut n, mut bad, mut refused, mut stops) = (0, 0, 0, 0);
    for line in text.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        n += 1;
        let got = one_character_column(&unescape(f[0]), Version::V1_18_6_1);
        let same = match (&got, f[1]) {
            (Err(ColumnError::NotPorted(_)), _) => { refused += 1; continue; }
            (Err(ColumnError::Stop(m)), "E") => { stops += 1; f.len() == 3 && m == f[2] }
            (Ok(v), "0") => v.is_empty() && f.len() == 2,
            (Ok(v), "1") => {
                let want: Vec<Option<Vec<u8>>> = f[2..].iter().map(|s| if *s == "\\N" { None } else { Some(unescape(s)) }).collect();
                v.len() == want.len() && v.iter().zip(&want).all(|(g, w)| g.as_ref().map(|s| s.as_bytes().to_vec()) == *w)
            }
            _ => false,
        };
        if !same { bad += 1; if bad <= 20 { eprintln!("{}: R gives {:?}, here {:?}", f[0], &f[1..f.len().min(8)], got.as_ref().map(|v| &v[..v.len().min(6)])); } }
    }
    eprintln!("fread_ids: {} of {n} files identical ({stops} stops), {refused} refused", n - bad - refused);
    assert!(n >= 1289, "only {n} files");
    assert_eq!(bad, 0, "{bad} files read otherwise than by fread");
    assert!(refused * 4 < n, "{refused} of {n} files refused");
}
