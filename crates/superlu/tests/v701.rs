// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! fast_superlu::v701::dgssv against SuperLU 7.0.1 itself, every bit
//! (tests/fixtures/dgssv_key.txt, made by validation/superlu/make_key.sh).
//!
//! A line of the key gives the kind of matrix, its order and the seed it is made from (the
//! generator of validation/superlu/gen_dgssv.c is repeated here), `info`, `perm_c`, `perm_r`
//! and then either every word of the solution or, after `h:`, a 64-bit hash of them (the
//! committed key, for orders above 64). With `FAST_SUPERLU_KEY=<directory>` the full key
//! `dgssv_key.txt` of that directory is read instead, which names the first word that differs.
use fast_superlu::v701::dgssv;

struct Gen(u64);
impl Gen {
    fn seeded(no: u64) -> Gen { Gen(0x1234567u64.wrapping_add(7919u64.wrapping_mul(no))) }
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn uni(&mut self) -> f64 { (self.next() >> 11) as f64 * (1.0 / 9007199254740992.0) }
}

fn fnv(words: &[u64]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for w in words { for b in w.to_le_bytes() { h ^= b as u64; h = h.wrapping_mul(0x100000001b3); } }
    h
}

/// The matrix (values, row indices, column pointers) and the right-hand side of a case.
fn system(kind: &str, n: usize, seed: u64) -> (Vec<f64>, Vec<usize>, Vec<usize>, Vec<f64>) {
    let mut g = Gen::seeded(seed);
    let mut d = vec![0.0f64; n * n];
    if kind == "fam" {
        let bs = 2 + (seed % 7) as usize;
        for j in 0..n {
            for i in 0..j {
                if i / bs == j / bs {
                    let v = 0.05 + 0.5 * g.uni();
                    d[i + j * n] = v;
                    d[j + i * n] = v;
                }
            }
        }
        for _ in 0..n / 3 {
            let i = (g.next() % n as u64) as usize;
            let j = (g.next() % n as u64) as usize;
            let v = 0.02 + 0.1 * g.uni();
            if i != j {
                d[i + j * n] = v;
                d[j + i * n] = v;
            }
        }
        for i in 0..n { d[i + i * n] = 1.0 + 2.0 * g.uni(); }
    } else {
        let dens = 0.02 + 0.2 * g.uni();
        for j in 0..n {
            for i in 0..n {
                if i != j {
                    let u = g.uni();
                    let v = 2.0 * g.uni() - 1.0;
                    if u < dens { d[i + j * n] = v; }
                }
            }
        }
        for i in 0..n { d[i + i * n] = if kind == "gen" { 0.5 * n as f64 + g.uni() } else { 0.05 * (g.uni() + 0.01) }; }
    }
    let (mut a, mut asub, mut xa) = (Vec::new(), Vec::new(), Vec::with_capacity(n + 1));
    for j in 0..n {
        xa.push(a.len());
        for i in 0..n {
            if d[i + j * n] != 0.0 {
                a.push(d[i + j * n]);
                asub.push(i);
            }
        }
    }
    xa.push(a.len());
    let b: Vec<f64> = (0..n).map(|_| 2.0 * g.uni() - 1.0).collect();
    (a, asub, xa, b)
}

fn key() -> String {
    if let Ok(dir) = std::env::var("FAST_SUPERLU_KEY") {
        let p = std::path::Path::new(&dir).join("dgssv_key.txt");
        if let Ok(s) = std::fs::read_to_string(&p) { return s; }
    }
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/dgssv_key.txt");
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

#[test]
fn dgssv_as_spsolve() {
    let text = key();
    let (mut cases, mut bad) = (0usize, 0usize);
    let mut passed: std::collections::BTreeMap<String, (usize, usize)> = Default::default();
    for line in text.lines().filter(|l| !l.starts_with('#') && !l.is_empty()) {
        let parts: Vec<&str> = line.split('|').collect();
        assert_eq!(parts.len(), 4, "a key line has three bars");
        let mut it = parts[0].split_whitespace();
        assert_eq!(it.next(), Some("dgssv"));
        let p: std::collections::HashMap<&str, &str> = it.map(|kv| kv.split_once('=').unwrap()).collect();
        let (kind, n, seed, info) = (p["kind"], p["n"].parse::<usize>().unwrap(), p["seed"].parse::<u64>().unwrap(), p["info"].parse::<i32>().unwrap());
        let want_c: Vec<i32> = parts[1].split_whitespace().map(|v| v.parse().unwrap()).collect();
        let want_r: Vec<i32> = parts[2].split_whitespace().map(|v| v.parse().unwrap()).collect();

        let (a, asub, xa, b) = system(kind, n, seed);
        let got = dgssv(n, &a, &asub, &xa, &b);
        let words: Vec<u64> = got.x.iter().map(|v| v.to_bits()).collect();
        cases += 1;
        let head = parts[0].trim();
        let mut ok = true;
        let say = |msg: String| { if bad < 8 { eprintln!("{head}: {msg}"); } };
        if got.info != info { say(format!("info is {}, the library gives {info}", got.info)); ok = false; }
        if got.perm_c != want_c {
            let i = (0..n).find(|&i| got.perm_c[i] != want_c[i]).unwrap();
            say(format!("perm_c[{i}] is {}, the library gives {} ({} of {n} differ)", got.perm_c[i], want_c[i], (0..n).filter(|&i| got.perm_c[i] != want_c[i]).count()));
            ok = false;
        }
        if got.perm_r != want_r {
            let i = (0..n).find(|&i| got.perm_r[i] != want_r[i]).unwrap();
            say(format!("perm_r[{i}] is {}, the library gives {} ({} of {n} differ)", got.perm_r[i], want_r[i], (0..n).filter(|&i| got.perm_r[i] != want_r[i]).count()));
            ok = false;
        }
        let out = parts[3].trim();
        if let Some(h) = out.strip_prefix("h:") {
            if u64::from_str_radix(h, 16).unwrap() != fnv(&words) { say("the hash of x differs".to_string()); ok = false; }
        } else {
            let want: Vec<u64> = out.split_whitespace().map(|w| u64::from_str_radix(w, 16).unwrap()).collect();
            assert_eq!(want.len(), n);
            if let Some(i) = (0..n).find(|&i| want[i] != words[i]) {
                say(format!("x[{i}] is {:016x}, the library gives {:016x} ({} of {n} words differ)", words[i], want[i], (0..n).filter(|&i| want[i] != words[i]).count()));
                ok = false;
            }
        }
        let e = passed.entry(kind.to_string()).or_insert((0, 0));
        e.1 += 1;
        if ok { e.0 += 1; } else { bad += 1; }
    }
    for (kind, (good, all)) in &passed { eprintln!("dgssv {kind}: {good} of {all} cases agree"); }
    assert!(cases >= 418, "only {cases} cases in the key");
    assert!(bad == 0, "{bad} of {cases} cases differ");
}
