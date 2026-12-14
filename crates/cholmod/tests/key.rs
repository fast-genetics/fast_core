// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! fast_cholmod against the keys of validation/cholmod/make_key.R and make_key_scan.R: Matrix
//! 1.7-6 under R 4.5.2.
mod common;
use common::*;
use fast_cholmod::matrix176::{dot_sparse, parse_real, read_mm, read_mm_scan, sparse_entries, tsort, Solver, SymCsc};
use fast_cholmod::v520::Error;

fn ul(a: &SymCsc) -> &'static str { if a.upper { "U" } else { "L" } }

/// SAIGE's lines on a matrix as readMM returns it, the factorisation and the solve, held
/// against a line of the key.
fn solve_line(c: &Case, mut w: Want, grm: &SymCsc) -> Option<bool> {
    let (seed, ord, up) = (c.u("seed"), c.u("ord"), c.u("up") == 1);
    let (tau1, tau2) = (c.b("tau1"), c.b("tau2"));
    let idx = index(ord, c.n("n"), seed);
    let m = idx.len();
    let sub = grm.subset(&idx).unwrap();
    w.stage = "classes";
    w.tok("dsTMatrixL");
    w.tok(&format!("dsTMatrix{}", ul(&sub)));
    w.tok(&format!("dsCMatrix{}", ul(&sub)));
    // sparseSigma = sparseGRM * tau[2]; diag(sparseSigma) = diag(sparseSigma) + (1 / W) * tau[1]
    let wt = weights(seed, m);
    let mut s = sub.clone();
    for v in s.x.iter_mut() { *v *= tau2; }
    let d: Vec<f64> = s.diag().iter().zip(&wt).map(|(d, w)| d + (1.0 / w) * tau1).collect();
    s = s.with_diag(&d);
    if up { s = s.t(); }
    w.tok(&format!("dsCMatrix{}", ul(&s)));
    w.stage = "the matrix";
    w.ints(&s.p);
    w.ints(&s.i);
    w.vec(&s.x);
    if !w.ok { return Some(false); }
    let mut solver = match Solver::new(&s) {
        Ok(v) => v,
        Err(Error::Metis) => return None,
        Err(e) => { w.stage = "the error"; w.err(&e.to_string()); return Some(w.done()); }
    };
    w.tok("dCHMsimpl");
    let f = &solver.factor;
    w.stage = "perm";
    w.ints(&f.perm);
    w.stage = "colcount";
    w.ints(&f.colcount);
    w.stage = "L";
    w.ints(&f.p);
    w.ints(&f.i.iter().map(|&v| v as usize).collect::<Vec<_>>());
    w.vec(&f.x);
    w.tok("dgCMatrix");
    let nc = c.u("nc");
    let g1 = rhs(c.u("rk"), m, seed, 1);
    let (mut xp, mut xi, mut xx, mut v) = (vec![0usize], Vec::new(), Vec::new(), Vec::new());
    for col in 1..=nc {
        let g = rhs(c.u("rk"), m, seed, col);
        let x = solver.solve_column(&g, (col - 1) / 4 * 4 + 4 <= nc).to_vec();
        let (i, e) = sparse_entries(&x);
        xi.extend(i);
        xx.extend(e);
        xp.push(xi.len());
        v.push(dot_sparse(&g1, &x));
        if nc == 1 { assert_eq!(solver.quad(&g).to_bits(), v[0].to_bits()); }
    }
    if std::env::var("FAST_CHOLMOD_SHOW").is_ok_and(|v| v == c.s("id")) {
        let h = |v: &[f64]| v.iter().map(|x| format!("{:016x}", x.to_bits())).collect::<Vec<_>>().join(" ");
        eprintln!("S p {:?} i {:?} x {}\nperm {:?}\nL p {:?} i {:?} x {}\ng1 {}\nX p {:?} i {:?} x {}\nv {}", s.p, s.i, h(&s.x), solver.factor.perm, solver.factor.p, solver.factor.i, h(&solver.factor.x), h(&g1), xp, xi, h(&xx), h(&v));
    }
    w.stage = "x";
    w.ints(&xp);
    w.ints(&xi);
    w.vec(&xx);
    w.stage = "product";
    w.vec(&v);
    // the factorisation again on the same pattern gives the same factor
    let before = solver.factor.x.clone();
    solver.refactor(&s).unwrap();
    assert!(before.iter().zip(&solver.factor.x).all(|(a, b)| a.to_bits() == b.to_bits()));
    Some(w.done())
}

#[test]
fn solve_of_a_sparse_symmetric_matrix() {
    let (same, refused, n) = replay("solve", 250, |c, w| {
        let (i, j, x) = gen(c.s("kind"), c.n("n"), c.u("seed"), c.u("dens"), c.u("bmax"));
        let grm = SymCsc::from_triplets(c.n("n"), false, &i, &j, &x).unwrap();
        solve_line(c, w, &grm)
    });
    assert!(refused * 5 <= n, "solve: {refused} of {n} refused, {same} identical");
}

/// The text of the file of a case of pipe.txt.
fn mm_text(c: &Case) -> String {
    let (n, seed) = (c.n("n"), c.u("seed"));
    let (mut ii, mut jj, _) = gen("fam", n, seed, c.u("dens"), 20);
    let k = rnd(seed + 8, ii.len());
    let mut txt: Vec<String> = (0..ii.len()).map(|e| {
        if ii[e] != jj[e] { format!("0.{:06}", k[e] % 600000) } else { format!("{}{:03}", ["1", "1.0", "0.9", "1.1"][(k[e] % 4) as usize], k[e] % 997) }
    }).collect();
    let off: Vec<usize> = (0..ii.len()).filter(|&e| ii[e] != jj[e]).collect();
    if c.u("zero") == 1 && !off.is_empty() { txt[off[0]] = "0".into(); }
    if c.u("dup") == 1 && !off.is_empty() {
        let du: Vec<usize> = off.iter().copied().step_by(3).collect();
        for &e in &du { ii.push(ii[e]); jj.push(jj[e]); }
        for &e in du.iter().rev() { let t = txt[e].clone(); txt.push(t); }
    }
    let o: Vec<usize> = if c.u("shuf") == 1 { order(&rnd(seed + 9, ii.len())) } else { (0..ii.len()).collect() };
    let mut s = String::from("%%MatrixMarket matrix coordinate real symmetric\n");
    if c.u("cm") == 1 { s.push_str("% written for a test\n%\n"); }
    s.push_str(&format!("{n} {n} {}\n", ii.len()));
    for &e in &o { s.push_str(&format!("{} {} {}\n", ii[e] + 1, jj[e] + 1, txt[e])); }
    s
}

#[test]
fn a_matrixmarket_file_to_the_solution() {
    replay("pipe", 25, |c, w| {
        let t = read_mm(mm_text(c).as_bytes()).unwrap();
        let grm = SymCsc::from_mm(&t).unwrap();
        solve_line(c, w, &grm)
    });
}

#[test]
fn triplets_to_columns() {
    replay("tsort", 80, |c, mut w| {
        let (n, seed, nz, sym) = (c.n("n"), c.u("seed"), c.n("nz"), c.u("sym"));
        let (a, b, r) = (rnd(seed, nz), rnd(seed + 1, nz), rnd(seed + 2, nz));
        let x: Vec<f64> = r.iter().map(|&r| if c.u("zero") == 1 && r % 5 == 0 { 0.0 } else { (r as f64 - 33554432.0) * pow2((r % 40) as i32 - 50) }).collect();
        let a: Vec<usize> = a.iter().map(|&v| (v % n as u64) as usize).collect();
        let b: Vec<usize> = b.iter().map(|&v| (v % n as u64) as usize).collect();
        let hi: Vec<usize> = a.iter().zip(&b).map(|(a, b)| *a.max(b)).collect();
        let lo: Vec<usize> = a.iter().zip(&b).map(|(a, b)| *a.min(b)).collect();
        let (cl, (p, i, v)) = match sym {
            0 => ("dgCMatrix".to_string(), tsort(n, n, &a, &b, &x)),
            1 => { let m = SymCsc::from_triplets(n, false, &hi, &lo, &x).unwrap(); ("dsCMatrixL".into(), (m.p, m.i, m.x)) }
            _ => { let m = SymCsc::from_triplets(n, true, &lo, &hi, &x).unwrap(); ("dsCMatrixU".into(), (m.p, m.i, m.x)) }
        };
        w.tok(&cl);
        w.ints(&p);
        w.ints(&i);
        w.vec(&v);
        Some(w.done())
    });
}

#[test]
fn numbers_as_scan_reads_them() {
    replay("readmm", 1200, |c, mut w| {
        match parse_real(c.s("t").as_bytes()) { Some(v) => w.vec(&[v]), None => w.ok = false }
        Some(w.done())
    });
}

#[test]
fn files_readmm_refuses_or_reads() {
    replay("readmm_bad", 10, |c, mut w| {
        let text = c.s("text").replace("\\n", "\n").replace('_', " ") + "\n";
        match read_mm(text.as_bytes()) {
            Err(e) => {
                // what R reads and this crate does not is said so, not held against R
                if e.to_string().contains("not ported") { return None; }
                w.err(&e.to_string())
            }
            Ok(t) => {
                w.tok(if t.symmetric { "dsTMatrixL" } else { "dgTMatrix" });
                w.ints(&t.i);
                w.ints(&t.j);
                w.vec(&t.x);
            }
        }
        Some(w.done())
    });
}

/// The file of the generator of make_key_scan.R: a lower triangle, each sample with relatives
/// among the three before it.
fn gtext(n: usize, seed: u64, sym: bool) -> String {
    let r = rnd(seed, 3 * n);
    let mut e = Vec::new();
    for a in 1..=n {
        for d in [3usize, 2, 1] {
            let v = r[3 * (a - 1) + d - 1];
            if a > d && v % 3 == 0 { e.push(format!("{a} {} 0.{:06}", a - d, v % 1000000)); }
        }
        e.push(format!("{a} {a} 1.{:03}", r[3 * (a - 1)] % 1000));
    }
    let body: String = e.iter().map(|l| format!("{l}\n")).collect();
    format!("%%MatrixMarket matrix coordinate real {}\n{n} {n} {}\n{body}", if sym { "symmetric" } else { "general" }, e.len())
}

/// The text of a file as make_key_scan.R writes it in a line of its key.
fn unescape(t: &str) -> String { t.replace("\\n", "\n").replace("\\r", "\r").replace("\\t", "\t").replace('_', " ") }

/// Whole files, files cut at every byte, files longer than their header says, and NA, NaN,
/// Inf and other words where numbers belong: R's matrix or its stop, and its warnings.
#[test]
fn damaged_files_as_readmm_scans_them() {
    let (same, refused, n) = replay("readmm_scan", 519, |c, mut w| {
        let text = if c.has("text") { unescape(c.s("text")) } else {
            let full = gtext(c.n("n"), c.u("seed"), c.u("sym") == 1);
            let cut: i64 = c.s("cut").parse().unwrap();
            let mut t = if cut >= 0 { full[..cut as usize].to_string() } else { full };
            if c.s("extra") != "-" { t.push_str(&unescape(c.s("extra"))); }
            t
        };
        let got = read_mm_scan(text.as_bytes());
        w.stage = "the warnings";
        w.tok("W");
        w.tok(&got.warnings.len().to_string());
        for m in &got.warnings { w.tok(&m.replace(' ', "_")); }
        match &got.result {
            Err(e) if e.to_string().contains("not ported") => return None,
            Err(e) => {
                w.stage = "the error";
                let want = w.rest();
                if want != format!("E {}", e.to_string().split_whitespace().collect::<Vec<_>>().join(" ")) { w.ok = false; eprintln!("    R: {want}\n    here: {e}"); }
                return Some(w.ok);
            }
            Ok(t) => {
                w.stage = "the class";
                w.tok(match (t.symmetric, got.pattern) { (true, false) => "dsTMatrixL", (false, false) => "dgTMatrix", (true, true) => "nsTMatrixL", (false, true) => "ngTMatrix" });
                w.stage = "the rows";
                w.ints(&t.i);
                w.stage = "the columns";
                w.ints(&t.j);
                w.stage = "the values";
                if got.pattern { w.tok("nox"); }
                else if t.x.is_empty() { w.tok("-"); }
                else if t.x.len() <= 8 { for v in &t.x { w.tok(&format!("{:016x}", v.to_bits())); } }
                else {
                    // the script's hash keeps NA (as 1) apart from NaN (as 0)
                    let h: Vec<f64> = t.x.iter().map(|&v| if fast_base::is_na(v) { 1.0 } else if v.is_nan() { 0.0 } else { v }).collect();
                    w.tok(&hash(&h));
                    w.tok("last");
                    w.tok(&format!("{:016x}", t.x[t.x.len() - 1].to_bits()));
                }
            }
        }
        Some(w.done())
    });
    eprintln!("readmm_scan: {same} identical, {refused} refused, {n} lines");
    assert!(refused <= 6, "{refused} files refused");
}

/// A factorisation on the pattern of another matrix is the factorisation of the new one.
#[test]
fn refactor_is_a_new_factorisation() {
    for (n, seed) in [(50usize, 3u64), (700, 5), (3000, 9)] {
        let (i, j, x) = gen("fam", n, seed, 600, 20);
        let a = SymCsc::from_triplets(n, false, &i, &j, &x).unwrap().subset(&index(1, n, seed)).unwrap();
        let wt = weights(seed, n);
        let with = |tau1: f64, tau2: f64| {
            let mut s = a.clone();
            for v in s.x.iter_mut() { *v *= tau2; }
            let d: Vec<f64> = s.diag().iter().zip(&wt).map(|(d, w)| d + (1.0 / w) * tau1).collect();
            s.with_diag(&d)
        };
        let (s1, s2) = (with(1.0, 0.25), with(0.7, 1.9));
        let mut f = Solver::new(&s1).unwrap();
        f.refactor(&s2).unwrap();
        let fresh = Solver::new(&s2).unwrap();
        assert_eq!(f.factor.i, fresh.factor.i);
        assert!(f.factor.x.iter().zip(&fresh.factor.x).all(|(a, b)| a.to_bits() == b.to_bits()));
        let g = rhs(100, n, seed, 1);
        let mut fresh = fresh;
        assert!(f.solve(&g).iter().zip(fresh.solve(&g)).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
}
