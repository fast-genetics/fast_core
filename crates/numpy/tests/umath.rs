// fast_numpy::umath against the pinned NumPy (tests/fixtures/umath_gen.py).
mod common;
use common::*;

#[test]
fn power() {
    let (mut n, mut bad) = (0, 0);
    for line in fixture("umath.tsv").lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let (e, x, want) = (unhex(f[0]), unhex(f[1]), unhex(f[2]));
        n += 1;
        if !same(fast_numpy::umath::power(x, e), want) { bad += 1; if bad < 10 { eprintln!("power({x:e}, {e}): {:e} against {want:e}", fast_numpy::umath::power(x, e)); } }
    }
    assert_eq!(bad, 0, "{bad} of {n} differ");
    eprintln!("power: {n} values identical to NumPy");
}
