// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! `stats::integrate` against R 4.5.2's `integrate()`, every bit of the value and of the error
//! estimate, the number of subdivisions and the message of every error:
//! tests/fixtures/integrate.txt, made by validation/skat/make_key.R (every third line of its
//! file; `FAST_SKAT_KEY=<directory>` reads a whole key).
use fast_rstats::stats::integrate::integrate;
#[path = "../../skat/tests/common/mod.rs"]
mod keyfile;
use keyfile::*;
const PREFIX: &str = "";

fn integrand(k: u64, x: f64) -> f64 {
    match k {
        1 => 1.0 / (1.0 + x * x),
        2 => x * (1.0 - x),
        3 => x.abs().sqrt(),
        4 => 1.0 / x.abs().sqrt(),
        5 => (x - 1.0 / 3.0).abs(),
        6 => 1.0 / ((x - 0.3) * (x - 0.3) + 1e-4),
        7 => if x > 0.4321 { 1.0 } else { 0.0 },
        8 => 1.0 / x,
        9 => ((((x - 2.0) * x + 3.0) * x - 1.0) * x + 0.5) * x,
        10 => x - x.floor(),
        11 => 1.0 / ((1.0 + x) * (1.0 + x)),
        12 => if x > 0.7 { f64::NAN } else { x },
        13 => 1.0 / (1.0 + x * x * x * x),
        14 => x.abs().sqrt() / (1.0 + x * x),
        15 => 1.0 / (1e-12 + x * x),
        16 => x * 0.0,
        17 => 1.0 / (x * (1.0 - x)).abs().sqrt(),
        18 => 1.0,
        _ => panic!(),
    }
}

#[test]
fn integrate_() {
    replay("integrate", 100, |c, mut w| {
        let k = c.u("f");
        let re = integrate(|x, y| { for (yi, &xi) in y.iter_mut().zip(x) { *yi = integrand(k, xi); } Ok(()) }, c.b("lo"), c.b("hi"), c.i("sub"), c.b("rel"), c.b("abs"), c.u("stop") == 1);
        match re {
            Err(e) => w.err(&e.to_string()),
            Ok(r) => { w.tok(&r.subdivisions.to_string()); w.tok(&r.ierr.to_string()); w.nums(&[r.value, r.abs_error]); }
        }
        w.done()
    });
}

