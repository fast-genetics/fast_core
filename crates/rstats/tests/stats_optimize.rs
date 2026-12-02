// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! optimize and optim(method = "Brent") against R 4.3.3 (fixtures/stats_optimize.txt, made by
//! fixtures/stats_gen_optimize.R): the result, the objective and the number of calls of the
//! objective, every bit, with R's warnings and errors. The objective functions repeat those of
//! the R script, operation for operation.
mod stats_fixture;
use fast_libm::Glibc;
use fast_rstats::stats::{self, sum};
use std::cell::Cell;
use stats_fixture::run;

fn sq(a: f64) -> f64 { a * a }
fn objective(name: &str, x: f64, z: &[f64]) -> f64 {
    match name {
        "parab" => sq(x - 0.3) + 1.0,
        "quartic" => sq(x * x - 2.0) + 0.5 * x,
        "cosx" => x.glibc_cos() + 0.1 * x,
        "absx" => (x - 1.25).abs() + 0.25 * (x + 2.0).abs(),
        "flat" => 7.0,
        "steps" => sq((4.0 * x).floor()),
        "expq" => x.glibc_exp() - 3.0 * x,
        "logq" => x - 2.0 * x.glibc_ln(),
        "nanwall" => if x < 0.5 { f64::NAN } else { sq(x - 0.75) },
        "infwall" => if x > 2.0 { f64::INFINITY } else { sq(x - 1.5) },
        "neginf" => if x.abs() < 1e-3 { f64::NEG_INFINITY } else { sq(x) },
        "tiny" => 2f64.powi(-1000) * (sq(x - 0.1) + 1.0),
        "huge" => 2f64.powi(1000) * (sq(x + 0.2) + 1.0),
        "lse" => {
            let v = x.glibc_exp();
            let terms: Vec<f64> = z.iter().map(|&zi| (0.5 * sq(zi) * v / (1.0 + v) - 0.5 * (1.0 + v).glibc_ln()).glibc_exp()).collect();
            -(sum(&terms, false) / z.len() as f64).glibc_ln()
        }
        _ => panic!("objective {name}"),
    }
}

#[test]
fn optimize_matches_r() {
    run("stats_optimize", &|c, out| {
        let name = c.arg("obj").unwrap();
        let z = c.vec("z");
        let calls = Cell::new(0usize);
        let f = |x: f64| { calls.set(calls.get() + 1); objective(name, x, z) };
        let (lower, upper) = (c.arg_f64("lower").unwrap(), c.arg_f64("upper").unwrap());
        let (r, xname, oname) = match c.func.as_str() {
            "optimize" => {
                let tol = c.arg_f64("tol").unwrap_or_else(stats::optimize_tol);
                (stats::optimize(f, lower, upper, c.flag("maximum"), tol), "x", "objective")
            }
            "optim_brent" => {
                let fnscale = c.arg_f64("fnscale").unwrap_or(1.0);
                let reltol = c.arg_f64("reltol").unwrap_or(f64::EPSILON.sqrt());
                (stats::optim_brent(c.vec("par").len(), f, lower, upper, fnscale, reltol), "par", "value")
            }
            _ => return false,
        };
        out.warns(&r.warnings);
        match r.value {
            Err(e) => out.err(&e),
            Ok(o) => { out.num(xname, o.x); out.num(oname, o.objective); out.num("calls", calls.get() as f64); }
        }
        true
    });
}
