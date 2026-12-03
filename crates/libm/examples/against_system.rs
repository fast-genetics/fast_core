// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! Compares the port with the C library of the machine it runs on, which must be glibc 2.39 on
//! an x86-64 processor with FMA and AVX2 (or on Linux arm64) to be the original:
//!   cargo run --release -p fast_libm --example against_system -- <function|all> <millions> [seed] [portable]
//! Inputs: random bit patterns (NaNs with every payload among them), uniform values over the
//! ranges where each function's code paths change, their near neighbours, small integers and
//! halves. Prints the differences (at most 20 per function) and a count; exit status 1 if any.
use std::env;

mod sys {
    extern "C" {
        pub fn exp(x: f64) -> f64;
        pub fn log(x: f64) -> f64;
        pub fn log2(x: f64) -> f64;
        pub fn log10(x: f64) -> f64;
        pub fn pow(x: f64, y: f64) -> f64;
        pub fn log1p(x: f64) -> f64;
        pub fn expm1(x: f64) -> f64;
        pub fn sin(x: f64) -> f64;
        pub fn cos(x: f64) -> f64;
        pub fn acos(x: f64) -> f64;
        pub fn lgamma(x: f64) -> f64;
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 }
    fn unit(&mut self) -> f64 { (self.next() >> 11) as f64 / (1u64 << 53) as f64 }
    fn below(&mut self, n: u64) -> u64 { self.next() % n }
}

/// An input from one of the ranges: a random pattern, a uniform value, a near neighbour of one,
/// a value with a random exponent, a small integer or half.
fn input(rng: &mut Rng, ranges: &[(f64, f64)]) -> f64 {
    let (lo, hi) = ranges[rng.below(ranges.len() as u64) as usize];
    match rng.below(8) {
        0 => f64::from_bits(rng.next()),
        1 => { let e = rng.below(2047); f64::from_bits((rng.next() & 0x800f_ffff_ffff_ffff) | (e << 52)) }
        2 => { let v = (rng.below(81) as f64 - 40.0) * 0.5; if rng.below(2) == 0 { v } else { f64::from_bits(v.to_bits().wrapping_add(rng.below(5)).wrapping_sub(2)) } }
        3 => { let x = lo + (hi - lo) * rng.unit(); f64::from_bits(x.to_bits().wrapping_add(rng.below(64)).wrapping_sub(32)) }
        _ => lo + (hi - lo) * rng.unit(),
    }
}

fn same(a: f64, b: f64) -> bool { a.to_bits() == b.to_bits() }

fn run(name: &str, n: u64, rng: &mut Rng, portable: bool) -> u64 {
    let one: &[(f64, f64)] = match name {
        "exp" => &[(-746.0, 710.0), (-1.0, 1.0), (-1e-3, 1e-3)],
        "log" | "log2" | "log10" => &[(0.0, 4.0), (0.9, 1.1), (0.0, 1e-300), (0.0, 1e300)],
        "log1p" => &[(-1.0, 4.0), (-1e-3, 1e-3), (-1e-9, 1e-9), (0.0, 1e20)],
        "expm1" => &[(-40.0, 710.0), (-1.0, 1.0), (-1e-3, 1e-3), (-1e-9, 1e-9)],
        "sin" | "cos" => &[(-10.0, 10.0), (-1.0, 1.0), (-1e5, 1e5), (-1e22, 1e22), (-1e-6, 1e-6)],
        "acos" => &[(-1.0, 1.0), (-1.0, 1.0), (-0.125, 0.125), (0.96875, 1.0), (-1.0, -0.96875), (-1e-15, 1e-15), (-2.0, 2.0)],
        "lgamma" => &[(0.0, 1e-300), (0.0, 3.0), (0.0, 10.0), (8.0, 1e6), (0.0, 1e20)],
        "pow" => &[(0.0, 4.0), (-4.0, 4.0), (0.99, 1.01), (0.0, 1e-300), (0.0, 1e300)],
        _ => panic!("unknown function {name}"),
    };
    let ys: &[(f64, f64)] = &[(-4.0, 4.0), (-1100.0, 1100.0), (-1e-3, 1e-3), (-1e19, 1e19)];
    let mut bad = 0u64;
    for _ in 0..n {
        let x = input(rng, one);
        let y = input(rng, ys);
        let got_portable = || {
            use fast_libm::portable as p;
            match name {
                "exp" => p::exp(x), "log" => p::log(x), "log2" => p::log2(x), "log10" => p::log10(x), "pow" => p::pow(x, y), "log1p" => p::log1p(x),
                "expm1" => p::expm1(x), "sin" => p::sin(x), "cos" => p::cos(x), "acos" => p::acos(x),
                "lgamma" => p::lgamma(if x < 0.0 && x.abs() >= f64::from_bits(0x3b90_0000_0000_0000) { -x } else { x }),
                _ => unreachable!(),
            }
        };
        let (got, want) = unsafe {
            match name {
                "exp" => (fast_libm::exp(x), sys::exp(x)),
                "log" => (fast_libm::log(x), sys::log(x)),
                "log2" => (fast_libm::log2(x), sys::log2(x)),
                "log10" => (fast_libm::log10(x), sys::log10(x)),
                "pow" => (fast_libm::pow(x, y), sys::pow(x, y)),
                "log1p" => (fast_libm::log1p(x), sys::log1p(x)),
                "expm1" => (fast_libm::expm1(x), sys::expm1(x)),
                "sin" => (fast_libm::sin(x), sys::sin(x)),
                "cos" => (fast_libm::cos(x), sys::cos(x)),
                "acos" => (fast_libm::acos(x), sys::acos(x)),
                "lgamma" => { let x = if x < 0.0 && x.abs() >= f64::from_bits(0x3b90_0000_0000_0000) { -x } else { x }; (fast_libm::lgamma(x), sys::lgamma(x)) }
                _ => unreachable!(),
            }
        };
        let got = if portable { got_portable() } else { got };
        if !same(got, want) {
            bad += 1;
            if bad <= 20 {
                if name == "pow" { println!("pow({:e} [{:016x}], {:e} [{:016x}]): port {:016x}, system {:016x}", x, x.to_bits(), y, y.to_bits(), got.to_bits(), want.to_bits()); }
                else { println!("{name}({:e} [{:016x}]): port {:016x}, system {:016x}", x, x.to_bits(), got.to_bits(), want.to_bits()); }
            }
        }
    }
    println!("{name}: {n} inputs, {bad} different");
    bad
}

/// Whether this machine's C library is the original: glibc 2.39 on x86-64 with FMA and AVX2.
fn pinned_platform() -> Result<(), String> {
    #[cfg(all(target_arch = "x86_64", target_os = "linux", target_env = "gnu"))]
    {
        extern "C" { fn gnu_get_libc_version() -> *const std::os::raw::c_char; }
        // SAFETY: glibc returns a static NUL-terminated string.
        let v = unsafe { std::ffi::CStr::from_ptr(gnu_get_libc_version()) }.to_string_lossy().into_owned();
        if v != "2.39" { return Err(format!("glibc {v}, not 2.39")); }
        if !(std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("avx2")) { return Err("a processor without FMA and AVX2".into()); }
        Ok(())
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux", target_env = "gnu")))]
    { Err("not Linux x86-64 with glibc".into()) }
}

fn main() {
    if let Err(why) = pinned_platform() {
        println!("not the pinned platform ({why}): nothing compared");
        return;
    }
    let a: Vec<String> = env::args().collect();
    let name = a.get(1).map(|s| s.as_str()).unwrap_or("all");
    let n = (a.get(2).and_then(|s| s.parse::<f64>().ok()).unwrap_or(1.0) * 1e6) as u64;
    let mut rng = Rng(a.get(3).and_then(|s| s.parse().ok()).unwrap_or(0x9e37_79b9_7f4a_7c15));
    let names: Vec<&str> = if name == "all" { vec!["exp", "log", "log2", "log10", "pow", "log1p", "expm1", "sin", "cos", "acos", "lgamma"] } else { vec![name] };
    let portable = a.get(4).map(|s| s == "portable").unwrap_or(false);
    if portable { println!("the portable path (as on a processor without FMA)"); }
    let bad: u64 = names.iter().map(|f| run(f, n, &mut rng, portable)).sum();
    std::process::exit(if bad == 0 { 0 } else { 1 });
}
