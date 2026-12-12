// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The `long double` functions of glibc 2.31 on x86-64 that Boost and R call: [`expl`],
//! [`expm1l`], [`logl`], [`log1pl`] and [`powl`], as the x87 code of their sources
//! (sysdeps/x86_64/fpu/e_expl.S, built twice, as `expl` and `expm1l`; e_logl.S; s_log1pl.S;
//! e_powl.S with sysdeps/x86/fpu/powl_helper.c) on [`F80`], with every branch of those
//! sources. The program's `long double` is the 80-bit format of the x87 unit. `logl` is the
//! function a program calls, with glibc's wrapper (math/w_logl_compat.c), which gives -∞ at
//! ±0 and a positive NaN below 0; the wrappers of `expl` and `powl` change no result.
//!
//! **The result is the processor's.** Those sources rest on three instructions of the x87
//! unit, `f2xm1` (2^f - 1), `fyl2x` (y log2 x) and `fyl2xp1` (y log2(1 + x)), whose last bit is
//! computed by the processor's microcode, which the manufacturers document only as accurate to
//! within one unit in the last place. Here each of them returns the correctly rounded value
//! ([`f2xm1`], [`fyl2x`], [`fyl2xp1`]). On the AMD processors measured the instructions are
//! not correctly rounded (up to 0.62 units of the 64-bit significand from the exact value),
//! and about 3% of their results are the neighbour of the correctly rounded one; no rounding
//! of the exact value to a wider precision gives them. The answer key holds what the
//! processors return; its test (tests/v231_x87.rs) compares every line exactly, and the lines
//! where this module gives another 64-bit result are listed with both values in
//! `validation/libm/v231_x87_<processor>_known_differences.tsv` (docs/releases/v0.19.0.md has
//! the numbers). A program that rounds the result to double hides most of those differences.
//!
//! [`native`] (since 0.20.0) runs the three instructions on the processor's own x87 unit on
//! x86-64, around the same code, and so gives the processor's result: the bits of glibc on the
//! machine the program runs on. The functions of this module stay as they were released.
//!
//! [`expl`] gives the bits of `fast_rlib::nmath::r452::expl` (the same routine, which that
//! crate holds for R's `pnchisq`; a test there compares the two on fresh arguments).
//!
//! The arithmetic of [`F80`] keeps no extended subnormals: an intermediate value beyond the
//! range of the 80-bit format (below 2^-16382 or above 2^16383) is not reproduced, except
//! where these sources multiply (`fmul` in `powl`'s loop for small integers) or scale by a
//! power of two (`fscale`), which are.
use fast_base::f80::F80;
use fast_mpfr::{Kind, Mpfr};
use std::sync::OnceLock;

fn ld(x: f64) -> F80 { F80::from_f64(x) }
fn one() -> F80 { ld(1.0) }
fn abs(x: F80) -> F80 { if sign(x) { x.neg() } else { x } }
/// The sign bit.
fn sign(x: F80) -> bool { x.to_x87().1 >> 15 == 1 }
fn neg_zero() -> F80 { F80::ZERO.neg() }
fn inf(neg: bool) -> F80 { let i = ld(f64::INFINITY); if neg { i.neg() } else { i } }
fn is_inf(x: F80) -> bool { let (m, se) = x.to_x87(); se & 0x7fff == 0x7fff && m << 1 == 0 }
/// The invalid operation's result of the x87 unit (the negative quiet NaN, "real indefinite").
fn indefinite() -> F80 { F80::from_x87(0xC000_0000_0000_0000, 0xffff) }
/// A NaN made quiet, as an arithmetic operation of the x87 unit returns it (x + x).
fn quiet(x: F80) -> F80 { x.add(x) }
/// The biased exponent with the sign, of the register image.
fn se(x: F80) -> u16 { x.to_x87().1 }

// ---------------------------------------------------------------------------------------------
// the three instructions

/// A finite non-zero value as a significand of 64 bits with its leading bit set and the
/// exponent of that bit (also for the denormals of the format).
fn parts(x: F80) -> (u64, i64) {
    let (man, se) = x.to_x87();
    let e = (se & 0x7fff) as i64;
    if e == 0 || man >> 63 == 0 {
        let lz = man.leading_zeros();
        (man << lz, 1 - 16383 - lz as i64)
    } else {
        (man, e - 16383)
    }
}

/// A finite non-zero value at 128 bits, exactly.
fn to_mp(x: F80) -> Mpfr {
    let (man, e) = parts(x);
    Mpfr { kind: Kind::Finite, neg: sign(x), mant: (man as u128) << 64, exp: e + 1, prec: 128 }
}

/// Rounded to 64 bits, to nearest even.
fn from_mp(m: &Mpfr) -> F80 {
    match m.kind {
        Kind::Zero => if m.neg { neg_zero() } else { F80::ZERO },
        Kind::Finite => {
            let sh = m.prec - 64;
            let mut hi = (m.mant >> sh) as u64;
            let rem = m.mant & ((1u128 << sh) - 1);
            let half = 1u128 << (sh - 1);
            let mut e = m.exp - 1;
            if rem > half || (rem == half && hi & 1 == 1) {
                hi = hi.wrapping_add(1);
                if hi == 0 { hi = 1 << 63; e += 1; }
            }
            F80::from_parts(m.neg, hi, e as i32)
        }
        _ => panic!("x87: a finite value is expected"),
    }
}

fn ln2() -> Mpfr {
    static L: OnceLock<Mpfr> = OnceLock::new();
    *L.get_or_init(|| Mpfr::from_i64(2, 128).log())
}

/// ln(1 + t) at 128 bits, for t > -1.
fn ln1p(t: F80) -> Mpfr {
    let tm = to_mp(t);
    if tm.exp < -40 {
        // below 2^-41, 1 + t does not fit 128 bits: the series to t^4 is enough
        let t2 = tm.mul(&tm);
        let t3 = t2.mul(&tm);
        let t4 = t3.mul(&tm);
        return tm.sub(&t2.div_f64(2.0)).add(&t3.div_f64(3.0)).sub(&t4.div_f64(4.0));
    }
    Mpfr::from_i64(1, 128).add(&tm).log()
}

fn check_y(y: F80, name: &str) {
    assert!(!y.is_nan() && !is_inf(y), "{name}: modelled for a finite y");
}
fn zero(neg: bool) -> F80 { if neg { neg_zero() } else { F80::ZERO } }

/// The instruction `fyl2x`, y log2(x), correctly rounded, for a finite y (glibc passes ln 2
/// and 1): a NaN x gives it back quiet, a negative x the invalid operation's NaN, as do 0 and
/// +∞ with y = 0; 0 gives ∞ with the sign opposite to y's, +∞ ∞ with y's sign, and 1 a zero
/// with y's sign.
pub fn fyl2x(x: F80, y: F80) -> F80 {
    check_y(y, "fyl2x");
    if x.is_nan() { return quiet(x); }
    if x.is_zero() { return if y.is_zero() { indefinite() } else { inf(!sign(y)) }; }
    if sign(x) { return indefinite(); }
    if is_inf(x) { return if y.is_zero() { indefinite() } else { inf(sign(y)) }; }
    let l = to_mp(x).log();
    if l.is_zero() { return zero(sign(y)); }
    if y.is_zero() { return zero(sign(y) != l.neg); }
    from_mp(&to_mp(y).mul(&l.div(&ln2())))
}

/// The instruction `fyl2xp1`, y log2(1 + x), correctly rounded, for |x| < 1 - √2/2 (the
/// range of the instruction) and a finite y: a zero x or y gives a zero with the sign of the
/// product, a NaN x its quiet form.
pub fn fyl2xp1(x: F80, y: F80) -> F80 {
    check_y(y, "fyl2xp1");
    if x.is_nan() { return quiet(x); }
    if x.is_zero() || y.is_zero() { return zero(sign(x) != sign(y)); }
    assert!(abs(x).lt(ld(0.2928932188134524)), "fyl2xp1: |x| beyond the range of the instruction");
    from_mp(&to_mp(y).mul(&ln1p(x).div(&ln2())))
}

// 2^f - 1, correctly rounded to 64 bits: fixed point with 192 fractional bits (the routine of
// fast_rlib::nmath::r452, which expl there rests on)
type Fx = [u64; 4]; // least significant limb first; the value is the integer / 2^192
fn fx_add(a: &Fx, b: &Fx) -> Fx {
    let mut r = [0u64; 4];
    let mut c = 0u128;
    for i in 0..4 { let s = a[i] as u128 + b[i] as u128 + c; r[i] = s as u64; c = s >> 64; }
    r
}
fn fx_sub(a: &Fx, b: &Fx) -> Fx {
    let mut r = [0u64; 4];
    let mut bw = 0u64;
    for i in 0..4 {
        let (d1, o1) = a[i].overflowing_sub(b[i]);
        let (d2, o2) = d1.overflowing_sub(bw);
        r[i] = d2;
        bw = (o1 || o2) as u64;
    }
    r
}
fn fx_mul(a: &Fx, b: &Fx) -> Fx {
    let mut w = [0u64; 8];
    for i in 0..4 {
        let mut c = 0u128;
        for j in 0..4 {
            let t = a[i] as u128 * b[j] as u128 + w[i + j] as u128 + c;
            w[i + j] = t as u64;
            c = t >> 64;
        }
        w[i + 4] = c as u64;
    }
    [w[3], w[4], w[5], w[6]]
}
fn fx_div_small(a: &Fx, d: u64) -> Fx {
    let mut r = [0u64; 4];
    let mut rem = 0u128;
    for i in (0..4).rev() { let cur = (rem << 64) | a[i] as u128; r[i] = (cur / d as u128) as u64; rem = cur % d as u128; }
    r
}
/// ln 2 = 0.b17217f7d1cf79abc9e3b39803f2f6af40f343267298b62d8a0d175b8baafa2b...
const LN2_FX: Fx = [0x40f343267298b62d, 0xc9e3b39803f2f6af, 0xb17217f7d1cf79ab, 0];

/// The instruction `f2xm1`, 2^f - 1, correctly rounded, for -1 <= f <= 1 (the range of the
/// instruction): a zero gives itself, a NaN its quiet form.
pub fn f2xm1(f: F80) -> F80 {
    if f.is_nan() { return quiet(f); }
    let (man, se) = f.to_x87();
    if man == 0 { return f; }
    let neg = se >> 15 == 1;
    if f.partial_cmp(ld(1.0)) == Some(std::cmp::Ordering::Equal) { return f; }
    if f.partial_cmp(ld(-1.0)) == Some(std::cmp::Ordering::Equal) { return ld(-0.5); }
    let (man, exp) = parts(f);
    let exp = exp as i32; // of the leading bit; below 0
    assert!(exp < 0, "f2xm1: |f| beyond the range of the instruction");
    // z = |f| ln 2 in fixed point (zero where f is below 2^-192: the series is then 1)
    let z: Fx = if exp < -200 { [0; 4] } else {
        let mut w = [0u64; 5];
        let mut c = 0u128;
        for i in 0..4 { let t = man as u128 * LN2_FX[i] as u128 + c; w[i] = t as u64; c = t >> 64; }
        w[4] = c as u64;
        let sh = (63 - exp) as u32;
        let (limbs, bits) = ((sh / 64) as usize, sh % 64);
        let mut r = [0u64; 4];
        for (i, v) in r.iter_mut().enumerate() {
            let lo = if i + limbs < 5 { w[i + limbs] } else { 0 };
            let hi = if i + limbs + 1 < 5 { w[i + limbs + 1] } else { 0 };
            *v = if bits == 0 { lo } else { (lo >> bits) | (hi << (64 - bits)) };
        }
        r
    };
    // S = 1 + z/2 + z^2/6 + ... (signs alternate for a negative f): (2^f - 1) = f ln2 S
    let one: Fx = [0, 0, 0, 1];
    let (mut pos, mut negs) = (one, [0u64; 4]);
    let mut term = one;
    let mut k = 1u64;
    loop {
        term = fx_div_small(&fx_mul(&term, &z), k + 1);
        if term == [0; 4] { break; }
        if neg && k % 2 == 1 { negs = fx_add(&negs, &term) } else { pos = fx_add(&pos, &term) }
        k += 1;
    }
    let s = fx_sub(&pos, &negs);
    let p = fx_mul(&LN2_FX, &s);
    let mut w = [0u64; 5];
    let mut c = 0u128;
    for i in 0..4 { let t = man as u128 * p[i] as u128 + c; w[i] = t as u64; c = t >> 64; }
    w[4] = c as u64;
    let top = (0..5).rev().find(|&i| w[i] != 0).expect("f2xm1: a product of non-zero numbers");
    let msb = 64 * top as i32 + 63 - w[top].leading_zeros() as i32;
    let bit = |q: i32| -> u64 { if q < 0 { 0 } else { (w[(q / 64) as usize] >> (q % 64)) & 1 } };
    let mut m = 0u64;
    for i in 0..64 { m = (m << 1) | bit(msb - i); }
    let mut e = msb + exp - 63 - 192;
    if bit(msb - 64) == 1 {
        m = m.wrapping_add(1);
        if m == 0 { m = 1 << 63; e += 1; }
    }
    F80::from_parts(neg, m, e)
}

/// The three instructions under the functions: correctly rounded ([`Rounded`], the functions
/// above) or the processor's own ([`native`]). The sequences of glibc below are written once,
/// over this.
trait Unit {
    fn f2xm1(f: F80) -> F80;
    fn fyl2x(x: F80, y: F80) -> F80;
    fn fyl2xp1(x: F80, y: F80) -> F80;
}

/// The instructions correctly rounded.
struct Rounded;
impl Unit for Rounded {
    fn f2xm1(f: F80) -> F80 { f2xm1(f) }
    fn fyl2x(x: F80, y: F80) -> F80 { fyl2x(x, y) }
    fn fyl2xp1(x: F80, y: F80) -> F80 { fyl2xp1(x, y) }
}

// ---------------------------------------------------------------------------------------------
// the other instructions and constants of the sources

/// `fldln2`
fn ln2_80() -> F80 { F80::from_x87(0xb172_17f7_d1cf_79ac, 0x3ffe) }
/// `fldl2e`
fn log2e_80() -> F80 { F80::from_x87(0xb8aa_3b29_5c17_f0bc, 0x3fff) }

/// `frndint` in round-to-nearest.
fn rint(x: F80) -> F80 {
    let (man, se) = x.to_x87();
    if man == 0 || se & 0x7fff == 0x7fff { return x; }
    let neg = se >> 15 == 1;
    let exp = (se & 0x7fff) as i32 - 16383;
    if exp >= 63 { return x; }
    if exp < -1 { return if neg { neg_zero() } else { F80::ZERO }; }
    let drop = (63 - exp) as u32;
    let (kept, rem, half) = if drop == 64 { (0u64, man as u128, 1u128 << 63) } else { (man >> drop, (man & ((1u64 << drop) - 1)) as u128, 1u128 << (drop - 1)) };
    let mut k = kept;
    if rem > half || (rem == half && k & 1 == 1) { k += 1; }
    if k == 0 { return if neg { neg_zero() } else { F80::ZERO }; }
    let r = F80::from_u64(k);
    if neg { r.neg() } else { r }
}

/// `roundl`: to nearest, halves away from zero.
fn roundl(x: F80) -> F80 {
    let (man, se) = x.to_x87();
    if man == 0 || se & 0x7fff == 0x7fff { return x; }
    let neg = se >> 15 == 1;
    let exp = (se & 0x7fff) as i32 - 16383;
    if exp >= 63 { return x; }
    if exp < -1 { return if neg { neg_zero() } else { F80::ZERO }; }
    let drop = (63 - exp) as u32;
    let (kept, rem, half) = if drop == 64 { (0u64, man as u128, 1u128 << 63) } else { (man >> drop, (man & ((1u64 << drop) - 1)) as u128, 1u128 << (drop - 1)) };
    let k = kept + (rem >= half) as u64;
    if k == 0 { return if neg { neg_zero() } else { F80::ZERO }; }
    let r = F80::from_u64(k);
    if neg { r.neg() } else { r }
}

/// `fscale` by an integer n: x 2^n within the range of the format.
fn scale(x: F80, n: i64) -> F80 {
    let n = n.clamp(-40000, 40000) as i32;
    x.mul_x87(F80::from_parts(false, 1 << 63, n))
}
/// `fscale` by a `long double` (truncated toward zero; finite).
fn scale80(x: F80, n: F80) -> F80 {
    let t = rint_toward_zero(n);
    if t.is_zero() { return x.mul_x87(one()); }
    if abs(t).gt(ld(40000.0)) { return scale(x, if sign(t) { -40000 } else { 40000 }); }
    scale(x, to_i64(t))
}

/// A value whose magnitude is an integer below 2^63, as an integer (`fistp`).
fn to_i64(x: F80) -> i64 {
    if x.is_zero() { return 0; }
    let (man, e) = parts(x);
    let v = (man >> (63 - e)) as i64;
    if sign(x) { -v } else { v }
}

/// Whether x (finite, |x| < 2^64) is an integer, and its integer part modulo 2^64 when it is.
fn integer(x: F80) -> Option<u64> {
    if x.is_zero() { return Some(0); }
    let (man, e) = parts(x);
    if e < 0 { return None; }
    if e >= 63 { return Some(man.checked_shl((e - 63) as u32).unwrap_or(0)); }
    let drop = (63 - e) as u32;
    if man & ((1u64 << drop) - 1) != 0 { return None; }
    Some(man >> drop)
}

// ---------------------------------------------------------------------------------------------
// the functions

/// `expl(x)`.
pub fn expl(x: F80) -> F80 { expl_on::<Rounded>(x) }
fn expl_on<U: Unit>(x: F80) -> F80 {
    if x.is_nan() { return x.add(x); }
    let (_, se) = x.to_x87();
    let neg = se >> 15 == 1;
    let e = se & 0x7fff;
    if e == 0x7fff { return if neg { F80::ZERO } else { x }; }
    let one = one();
    if e < 0x3fbc { return one.add(x); }
    let x = if e > 0x400d { let c = F80::from_x87(0x8000_0000_0000_0000, 0x400e); if neg { c.neg() } else { c } } else { x };
    let c0 = F80::from_x87(0xb8aa_0000_0000_0000, 0x3fff);
    let c1 = F80::from_x87(0xeca5_705f_c2ee_fa20, 0x3fed);
    let i = rint(log2e_80().mul(x));
    let xi = rint(x);
    let mut f = c0.mul(xi).sub(i);
    let xf = x.sub(xi);
    f = f.add(c0.mul(xf));
    f = f.add(c1.mul(x));
    let r = U::f2xm1(f).add(one);
    // fscale by the integer i
    let iv = i.to_f64();
    if iv > 20000.0 { return F80::from_f64(f64::INFINITY); }
    if iv < -20000.0 { return F80::ZERO; }
    r.mul_x87(F80::from_parts(false, 1 << 63, iv as i32))
}

/// `expm1l(x)`: e_expl.S built as `__expm1l`.
pub fn expm1l(x: F80) -> F80 { expm1l_on::<Rounded>(x) }
fn expm1l_on<U: Unit>(x: F80) -> F80 {
    let s = se(x);
    // positive and at least 128 (NaN and +∞ too): expl
    if s ^ 0x8000 >= 0xc006 { return expl_on::<U>(x); }
    if s >= 0xc006 {
        // at most -128, -∞, or a negative NaN
        return if x.is_nan() { quiet(x) } else { one().neg() };
    }
    let e = s & 0x7fff;
    if x.is_zero() || e < 0x3fbf { return x; }
    let c0 = F80::from_x87(0xb8aa_0000_0000_0000, 0x3fff);
    let c1 = F80::from_x87(0xeca5_705f_c2ee_fa20, 0x3fed);
    let i = rint(log2e_80().mul(x));
    let xi = rint(x);
    let mut f = c0.mul(xi).sub(i);
    let xf = x.sub(xi);
    f = f.add(c0.mul(xf));
    f = f.add(c1.mul(x));
    let r = U::f2xm1(f);
    let n = to_i64(i);
    let a = scale(r, n);
    let b = scale(one(), n).sub(one());
    a.add(b)
}

/// `logl(x)`, as a program calls it: glibc's wrapper (math/w_logl_compat.c with
/// sysdeps/ieee754/k_standard.c) gives -∞ for ±0 and a positive NaN for x < 0 (also -∞);
/// e_logl.S otherwise.
pub fn logl(x: F80) -> F80 { logl_on::<Rounded>(x) }
fn logl_on<U: Unit>(x: F80) -> F80 {
    if !x.is_nan() && (x.is_zero() || sign(x)) {
        return if x.is_zero() { inf(true) } else { F80::from_x87(0xC000_0000_0000_0000, 0x7fff) };
    }
    ieee754_logl_on::<U>(x)
}

/// `__ieee754_logl(x)` (e_logl.S).
fn ieee754_logl_on<U: Unit>(x: F80) -> F80 {
    if x.is_nan() { return quiet(x); }
    // at most -2: x itself, else x - 1 (also for ±∞)
    let t = if !is_inf(x) && se(x) >= 0xc000 { x } else { x.sub(one()) };
    if abs(t).gt(ld(0.29)) { return U::fyl2x(x, ln2_80()); }
    let t = if t.is_zero() { F80::ZERO } else { t };
    U::fyl2xp1(t, ln2_80())
}

/// `log1pl(x)` (s_log1pl.S).
pub fn log1pl(x: F80) -> F80 { log1pl_on::<Rounded>(x) }
fn log1pl_on<U: Unit>(x: F80) -> F80 {
    if x.is_nan() { return quiet(x); }
    let limit = F80::from_x87(0x947a_e147_ae14_7ae1, 0x3ffd); // .tfloat 0.29
    if limit.lt(abs(x)) {
        // 1 + x, unless x is positive and at least 2^65
        let y = if se(x) ^ 0x8000 >= 0xc040 { x } else { x.add(one()) };
        U::fyl2x(y, ln2_80())
    } else {
        U::fyl2xp1(x, ln2_80())
    }
}

/// A hexadecimal `long double` literal that fits 64 bits.
fn hx(s: &str) -> F80 {
    let (neg, s) = match s.strip_prefix('-') { Some(r) => (true, r), None => (false, s) };
    let s = s.strip_prefix("0x").expect("hex literal");
    let (m, p) = s.split_once('p').expect("hex literal");
    let p: i32 = p.parse().expect("hex literal");
    let (ip, fp) = m.split_once('.').unwrap_or((m, ""));
    let v = u128::from_str_radix(&format!("{ip}{fp}"), 16).expect("hex literal");
    if v == 0 { return if neg { neg_zero() } else { F80::ZERO }; }
    let top = 127 - v.leading_zeros() as i32;
    let man = if top >= 63 {
        assert!(v & ((1u128 << (top - 63)) - 1) == 0, "hex literal of more than 64 bits");
        (v >> (top - 63)) as u64
    } else { (v << (63 - top)) as u64 };
    F80::from_parts(neg, man, p - 4 * fp.len() as i32 + top)
}
/// `powl_log_table` of powl_helper.c.
const POWL_LOG_TABLE: [&str; 26] = [
    "0x4.9a58844d36e49e1p-4", "-0x1.0522624fd558f574p-68",
    "0x3.527da7915b3c6de4p-4", "0x1.7d4ef4b901b99b9ep-68",
    "0x2.22f1d044fc8f7bc8p-4", "-0x1.8e97c071a42fc388p-68",
    "0x1.08598b59e3a0688ap-4", "0x3.fd9bf503372c12fcp-72",
    "-0x0p+0", "0x0p+0",
    "-0xf.85186008b15330cp-8", "0x1.9b47488a6687672cp-72",
    "-0x1.e27076e2af2e5e9ep-4", "-0xa.87ffe1fe9e155dcp-72",
    "-0x2.bfe60e14f27a791p-4", "0x1.83bebf1bdb88a032p-68",
    "-0x3.91fef8f353443584p-4", "-0xb.b03de5ff734495cp-72",
    "-0x4.59d72aeae98380e8p-4", "0xc.e0aa3be4747dc1p-72",
    "-0x5.1862f08717b09f4p-4", "-0x2.decdeccf1cd10578p-68",
    "-0x5.ce75fdaef401a738p-4", "-0x9.314feb4fbde5aaep-72",
    "-0x6.7cc8fb2fe612fcbp-4", "0x2.5ca2642feb779f98p-68",
];
/// The fields of `GET_LDOUBLE_WORDS` with bits of the significand cleared.
fn masked(x: F80, keep: u64) -> F80 {
    let (man, se) = x.to_x87();
    F80::from_x87(man & keep, se)
}
fn acc_split(hi: F80, lo: F80, x: F80) -> (F80, F80) {
    let thi = hi.add(x);
    let tlo = hi.sub(thi).add(x).add(lo);
    let rhi = thi.add(tlo);
    (rhi, thi.sub(rhi).add(tlo))
}

/// `__powl_helper(x, y)`: x finite and non-zero, 2^-79 <= |y| <= 2^78.
fn powl_helper_on<U: Unit>(x: F80, y: F80) -> F80 {
    static TABLE: OnceLock<Vec<F80>> = OnceLock::new();
    let table = TABLE.get_or_init(|| POWL_LOG_TABLE.iter().map(|s| hx(s)).collect());
    let mut x = x;
    let mut negate = false;
    if x.lt(F80::ZERO) {
        let absy = abs(y);
        if absy.lt(ld(18446744073709551616.0)) {
            match integer(absy) {
                None => return expl_on::<U>(y.mul(ieee754_logl_on::<U>(x))),
                Some(n) => negate = n & 1 == 1,
            }
        }
        x = abs(x);
    }
    // frexpl, then the fraction to (2/3, 4/3]
    let (xm, xe) = parts(x);
    let mut x_int_exponent = (xe + 1) as i32;
    let mut x_frac = F80::from_x87(xm, 0x3ffe);
    if x_frac.le(F80::from_x87(0xaaaa_aaaa_aaaa_aaaa, 0x3ffe)) {
        x_frac = x_frac.mul(ld(2.0));
        x_int_exponent -= 1;
    }
    let k = to_i64(rint_toward_zero(ld(16.0).div(x_frac).add(ld(0.5)))) as i32;
    let (mut hi, mut lo) = (table[(2 * k - 24) as usize], table[(2 * k - 23) as usize]);
    let x_frac_low;
    if k == 16 {
        x_frac_low = F80::ZERO;
    } else {
        let full = x_frac;
        x_frac = masked(x_frac, 0xffff_ffff_ffff_ffe0);
        x_frac_low = full.sub(x_frac).div(x_frac);
        x_frac = x_frac.mul(F80::from_u64(k as u64).div(ld(16.0)));
    }
    let w = x_frac.sub(one());
    let w_hi = masked(w, 0xffff_0000_0000_0000);
    let w_lo = w.sub(w_hi);
    let mut wp = w_hi;
    (hi, lo) = acc_split(hi, lo, wp);
    wp = wp.mul(w_hi.neg());
    (hi, lo) = acc_split(hi, lo, wp.div(ld(2.0)));
    wp = wp.mul(w_hi.neg());
    (hi, lo) = acc_split(hi, lo, wp.mul(hx("0x0.5555p0")));
    (hi, lo) = acc_split(hi, lo, wp.mul(hx("0x0.5555555555555555p-16")));
    wp = wp.mul(w_hi.neg());
    (hi, lo) = acc_split(hi, lo, wp.div(ld(4.0)));
    for i in 5..=17u64 {
        wp = wp.mul(w_hi.neg());
        (hi, lo) = acc_split(hi, lo, wp.div(F80::from_u64(i)));
    }
    let log2e_hi = hx("0x1.71547652p+0");
    let log2e_lo = hx("0xb.82fe1777d0ffda1p-36");
    let hi32 = masked(hi, 0xffff_ffff_0000_0000);
    let lo64 = hi.sub(hi32).add(lo);
    let l2hi1 = hi32.mul(log2e_hi);
    let l2lo1 = lo64.mul(log2e_hi).add(hi.mul(log2e_lo));
    let mut l2hi = l2hi1.add(l2lo1);
    let mut l2lo = l2hi1.sub(l2hi).add(l2lo1);
    let log2_1p_w_lo = U::fyl2xp1(w_lo.div(one().add(w_hi)), one());
    (l2hi, l2lo) = acc_split(l2hi, l2lo, log2_1p_w_lo);
    (l2hi, l2lo) = acc_split(l2hi, l2lo, x_frac_low.mul(log2e_80()));
    let xe = if x_int_exponent < 0 { F80::from_u64((-x_int_exponent) as u64).neg() } else { F80::from_u64(x_int_exponent as u64) };
    let log2_x_hi = xe.add(l2hi);
    let log2_x_lo = xe.sub(log2_x_hi).add(l2hi).add(l2lo);
    let log2_x_hi32 = masked(log2_x_hi, 0xffff_ffff_0000_0000);
    let log2_x_lo64 = log2_x_hi.sub(log2_x_hi32).add(log2_x_lo);
    let y_hi32 = masked(y, 0xffff_ffff_0000_0000);
    let y_lo32 = y.sub(y_hi32);
    let res_hi = log2_x_hi32.mul(y_hi32);
    let res_lo = log2_x_hi32.mul(y_lo32).add(log2_x_lo64.mul(y));
    let res_int = roundl(res_hi);
    let mut res_frac = res_hi.sub(res_int).add(res_lo);
    if abs(res_int).gt(ld(16500.0)) { res_frac = F80::ZERO; }
    let mut res = U::f2xm1(res_frac).add(one());
    if negate { res = res.neg(); }
    scale80(res, res_int)
}

/// The conversion of C to an integer type, toward zero, as a value.
fn rint_toward_zero(x: F80) -> F80 {
    if x.is_zero() { return x; }
    let (man, e) = parts(x);
    if e < 0 { return F80::ZERO; }
    if e >= 63 { return x; }
    let r = F80::from_u64(man >> (63 - e));
    if sign(x) { r.neg() } else { r }
}

/// What e_powl.S makes of a finite y with |y| < 2^64 to find out whether it is an odd
/// integer: `fprem` by 2^63, then `fistpll` and `fildll`; the integer, or None where the
/// remainder is not one. Its sign is the remainder's, so y = -2^63 gives +0.
fn int_of_rem(y: F80) -> Option<i64> {
    let p63 = ld(9223372036854775808.0);
    let rem = if abs(y).lt(p63) { y } else if sign(y) { y.add(p63) } else { y.sub(p63) };
    let r = rint(rem);
    if r.partial_cmp(rem) != Some(std::cmp::Ordering::Equal) { return None; }
    Some(to_i64(r))
}

/// `powl(x, y)` (e_powl.S with powl_helper.c), for every x and y. glibc's wrapper around it
/// changes no result: it gives ±∞ and ±0 the signs e_powl.S gives them, and pow(sNaN, 0) is
/// the quiet NaN in the key (a wrapper in POSIX mode would give 1).
pub fn powl(x: F80, y: F80) -> F80 { powl_on::<Rounded>(x, y) }
fn powl_on<U: Unit>(x: F80, y: F80) -> F80 {
    let p63 = ld(9223372036854775808.0);
    let p64 = ld(18446744073709551616.0);
    let one = one();
    let quiet_bit = |v: F80| v.to_x87().0 & (1 << 62) != 0;
    // y = ±0: 1, unless x is a signalling NaN
    if y.is_zero() {
        return if x.is_nan() && !quiet_bit(x) { quiet(x) } else { one };
    }
    // y = ±∞
    if is_inf(y) {
        if x.is_nan() { return quiet(x); }
        let ax = abs(x);
        if ax.partial_cmp(one) == Some(std::cmp::Ordering::Equal) { return one; }
        return if sign(y) != ax.lt(one) { F80::ZERO } else { inf(false) };
    }
    // y a NaN: 1 for x = 1 and a quiet y
    if y.is_nan() {
        if x.partial_cmp(one) == Some(std::cmp::Ordering::Equal) && quiet_bit(y) { return one; }
        return x.add(y);
    }
    // x = ±0
    if x.is_zero() {
        let odd = sign(x) && abs(y).lt(p64) && int_of_rem(y).is_some_and(|n| n & 1 == 1);
        return if sign(y) { inf(odd) } else { zero(odd) };
    }
    // x = ±∞: for -∞ and |y| < 2^64 the sign of the integer above decides
    if is_inf(x) {
        if !sign(x) || !abs(y).lt(p64) {
            return if sign(y) { F80::ZERO } else { inf(false) };
        }
        return match int_of_rem(y) {
            None => if sign(y) { F80::ZERO } else { inf(false) },
            Some(n) if n & 1 == 1 => if n < 0 { neg_zero() } else { inf(true) },
            Some(n) => if n < 0 { F80::ZERO } else { inf(false) },
        };
    }
    if x.is_nan() { return x.add(y); }
    let ay = abs(y);
    let y = if !ay.lt(p63) {
        // a large integer: saturated to ±2^78
        let p78 = ld(2f64.powi(78));
        if ay.lt(p78) { y } else if sign(y) { p78.neg() } else { p78 }
    } else if let Some(n) = integer(ay) {
        if ay.lt(ld(4.0)) {
            // the exact algorithm for small integers
            let mut n = n;
            let mut x = if sign(y) { one.div(x) } else { x };
            let mut acc = one;
            if n & 1 == 0 { x = abs(x); }
            loop {
                if n & 1 == 1 { acc = abs(acc).mul_x87(x); }
                x = abs(x).mul_x87(x);
                n >>= 1;
                if n == 0 { break; }
            }
            return acc;
        }
        y
    } else {
        // not an integer: |y| at least 2^-79, else 2^-79 with the sign e_powl.S gives it (a
        // negative y becomes positive and a positive one negative: `jnz` on the sign there)
        let m79 = ld(2f64.powi(-79));
        if !ay.lt(m79) { y } else if sign(y) { m79 } else { m79.neg() }
    };
    powl_helper_on::<U>(x, y)
}

/// The same functions on the processor's own instructions: on x86-64 (every operating system)
/// `f2xm1`, `fyl2x` and `fyl2xp1` run on the x87 unit of the processor the program runs on,
/// and everything around them is the code of the module above, so each result is the one
/// glibc 2.31 gives on that processor: the bits of a C or C++ program that calls these
/// functions on the same machine. On other targets there is no x87 unit, and these are the
/// functions of the module above (the instructions correctly rounded).
///
/// This is the one exception to the rule that every platform gives the same bits: the result
/// depends on the processor, as glibc's does. The keys are per processor
/// (tests/v231_x87_<processor>.tsv); on a processor with a key every line is the key's, with no
/// list of differences (tests/v231_x87_native.rs).
pub mod native {
    use super::{Unit, F80};

    #[cfg(target_arch = "x86_64")]
    struct Native;
    #[cfg(target_arch = "x86_64")]
    impl Unit for Native {
        fn f2xm1(f: F80) -> F80 { unit::f2xm1(f) }
        fn fyl2x(x: F80, y: F80) -> F80 { unit::fyl2x(x, y) }
        fn fyl2xp1(x: F80, y: F80) -> F80 { unit::fyl2xp1(x, y) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    type Native = super::Rounded;

    /// The instruction `f2xm1`, 2^f - 1, of this processor (for -1 <= f <= 1).
    pub fn f2xm1(f: F80) -> F80 { Native::f2xm1(f) }
    /// The instruction `fyl2x`, y log2(x), of this processor.
    pub fn fyl2x(x: F80, y: F80) -> F80 { Native::fyl2x(x, y) }
    /// The instruction `fyl2xp1`, y log2(1 + x), of this processor (for |x| < 1 - √2/2).
    pub fn fyl2xp1(x: F80, y: F80) -> F80 { Native::fyl2xp1(x, y) }
    /// `expl(x)`.
    pub fn expl(x: F80) -> F80 { super::expl_on::<Native>(x) }
    /// `expm1l(x)`.
    pub fn expm1l(x: F80) -> F80 { super::expm1l_on::<Native>(x) }
    /// `logl(x)`, with glibc's wrapper.
    pub fn logl(x: F80) -> F80 { super::logl_on::<Native>(x) }
    /// `log1pl(x)`.
    pub fn log1pl(x: F80) -> F80 { super::log1pl_on::<Native>(x) }
    /// `powl(x, y)`.
    pub fn powl(x: F80, y: F80) -> F80 { super::powl_on::<Native>(x, y) }

    /// The three instructions on the x87 unit. Each block saves the control word, sets it to
    /// 0x037f (every exception masked, 64-bit precision, rounding to nearest: what Linux starts a
    /// process with; Windows starts at 53 bits) and restores it.
    #[cfg(target_arch = "x86_64")]
    mod unit {
        use fast_base::f80::F80;
        use std::arch::asm;

        /// An 80-bit value as the x87 unit loads and stores it (`fld`/`fstp tbyte`), padded.
        #[repr(C, align(16))]
        struct Ld([u8; 16]);
        impl Ld {
            fn of(v: F80) -> Ld { let (m, se) = v.to_x87(); let mut b = [0u8; 16]; b[..8].copy_from_slice(&m.to_le_bytes()); b[8..10].copy_from_slice(&se.to_le_bytes()); Ld(b) }
            fn get(&self) -> F80 { F80::from_x87(u64::from_le_bytes(self.0[..8].try_into().unwrap()), u16::from_le_bytes([self.0[8], self.0[9]])) }
        }
        const CW: u16 = 0x037f;

        macro_rules! x87 {
            ($($body:tt)*) => {
                asm!($($body)*,
                    out("st(0)") _, out("st(1)") _, out("st(2)") _, out("st(3)") _,
                    out("st(4)") _, out("st(5)") _, out("st(6)") _, out("st(7)") _,
                    options(nostack))
            };
        }

        pub fn f2xm1(f: F80) -> F80 {
            let (a, mut out) = (Ld::of(f), Ld([0; 16]));
            let (mut saved, cw) = (0u16, CW);
            // SAFETY: reads 10 bytes of a, writes 10 bytes of out; the x87 stack is left empty and
            // the control word as it was.
            unsafe {
                x87!(
                    "fnstcw word ptr [{sv}]",
                    "fldcw word ptr [{cw}]",
                    "fld tbyte ptr [{a}]",
                    "f2xm1",
                    "fstp tbyte ptr [{o}]",
                    "fldcw word ptr [{sv}]",
                    a = in(reg) a.0.as_ptr(),
                    o = in(reg) out.0.as_mut_ptr(),
                    sv = in(reg) &mut saved as *mut u16,
                    cw = in(reg) &cw as *const u16
                );
            }
            out.get()
        }

        /// `fyl2x` (`p1` false) or `fyl2xp1` (`p1` true): st(1) = y, st(0) = x.
        fn two(x: F80, y: F80, p1: bool) -> F80 {
            let (a, b, mut out) = (Ld::of(x), Ld::of(y), Ld([0; 16]));
            let (mut saved, cw) = (0u16, CW);
            // SAFETY: as in f2xm1; the instruction pops one of the two values loaded, fstp the other.
            unsafe {
                if p1 {
                    x87!(
                        "fnstcw word ptr [{sv}]",
                        "fldcw word ptr [{cw}]",
                        "fld tbyte ptr [{b}]",
                        "fld tbyte ptr [{a}]",
                        "fyl2xp1",
                        "fstp tbyte ptr [{o}]",
                        "fldcw word ptr [{sv}]",
                        a = in(reg) a.0.as_ptr(),
                        b = in(reg) b.0.as_ptr(),
                        o = in(reg) out.0.as_mut_ptr(),
                        sv = in(reg) &mut saved as *mut u16,
                        cw = in(reg) &cw as *const u16
                    );
                } else {
                    x87!(
                        "fnstcw word ptr [{sv}]",
                        "fldcw word ptr [{cw}]",
                        "fld tbyte ptr [{b}]",
                        "fld tbyte ptr [{a}]",
                        "fyl2x",
                        "fstp tbyte ptr [{o}]",
                        "fldcw word ptr [{sv}]",
                        a = in(reg) a.0.as_ptr(),
                        b = in(reg) b.0.as_ptr(),
                        o = in(reg) out.0.as_mut_ptr(),
                        sv = in(reg) &mut saved as *mut u16,
                        cw = in(reg) &cw as *const u16
                    );
                }
            }
            out.get()
        }
        pub fn fyl2x(x: F80, y: F80) -> F80 { two(x, y, false) }
        pub fn fyl2xp1(x: F80, y: F80) -> F80 { two(x, y, true) }
    }
}
