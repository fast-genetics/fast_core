// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! Floating-point numbers of a fixed precision with correct rounding, as MPFR 4.2.1 computes
//! them with rounding to nearest, ties to even, and its default exponent range
//! (`emin = 1 - 2^30`, `emax = 2^30 - 1`): what R's package Rmpfr returns for
//! `mpfr(x, precBits)`, `+`, `-`, `*`, `/`, `exp`, `log`, comparisons and `asNumeric`.
//!
//! MPFR's results are defined by the mathematics, not by its code: every operation returns
//! the number of the given precision nearest to the exact result. So this crate does not
//! follow MPFR's algorithms; it computes the exact result (sums, products, quotients) or an
//! interval that contains it (`exp`, `log`, widened until both ends round to the same number)
//! and rounds. The answer key (`tests/mpfr_fixture.tsv`, made with Rmpfr 0.9-5 on MPFR 4.2.1)
//! checks that the two agree, bit for bit.
//!
//! A number is `(-1)^neg * mant * 2^(exp - prec)` with `2^(prec-1) <= mant < 2^prec`, so that
//! `exp` is MPFR's exponent (the value is in `[2^(exp-1), 2^exp)`). Precisions from 2 to 128
//! bits are supported.
use num_bigint::{BigInt, BigUint, Sign};
use num_integer::Integer;
use num_traits::{One, Signed, ToPrimitive, Zero};
use std::cell::RefCell;
use std::cmp::Ordering;

pub const EMAX: i64 = (1 << 30) - 1;
pub const EMIN: i64 = 1 - (1 << 30);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind { Nan, Inf, Zero, Finite }

/// A number of `prec` bits. `neg` is the sign (MPFR keeps the sign of zeros and infinities;
/// a NaN is reported with `neg` false).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mpfr { pub kind: Kind, pub neg: bool, pub mant: u128, pub exp: i64, pub prec: u32 }

/// An exact dyadic number, `m * 2^e`.
#[derive(Clone, Debug)]
struct Bf { m: BigInt, e: i64 }

impl Bf {
    fn int(v: i64) -> Bf { Bf { m: BigInt::from(v), e: 0 } }
    fn add(&self, o: &Bf) -> Bf {
        let e = self.e.min(o.e);
        Bf { m: (&self.m << ((self.e - e) as usize)) + (&o.m << ((o.e - e) as usize)), e }
    }
    fn neg(&self) -> Bf { Bf { m: -&self.m, e: self.e } }
    fn sub(&self, o: &Bf) -> Bf { self.add(&o.neg()) }
    fn mul(&self, o: &Bf) -> Bf { Bf { m: &self.m * &o.m, e: self.e + o.e } }
    fn shl(&self, k: i64) -> Bf { Bf { m: self.m.clone(), e: self.e + k } }
    fn is_neg(&self) -> bool { self.m.is_negative() }
    fn cmp(&self, o: &Bf) -> Ordering { self.sub(o).m.cmp(&BigInt::zero()) }
    /// Cut to at most `w` significant bits, towards minus infinity (`up` false) or plus infinity.
    fn cut(&self, w: u64, up: bool) -> Bf {
        let bits = self.m.bits();
        if bits <= w { return self.clone(); }
        let k = (bits - w) as usize;
        let mut m: BigInt = &self.m >> k;                      // floor for either sign (arithmetic shift)
        if up && (&m << k) != self.m { m += 1; }
        Bf { m, e: self.e + k as i64 }
    }
    /// The quotient cut to about `w` bits, towards minus or plus infinity. `o` is not zero.
    fn div(&self, o: &Bf, w: u64, up: bool) -> Bf {
        let shift = (w + o.m.bits()).saturating_sub(self.m.bits()) as usize + 2;
        let (q, r) = (&self.m << shift).div_mod_floor(&o.m);     // floor division, remainder has the sign of the divisor
        let q = if up && !r.is_zero() { q + 1 } else { q };
        Bf { m: q, e: self.e - o.e - shift as i64 }
    }
}

/// An interval of dyadic numbers that contains the value being computed.
#[derive(Clone, Debug)]
struct Iv { lo: Bf, hi: Bf }
impl Iv {
    fn exact(b: Bf) -> Iv { Iv { lo: b.clone(), hi: b } }
    fn cut(&self, w: u64) -> Iv { Iv { lo: self.lo.cut(w, false), hi: self.hi.cut(w, true) } }
    fn add(&self, o: &Iv, w: u64) -> Iv { Iv { lo: self.lo.add(&o.lo), hi: self.hi.add(&o.hi) }.cut(w) }
    fn sub(&self, o: &Iv, w: u64) -> Iv { Iv { lo: self.lo.sub(&o.hi), hi: self.hi.sub(&o.lo) }.cut(w) }
    fn mul(&self, o: &Iv, w: u64) -> Iv {
        let p = [self.lo.mul(&o.lo), self.lo.mul(&o.hi), self.hi.mul(&o.lo), self.hi.mul(&o.hi)];
        let (mut lo, mut hi) = (p[0].clone(), p[0].clone());
        for x in &p[1..] { if x.cmp(&lo) == Ordering::Less { lo = x.clone(); } if x.cmp(&hi) == Ordering::Greater { hi = x.clone(); } }
        Iv { lo, hi }.cut(w)
    }
    /// Division by an interval of positive numbers.
    fn div_pos(&self, o: &Iv, w: u64) -> Iv {
        let lo = if self.lo.is_neg() { self.lo.div(&o.lo, w, false) } else { self.lo.div(&o.hi, w, false) };
        let hi = if self.hi.is_neg() { self.hi.div(&o.hi, w, true) } else { self.hi.div(&o.lo, w, true) };
        Iv { lo, hi }
    }
    fn mul_int(&self, k: i64, w: u64) -> Iv { self.mul(&Iv::exact(Bf::int(k)), w) }
    fn div_int(&self, k: i64, w: u64) -> Iv { self.div_pos(&Iv::exact(Bf::int(k)), w) }
    fn shl(&self, k: i64) -> Iv { Iv { lo: self.lo.shl(k), hi: self.hi.shl(k) } }
    /// The largest absolute value, as an upper bound cut to a few bits.
    fn abs_hi(&self) -> Bf { let (a, b) = (if self.lo.is_neg() { self.lo.neg() } else { self.lo.clone() }, if self.hi.is_neg() { self.hi.neg() } else { self.hi.clone() }); if a.cmp(&b) == Ordering::Greater { a } else { b } }
}

/// atanh(t) for an interval inside (-1/2, 1/2): the series t + t^3/3 + t^5/5 + ..., with the
/// rest of the series added to the interval.
fn atanh(t: &Iv, w: u64) -> Iv {
    let t2 = t.mul(t, w);
    let (mut sum, mut pow) = (t.clone(), t.clone());
    let mut k = 1i64;
    loop {
        pow = pow.mul(&t2, w); k += 2;
        let term = pow.div_int(k, w);
        sum = sum.add(&term, w);
        // the terms decrease by a factor below 1/4: the rest is below a third of the last term
        let a = term.abs_hi();
        if a.m.is_zero() || (a.m.bits() as i64 + a.e) < sum_exp(&sum) - w as i64 - 4 {
            let rest = Iv { lo: a.neg(), hi: a };
            return sum.add(&rest, w + 8);
        }
    }
}
fn sum_exp(s: &Iv) -> i64 { let a = s.abs_hi(); if a.m.is_zero() { i64::MIN / 2 } else { a.m.bits() as i64 + a.e } }
thread_local! { static LN2: RefCell<Vec<(u64, Iv)>> = const { RefCell::new(Vec::new()) }; }
/// ln 2 = 2 atanh(1/3), kept for the working precisions that were asked for.
fn ln2(w: u64) -> Iv {
    LN2.with(|c| {
        if let Some((_, v)) = c.borrow().iter().find(|(k, _)| *k == w) { return v.clone(); }
        let v = atanh(&Iv::exact(Bf::int(1)).div_int(3, w + 8), w + 8).shl(1);
        c.borrow_mut().push((w, v.clone()));
        v
    })
}

/// exp of an interval of small numbers (|r| below 1): the series of exp(r / 2^s), squared s times.
fn exp_small(r: &Iv, w: u64) -> Iv {
    let s = 16i64;
    let x = r.shl(-s);
    let one = Iv::exact(Bf::int(1));
    let (mut sum, mut term) = (one.clone(), one.clone());
    let mut k = 0i64;
    loop {
        k += 1;
        term = term.mul(&x, w).div_int(k, w);
        sum = sum.add(&term, w);
        let a = term.abs_hi();
        // |x| < 2^-16: the rest of the series is below the last term
        if a.m.is_zero() || (a.m.bits() as i64 + a.e) < -(w as i64) - 4 {
            sum = sum.add(&Iv { lo: a.neg(), hi: a }, w + 8);
            break;
        }
    }
    for _ in 0..s { sum = sum.mul(&sum, w); }
    sum
}

/// The number of `prec` bits nearest to an exact dyadic value (ties to even), before the
/// exponent range is applied: sign, mantissa, MPFR's exponent. `None` for zero.
fn round_bf(b: &Bf, prec: u32) -> Option<(bool, u128, i64)> {
    if b.m.is_zero() { return None; }
    let neg = b.m.is_negative();
    let a: BigUint = b.m.magnitude().clone();
    let bits = a.bits() as i64;
    let p = prec as i64;
    let (mant, exp) = if bits <= p { (a << ((p - bits) as usize), b.e + bits) } else {
        let k = (bits - p) as usize;
        let q: BigUint = &a >> k;
        let rem = &a - (&q << k);
        let half = BigUint::one() << (k - 1);
        let up = match rem.cmp(&half) { Ordering::Greater => true, Ordering::Less => false, Ordering::Equal => q.is_odd() };
        let q = if up { q + 1u32 } else { q };
        if q.bits() as i64 > p { (q >> 1usize, b.e + bits + 1) } else { (q, b.e + bits) }
    };
    Some((neg, mant.to_u128().unwrap(), exp))
}

impl Mpfr {
    pub fn nan(prec: u32) -> Mpfr { Mpfr { kind: Kind::Nan, neg: false, mant: 0, exp: 0, prec } }
    pub fn inf(neg: bool, prec: u32) -> Mpfr { Mpfr { kind: Kind::Inf, neg, mant: 0, exp: 0, prec } }
    pub fn zero(neg: bool, prec: u32) -> Mpfr { Mpfr { kind: Kind::Zero, neg, mant: 0, exp: 0, prec } }
    pub fn is_nan(&self) -> bool { self.kind == Kind::Nan }
    pub fn is_zero(&self) -> bool { self.kind == Kind::Zero }
    pub fn is_inf(&self) -> bool { self.kind == Kind::Inf }

    /// `mpfr(x, prec)`: exact for a precision of 53 bits or more, rounded otherwise.
    pub fn from_f64(x: f64, prec: u32) -> Mpfr {
        assert!((2..=128).contains(&prec), "precision {prec}");
        if x.is_nan() { return Mpfr::nan(prec); }
        if x.is_infinite() { return Mpfr::inf(x < 0.0, prec); }
        if x == 0.0 { return Mpfr::zero(x.is_sign_negative(), prec); }
        Mpfr::finish(&f64_bf(x), prec, false)
    }
    pub fn from_i64(v: i64, prec: u32) -> Mpfr { if v == 0 { Mpfr::zero(false, prec) } else { Mpfr::finish(&Bf::int(v), prec, false) } }

    fn bf(&self) -> Bf {
        let m = BigInt::from_biguint(if self.neg { Sign::Minus } else { Sign::Plus }, BigUint::from(self.mant));
        Bf { m, e: self.exp - self.prec as i64 }
    }
    /// Round an exact value and apply the exponent range. `zero_neg` is the sign of an exact zero.
    fn finish(b: &Bf, prec: u32, zero_neg: bool) -> Mpfr {
        match round_bf(b, prec) {
            None => Mpfr::zero(zero_neg, prec),
            Some((neg, mant, exp)) => {
                if exp > EMAX { return Mpfr::inf(neg, prec); }
                if exp < EMIN {
                    // underflow, rounding to nearest: zero if the exact value is at most half of the
                    // smallest number, 2^(EMIN-1); the smallest number otherwise
                    let half_min = Bf { m: BigInt::one(), e: EMIN - 2 };
                    let abs = if b.is_neg() { b.neg() } else { b.clone() };
                    return if abs.cmp(&half_min) != Ordering::Greater { Mpfr::zero(neg, prec) } else { Mpfr { kind: Kind::Finite, neg, mant: 1u128 << (prec - 1), exp: EMIN, prec } };
                }
                Mpfr { kind: Kind::Finite, neg, mant, exp, prec }
            }
        }
    }

    /// `x + y`, to the larger of the two precisions.
    pub fn add(&self, o: &Mpfr) -> Mpfr {
        let prec = self.prec.max(o.prec);
        match (self.kind, o.kind) {
            (Kind::Nan, _) | (_, Kind::Nan) => Mpfr::nan(prec),
            (Kind::Inf, Kind::Inf) => if self.neg == o.neg { Mpfr::inf(self.neg, prec) } else { Mpfr::nan(prec) },
            (Kind::Inf, _) => Mpfr::inf(self.neg, prec),
            (_, Kind::Inf) => Mpfr::inf(o.neg, prec),
            (Kind::Zero, Kind::Zero) => Mpfr::zero(self.neg && o.neg, prec),
            (Kind::Zero, _) => Mpfr::finish(&o.bf(), prec, false),
            (_, Kind::Zero) => Mpfr::finish(&self.bf(), prec, false),
            _ => {
                // far apart: the small one only decides the direction of rounding, so a number of
                // the same sign well below the last place of the large one stands in for it
                let gap = prec as i64 + 6;
                let (a, b) = if self.exp >= o.exp { (self, o) } else { (o, self) };
                if a.exp - b.exp > gap + b.prec as i64 {
                    let tiny = Bf { m: BigInt::from(if b.neg { -1 } else { 1 }), e: a.exp - a.prec.max(prec) as i64 - gap };
                    return Mpfr::finish(&a.bf().add(&tiny), prec, false);
                }
                Mpfr::finish(&self.bf().add(&o.bf()), prec, false)
            }
        }
    }
    pub fn neg(&self) -> Mpfr { let mut r = *self; if r.kind != Kind::Nan { r.neg = !r.neg; } r }
    pub fn sub(&self, o: &Mpfr) -> Mpfr { self.add(&o.neg()) }
    pub fn mul(&self, o: &Mpfr) -> Mpfr {
        let prec = self.prec.max(o.prec);
        let neg = self.neg != o.neg;
        match (self.kind, o.kind) {
            (Kind::Nan, _) | (_, Kind::Nan) => Mpfr::nan(prec),
            (Kind::Inf, Kind::Zero) | (Kind::Zero, Kind::Inf) => Mpfr::nan(prec),
            (Kind::Inf, _) | (_, Kind::Inf) => Mpfr::inf(neg, prec),
            (Kind::Zero, _) | (_, Kind::Zero) => Mpfr::zero(neg, prec),
            _ => Mpfr::finish(&self.bf().mul(&o.bf()), prec, neg),
        }
    }
    pub fn div(&self, o: &Mpfr) -> Mpfr {
        let prec = self.prec.max(o.prec);
        let neg = self.neg != o.neg;
        match (self.kind, o.kind) {
            (Kind::Nan, _) | (_, Kind::Nan) => Mpfr::nan(prec),
            (Kind::Inf, Kind::Inf) | (Kind::Zero, Kind::Zero) => Mpfr::nan(prec),
            (Kind::Inf, _) | (_, Kind::Zero) => Mpfr::inf(neg, prec),
            (Kind::Zero, _) | (_, Kind::Inf) => Mpfr::zero(neg, prec),
            _ => {
                // the quotient with enough bits that the sticky bit decides the rounding
                let (a, b) = (self.bf(), o.bf());
                let shift = prec as usize + 4 + b.m.bits() as usize;
                let (q, r) = (a.m.magnitude() << shift).div_rem(b.m.magnitude());
                let q = (q << 1usize) + if r.is_zero() { 0u32 } else { 1u32 };
                let m = BigInt::from_biguint(if neg { Sign::Minus } else { Sign::Plus }, q);
                Mpfr::finish(&Bf { m, e: a.e - b.e - shift as i64 - 1 }, prec, neg)
            }
        }
    }
    /// The operations of Rmpfr between a number and a double: the double is taken exactly and
    /// the result has the precision of the number.
    pub fn add_f64(&self, d: f64) -> Mpfr { self.with_f64(d, |a, b| a.add(b)) }
    pub fn sub_f64(&self, d: f64) -> Mpfr { self.with_f64(d, |a, b| a.sub(b)) }
    pub fn mul_f64(&self, d: f64) -> Mpfr { self.with_f64(d, |a, b| a.mul(b)) }
    pub fn div_f64(&self, d: f64) -> Mpfr { self.with_f64(d, |a, b| a.div(b)) }
    /// `d / x`.
    pub fn f64_div(d: f64, x: &Mpfr) -> Mpfr { assert!(x.prec >= 64); Mpfr::exact_f64(d).div(x) }
    /// Rmpfr hands a double that is a whole number to MPFR as an integer, so -0 arrives as 0.
    fn exact_f64(d: f64) -> Mpfr { Mpfr::from_f64(if d == 0.0 { 0.0 } else { d }, 64) }
    fn with_f64(&self, d: f64, f: impl Fn(&Mpfr, &Mpfr) -> Mpfr) -> Mpfr {
        // a double has 53 significant bits: at a precision of 64 bits it is exact, and the result
        // of an operation takes the larger precision, which must be this number's
        assert!(self.prec >= 64, "operations with a double need a precision of 64 bits or more");
        f(self, &Mpfr::exact_f64(d))
    }

    /// Compare as MPFR does; `None` if one of the two is NaN (R's NA).
    pub fn partial_cmp(&self, o: &Mpfr) -> Option<Ordering> {
        if self.is_nan() || o.is_nan() { return None; }
        let rank = |x: &Mpfr| -> i32 { match x.kind { Kind::Inf => if x.neg { -2 } else { 2 }, Kind::Zero => 0, _ => if x.neg { -1 } else { 1 } } };
        let (a, b) = (rank(self), rank(o));
        if a != b || a.abs() != 1 { return Some(a.cmp(&b)); }
        let mag = self.exp.cmp(&o.exp).then_with(|| {
            // same exponent: compare the mantissas at a common precision
            let p = self.prec.max(o.prec);
            (BigUint::from(self.mant) << (p - self.prec) as usize).cmp(&(BigUint::from(o.mant) << (p - o.prec) as usize))
        });
        Some(if a > 0 { mag } else { mag.reverse() })
    }
    pub fn cmp_f64(&self, d: f64) -> Option<Ordering> { self.partial_cmp(&Mpfr::exact_f64(d)) }
    pub fn lt(&self, o: &Mpfr) -> Option<bool> { self.partial_cmp(o).map(|c| c == Ordering::Less) }

    /// `asNumeric(x)`: the double nearest to the number (ties to even), with the overflow and
    /// the subnormal numbers of IEEE arithmetic.
    pub fn to_f64(&self) -> f64 {
        match self.kind {
            Kind::Nan => f64::NAN,
            Kind::Inf => if self.neg { f64::NEG_INFINITY } else { f64::INFINITY },
            Kind::Zero => if self.neg { -0.0 } else { 0.0 },
            Kind::Finite => {
                let sign = if self.neg { -1.0 } else { 1.0 };
                if self.exp > 1024 { return sign * f64::INFINITY; }
                if self.exp < -1080 { return sign * 0.0; }
                // the number of bits a double has for a value in [2^(exp-1), 2^exp)
                let bits = (53i64.min(self.exp + 1074)).max(0) as u32;
                if bits == 0 {
                    // below the smallest subnormal: half of it or less rounds to zero (ties to even)
                    let tiny = Bf { m: BigInt::one(), e: -1075 };
                    let abs = Bf { m: BigInt::from(self.mant), e: self.exp - self.prec as i64 };
                    return if abs.cmp(&tiny) == Ordering::Greater { sign * f64::from_bits(1) } else { sign * 0.0 };
                }
                let (_, mant, exp) = round_bf(&Bf { m: BigInt::from(self.mant), e: self.exp - self.prec as i64 }, bits).unwrap();
                if exp > 1024 { return sign * f64::INFINITY; }
                // mant has `bits` bits and the value is mant * 2^(exp - bits)
                sign * (mant as f64) * pow2(exp - bits as i64)
            }
        }
    }

    /// `exp(x)`.
    pub fn exp(&self) -> Mpfr { self.exp_from(40) }
    /// `exp(x)` with a first working precision of `guard` bits beyond the result's. The result
    /// does not depend on it; a small value makes the widening loop run, which the tests use.
    pub fn exp_from(&self, guard: u64) -> Mpfr {
        let prec = self.prec;
        match self.kind {
            Kind::Nan => return Mpfr::nan(prec),
            Kind::Inf => return if self.neg { Mpfr::zero(false, prec) } else { Mpfr::inf(false, prec) },
            Kind::Zero => return Mpfr::from_i64(1, prec),
            Kind::Finite => {}
        }
        // beyond the exponent range whatever the digits: |x| above 2^30 (ln 2 is below 1)
        if self.exp > 31 { return if self.neg { Mpfr::zero(false, prec) } else { Mpfr::inf(false, prec) }; }
        let x = self.bf();
        let xf = self.to_f64();
        let n = (xf / std::f64::consts::LN_2).round() as i64;
        let mut w = prec as u64 + guard;
        loop {
            // r = x - n ln 2, with ln 2 known to w + 40 bits beyond the size of n
            let l2 = ln2(w + 72);
            let r = Iv::exact(x.clone()).sub(&l2.mul_int(n, w + 72), w + 72);
            let e = exp_small(&r, w + 24).shl(n);
            if let Some(v) = same_rounding(&e, prec) { return v; }
            w += 64;
        }
    }
    /// `log(x)`.
    pub fn log(&self) -> Mpfr { self.log_from(40) }
    /// `log(x)` with a first working precision of `guard` bits beyond the result's (see `exp_from`).
    pub fn log_from(&self, guard: u64) -> Mpfr {
        let prec = self.prec;
        match self.kind {
            Kind::Nan => return Mpfr::nan(prec),
            Kind::Zero => return Mpfr::inf(true, prec),
            Kind::Inf => return if self.neg { Mpfr::nan(prec) } else { Mpfr::inf(false, prec) },
            Kind::Finite => {}
        }
        if self.neg { return Mpfr::nan(prec); }
        if self.mant == 1u128 << (prec - 1) && self.exp == 1 { return Mpfr::zero(false, prec); }      // log(1) = +0
        // x = m * 2^k with m in [3/4, 3/2): log x = k ln 2 + 2 atanh((m - 1) / (m + 1))
        let top = self.mant >> (prec - 2);                                  // the two leading bits: 10 or 11
        let k = if top == 3 { self.exp } else { self.exp - 1 };
        let m = Bf { m: BigInt::from(self.mant), e: self.exp - self.prec as i64 - k };
        let one = Bf::int(1);
        let mut w = prec as u64 + guard;
        loop {
            let t = Iv::exact(m.sub(&one)).div_pos(&Iv::exact(m.add(&one)), w + 16);
            let lm = atanh(&t, w + 16).shl(1);
            let v = if k == 0 { lm } else { lm.add(&ln2(w + 80).mul_int(k, w + 80), w + 80) };
            if let Some(v) = same_rounding(&v, prec) { return v; }
            w += 64;
        }
    }
}

/// If both ends of the interval round to the same number, that number.
fn same_rounding(v: &Iv, prec: u32) -> Option<Mpfr> {
    if v.lo.m.is_zero() || v.hi.m.is_zero() || v.lo.is_neg() != v.hi.is_neg() { return None; }
    let (a, b) = (round_bf(&v.lo, prec)?, round_bf(&v.hi, prec)?);
    if a != b { return None; }
    // the exponent range is applied to an end of the interval; the two ends agree on it except
    // within one unit of the last place of the bounds of the range
    let (x, y) = (Mpfr::finish(&v.lo, prec, false), Mpfr::finish(&v.hi, prec, false));
    if x == y { Some(x) } else { None }
}
fn f64_bf(x: f64) -> Bf {
    let bits = x.to_bits();
    let (neg, e, frac) = (bits >> 63 == 1, ((bits >> 52) & 0x7ff) as i64, bits & ((1u64 << 52) - 1));
    let (m, e) = if e == 0 { (frac, -1074) } else { (frac | (1u64 << 52), e - 1075) };
    let m = BigInt::from(m);
    Bf { m: if neg { -m } else { m }, e }
}
fn pow2(e: i64) -> f64 {
    // 2^e for e in [-1074, 1023]
    if e >= -1022 { f64::from_bits(((e + 1023) as u64) << 52) } else { f64::from_bits(1u64 << (e + 1074)) }
}
