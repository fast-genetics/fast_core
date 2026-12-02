// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The 80-bit extended precision of x86 (`long double`), in integer arithmetic. R accumulates
//! sums, means, variances and covariances in `long double` and rounds to double at the end.
//! Reproducing that needs arithmetic with a 64-bit mantissa, rounded to nearest even after
//! every operation as the x87 unit does; written portably, it gives the same bits on every
//! platform. Not reproduced: the extended format's own subnormals and overflow (beyond
//! 2^±16382), which sums of doubles cannot reach.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind { Zero, Finite, Inf, Nan }

/// A value sign × man × 2^(exp − 63), with the top bit of `man` set when finite.
#[derive(Clone, Copy, Debug)]
pub struct F80 { kind: Kind, neg: bool, exp: i32, man: u64 }

fn finish(neg: bool, wide: u128, sticky: bool, exp_bit0: i32) -> F80 {
    if wide == 0 { return F80 { kind: Kind::Zero, neg, exp: 0, man: 0 }; }
    let mut p = 127 - wide.leading_zeros() as i32;
    let man;
    if p > 63 {
        let shift = (p - 63) as u32;
        let rem = wide & ((1u128 << shift) - 1);
        let half = 1u128 << (shift - 1);
        let mut m = (wide >> shift) as u64;
        if rem > half || (rem == half && (sticky || m & 1 == 1)) {
            m = m.wrapping_add(1);
            if m == 0 { m = 1 << 63; p += 1; }
        }
        man = m;
    } else {
        man = (wide << (63 - p) as u32) as u64;
    }
    F80 { kind: Kind::Finite, neg, exp: exp_bit0 + p, man }
}

impl F80 {
    pub const ZERO: F80 = F80 { kind: Kind::Zero, neg: false, exp: 0, man: 0 };
    const NAN: F80 = F80 { kind: Kind::Nan, neg: true, exp: 0, man: 1 << 51 };
    fn inf(neg: bool) -> F80 { F80 { kind: Kind::Inf, neg, exp: 0, man: 0 } }

    /// The finite value `man * 2^(exp - 63)`, for a significand with its leading bit set: a
    /// long double from its two fields (`exp` is the exponent of the leading bit).
    pub fn from_parts(neg: bool, man: u64, exp: i32) -> F80 {
        assert!(man >> 63 == 1, "F80::from_parts: the leading bit of the significand must be set");
        F80 { kind: Kind::Finite, neg, exp, man }
    }

    pub fn from_f64(x: f64) -> F80 {
        let bits = x.to_bits();
        let neg = bits >> 63 == 1;
        let e = ((bits >> 52) & 0x7FF) as i32;
        let m = bits & 0x000F_FFFF_FFFF_FFFF;
        if e == 0x7FF { return if m == 0 { F80::inf(neg) } else { F80 { kind: Kind::Nan, neg, exp: 0, man: m } }; }
        if e == 0 {
            if m == 0 { return F80 { kind: Kind::Zero, neg, exp: 0, man: 0 }; }
            return finish(neg, m as u128, false, -1074);
        }
        F80 { kind: Kind::Finite, neg, exp: e - 1023, man: (m | (1 << 52)) << 11 }
    }

    /// Rounded to double, to nearest even (the second rounding of a `long double` result).
    /// A NaN that came from a double keeps its payload, so R's NA stays NA.
    pub fn to_f64(self) -> f64 {
        let sign = (self.neg as u64) << 63;
        match self.kind {
            Kind::Zero => f64::from_bits(sign),
            Kind::Inf => f64::from_bits(sign | 0x7FF0_0000_0000_0000),
            Kind::Nan => f64::from_bits(sign | 0x7FF8_0000_0000_0000 | self.man),
            Kind::Finite => {
                if self.exp > 1023 { return f64::from_bits(sign | 0x7FF0_0000_0000_0000); }
                // bits to drop: 11 for a normal double, more for a subnormal one
                let drop = if self.exp >= -1022 { 11 } else { 11 + (-1022 - self.exp) };
                if drop > 64 { return f64::from_bits(sign); }
                let (kept, rem, half) = if drop == 64 { (0u64, self.man as u128, 1u128 << 63) }
                    else { (self.man >> drop, (self.man & ((1u64 << drop) - 1)) as u128, 1u128 << (drop - 1)) };
                let mut m = kept;
                if rem > half || (rem == half && m & 1 == 1) { m += 1; }
                if self.exp >= -1022 {
                    let mut e = (self.exp + 1023) as u64;
                    if m == 1 << 53 { m >>= 1; e += 1; }
                    if e >= 0x7FF { return f64::from_bits(sign | 0x7FF0_0000_0000_0000); }
                    f64::from_bits(sign | (e << 52) | (m & 0x000F_FFFF_FFFF_FFFF))
                } else {
                    f64::from_bits(sign | m)      // a carry into bit 52 is the smallest normal number
                }
            }
        }
    }

    pub fn neg(self) -> F80 { F80 { neg: !self.neg, ..self } }

    /// The NaN an operation returns when at least one operand is a NaN, by the rules of the
    /// x87 unit. A signalling NaN (R's NA is one: its quiet bit is clear) comes back quiet with
    /// its payload. Of a quiet and a signalling NaN the quiet one is returned, of two of the
    /// same kind the one with the larger significand, and of two with the same significand the
    /// positive one (so the negative default NaN of Inf - Inf, met by R's NaN, gives R's). This
    /// is why `sum(c(NaN, NA))` is NaN
    /// and `sum(c(NA, NaN))` is NA in R on this platform.
    fn nan_of(a: F80, b: F80) -> F80 {
        const QUIET: u64 = 1 << 51;
        let quiet = |x: F80| F80 { man: x.man | QUIET, ..x };
        match (a.kind == Kind::Nan, b.kind == Kind::Nan) {
            (true, false) => quiet(a),
            (false, true) => quiet(b),
            _ => {
                let (qa, qb) = (a.man & QUIET != 0, b.man & QUIET != 0);
                let (ma, mb) = (a.man | QUIET, b.man | QUIET);
                if qa != qb { if qa { a } else { b } }
                else if ma != mb { if ma > mb { quiet(a) } else { quiet(b) } }
                // the same significand: the x87 unit returns the positive one (checked on the
                // unit itself, crates/base/tests/ld.rs)
                else if a.neg && !b.neg { quiet(b) } else { quiet(a) }
            }
        }
    }

    /// Comparison as C compares two `long double`: None when either is a NaN; the two zeros
    /// are equal.
    pub fn partial_cmp(self, b: F80) -> Option<std::cmp::Ordering> {
        use std::cmp::Ordering::*;
        let a = self;
        if a.kind == Kind::Nan || b.kind == Kind::Nan { return None; }
        // the sign of a value: -1, 0, 1
        let sg = |x: F80| if x.kind == Kind::Zero { 0 } else if x.neg { -1 } else { 1 };
        let (sa, sb) = (sg(a), sg(b));
        if sa != sb { return Some(sa.cmp(&sb)); }
        if sa == 0 { return Some(Equal); }
        // same sign, neither zero: compare the magnitudes
        let mag = match (a.kind, b.kind) {
            (Kind::Inf, Kind::Inf) => Equal,
            (Kind::Inf, _) => Greater,
            (_, Kind::Inf) => Less,
            _ => (a.exp, a.man).cmp(&(b.exp, b.man)),
        };
        Some(if sa > 0 { mag } else { mag.reverse() })
    }
    pub fn gt(self, b: F80) -> bool { self.partial_cmp(b) == Some(std::cmp::Ordering::Greater) }
    pub fn lt(self, b: F80) -> bool { self.partial_cmp(b) == Some(std::cmp::Ordering::Less) }
    pub fn ge(self, b: F80) -> bool { matches!(self.partial_cmp(b), Some(std::cmp::Ordering::Greater | std::cmp::Ordering::Equal)) }
    pub fn le(self, b: F80) -> bool { matches!(self.partial_cmp(b), Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)) }
    pub fn is_zero(self) -> bool { self.kind == Kind::Zero }
    pub fn is_nan(self) -> bool { self.kind == Kind::Nan }

    pub fn add(self, b: F80) -> F80 {
        let a = self;
        match (a.kind, b.kind) {
            (Kind::Nan, _) | (_, Kind::Nan) => return F80::nan_of(a, b),
            (Kind::Inf, Kind::Inf) => return if a.neg == b.neg { a } else { F80::NAN },
            (Kind::Inf, _) => return a,
            (_, Kind::Inf) => return b,
            (Kind::Zero, Kind::Zero) => return F80 { neg: a.neg && b.neg, ..a },
            (Kind::Zero, _) => return b,
            (_, Kind::Zero) => return a,
            _ => {}
        }
        let (hi, lo) = if a.exp > b.exp || (a.exp == b.exp && a.man >= b.man) { (a, b) } else { (b, a) };
        let d = (hi.exp - lo.exp) as u32;
        let h = (hi.man as u128) << 63;
        let l0 = (lo.man as u128) << 63;
        let l = if d == 0 { l0 } else if d >= 127 { 1 } else { (l0 >> d) | ((l0 & ((1u128 << d) - 1) != 0) as u128) };
        if hi.neg == lo.neg { finish(hi.neg, h + l, false, hi.exp - 126) }
        else if h == l { F80::ZERO }
        else { finish(hi.neg, h - l, false, hi.exp - 126) }
    }
    pub fn sub(self, b: F80) -> F80 { self.add(b.neg()) }

    pub fn mul(self, b: F80) -> F80 {
        let a = self; let neg = a.neg != b.neg;
        match (a.kind, b.kind) {
            (Kind::Nan, _) | (_, Kind::Nan) => return F80::nan_of(a, b),
            (Kind::Inf, Kind::Zero) | (Kind::Zero, Kind::Inf) => return F80::NAN,
            (Kind::Inf, _) | (_, Kind::Inf) => return F80::inf(neg),
            (Kind::Zero, _) | (_, Kind::Zero) => return F80 { kind: Kind::Zero, neg, exp: 0, man: 0 },
            _ => {}
        }
        finish(neg, a.man as u128 * b.man as u128, false, a.exp + b.exp - 126)
    }

    pub fn div(self, b: F80) -> F80 {
        let a = self; let neg = a.neg != b.neg;
        match (a.kind, b.kind) {
            (Kind::Nan, _) | (_, Kind::Nan) => return F80::nan_of(a, b),
            (Kind::Inf, Kind::Inf) | (Kind::Zero, Kind::Zero) => return F80::NAN,
            (Kind::Inf, _) | (_, Kind::Zero) => return F80::inf(neg),
            (Kind::Zero, _) | (_, Kind::Inf) => return F80 { kind: Kind::Zero, neg, exp: 0, man: 0 },
            _ => {}
        }
        // 127 bits of quotient: (a.man << 64) / b.man has 64 or 65 bits; one more step of 62 bits
        let n = (a.man as u128) << 64;
        let q1 = n / b.man as u128; let r1 = n % b.man as u128;
        let n2 = r1 << 62;
        let q2 = n2 / b.man as u128; let r2 = n2 % b.man as u128;
        finish(neg, (q1 << 62) | q2, r2 != 0, a.exp - b.exp - 126)
    }

    pub fn sqrt(self) -> F80 {
        match self.kind {
            Kind::Nan => return F80::nan_of(self, self),
            Kind::Zero => return self,
            Kind::Inf => return if self.neg { F80::NAN } else { self },
            Kind::Finite => if self.neg { return F80::NAN },
        }
        // value = man × 2^(exp−63); make the exponent of bit 0 even, then an integer square root of 126 or 127 bits
        let e0 = self.exp - 63;
        let (wide, e) = if e0 & 1 == 0 { ((self.man as u128) << 62, e0 - 62) } else { ((self.man as u128) << 63, e0 - 63) };
        let mut r: u128 = 0; let mut bit: u128 = 1 << 126; let mut n = wide;
        while bit > n { bit >>= 2; }
        while bit != 0 {
            if n >= r + bit { n -= r + bit; r = (r >> 1) + bit; } else { r >>= 1; }
            bit >>= 2;
        }
        // r = floor(sqrt(wide)), n = wide − r². One more bit: (r + 1/2)² <= wide  ⇔  n > r.
        let extra = (n > r) as u128;
        let t = (r << 1) | extra;                       // the root in units of 1/2
        if t >> 64 != 0 { return finish(false, t, true, e / 2 - 1); }   // 65 bits: the last is the rounding bit, and a root is never a tie
        // 64 bits only (wide below 2^126): one further bit decides the rounding. (t + 1/2)² <= 4 wide  ⇔  4 wide − t² > t.
        let rem = (wide << 2) - t * t;
        let bit = (rem > t) as u128;
        finish(false, (t << 1) | bit, bit == 1 || rem != 0, e / 2 - 2)
    }

    /// An unsigned integer, exactly (64 bits fit the significand): C's `(long double)u`.
    pub fn from_u64(v: u64) -> F80 {
        if v == 0 { return F80::ZERO; }
        finish(false, v as u128, false, 0)
    }

    /// The value of an x87 register image: the 64-bit significand with its explicit integer
    /// bit, and the sign with the 15-bit exponent (biased by 16383). For constants that a C
    /// compiler stores as `long double` (data.table's powers of ten). A NaN keeps the top 52
    /// bits of its fraction as the payload a double would carry.
    pub fn from_x87(man: u64, sign_exp: u16) -> F80 {
        let neg = sign_exp >> 15 == 1;
        let e = (sign_exp & 0x7fff) as i32;
        if e == 0x7fff {
            return if man << 1 == 0 { F80::inf(neg) } else { F80 { kind: Kind::Nan, neg, exp: 0, man: (man >> 11) & 0x000F_FFFF_FFFF_FFFF } };
        }
        if man == 0 { return F80 { kind: Kind::Zero, neg, exp: 0, man: 0 }; }
        // a normal number has the integer bit set; a denormal is man × 2^(1 − 16383 − 63)
        if e == 0 || man >> 63 == 0 { return finish(neg, man as u128, false, (if e == 0 { 1 } else { e }) - 16383 - 63); }
        F80 { kind: Kind::Finite, neg, exp: e - 16383, man }
    }

    /// The x87 register image of this value (the inverse of `from_x87`): the significand with
    /// its integer bit, and the sign with the biased exponent. A NaN carries its double payload
    /// in the top 52 bits of the fraction, as the x87 unit loads a double NaN.
    pub fn to_x87(self) -> (u64, u16) {
        let sign = (self.neg as u16) << 15;
        match self.kind {
            Kind::Zero => (0, sign),
            Kind::Inf => (1 << 63, sign | 0x7fff),
            Kind::Nan => ((1 << 63) | (self.man << 11), sign | 0x7fff),
            Kind::Finite => {
                let biased = self.exp + 16383;
                if biased >= 1 { (self.man, sign | biased as u16) } else { (self.man >> (1 - biased) as u32, sign) }
            }
        }
    }

    /// `a * b` as the x87 unit computes it, within the range of the 80-bit format: a result
    /// above it is infinite, one below 2^-16382 is rounded once, from the exact product, to the
    /// format's denormals (multiples of 2^-16445) or to zero. `mul` leaves the exponent
    /// unbounded, which sums of doubles never need; a long product of doubles (R's `prod`) can
    /// leave the range.
    pub fn mul_x87(self, b: F80) -> F80 {
        let a = self;
        if a.kind != Kind::Finite || b.kind != Kind::Finite { return a.mul(b); }
        let neg = a.neg != b.neg;
        let wide = a.man as u128 * b.man as u128;
        let bit0 = a.exp + b.exp - 126;
        let top = bit0 + (127 - wide.leading_zeros() as i32);
        if top >= -16382 {
            let r = finish(neg, wide, false, bit0);
            return if r.exp > 16383 { F80::inf(neg) } else { r };
        }
        // denormal: keep the bits at or above 2^-16445, round to nearest even
        let drop = -16445 - bit0;
        if drop >= 128 { return F80 { kind: Kind::Zero, neg, exp: 0, man: 0 }; }
        let (kept, rem, half) = if drop <= 0 { (wide << (-drop) as u32, 0u128, 1u128) }
            else { (wide >> drop as u32, wide & ((1u128 << drop) - 1), 1u128 << (drop - 1)) };
        let mut k = kept;
        if drop > 0 && (rem > half || (rem == half && k & 1 == 1)) { k += 1; }
        if k == 0 { return F80 { kind: Kind::Zero, neg, exp: 0, man: 0 }; }
        finish(neg, k, false, -16445)
    }
}

impl From<f64> for F80 { fn from(x: f64) -> F80 { F80::from_f64(x) } }
