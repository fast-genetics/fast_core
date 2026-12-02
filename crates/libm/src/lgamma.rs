// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! lgamma: glibc 2.39 sysdeps/ieee754/dbl-64/e_lgamma_r.c (from Sun's fdlibm), for x >= 0 and
//! for |x| < 2^-70. glibc has no FMA variant of this file: it is built without fusion on
//! x86-64, so nothing is fused here; its calls of `__ieee754_log` reach the FMA variant of log.
//! Negative arguments beyond 2^-70 (`__lgamma_neg`, `sin_pi`) are not ported: R's `lbeta`, the
//! only caller, never passes one.
use crate::log::log;
use crate::quiet;

macro_rules! c { ($($n:ident = $v:expr),* $(,)?) => { $(const $n: f64 = f64::from_bits($v);)* } }
c!(TC = 0x3ff762d86356be3f, TF = 0xbfbf19b9bcc38a42, TT = 0xbc50c7caa48a971f,
   A0 = 0x3fb3c467e37db0c8, A1 = 0x3fd4a34cc4a60fad, A2 = 0x3fb13e001a5562a7, A3 = 0x3f951322ac92547b, A4 = 0x3f7e404fb68fefe8, A5 = 0x3f67add8ccb7926b,
   A6 = 0x3f538a94116f3f5d, A7 = 0x3f40b6c689b99c00, A8 = 0x3f2cf2eced10e54d, A9 = 0x3f1c5088987dfb07, A10 = 0x3efa7074428cfa52, A11 = 0x3f07858e90a45837,
   T0 = 0x3fdef72bc8ee38a2, T1 = 0xbfc2e4278dc6c509, T2 = 0x3fb08b4294d5419b, T3 = 0xbfa0c9a8df35b713, T4 = 0x3f9266e7970af9ec, T5 = 0xbf851f9fba91ec6a,
   T6 = 0x3f78fce0e370e344, T7 = 0xbf6e2effb3e914d7, T8 = 0x3f6282d32e15c915, T9 = 0xbf56fe8ebf2d1af1, T10 = 0x3f4cdf0cef61a8e9, T11 = 0xbf41a6109c73e0ec,
   T12 = 0x3f34af6d6c0ebbf7, T13 = 0xbf347f24ecc38c38, T14 = 0x3f35fd3ee8c2d3f4,
   U0 = 0xbfb3c467e37db0c8, U1 = 0x3fe4401e8b005dff, U2 = 0x3ff7475cd119bd6f, U3 = 0x3fef497644ea8450, U4 = 0x3fcd4eaef6010924, U5 = 0x3f8b678bbf2bab09,
   V1 = 0x4003a5d7c2bd619c, V2 = 0x40010725a42b18f5, V3 = 0x3fe89dfbe45050af, V4 = 0x3fbaae55d6537c88, V5 = 0x3f6a5abb57d0cf61,
   S0 = 0xbfb3c467e37db0c8, S1 = 0x3fcb848b36e20878, S2 = 0x3fd4d98f4f139f59, S3 = 0x3fc2bb9cbee5f2f7, S4 = 0x3f9b481c7e939961, S5 = 0x3f5e26b67368f239, S6 = 0x3f00bfecdd17e945,
   R1 = 0x3ff645a762c4ab74, R2 = 0x3fe71a1893d3dcdc, R3 = 0x3fc601edccfbdf27, R4 = 0x3f9317ea742ed475, R5 = 0x3f497ddaca41a95b, R6 = 0x3edebaf7a5b38140,
   W0 = 0x3fdacfe390c97d69, W1 = 0x3fb555555555553b, W2 = 0xbf66c16c16b02e5c, W3 = 0x3f4a019f98cf38b6, W4 = 0xbf4380cb8c0fe741, W5 = 0x3f4b67ba4cdad5d1, W6 = 0xbf5ab89d0b9e43e4);

/// log|Γ(x)| for x >= 0, for |x| < 2^-70, and for ±inf and NaN.
///
/// # Panics
/// On a negative x of magnitude at least 2^-70, which is not ported.
#[inline(always)]
pub fn lgamma(x: f64) -> f64 {
    let hx = (x.to_bits() >> 32) as u32 as i32;
    let lx = x.to_bits() as u32;
    let ix = hx & 0x7fff_ffff;
    if ix >= 0x7ff0_0000 { return if x.is_nan() { quiet(x) } else { x * x }; }
    if ix as u32 | lx == 0 { return 1.0 / x.abs(); }
    if ix < 0x3b90_0000 { return if hx < 0 { -log(-x) } else { -log(x) }; }
    assert!(hx >= 0, "fast_libm::lgamma: negative arguments are not ported");
    let r;
    if ((ix - 0x3ff0_0000) as u32 | lx) == 0 || ((ix - 0x4000_0000) as u32 | lx) == 0 {
        r = 0.0;
    } else if ix < 0x4000_0000 {
        let (mut rr, y, i);
        if ix <= 0x3fec_cccc {
            rr = -log(x);
            if ix >= 0x3fe7_6944 { y = 1.0 - x; i = 0; } else if ix >= 0x3fcd_a661 { y = x - (TC - 1.0); i = 1; } else { y = x; i = 2; }
        } else {
            rr = 0.0;
            if ix >= 0x3ffb_b4c3 { y = 2.0 - x; i = 0; } else if ix >= 0x3ff3_b4c4 { y = x - TC; i = 1; } else { y = x - 1.0; i = 2; }
        }
        match i {
            0 => {
                let z = y * y;
                let p1 = A0 + z * (A2 + z * (A4 + z * (A6 + z * (A8 + z * A10))));
                let p2 = z * (A1 + z * (A3 + z * (A5 + z * (A7 + z * (A9 + z * A11)))));
                let p = y * p1 + p2;
                rr += p - 0.5 * y;
            }
            1 => {
                let z = y * y;
                let w = z * y;
                let p1 = T0 + w * (T3 + w * (T6 + w * (T9 + w * T12)));
                let p2 = T1 + w * (T4 + w * (T7 + w * (T10 + w * T13)));
                let p3 = T2 + w * (T5 + w * (T8 + w * (T11 + w * T14)));
                let p = z * p1 - (TT - w * (p2 + y * p3));
                rr += TF + p;
            }
            _ => {
                let p1 = y * (U0 + y * (U1 + y * (U2 + y * (U3 + y * (U4 + y * U5)))));
                let p2 = 1.0 + y * (V1 + y * (V2 + y * (V3 + y * (V4 + y * V5))));
                rr += -0.5 * y + p1 / p2;
            }
        }
        r = rr;
    } else if ix < 0x4020_0000 {
        let i = x as i32;
        let y = x - i as f64;
        let p = y * (S0 + y * (S1 + y * (S2 + y * (S3 + y * (S4 + y * (S5 + y * S6))))));
        let q = 1.0 + y * (R1 + y * (R2 + y * (R3 + y * (R4 + y * (R5 + y * R6)))));
        let mut rr = 0.5 * y + p / q;
        let mut z = 1.0;
        if i >= 7 { z *= y + 6.0; }
        if i >= 6 { z *= y + 5.0; }
        if i >= 5 { z *= y + 4.0; }
        if i >= 4 { z *= y + 3.0; }
        if i >= 3 { z *= y + 2.0; rr += log(z); }
        r = rr;
    } else if ix < 0x4390_0000 {
        let t = log(x);
        let z = 1.0 / x;
        let y = z * z;
        let w = W0 + z * (W1 + y * (W2 + y * (W3 + y * (W4 + y * (W5 + y * W6)))));
        r = (x - 0.5) * (t - 1.0) + w;
    } else {
        r = x * (log(x) - 1.0);
    }
    r
}
