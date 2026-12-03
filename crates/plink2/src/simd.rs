// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The two inner loops of the LD matrix. On x86-64 they are compiled three times (AVX-512,
//! AVX2, plain) and chosen at run time, so one binary runs on any x86-64 machine and uses what
//! the CPU offers. On every other architecture there is one version, which the compiler
//! vectorises with what the target always has (NEON on arm64). They count bits: every version
//! gives the same integers.

/// The vector instructions a loop may use. Off x86-64 every level runs the same code.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Level {
    /// what every processor of the architecture has
    Baseline = 1,
    /// AVX2, FMA, BMI2 and POPCNT
    Avx2 = 2,
    /// AVX-512 (F, BW, DQ, VL), and VPOPCNTDQ where the processor has it
    Avx512 = 3,
}

impl Level {
    /// The highest level this processor runs.
    pub fn detect() -> Level {
        #[cfg(target_arch = "x86_64")]
        {
            use std::sync::atomic::{AtomicU8, Ordering};
            static LEVEL: AtomicU8 = AtomicU8::new(0);
            let mut l = LEVEL.load(Ordering::Relaxed);
            if l == 0 {
                l = 1;
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("bmi2") && is_x86_feature_detected!("popcnt") { l = 2; }
                if l == 2 && is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512dq") && is_x86_feature_detected!("avx512vl") { l = 3; }
                LEVEL.store(l, Ordering::Relaxed);
            }
            Level::from_number(l)
        }
        #[cfg(not(target_arch = "x86_64"))]
        { Level::Baseline }
    }
    /// 1, 2 or 3 (anything above 3 is 3, 0 is 1).
    pub fn from_number(n: u8) -> Level { match n { 0 | 1 => Level::Baseline, 2 => Level::Avx2, _ => Level::Avx512 } }
}

#[inline(always)]
fn count_bits3_body(lo: &mut [u8], hi: &mut [u8], both: &mut [u8], src: &[u8], m1: u8, m2: u8) {
    let m3 = m1 | m2;
    for (((l, h), b), &v) in lo.iter_mut().zip(hi.iter_mut()).zip(both.iter_mut()).zip(src.iter()) {
        *l += (v & m1 != 0) as u8; *h += (v & m2 != 0) as u8; *b += (v & m3 == m3) as u8;
    }
}

/// per byte of src: count whether bit m1 is set, bit m2 is set, and both are
#[inline]
pub(crate) fn count_bits3(level: Level, lo: &mut [u8], hi: &mut [u8], both: &mut [u8], src: &[u8], m1: u8, m2: u8) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma,bmi2,popcnt")]
        unsafe fn v512(lo: &mut [u8], hi: &mut [u8], both: &mut [u8], src: &[u8], m1: u8, m2: u8) { count_bits3_body(lo, hi, both, src, m1, m2) }
        #[target_feature(enable = "avx2,fma,bmi2,popcnt")]
        unsafe fn v2(lo: &mut [u8], hi: &mut [u8], both: &mut [u8], src: &[u8], m1: u8, m2: u8) { count_bits3_body(lo, hi, both, src, m1, m2) }
        // the caller's level never exceeds Level::detect()
        match level { Level::Avx512 => unsafe { v512(lo, hi, both, src, m1, m2) }, Level::Avx2 => unsafe { v2(lo, hi, both, src, m1, m2) }, Level::Baseline => count_bits3_body(lo, hi, both, src, m1, m2) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    { let _ = level; count_bits3_body(lo, hi, both, src, m1, m2) }
}

pub(crate) type DotFn = unsafe fn(&[u64], &[u64], &[u64], &[u64]) -> i64;

/// sum over samples of x_a * x_b from bit-planes (het, hom): c(het&het) + 2 c(het&hom | hom&het) + 4 c(hom&hom)
#[inline(always)]
fn dot_body(het_a: &[u64], hom_a: &[u64], het_b: &[u64], hom_b: &[u64]) -> i64 {
    let (mut c1, mut c2, mut c4) = (0u64, 0u64, 0u64);
    for k in 0..het_a.len() {
        c1 += (het_a[k] & het_b[k]).count_ones() as u64;
        c2 += ((het_a[k] & hom_b[k]) | (hom_a[k] & het_b[k])).count_ones() as u64;
        c4 += (hom_a[k] & hom_b[k]).count_ones() as u64;
    }
    (c1 + 2 * c2 + 4 * c4) as i64
}
unsafe fn dot_plain(a: &[u64], b: &[u64], c: &[u64], d: &[u64]) -> i64 { dot_body(a, b, c, d) }
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt,bmi2")]
unsafe fn dot_avx2(a: &[u64], b: &[u64], c: &[u64], d: &[u64]) -> i64 { dot_body(a, b, c, d) }
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
unsafe fn dot_avx512(het_a: &[u64], hom_a: &[u64], het_b: &[u64], hom_b: &[u64]) -> i64 {
    use std::arch::x86_64::*;
    let (mut a1, mut a2, mut a4) = (_mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512());
    for k in 0..het_a.len() / 8 {
        let ha = _mm512_loadu_si512(het_a.as_ptr().add(8 * k) as *const _);
        let oa = _mm512_loadu_si512(hom_a.as_ptr().add(8 * k) as *const _);
        let hb = _mm512_loadu_si512(het_b.as_ptr().add(8 * k) as *const _);
        let ob = _mm512_loadu_si512(hom_b.as_ptr().add(8 * k) as *const _);
        a1 = _mm512_add_epi64(a1, _mm512_popcnt_epi64(_mm512_and_si512(ha, hb)));
        a2 = _mm512_add_epi64(a2, _mm512_popcnt_epi64(_mm512_or_si512(_mm512_and_si512(ha, ob), _mm512_and_si512(oa, hb))));
        a4 = _mm512_add_epi64(a4, _mm512_popcnt_epi64(_mm512_and_si512(oa, ob)));
    }
    _mm512_reduce_add_epi64(_mm512_add_epi64(a1, _mm512_add_epi64(_mm512_slli_epi64(a2, 1), _mm512_slli_epi64(a4, 2))))
}

/// The dot kernel for this CPU. Plane lengths are multiples of 8 words.
#[cfg(target_arch = "x86_64")]
pub(crate) fn dot_fn(level: Level) -> DotFn {
    if level == Level::Avx512 && is_x86_feature_detected!("avx512vpopcntdq") { dot_avx512 } else if level >= Level::Avx2 { dot_avx2 } else { dot_plain }
}
#[cfg(not(target_arch = "x86_64"))]
pub(crate) fn dot_fn(_level: Level) -> DotFn { dot_plain }
