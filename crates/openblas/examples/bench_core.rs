// SPDX-License-Identifier: GPL-3.0-or-later
//! What the processor can do: fused multiply-adds per nanosecond with 4, 8 and 12 running
//! sums, with and without loads. A measurement for the design, not a part of the library.
#[cfg(target_arch = "x86_64")]
mod m {
    use std::arch::x86_64::*;
    use std::time::Instant;
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn run() {
        let n = 1984usize;
        let big: Vec<f32> = (0..4 * n + 64).map(|i| ((i * 7919) % 1000) as f32 / 500.0 - 1.0).collect();
        let skip = (64 - (big.as_ptr() as usize % 64)) / 4 % 16;
        let p = big.as_ptr().add(skip);
        let (x, y0, y1, y2) = (p, p.add(n), p.add(2 * n), p.add(3 * n));
        let reps = 400_000usize;
        let z = _mm256_setzero_ps();
        let mut sink = 0f32;
        macro_rules! time { ($name:expr, $fmas:expr, $body:block) => {{
            let t = Instant::now();
            for _ in 0..reps $body
            let ns = t.elapsed().as_nanos() as f64;
            println!("{:44} {:.3} ns per fused multiply-add of 8 floats", $name, ns / (reps as f64 * (n / 32) as f64 * $fmas as f64));
        }}; }
        time!("1 row, 4 sums (the chain of one row)", 4, {
            let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
            let mut k = 0; while k < n {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x.add(k)), _mm256_loadu_ps(y0.add(k)), a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x.add(k + 8)), _mm256_loadu_ps(y0.add(k + 8)), a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(x.add(k + 16)), _mm256_loadu_ps(y0.add(k + 16)), a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(x.add(k + 24)), _mm256_loadu_ps(y0.add(k + 24)), a3);
                k += 32; }
            sink += _mm256_cvtss_f32(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
        });
        time!("2 rows, 8 sums", 8, {
            let (mut a0, mut a1, mut a2, mut a3, mut b0, mut b1, mut b2, mut b3) = (z, z, z, z, z, z, z, z);
            let mut k = 0; while k < n {
                let x0 = _mm256_loadu_ps(x.add(k)); let x1 = _mm256_loadu_ps(x.add(k + 8)); let x2 = _mm256_loadu_ps(x.add(k + 16)); let x3 = _mm256_loadu_ps(x.add(k + 24));
                a0 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(y0.add(k)), a0); b0 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(y1.add(k)), b0);
                a1 = _mm256_fmadd_ps(x1, _mm256_loadu_ps(y0.add(k + 8)), a1); b1 = _mm256_fmadd_ps(x1, _mm256_loadu_ps(y1.add(k + 8)), b1);
                a2 = _mm256_fmadd_ps(x2, _mm256_loadu_ps(y0.add(k + 16)), a2); b2 = _mm256_fmadd_ps(x2, _mm256_loadu_ps(y1.add(k + 16)), b2);
                a3 = _mm256_fmadd_ps(x3, _mm256_loadu_ps(y0.add(k + 24)), a3); b3 = _mm256_fmadd_ps(x3, _mm256_loadu_ps(y1.add(k + 24)), b3);
                k += 32; }
            sink += _mm256_cvtss_f32(_mm256_add_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)), _mm256_add_ps(_mm256_add_ps(b0, b1), _mm256_add_ps(b2, b3))));
        });
        time!("3 rows, 12 sums", 12, {
            let (mut a0, mut a1, mut a2, mut a3, mut b0, mut b1, mut b2, mut b3, mut c0, mut c1, mut c2, mut c3) = (z, z, z, z, z, z, z, z, z, z, z, z);
            let mut k = 0; while k < n {
                let x0 = _mm256_loadu_ps(x.add(k));
                a0 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(y0.add(k)), a0); b0 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(y1.add(k)), b0); c0 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(y2.add(k)), c0);
                let x1 = _mm256_loadu_ps(x.add(k + 8));
                a1 = _mm256_fmadd_ps(x1, _mm256_loadu_ps(y0.add(k + 8)), a1); b1 = _mm256_fmadd_ps(x1, _mm256_loadu_ps(y1.add(k + 8)), b1); c1 = _mm256_fmadd_ps(x1, _mm256_loadu_ps(y2.add(k + 8)), c1);
                let x2 = _mm256_loadu_ps(x.add(k + 16));
                a2 = _mm256_fmadd_ps(x2, _mm256_loadu_ps(y0.add(k + 16)), a2); b2 = _mm256_fmadd_ps(x2, _mm256_loadu_ps(y1.add(k + 16)), b2); c2 = _mm256_fmadd_ps(x2, _mm256_loadu_ps(y2.add(k + 16)), c2);
                let x3 = _mm256_loadu_ps(x.add(k + 24));
                a3 = _mm256_fmadd_ps(x3, _mm256_loadu_ps(y0.add(k + 24)), a3); b3 = _mm256_fmadd_ps(x3, _mm256_loadu_ps(y1.add(k + 24)), b3); c3 = _mm256_fmadd_ps(x3, _mm256_loadu_ps(y2.add(k + 24)), c3);
                k += 32; }
            let s = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)), _mm256_add_ps(_mm256_add_ps(b0, b1), _mm256_add_ps(b2, b3)));
            sink += _mm256_cvtss_f32(_mm256_add_ps(s, _mm256_add_ps(_mm256_add_ps(c0, c1), _mm256_add_ps(c2, c3))));
        });
        time!("8 sums, no loads (what the adders can do)", 8, {
            let (mut a0, mut a1, mut a2, mut a3, mut b0, mut b1, mut b2, mut b3) = (z, z, z, z, z, z, z, z);
            let x0 = _mm256_loadu_ps(x); let v = _mm256_loadu_ps(y0);
            let mut k = 0; while k < n {
                a0 = _mm256_fmadd_ps(x0, v, a0); b0 = _mm256_fmadd_ps(x0, v, b0); a1 = _mm256_fmadd_ps(x0, v, a1); b1 = _mm256_fmadd_ps(x0, v, b1);
                a2 = _mm256_fmadd_ps(x0, v, a2); b2 = _mm256_fmadd_ps(x0, v, b2); a3 = _mm256_fmadd_ps(x0, v, a3); b3 = _mm256_fmadd_ps(x0, v, b3);
                k += 32; }
            sink += _mm256_cvtss_f32(_mm256_add_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)), _mm256_add_ps(_mm256_add_ps(b0, b1), _mm256_add_ps(b2, b3))));
        });
        time!("12 loads of 8 floats, no arithmetic", 12, {
            let mut a = _mm256_setzero_si256();
            let mut k = 0; while k < n {
                for q in 0..4 {
                    a = _mm256_xor_si256(a, _mm256_castps_si256(_mm256_loadu_ps(x.add(k + 8 * q))));
                    a = _mm256_xor_si256(a, _mm256_castps_si256(_mm256_loadu_ps(y0.add(k + 8 * q))));
                    a = _mm256_xor_si256(a, _mm256_castps_si256(_mm256_loadu_ps(y1.add(k + 8 * q))));
                }
                k += 32; }
            sink += _mm256_cvtss_f32(_mm256_castsi256_ps(a));
        });
        eprintln!("{sink}");
    }
}
fn main() {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") { unsafe { m::run() } }
}
