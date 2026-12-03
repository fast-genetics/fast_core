// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! `numpy.median`, `numpy.cov`, `numpy.linspace` as NumPy 2.4.3 computes them.
use crate::reduce::pairwise_sum;

/// `numpy.median(a)` of a one-dimensional array: the middle value, or the mean of the two
/// middle values; NaN if any value is NaN. (NumPy partitions instead of sorting, which gives
/// the same two values.)
pub fn median(a: &[f64]) -> f64 {
    let n = a.len();
    if n == 0 { return f64::NAN; }
    if a.iter().any(|x| x.is_nan()) { return f64::NAN; }
    let mut v = a.to_vec();
    let mid = n / 2;
    let (lo, m, _) = v.select_nth_unstable_by(mid, |x, y| x.total_cmp(y));
    let hi = *m;
    if n % 2 == 1 { return pairwise_sum(&[hi]); }                 // the mean of one value: -0 becomes 0
    let below = lo.iter().copied().fold(f64::NEG_INFINITY, |x, y| if y.total_cmp(&x).is_gt() { y } else { x });
    pairwise_sum(&[below, hi]) / 2.0
}

/// `numpy.cov(x.T, ddof=1)` for `x` of `n` rows (observations) and `p` columns (variables),
/// row-major: the p by p covariance matrix, row-major. As NumPy: the mean of each variable
/// is taken observation after observation (the array it works on is laid out by observation),
/// the deviations are multiplied and added in the same order (the reference BLAS), and the
/// sum is multiplied by `1 / (n - 1)`.
pub fn cov_of_rows(x: &[f64], n: usize, p: usize) -> Vec<f64> {
    assert_eq!(x.len(), n * p);
    let mut avg = vec![0.0f64; p];
    if n > 0 {
        avg = crate::reduce::sum_rows(x, n, p);
        for a in avg.iter_mut() { *a /= n as f64; }
    }
    let fact = n as f64 - 1.0;
    let scale = 1.0 / if fact <= 0.0 { 0.0 } else { fact };
    let mut c = vec![0.0f64; p * p];
    for a in 0..p {
        for b in a..p {
            let mut s = 0.0f64;
            for i in 0..n { s += (x[i * p + b] - avg[b]) * (x[i * p + a] - avg[a]); }
            let v = s * scale;
            c[a * p + b] = v;
            c[b * p + a] = v;
        }
    }
    c
}

/// `numpy.linspace(start, stop, num)` (with the end point): `arange(num) * step + start`
/// with `step = (stop - start) / (num - 1)`, and the last value set to `stop`.
pub fn linspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    if num == 0 { return Vec::new(); }
    if num == 1 { return vec![start]; }
    let div = (num - 1) as f64;
    let delta = stop - start;
    let step = delta / div;
    let mut y: Vec<f64> = (0..num).map(|i| i as f64).collect();
    if step == 0.0 { for v in y.iter_mut() { *v = *v / div * delta; } } else { for v in y.iter_mut() { *v *= step; } }
    for v in y.iter_mut() { *v += start; }
    y[num - 1] = stop;
    y
}
