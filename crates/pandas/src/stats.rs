// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The statistics of pandas 2.3.3 on float64 and int64 data, bit for bit, as they are computed
//! without bottleneck (`pandas/core/nanops.py` on NumPy's paths).
//!
//! What pandas does, found by reading `nanops.py` and by experiment (answer key
//! `tests/fixtures/stats_gen.py`):
//!
//! * Missing values (NaN; not infinities) are skipped by replacing them with 0 and adding the
//!   whole array, so the place of each NaN changes the order of the pairwise sum
//!   (`fast_numpy::reduce::pairwise_by`). `mean` divides that sum by the count of the values
//!   that are not NaN; `var` (ddof = 1) takes the deviations `(mean - x)^2`, with 0 for NaN,
//!   and adds them the same way.
//! * `median` and `quantile` drop NaN first; `quantile(q)` is `numpy.percentile` of
//!   `q * 100` (which divides by 100 again) with linear interpolation.
//! * A frame keeps its columns of one dtype in one 2-D block, and the sums of
//!   `DataFrame.sum(axis=0)` and `sum(axis=1)` follow the memory layout of that block: see
//!   [`Layout`]. `DataFrame.var()` always copies the block first, so every column is added
//!   pairwise, as `Series.var()`.
//! * `DataFrame.corr()` is `nancorr` of `pandas/_libs/algos.pyx`: Welford's running means
//!   over the rows where both columns are finite, `cov / sqrt(ssx * ssy)`.
//! * `sort_values` puts NaN last in their order and sorts the other values with NumPy's
//!   `argsort(kind='quicksort')`, which on the pinned original (x86-64 with AVX2) is
//!   x86-simd-sort's vectorised quicksort: equal values come out in the order of its sorting
//!   networks, emulated here lane by lane ([`argsort`]).
use fast_numpy::reduce::pairwise_by;

// ---------------------------------------------------------------- Series of float64

/// `Series.count()`: the values that are not NaN.
pub fn count(x: &[f64]) -> usize { x.iter().filter(|v| !v.is_nan()).count() }

/// `Series.sum()`: NaN taken as 0 in place, the whole array added pairwise. 0 when every
/// value is NaN or there is none.
pub fn sum(x: &[f64]) -> f64 { pairwise_by(x.len(), &|i| if x[i].is_nan() { 0.0 } else { x[i] }) }

/// `Series.mean()`: [`sum`] divided by [`count`]; NaN when nothing is left.
pub fn mean(x: &[f64]) -> f64 {
    let c = count(x);
    if c == 0 { return f64::NAN; }
    sum(x) / c as f64
}

/// `Series.var(ddof=ddof)`: two passes, NaN when there are `ddof` values or fewer.
pub fn var_ddof(x: &[f64], ddof: usize) -> f64 {
    let c = count(x) as f64;
    if c <= ddof as f64 { return f64::NAN; }
    let d = c - ddof as f64;
    let avg = sum(x) / c;
    let s = pairwise_by(x.len(), &|i| if x[i].is_nan() { 0.0 } else { let e = avg - x[i]; e * e });
    s / d
}

/// `Series.var()` (ddof = 1).
pub fn var(x: &[f64]) -> f64 { var_ddof(x, 1) }

/// `Series.std()` (ddof = 1): the square root of [`var`].
pub fn std(x: &[f64]) -> f64 { var(x).sqrt() }

/// `Series.min()`: NaN when every value is NaN. Of equal values (0 and -0) the later is
/// taken, as NumPy does for two values (longer runs of mixed zeros are not in the key).
pub fn min(x: &[f64]) -> f64 { extreme(x, |v, cur| v <= cur) }

/// `Series.max()`: NaN when every value is NaN.
pub fn max(x: &[f64]) -> f64 { extreme(x, |v, cur| v >= cur) }

fn extreme(x: &[f64], better: impl Fn(f64, f64) -> bool) -> f64 {
    let mut it = x.iter().copied().filter(|v| !v.is_nan());
    let Some(mut cur) = it.next() else { return f64::NAN };
    for v in it { if better(v, cur) { cur = v; } }
    cur
}

fn finite_part(x: &[f64]) -> Vec<f64> { x.iter().copied().filter(|v| !v.is_nan()).collect() }

/// `Series.median()`: `numpy.median` of the values that are not NaN; NaN if there is none.
pub fn median(x: &[f64]) -> f64 { fast_numpy::stats::median(&finite_part(x)) }

/// `Series.quantile(q)` (linear interpolation); NaN if every value is NaN.
pub fn quantile(x: &[f64], q: f64) -> f64 {
    let mut v = finite_part(x);
    if v.is_empty() { return f64::NAN; }
    v.sort_by(|a, b| a.total_cmp(b));
    quantile_sorted(&v, q)
}

/// `numpy.percentile(v, q * 100)` with `v` sorted, without NaN (method 'linear').
fn quantile_sorted(v: &[f64], q: f64) -> f64 {
    let n = v.len();
    let q = (q * 100.0) / 100.0;                          // pandas multiplies, NumPy divides
    let virt = (n - 1) as f64 * q;
    // the neighbouring indexes; past the end NumPy sets both to -1 (the last value), and the
    // weight is computed from that -1
    let (prev, next, prev_f) = if virt >= (n - 1) as f64 { (n - 1, n - 1, -1.0) } else if virt < 0.0 { (0, 0, 0.0) } else {
        let p = virt.floor();
        (p as usize, p as usize + 1, p)
    };
    lerp(v[prev], v[next], virt - prev_f)
}

/// NumPy's `_lerp`: `a + (b - a) * t`, or `b - (b - a) * (1 - t)` where `t >= 0.5`.
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    let diff = b - a;
    if t >= 0.5 { b - diff * (1.0 - t) } else { a + diff * t }
}

/// `Series.describe()` of a float Series: count, mean, std, min, 25%, 50%, 75%, max.
pub fn describe(x: &[f64]) -> [f64; 8] {
    let mut v = finite_part(x);
    v.sort_by(|a, b| a.total_cmp(b));
    let qs = if v.is_empty() { [f64::NAN; 3] } else { [quantile_sorted(&v, 0.25), quantile_sorted(&v, 0.5), quantile_sorted(&v, 0.75)] };
    [count(x) as f64, mean(x), std(x), min(x), qs[0], qs[1], qs[2], max(x)]
}

/// The row labels of [`describe`] and [`describe_int`].
pub const DESCRIBE_INDEX: [&str; 8] = ["count", "mean", "std", "min", "25%", "50%", "75%", "max"];

// ---------------------------------------------------------------- Series of int64

/// `Series.sum()` of int64: wrapping, as NumPy.
pub fn sum_int(x: &[i64]) -> i64 { x.iter().fold(0i64, |a, &b| a.wrapping_add(b)) }

/// The sum of int64 values as float64 (`values.sum(dtype=float64)`): NumPy casts in buffers
/// of 8192 values, adds each buffer pairwise and the buffers one after the other.
fn sum_int_as_float(x: &[i64]) -> f64 {
    let mut s = 0.0f64;
    for chunk in x.chunks(8192) { s += pairwise_by(chunk.len(), &|i| chunk[i] as f64); }
    s
}

/// `Series.mean()` of int64.
pub fn mean_int(x: &[i64]) -> f64 {
    if x.is_empty() { return f64::NAN; }
    sum_int_as_float(x) / x.len() as f64
}

fn as_float(x: &[i64]) -> Vec<f64> { x.iter().map(|&v| v as f64).collect() }

/// `Series.var()` of int64: the values are made float64 first.
pub fn var_int(x: &[i64]) -> f64 { var(&as_float(x)) }

/// `Series.std()` of int64.
pub fn std_int(x: &[i64]) -> f64 { var_int(x).sqrt() }

/// `Series.median()` of int64.
pub fn median_int(x: &[i64]) -> f64 { median(&as_float(x)) }

/// `Series.quantile(q)` of int64 (exact for values below 2^53).
pub fn quantile_int(x: &[i64], q: f64) -> f64 { quantile(&as_float(x), q) }

/// `Series.describe()` of an int64 Series (its result is float64).
pub fn describe_int(x: &[i64]) -> [f64; 8] {
    if x.is_empty() { return [0.0, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN]; }
    let f = as_float(x);
    let d = describe(&f);
    [x.len() as f64, mean_int(x), d[2], *x.iter().min().unwrap() as f64, d[4], d[5], d[6], *x.iter().max().unwrap() as f64]
}

// ---------------------------------------------------------------- frames

/// How the float block of a frame lies in memory, which decides the order of its sums.
///
/// * `Rows`: the frame was made from a C-ordered (row-major) 2-D NumPy array,
///   `pd.DataFrame(array, columns=...)`: pandas keeps the array (transposed) without a copy, so
///   the values of one row are next to each other.
/// * `Columns`: each column is contiguous: frames made from a dict of arrays, by `read_csv`,
///   by `pd.concat`, or from a Fortran-ordered array.
///
/// A sum along contiguous values is pairwise; a sum across them is taken element after
/// element, from the first. If the block has a NaN anywhere, pandas copies it (C order) to put
/// zeros in their place, and the sums of `sum(axis=0)` are pairwise whatever the layout; the
/// same for `sum(axis=1)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout { Rows, Columns }

fn has_nan(cols: &[Vec<f64>]) -> bool { cols.iter().any(|c| c.iter().any(|v| v.is_nan())) }

fn sequential(n: usize, at: &dyn Fn(usize) -> f64) -> f64 {
    if n == 1 { return pairwise_by(1, at); }            // one value is a contiguous run
    let mut s = at(0);
    for i in 1..n { s += at(i); }
    s
}

/// `DataFrame.sum(axis=0)` of float columns (given column by column, all the same length):
/// one sum per column.
pub fn frame_sum_axis0(cols: &[Vec<f64>], layout: Layout) -> Vec<f64> {
    // one column is one contiguous run whatever the layout
    let pairwise = layout == Layout::Columns || cols.len() == 1 || has_nan(cols);
    cols.iter().map(|c| {
        let at = |i: usize| if c[i].is_nan() { 0.0 } else { c[i] };
        if pairwise || c.len() == 0 { pairwise_by(c.len(), &at) } else { sequential(c.len(), &at) }
    }).collect()
}

/// `DataFrame.sum(axis=1)` of float columns: one sum per row, across the columns in order.
pub fn frame_sum_axis1(cols: &[Vec<f64>], layout: Layout) -> Vec<f64> {
    let n = cols.first().map_or(0, |c| c.len());
    let k = cols.len();
    let pairwise = layout == Layout::Rows || n == 1 || has_nan(cols);
    (0..n).map(|r| {
        let at = |j: usize| { let v = cols[j][r]; if v.is_nan() { 0.0 } else { v } };
        if pairwise || k == 0 { pairwise_by(k, &at) } else { sequential(k, &at) }
    }).collect()
}

/// `DataFrame.var()` of float columns: [`var`] of each column (pandas copies the block, so the
/// layout does not matter).
pub fn frame_var(cols: &[Vec<f64>]) -> Vec<f64> { cols.iter().map(|c| var(c)).collect() }

/// `DataFrame.sum(axis=0)` of int64 columns (exact, wrapping).
pub fn frame_sum_int_axis0(cols: &[Vec<i64>]) -> Vec<i64> { cols.iter().map(|c| sum_int(c)).collect() }

/// `DataFrame.sum(axis=1)` of int64 columns.
pub fn frame_sum_int_axis1(cols: &[Vec<i64>]) -> Vec<i64> {
    let n = cols.first().map_or(0, |c| c.len());
    (0..n).map(|r| cols.iter().fold(0i64, |a, c| a.wrapping_add(c[r]))).collect()
}

/// `DataFrame.corr()` (Pearson) of float columns: the k by k matrix, row-major. A pair is
/// taken over the rows where both values are finite; NaN where a column has no variance
/// there, or no such row.
pub fn corr(cols: &[Vec<f64>]) -> Vec<f64> {
    let k = cols.len();
    let n = cols.first().map_or(0, |c| c.len());
    let mut out = vec![f64::NAN; k * k];
    for xi in 0..k {
        for yi in 0..=xi {
            let (cx, cy) = (&cols[xi], &cols[yi]);
            let (mut nobs, mut ssqdmx, mut ssqdmy, mut covxy, mut meanx, mut meany) = (0i64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for i in 0..n {
                let (vx, vy) = (cx[i], cy[i]);
                if vx.is_finite() && vy.is_finite() {
                    nobs += 1;
                    let dx = vx - meanx;
                    let dy = vy - meany;
                    let f = 1.0 / nobs as f64;
                    meanx += f * dx;
                    meany += f * dy;
                    ssqdmx += (vx - meanx) * dx;
                    ssqdmy += (vy - meany) * dy;
                    covxy += (vx - meanx) * dy;
                }
            }
            let r = if nobs < 1 { f64::NAN } else {
                let divisor = (ssqdmx * ssqdmy).sqrt();
                if divisor != 0.0 { covxy / divisor } else { f64::NAN }
            };
            out[xi * k + yi] = r;
            out[yi * k + xi] = r;
        }
    }
    out
}

// ---------------------------------------------------------------- order

/// The order of the rows after `DataFrame.sort_values(by=col)` (ascending, `na_position='last'`,
/// `kind='quicksort'`): positions into `x`. The NaN come last, in their order.
pub fn sort_order(x: &[f64]) -> Vec<usize> {
    let idx: Vec<usize> = (0..x.len()).filter(|&i| !x[i].is_nan()).collect();
    let vals: Vec<f64> = idx.iter().map(|&i| x[i]).collect();
    let mut out: Vec<usize> = crate::stats::argsort(&vals).into_iter().map(|j| idx[j]).collect();
    out.extend((0..x.len()).filter(|&i| x[i].is_nan()));
    out
}

/// `numpy.argsort(v, kind='quicksort')` of float64 values without NaN, as NumPy 2.4.3 does it on
/// an x86-64 processor with AVX2 (the pinned original): x86-simd-sort's `avx2_argsort`
/// (`numpy/_core/src/npysort/x86-simd-sort/src/xss-common-argsort.h`), emulated lane by lane
/// so that equal values come out in the same order on every platform. It is not stable: the
/// order of equal values is the one of its sorting networks and partitions. An array already
/// in order is left as it is. (Infinite values are not handled: the networks pad with +inf.)
pub fn argsort(v: &[f64]) -> Vec<usize> {
    let n = v.len();
    let mut arg: Vec<usize> = (0..n).collect();
    if n <= 1 { return arg; }
    if v.windows(2).all(|w| !(w[1] < w[0])) { return arg; }    // std::is_sorted: unchanged
    let lg = (usize::BITS - 1 - n.leading_zeros()) as i64;      // (size_t)log2(n)
    xss::argsort_(v, &mut arg, 0, n - 1, 2 * lg);
    arg
}

/// The emulation of x86-simd-sort's 64-bit argsort on AVX2 (4 lanes) and of libstdc++'s
/// `std::sort`, to which it falls back.
mod xss {
    type K = [f64; 4];
    type I = [usize; 4];
    const PAD: usize = usize::MAX;

    // _mm256_min_pd / _mm256_max_pd: the second operand unless the first is smaller (larger)
    fn vmin(x: K, y: K) -> K { std::array::from_fn(|i| if x[i] < y[i] { x[i] } else { y[i] }) }
    fn vmax(x: K, y: K) -> K { std::array::from_fn(|i| if x[i] > y[i] { x[i] } else { y[i] }) }
    fn perm<T: Copy>(x: [T; 4], p: [usize; 4]) -> [T; 4] { std::array::from_fn(|i| x[p[i]]) }
    const SWAP2: [usize; 4] = [1, 0, 3, 2];
    const SWAP4: [usize; 4] = [2, 3, 0, 1];
    const REV4: [usize; 4] = [3, 2, 1, 0];

    /// cmp_merge with indexes: lanes in `mask` take the max, the others the min; an index
    /// follows its key where the key of the result equals the first key.
    fn cmp_merge(in1: K, in2: K, idx1: &mut I, idx2: I, mask: u8) -> K {
        let (mn, mx) = (vmin(in2, in1), vmax(in2, in1));
        let tmp: K = std::array::from_fn(|i| if mask >> i & 1 == 1 { mx[i] } else { mn[i] });
        *idx1 = std::array::from_fn(|i| if tmp[i] == in1[i] { idx1[i] } else { idx2[i] });
        tmp
    }

    fn sort_reg(k: &mut K, x: &mut I) {
        *k = cmp_merge(*k, perm(*k, SWAP2), x, perm(*x, SWAP2), 0xA);
        *k = cmp_merge(*k, perm(*k, REV4), x, perm(*x, REV4), 0xC);
        *k = cmp_merge(*k, perm(*k, SWAP2), x, perm(*x, SWAP2), 0xA);
    }

    fn bitonic_merge_reg(k: &mut K, x: &mut I) {
        *k = cmp_merge(*k, perm(*k, SWAP4), x, perm(*x, SWAP4), 0xC);
        *k = cmp_merge(*k, perm(*k, SWAP2), x, perm(*x, SWAP2), 0xA);
    }

    fn coex(keys: &mut [K], idx: &mut [I], a: usize, b: usize) {
        let (k1, k2) = (keys[a], keys[b]);
        let (t1, t2) = (vmin(k1, k2), vmax(k1, k2));
        let (i1, i2) = (idx[a], idx[b]);
        idx[a] = std::array::from_fn(|l| if t1[l] == k1[l] { i1[l] } else { i2[l] });
        idx[b] = std::array::from_fn(|l| if t1[l] == k1[l] { i2[l] } else { i1[l] });
        keys[a] = t1;
        keys[b] = t2;
    }

    fn reverse_at(keys: &mut [K], idx: &mut [I], a: usize) { keys[a] = perm(keys[a], REV4); idx[a] = perm(idx[a], REV4); }

    fn bitonic_merge_n_vec(keys: &mut [K], idx: &mut [I]) {
        let m = keys.len();
        for i in 0..m / 2 {
            reverse_at(keys, idx, m - i - 1);
            coex(keys, idx, i, m - i - 1);
            reverse_at(keys, idx, m - i - 1);
        }
        let mut num = m / 2;
        while num >= 2 {
            for j in (0..m).step_by(num) { for i in 0..num / 2 { coex(keys, idx, i + j, i + j + num / 2); } }
            num /= 2;
        }
        for i in 0..m { bitonic_merge_reg(&mut keys[i], &mut idx[i]); }
    }

    /// argsort_n<..., 256>: sorts `arg` (at most 256 positions) by the values they point to.
    fn argsort_n(v: &[f64], arg: &mut [usize]) {
        let n = arg.len();
        let mut nv = 64usize;
        while nv > 1 && n * 2 <= nv * 4 { nv /= 2; }
        let mut keys = vec![[f64::INFINITY; 4]; nv];
        let mut idx = vec![[PAD; 4]; nv];
        for i in 0..nv { for l in 0..4 { let p = i * 4 + l; if p < n { idx[i][l] = arg[p]; keys[i][l] = v[arg[p]]; } } }
        for i in 0..nv { sort_reg(&mut keys[i], &mut idx[i]); }
        let mut per = 2;
        while per <= nv {
            for i in 0..nv / per { bitonic_merge_n_vec(&mut keys[i * per..(i + 1) * per], &mut idx[i * per..(i + 1) * per]); }
            per *= 2;
        }
        for p in 0..n { arg[p] = idx[p / 4][p % 4]; }
    }

    fn get_pivot(v: &[f64], arg: &[usize], left: usize, right: usize) -> f64 {
        if right - left >= 4 {
            let size = (right - left) / 4;
            let mut s = [v[arg[left + size]], v[arg[left + 2 * size]], v[arg[left + 3 * size]], v[arg[left + 4 * size]]];
            s.sort_by(|a, b| a.partial_cmp(b).unwrap());
            s[2]
        } else { v[arg[right]] }
    }

    struct Ends { smallest: f64, biggest: f64 }
    impl Ends {
        fn see(&mut self, x: f64) {
            if x < self.smallest { self.smallest = x; }
            if self.biggest < x { self.biggest = x; }
        }
    }

    /// partition_vec_avx2 with avx2_double_compressstore64: the positions whose values are
    /// below the pivot first, the others last in reverse order; the vector is stored whole at
    /// `l_store` and then at `r_end - 4`. Returns how many are >= pivot.
    fn partition_vec(v: &[f64], arg: &mut [usize], l_store: usize, r_end: usize, a: I, pivot: f64, e: &mut Ends) -> usize {
        let mut temp = [0usize; 4];
        let (mut lo, mut hi) = (0usize, 3isize);
        let mut count = 0;
        for j in 0..4 {
            let x = v[a[j]];
            e.see(x);
            if x >= pivot { temp[hi as usize] = a[j]; hi -= 1; count += 1; } else { temp[lo] = a[j]; lo += 1; }
        }
        arg[l_store..l_store + 4].copy_from_slice(&temp);
        arg[r_end - 4..r_end].copy_from_slice(&temp);
        count
    }

    fn load(arg: &[usize], at: usize) -> I { [arg[at], arg[at + 1], arg[at + 2], arg[at + 3]] }

    fn scalar_prefix(v: &[f64], arg: &mut [usize], left: &mut usize, right: &mut usize, count: usize, pivot: f64, e: &mut Ends) {
        for _ in 0..count {
            let x = v[arg[*left]];
            e.see(x);
            if !(x < pivot) { *right -= 1; arg.swap(*left, *right); } else { *left += 1; }
        }
    }

    fn argpartition(v: &[f64], arg: &mut [usize], mut left: usize, mut right: usize, pivot: f64, e: &mut Ends) -> usize {
        let c = (right - left) % 4;
        scalar_prefix(v, arg, &mut left, &mut right, c, pivot, e);
        if left == right { return left; }
        if right - left == 4 {
            let a = load(arg, left);
            let g = partition_vec(v, arg, left, left + 4, a, pivot, e);
            return left + (4 - g);
        }
        let argvec_left = load(arg, left);
        let argvec_right = load(arg, right - 4);
        let mut r_store = right - 4;
        let mut l_store = left;
        left += 4;
        right -= 4;
        while right != left {
            let a;
            if r_store.wrapping_add(4).wrapping_sub(right) < left - l_store { right -= 4; a = load(arg, right); } else { a = load(arg, left); left += 4; }
            let g = partition_vec(v, arg, l_store, r_store.wrapping_add(4), a, pivot, e);
            r_store = r_store.wrapping_sub(g);
            l_store += 4 - g;
        }
        let g = partition_vec(v, arg, l_store, r_store.wrapping_add(4), argvec_left, pivot, e);
        l_store += 4 - g;
        let g = partition_vec(v, arg, l_store, l_store + 4, argvec_right, pivot, e);
        l_store += 4 - g;
        l_store
    }

    fn argpartition_unrolled(v: &[f64], arg: &mut [usize], mut left: usize, mut right: usize, pivot: f64, e: &mut Ends) -> usize {
        const U: usize = 4;
        if right - left <= 8 * U * 4 { return argpartition(v, arg, left, right, pivot, e); }
        let c = (right - left) % (U * 4);
        scalar_prefix(v, arg, &mut left, &mut right, c, pivot, e);
        if left == right { return left; }
        let vl: Vec<I> = (0..U).map(|ii| load(arg, left + 4 * ii)).collect();
        let vr: Vec<I> = (0..U).map(|ii| load(arg, right - 4 * (U - ii))).collect();
        let mut r_store = right - 4;
        let mut l_store = left;
        left += U * 4;
        right -= U * 4;
        while right != left {
            let a: Vec<I>;
            if r_store.wrapping_add(4).wrapping_sub(right) < left - l_store {
                right -= U * 4;
                a = (0..U).map(|ii| load(arg, right + ii * 4)).collect();
            } else {
                a = (0..U).map(|ii| load(arg, left + ii * 4)).collect();
                left += U * 4;
            }
            for x in a {
                let g = partition_vec(v, arg, l_store, r_store.wrapping_add(4), x, pivot, e);
                l_store += 4 - g;
                r_store = r_store.wrapping_sub(g);
            }
        }
        for x in vl.into_iter().chain(vr) {
            let g = partition_vec(v, arg, l_store, r_store.wrapping_add(4), x, pivot, e);
            l_store += 4 - g;
            r_store = r_store.wrapping_sub(g);
        }
        l_store
    }

    pub(super) fn argsort_(v: &[f64], arg: &mut [usize], left: usize, right: usize, max_iters: i64) {
        if max_iters <= 0 { std_sort(v, &mut arg[left..right + 1]); return; }
        if right + 1 - left <= 256 { argsort_n(v, &mut arg[left..right + 1]); return; }
        let pivot = get_pivot(v, arg, left, right);
        let mut e = Ends { smallest: f64::INFINITY, biggest: f64::NEG_INFINITY };
        let pi = argpartition_unrolled(v, arg, left, right + 1, pivot, &mut e);
        if pivot != e.smallest { argsort_(v, arg, left, pi - 1, max_iters - 1); }
        if pivot != e.biggest { argsort_(v, arg, pi, right, max_iters - 1); }
    }

    // ---- libstdc++'s std::sort (introsort) with the comparison v[a] < v[b]

    fn std_sort(v: &[f64], a: &mut [usize]) {
        let n = a.len();
        if n < 2 { return; }
        let lg = (usize::BITS - 1 - n.leading_zeros()) as i64;
        introsort_loop(v, a, 0, n, 2 * lg);
        let lt = |x: usize, y: usize| v[x] < v[y];
        if n > 16 {
            insertion_sort(v, a, 0, 16);
            for i in 16..n { unguarded_linear_insert(&lt, a, i); }
        } else { insertion_sort(v, a, 0, n); }
    }

    fn introsort_loop(v: &[f64], a: &mut [usize], first: usize, mut last: usize, mut depth: i64) {
        let lt = |x: usize, y: usize| v[x] < v[y];
        while last - first > 16 {
            if depth == 0 { heap_sort(&lt, &mut a[first..last]); return; }
            depth -= 1;
            let mid = first + (last - first) / 2;
            move_median_to_first(&lt, a, first, first + 1, mid, last - 1);
            // __unguarded_partition(first + 1, last, first)
            let (mut l, mut r) = (first + 1, last);
            let cut = loop {
                while lt(a[l], a[first]) { l += 1; }
                r -= 1;
                while lt(a[first], a[r]) { r -= 1; }
                if !(l < r) { break l; }
                a.swap(l, r);
                l += 1;
            };
            introsort_loop(v, a, cut, last, depth);
            last = cut;
        }
    }

    fn move_median_to_first(lt: &dyn Fn(usize, usize) -> bool, a: &mut [usize], result: usize, x: usize, y: usize, z: usize) {
        let (ax, ay, az) = (a[x], a[y], a[z]);
        let pick = if lt(ax, ay) {
            if lt(ay, az) { y } else if lt(ax, az) { z } else { x }
        } else if lt(ax, az) { x } else if lt(ay, az) { z } else { y };
        a.swap(result, pick);
    }

    fn insertion_sort(v: &[f64], a: &mut [usize], first: usize, last: usize) {
        let lt = |x: usize, y: usize| v[x] < v[y];
        for i in first + 1..last {
            if lt(a[i], a[first]) {
                let val = a[i];
                a.copy_within(first..i, first + 1);
                a[first] = val;
            } else { unguarded_linear_insert(&lt, a, i); }
        }
    }

    fn unguarded_linear_insert(lt: &dyn Fn(usize, usize) -> bool, a: &mut [usize], mut last: usize) {
        let val = a[last];
        let mut next = last - 1;
        while lt(val, a[next]) { a[last] = a[next]; last = next; next -= 1; }
        a[last] = val;
    }

    fn heap_sort(lt: &dyn Fn(usize, usize) -> bool, a: &mut [usize]) {
        let len = a.len();
        if len >= 2 {
            let mut parent = (len - 2) / 2;
            loop {
                let value = a[parent];
                adjust_heap(lt, a, parent, len, value);
                if parent == 0 { break; }
                parent -= 1;
            }
        }
        let mut last = len;
        while last > 1 {
            last -= 1;
            let value = a[last];
            a[last] = a[0];
            adjust_heap(lt, a, 0, last, value);
        }
    }

    fn adjust_heap(lt: &dyn Fn(usize, usize) -> bool, a: &mut [usize], mut hole: usize, len: usize, value: usize) {
        let top = hole;
        let mut second = hole;
        while second < (len.saturating_sub(1)) / 2 {
            second = 2 * (second + 1);
            if lt(a[second], a[second - 1]) { second -= 1; }
            a[hole] = a[second];
            hole = second;
        }
        if len & 1 == 0 && second == (len - 2) / 2 {
            second = 2 * (second + 1);
            a[hole] = a[second - 1];
            hole = second - 1;
        }
        let mut parent = (hole.wrapping_sub(1)) / 2;
        while hole > top && lt(a[parent], value) {
            a[hole] = a[parent];
            hole = parent;
            parent = (hole.wrapping_sub(1)) / 2;
        }
        a[hole] = value;
    }
}
