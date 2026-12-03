// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The LD matrix of plink2, from the 2-bit genotype rows of a PLINK 1 binary fileset.
//!
//! Gives what `plink2 --maf <m> --r-unphased square bin4 ref-based` gives (plink2 2.0.0-b.1.4):
//! the variants are filtered on minor allele frequency, and their pairwise unphased
//! correlations are computed on the samples non-missing for BOTH variants (pairwise deletion,
//! as plink2 does), then rounded to float32 as plink2 stores them.
//!
//! All sums are exact integers; the only floating-point step is plink2's own
//! r = +-sqrt(cov^2 / (var_a * var_b)). The work is split in two:
//!   * the genotype dot product over all samples, from bit-planes with popcounts (AVX-512
//!     VPOPCNTDQ where the CPU has it), in tiles small enough to stay in cache;
//!   * the correction for missing calls, which only involves the samples missing at one of the
//!     two variants: for each variant b, the genotypes of all other variants at b's missing
//!     samples are counted from the transposed genotype bytes.
//!
//! Like plink2, only founders (samples with both parental ids "0") are to be used: the caller
//! reads the fileset and names them (`Genotypes::founders`). Autosomes only: plink2 computes
//! LD on chromosome X, Y and MT with its own haploid rules, which are not reproduced.
//!
//! Taken from susie_fast's `src/panel.rs`. The answer key (`tests/fixtures`) is made by
//! `validation/plink2/make_key.sh` with plink2 itself.
use rayon::prelude::*;

pub mod simd;

/// plink2 compares against min_maf * (1 - kSmallEpsilon), kSmallEpsilon = 2^-44
pub const MAF_EPS: f64 = 5.684341886080801486968994140625e-14;

/// the NaN plink2 writes for an undefined correlation (0.0 / 0.0 on x86-64: sign bit set)
const PLINK_NAN: u32 = 0xffc0_0000;

/// Variant-major 2-bit genotypes as stored (low bits first: 0 = hom A1, 1 = missing, 2 = het,
/// 3 = hom A2) with the per-variant counts.
pub struct Genotypes {
    raw: Vec<u8>, pub n_samples: usize, bpv: usize,
    pub n_het: Vec<u32>, pub n_hom: Vec<u32>, pub n_miss: Vec<u32>,
}

impl Genotypes {
    /// `raw`: `n_var` rows of `(n_samples + 3) / 4` bytes, as they stand in a variant-major
    /// `.bed` file after its three leading bytes; `n_samples` (at least 1) are all used, so
    /// they must be the founders (see `founders`).
    pub fn new(raw: Vec<u8>, n_var: usize, n_samples: usize) -> Genotypes {
        assert!(n_samples >= 1, "no samples");
        let bpv = n_samples.div_ceil(4);
        assert_eq!(raw.len(), n_var * bpv, "genotype rows of the wrong length");
        // per byte: number of het / hom A1 / missing among its four samples, and for the last
        // byte of a row the same restricted to the samples that exist
        let count = |b: usize, k_max: usize| -> (u32, u32, u32) {
            let (mut h, mut o, mut m) = (0, 0, 0);
            for k in 0..k_max { match (b >> (2 * k)) & 3 { 0 => o += 1, 1 => m += 1, 2 => h += 1, _ => {} } }
            (h, o, m)
        };
        let full: Vec<(u32, u32, u32)> = (0..256).map(|b| count(b, 4)).collect();
        let tail_n = if n_samples % 4 == 0 { 4 } else { n_samples % 4 };
        let tail: Vec<(u32, u32, u32)> = (0..256).map(|b| count(b, tail_n)).collect();
        let (mut n_het, mut n_hom, mut n_miss) = (vec![0u32; n_var], vec![0u32; n_var], vec![0u32; n_var]);
        for v in 0..n_var {
            let row = &raw[v * bpv..(v + 1) * bpv];
            let (mut h, mut o, mut m) = (0u32, 0u32, 0u32);
            for &b in &row[..bpv - 1] { let c = full[b as usize]; h += c.0; o += c.1; m += c.2; }
            let c = tail[row[bpv - 1] as usize]; h += c.0; o += c.1; m += c.2;
            n_het[v] = h; n_hom[v] = o; n_miss[v] = m;
        }
        Genotypes { raw, n_samples, bpv, n_het, n_hom, n_miss }
    }

    /// The same from rows that hold every sample of the file, of which only the founders
    /// (their indices among the file's samples, ascending) are used, as plink2 does.
    pub fn founders(raw: &[u8], n_var: usize, n_file_samples: usize, founders: &[usize]) -> Genotypes {
        let bpv = n_file_samples.div_ceil(4);
        assert_eq!(raw.len(), n_var * bpv, "genotype rows of the wrong length");
        assert!(!founders.is_empty(), "no founders");
        // repack each row to the founders only; padding bits are code 3 (in no plane)
        let nb = founders.len().div_ceil(4);
        let mut packed = vec![0xffu8; n_var * nb];
        packed.par_chunks_mut(nb).zip(raw.par_chunks(bpv)).for_each(|(dst, src)| {
            for (k, &s) in founders.iter().enumerate() {
                let g = (src[s / 4] >> (2 * (s % 4))) & 3;
                dst[k / 4] = (dst[k / 4] & !(3 << (2 * (k % 4)))) | (g << (2 * (k % 4)));
            }
        });
        Genotypes::new(packed, n_var, founders.len())
    }

    pub fn n_variants(&self) -> usize { self.n_het.len() }

    /// plink2 --maf: minor allele frequency over the non-missing calls. A variant without a
    /// single call among the founders has no frequency; plink2 gives its alleles equal
    /// frequencies, so it passes the filter and its row of the matrix is undefined (NaN).
    pub fn maf(&self, i: usize) -> f64 {
        let nobs = self.n_samples as u32 - self.n_miss[i];
        if nobs == 0 { return 0.5; }
        let a1 = (self.n_het[i] + 2 * self.n_hom[i]) as f64;
        let f = a1 / (2.0 * nobs as f64);
        f.min(1.0 - f)
    }

    /// plink2's `--maf min_maf`: is variant `i` kept?
    pub fn passes_maf(&self, i: usize, min_maf: f64) -> bool { self.maf(i) >= min_maf * (1.0 - MAF_EPS) }

    #[inline] fn row(&self, v: usize) -> &[u8] { &self.raw[v * self.bpv..(v + 1) * self.bpv] }

    /// Unphased Pearson correlation matrix of the variants `keep`, float32, row-major, exactly
    /// symmetric: the bytes `plink2 --r-unphased square bin4 ref-based` writes. Uses the
    /// vector instructions the processor has; runs on rayon's current thread pool.
    pub fn ld_matrix(&self, keep: &[usize]) -> Vec<f32> { self.ld_matrix_at(keep, simd::Level::detect()) }

    /// `ld_matrix` with at most the given vector instructions (every level gives the same
    /// bytes; the tests run them all).
    pub fn ld_matrix_at(&self, keep: &[usize], level: simd::Level) -> Vec<f32> {
        let level = level.min(simd::Level::detect());
        let p = keep.len();
        if p == 0 { return Vec::new(); }
        let n_all = self.n_samples;
        let bpv = self.bpv;
        let w = (n_all + 63) / 64;
        let w8 = (w + 7) / 8 * 8; // padded to whole 512-bit vectors

        // ---- bit-planes: het, hom A1, missing (one array each, w8 words per variant) ---------
        let tail = n_all % 64;
        let tail_mask: u64 = if tail == 0 { !0 } else { (1u64 << tail) - 1 };
        // 64-byte aligned so that no 512-bit load straddles two cache lines
        let (mut het_al, mut hom_al, mut mis_al) = (vec![Line([0; 8]); p * w8 / 8], vec![Line([0; 8]); p * w8 / 8], vec![Line([0; 8]); p * w8 / 8]);
        let het_pl: &mut [u64] = unsafe { std::slice::from_raw_parts_mut(het_al.as_mut_ptr() as *mut u64, p * w8) };
        let hom_pl: &mut [u64] = unsafe { std::slice::from_raw_parts_mut(hom_al.as_mut_ptr() as *mut u64, p * w8) };
        let mis_pl: &mut [u64] = unsafe { std::slice::from_raw_parts_mut(mis_al.as_mut_ptr() as *mut u64, p * w8) };
        het_pl.par_chunks_mut(w8).zip(hom_pl.par_chunks_mut(w8)).zip(mis_pl.par_chunks_mut(w8)).zip(keep.par_iter())
            .for_each(|(((het, hom), mis), &v)| {
                let row = self.row(v);
                const M: u64 = 0x5555_5555_5555_5555;
                // 16 bytes = 64 samples = one word of each plane
                for wi in 0..w {
                    let mut bytes = [0xffu8; 16]; // padding decodes as hom A2: in no plane
                    let lo_b = wi * 16;
                    let hi_b = (lo_b + 16).min(bpv);
                    bytes[..hi_b - lo_b].copy_from_slice(&row[lo_b..hi_b]);
                    let (mut h, mut o, mut m) = (0u64, 0u64, 0u64);
                    for half in 0..2 {
                        let x = u64::from_le_bytes(bytes[8 * half..8 * half + 8].try_into().unwrap());
                        let (lo, hi) = (x & M, (x >> 1) & M);
                        h |= compress_even(hi & !lo) << (32 * half);
                        o |= compress_even(!hi & !lo & M) << (32 * half);
                        m |= compress_even(!hi & lo) << (32 * half);
                    }
                    het[wi] = h; hom[wi] = o; mis[wi] = m;
                }
                het[w - 1] &= tail_mask; hom[w - 1] &= tail_mask; mis[w - 1] &= tail_mask;
            });
        let (het_pl, hom_pl, mis_pl): (&[u64], &[u64], &[u64]) = (het_pl, hom_pl, mis_pl);
        let het = |i: usize| &het_pl[i * w8..(i + 1) * w8];
        let hom = |i: usize| &hom_pl[i * w8..(i + 1) * w8];
        let mis = |i: usize| &mis_pl[i * w8..(i + 1) * w8];

        let n_miss: Vec<i64> = keep.iter().map(|&i| self.n_miss[i] as i64).collect();
        let sum: Vec<i64> = keep.iter().map(|&i| (self.n_het[i] + 2 * self.n_hom[i]) as i64).collect();
        let ssq: Vec<i64> = keep.iter().map(|&i| (self.n_het[i] + 4 * self.n_hom[i]) as i64).collect();
        // a variant with this many missing calls does not fit the packed correction below and
        // takes the dense route (five more popcounts per pair)
        const HEAVY: i64 = 1024;
        let heavy: Vec<bool> = n_miss.iter().map(|&m| m >= HEAVY).collect();

        // ---- the raw bytes transposed: tr[y * p + a] = byte y (samples 4y..4y+3) of variant a
        let mut tr = vec![0u8; bpv * p];
        {
            const TB: usize = 64;
            let ptr = SyncPtr(tr.as_mut_ptr());
            (0..(p + TB - 1) / TB).into_par_iter().for_each(|blk| {
                let ptr = &ptr;
                let (a0, a1) = (blk * TB, ((blk + 1) * TB).min(p));
                let rows: Vec<&[u8]> = (a0..a1).map(|a| self.row(keep[a])).collect();
                for y in 0..bpv {
                    let dst = unsafe { std::slice::from_raw_parts_mut(ptr.0.add(y * p + a0), a1 - a0) };
                    for (d, r) in dst.iter_mut().zip(rows.iter()) { *d = r[y]; }
                }
            });
        }
        // the missing samples of every variant
        let miss_list: Vec<Vec<u32>> = (0..p).into_par_iter().map(|b| {
            let mut v = Vec::with_capacity(n_miss[b] as usize);
            for (wi, &word) in mis(b).iter().enumerate() {
                let mut bits = word;
                while bits != 0 { v.push((wi * 64) as u32 + bits.trailing_zeros()); bits &= bits - 1; }
            }
            v
        }).collect();

        // ---- pass 1: out[b][a] <- (sum, count of 2s, count of missing) of a over b's missing --
        // By blocks of columns a, so that the slice of `tr` being read stays in the L2 cache.
        // Per sample the 2-bit code g of a is: 0 hom A1, 1 missing, 2 het, 3 hom A2; counting
        // its low bit, its high bit and both gives the three counts wanted.
        let mut out = vec![0u32; p * p];
        {
            const CB: usize = 128;
            let ptr = SyncPtr(out.as_mut_ptr());
            (0..(p + CB - 1) / CB).into_par_iter().for_each(|blk| {
                let ptr = &ptr;
                let (a0, a1) = (blk * CB, ((blk + 1) * CB).min(p));
                let m = a1 - a0;
                let (mut lo8, mut hi8, mut bo8): ([u8; CB], [u8; CB], [u8; CB]);
                let (mut lo16, mut hi16, mut bo16): ([u16; CB], [u16; CB], [u16; CB]);
                for b in 0..p {
                    if heavy[b] || n_miss[b] == 0 { continue; }
                    lo16 = [0; CB]; hi16 = [0; CB]; bo16 = [0; CB];
                    for group in miss_list[b].chunks(255) {
                        lo8 = [0; CB]; hi8 = [0; CB]; bo8 = [0; CB];
                        for &s in group {
                            let (y, sh) = ((s / 4) as usize, 2 * (s % 4));
                            let src = &tr[y * p + a0..y * p + a1];
                            simd::count_bits3(level, &mut lo8[..m], &mut hi8[..m], &mut bo8[..m], src, 1u8 << sh, 2u8 << sh);
                        }
                        for k in 0..CB { lo16[k] += lo8[k] as u16; hi16[k] += hi8[k] as u16; bo16[k] += bo8[k] as u16; }
                    }
                    let dst = unsafe { std::slice::from_raw_parts_mut(ptr.0.add(b * p + a0), m) };
                    let mb = n_miss[b] as u32;
                    for k in 0..m {
                        let k3 = bo16[k] as u32;
                        let kmis = lo16[k] as u32 - k3;
                        let n1 = hi16[k] as u32 - k3;
                        let n2 = mb - kmis - n1 - k3;
                        dst[k] = (n1 + 2 * n2) | n2 << 11 | kmis << 21;
                    }
                }
            });
        }
        drop(tr);

        // ---- pass 2: the dot products and r --------------------------------------------------
        // Tiles of TA x TA variants (both sides in L2); inside a tile, 8 variants b at a time stay
        // in L1 while the a side streams past.
        let dot = simd::dot_fn(level);
        const TA: usize = 128;
        const NB: usize = 8;
        let nb = (p + TA - 1) / TA;
        let tiles: Vec<(usize, usize)> = (0..nb).flat_map(|i| (i..nb).map(move |j| (i, j))).collect();
        let ptr = SyncPtr(out.as_mut_ptr());
        let nf = n_all as i64;
        tiles.par_iter().for_each(|&(bi, bj)| {
            let ptr = &ptr;
            let at = |i: usize, j: usize| unsafe { ptr.0.add(i * p + j) };
            let (a_lo, a_hi) = (bi * TA, ((bi + 1) * TA).min(p));
            let (b_lo, b_hi) = (bj * TA, ((bj + 1) * TA).min(p));
            // the diagonal goes through the same formula in plink2: 1, or NaN for a variant
            // with no variance among its non-missing samples
            if bi == bj { for a in a_lo..a_hi {
                let n_obs = nf - n_miss[a];
                let va = n_obs * ssq[a] - sum[a] * sum[a];
                unsafe { *at(a, a) = if va == 0 { PLINK_NAN } else { 1.0f32.to_bits() }; }
            } }
            let mut b0 = b_lo;
            while b0 < b_hi {
                let b1 = (b0 + NB).min(b_hi);
                let any_heavy_b = (b0..b1).any(|b| heavy[b]);
                for a in a_lo..a_hi.min(b1) {
                    let bs = b0.max(a + 1);
                    if bs >= b1 { continue; }
                    let m = b1 - bs;
                    let (het_a, hom_a) = (het(a), hom(a));
                    let mut d = [0i64; NB];
                    for k in 0..m { d[k] = unsafe { dot(het_a, hom_a, het(bs + k), hom(bs + k)) }; }
                    let (mut n, mut sa, mut qa, mut sb, mut qb) = ([0i64; NB], [0i64; NB], [0i64; NB], [0i64; NB], [0i64; NB]);
                    if heavy[a] || any_heavy_b {
                        for k in 0..m {
                            let b = bs + k;
                            let c = if heavy[a] || heavy[b] {
                                let c = dense_missing(het_a, hom_a, mis(a), het(b), hom(b), mis(b));
                                (c.0, c.1 + 2 * c.2, c.1 + 4 * c.2, c.3 + 2 * c.4, c.3 + 4 * c.4)
                            } else {
                                let (ua, ub) = unsafe { (*at(a, b), *at(b, a)) };
                                let (s_b, h_b, kk) = ((ua & 0x7ff) as i64, ((ua >> 11) & 0x3ff) as i64, (ua >> 21) as i64);
                                let (s_a, h_a) = ((ub & 0x7ff) as i64, ((ub >> 11) & 0x3ff) as i64);
                                (kk, s_a, s_a + 2 * h_a, s_b, s_b + 2 * h_b)
                            };
                            n[k] = nf + c.0 - n_miss[a] - n_miss[b];
                            sa[k] = sum[a] - c.1; qa[k] = ssq[a] - c.2;
                            sb[k] = sum[b] - c.3; qb[k] = ssq[b] - c.4;
                        }
                    } else {
                        // over a's missing samples: what b loses (row a); over b's: what a loses
                        for k in 0..m {
                            let b = bs + k;
                            let (ua, ub) = unsafe { (*at(a, b), *at(b, a)) };
                            let (s_b, h_b, kk) = ((ua & 0x7ff) as i64, ((ua >> 11) & 0x3ff) as i64, (ua >> 21) as i64);
                            let (s_a, h_a) = ((ub & 0x7ff) as i64, ((ub >> 11) & 0x3ff) as i64);
                            n[k] = nf + kk - n_miss[a] - n_miss[b];
                            sa[k] = sum[a] - s_a; qa[k] = ssq[a] - (s_a + 2 * h_a);
                            sb[k] = sum[b] - s_b; qb[k] = ssq[b] - (s_b + 2 * h_b);
                        }
                    }
                    let mut r = [0f32; NB];
                    for k in 0..NB {
                        let cov = n[k] * d[k] - sa[k] * sb[k];
                        let va = n[k] * qa[k] - sa[k] * sa[k];
                        let vb = n[k] * qb[k] - sb[k] * sb[k];
                        // plink2's ComputeR2 + VcorMatrixThread, operation for operation:
                        // r2 = cov * cov / (var_a * var_b), then r = +-sqrt(r2), then float
                        let cov_d = cov as f64;
                        let prod = (va as f64) * (vb as f64);
                        let root = (cov_d * cov_d / prod).sqrt();
                        let signed = if cov_d < 0.0 { -root } else { root };
                        r[k] = if prod == 0.0 { f32::from_bits(PLINK_NAN) } else { signed as f32 };
                    }
                    for k in 0..m { unsafe { *at(a, bs + k) = r[k].to_bits(); *at(bs + k, a) = r[k].to_bits(); } }
                }
                b0 = b1;
            }
        });
        // same size and alignment: reinterpret the buffer as float32
        let mut out = std::mem::ManuallyDrop::new(out);
        unsafe { Vec::from_raw_parts(out.as_mut_ptr() as *mut f32, out.len(), out.capacity()) }
    }
}

/// Gather the bits at even positions of x into the low 32 bits.
#[inline(always)]
fn compress_even(x: u64) -> u64 {
    #[cfg(target_feature = "bmi2")]
    { unsafe { std::arch::x86_64::_pext_u64(x, 0x5555_5555_5555_5555) } }
    #[cfg(not(target_feature = "bmi2"))]
    {
        let mut x = x & 0x5555_5555_5555_5555;
        x = (x | (x >> 1)) & 0x3333_3333_3333_3333;
        x = (x | (x >> 2)) & 0x0f0f_0f0f_0f0f_0f0f;
        x = (x | (x >> 4)) & 0x00ff_00ff_00ff_00ff;
        x = (x | (x >> 8)) & 0x0000_ffff_0000_ffff;
        (x | (x >> 16)) & 0x0000_0000_ffff_ffff
    }
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Line([u64; 8]);

struct SyncPtr<T>(*mut T);
unsafe impl<T> Sync for SyncPtr<T> {}
unsafe impl<T> Send for SyncPtr<T> {}

/// (missing in both, het_a & mis_b, hom_a & mis_b, het_b & mis_a, hom_b & mis_a)
fn dense_missing(het_a: &[u64], hom_a: &[u64], mis_a: &[u64], het_b: &[u64], hom_b: &[u64], mis_b: &[u64])
                 -> (i64, i64, i64, i64, i64) {
    let (mut both, mut a1, mut a2, mut b1, mut b2) = (0u32, 0u32, 0u32, 0u32, 0u32);
    for k in 0..het_a.len() {
        both += (mis_a[k] & mis_b[k]).count_ones();
        a1 += (het_a[k] & mis_b[k]).count_ones();
        a2 += (hom_a[k] & mis_b[k]).count_ones();
        b1 += (het_b[k] & mis_a[k]).count_ones();
        b2 += (hom_b[k] & mis_a[k]).count_ones();
    }
    (both as i64, a1 as i64, a2 as i64, b1 as i64, b2 as i64)
}
