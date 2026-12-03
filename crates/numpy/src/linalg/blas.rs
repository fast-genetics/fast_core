// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The reference BLAS of LAPACK 3.11.0 (BLAS/SRC/*.f, dnrm2.f90), loop for loop: the library
//! numpy is linked to on the pinned platform. Arguments as in Fortran (see `f.rs`); only
//! positive increments are used by the LAPACK routines ported here, and only those are
//! accepted.
use super::f::{A, ZERO, ONE};

#[inline(always)]
fn pos(inc: isize) { assert!(inc > 0, "only positive increments are ported"); }

/// DDOT. The unrolled loop adds its five products from left to right after the running sum,
/// which is the plain sequential sum.
pub fn ddot(n: isize, dx: A, incx: isize, dy: A, incy: isize) -> f64 {
    let mut dtemp = ZERO;
    if n <= 0 { return dtemp; }
    pos(incx); pos(incy);
    let (mut ix, mut iy) = (1, 1);
    for _ in 0..n { dtemp += dx.g(ix) * dy.g(iy); ix += incx; iy += incy; }
    dtemp
}

/// DAXPY: dy := dy + da dx.
pub fn daxpy(n: isize, da: f64, dx: A, incx: isize, dy: A, incy: isize) {
    if n <= 0 || da == 0.0 { return; }
    pos(incx); pos(incy);
    let (mut ix, mut iy) = (1, 1);
    for _ in 0..n { dy.s(iy, dy.g(iy) + da * dx.g(ix)); ix += incx; iy += incy; }
}

/// DSCAL: dx := da dx (nothing when da is one).
pub fn dscal(n: isize, da: f64, dx: A, incx: isize) {
    if n <= 0 || incx <= 0 || da == ONE { return; }
    let mut i = 1;
    for _ in 0..n { dx.s(i, da * dx.g(i)); i += incx; }
}

/// DCOPY.
pub fn dcopy(n: isize, dx: A, incx: isize, dy: A, incy: isize) {
    if n <= 0 { return; }
    pos(incx); pos(incy);
    let (mut ix, mut iy) = (1, 1);
    for _ in 0..n { dy.s(iy, dx.g(ix)); ix += incx; iy += incy; }
}

/// DSWAP.
pub fn dswap(n: isize, dx: A, incx: isize, dy: A, incy: isize) {
    if n <= 0 { return; }
    pos(incx); pos(incy);
    let (mut ix, mut iy) = (1, 1);
    for _ in 0..n { let t = dx.g(ix); dx.s(ix, dy.g(iy)); dy.s(iy, t); ix += incx; iy += incy; }
}

/// DROT: the plane rotation (c, s) applied to the pairs (dx, dy).
pub fn drot(n: isize, dx: A, incx: isize, dy: A, incy: isize, c: f64, s: f64) {
    if n <= 0 { return; }
    pos(incx); pos(incy);
    let (mut ix, mut iy) = (1, 1);
    for _ in 0..n {
        let dtemp = c * dx.g(ix) + s * dy.g(iy);
        dy.s(iy, c * dy.g(iy) - s * dx.g(ix));
        dx.s(ix, dtemp);
        ix += incx; iy += incy;
    }
}

/// IDAMAX: the first index of the largest absolute value (0 for n < 1).
pub fn idamax(n: isize, dx: A, incx: isize) -> isize {
    if n < 1 || incx <= 0 { return 0; }
    if n == 1 { return 1; }
    let mut imax = 1;
    let mut dmax = dx.g(1).abs();
    let mut ix = 1 + incx;
    for i in 2..=n {
        if dx.g(ix).abs() > dmax { imax = i; dmax = dx.g(ix).abs(); }
        ix += incx;
    }
    imax
}

/// DNRM2 of BLAS 3.10 and later (dnrm2.f90: Blue's algorithm with three accumulators).
pub fn dnrm2(n: isize, x: A, incx: isize) -> f64 {
    if n <= 0 { return ZERO; }
    pos(incx);
    let tsml = super::f::pow2(-511);
    let tbig = super::f::pow2(486);
    let ssml = super::f::pow2(537);
    let sbig = super::f::pow2(-538);
    let maxn = f64::MAX;
    let mut notbig = true;
    let (mut asml, mut amed, mut abig) = (ZERO, ZERO, ZERO);
    let mut ix = 1;
    for _ in 0..n {
        let ax = x.g(ix).abs();
        if ax > tbig {
            let t = ax * sbig;
            abig += t * t;
            notbig = false;
        } else if ax < tsml {
            if notbig { let t = ax * ssml; asml += t * t; }
        } else {
            amed += ax * ax;
        }
        ix += incx;
    }
    let (scl, sumsq);
    if abig > ZERO {
        if amed > ZERO || amed > maxn || amed.is_nan() { abig += (amed * sbig) * sbig; }
        scl = ONE / sbig;
        sumsq = abig;
    } else if asml > ZERO {
        if amed > ZERO || amed > maxn || amed.is_nan() {
            let amed = amed.sqrt();
            let asml = asml.sqrt() / ssml;
            let (ymin, ymax) = if asml > amed { (amed, asml) } else { (asml, amed) };
            scl = ONE;
            let r = ymin / ymax;
            sumsq = (ymax * ymax) * (ONE + r * r);
        } else {
            scl = ONE / ssml;
            sumsq = asml;
        }
    } else {
        scl = ONE;
        sumsq = amed;
    }
    scl * sumsq.sqrt()
}

/// DGEMV: y := alpha op(A) x + beta y.
pub fn dgemv(trans: u8, m: isize, n: isize, alpha: f64, a: A, lda: isize, x: A, incx: isize, beta: f64, y: A, incy: isize) {
    if m == 0 || n == 0 || (alpha == ZERO && beta == ONE) { return; }
    pos(incx); pos(incy);
    let notr = trans == b'N';
    let (_lenx, leny) = if notr { (n, m) } else { (m, n) };
    if beta != ONE {
        let mut iy = 1;
        for _ in 0..leny { if beta == ZERO { y.s(iy, ZERO) } else { y.s(iy, beta * y.g(iy)) } iy += incy; }
    }
    if alpha == ZERO { return; }
    if notr {
        let mut jx = 1;
        for j in 1..=n {
            let temp = alpha * x.g(jx);
            let mut iy = 1;
            for i in 1..=m { y.s(iy, y.g(iy) + temp * a.g2(i, j, lda)); iy += incy; }
            jx += incx;
        }
    } else {
        let mut jy = 1;
        for j in 1..=n {
            let mut temp = ZERO;
            let mut ix = 1;
            for i in 1..=m { temp += a.g2(i, j, lda) * x.g(ix); ix += incx; }
            y.s(jy, y.g(jy) + alpha * temp);
            jy += incy;
        }
    }
}

/// DGER: A := alpha x y' + A. A zero element of y skips its column.
pub fn dger(m: isize, n: isize, alpha: f64, x: A, incx: isize, y: A, incy: isize, a: A, lda: isize) {
    if m == 0 || n == 0 || alpha == ZERO { return; }
    pos(incx); pos(incy);
    let mut jy = 1;
    for j in 1..=n {
        if y.g(jy) != ZERO {
            let temp = alpha * y.g(jy);
            let mut ix = 1;
            for i in 1..=m { a.s2(i, j, lda, a.g2(i, j, lda) + x.g(ix) * temp); ix += incx; }
        }
        jy += incy;
    }
}

/// DGEMM: C := alpha op(A) op(B) + beta C.
pub fn dgemm(transa: u8, transb: u8, m: isize, n: isize, k: isize, alpha: f64, a: A, lda: isize, b: A, ldb: isize, beta: f64, c: A, ldc: isize) {
    let nota = transa == b'N';
    let notb = transb == b'N';
    if m == 0 || n == 0 || ((alpha == ZERO || k == 0) && beta == ONE) { return; }
    if alpha == ZERO {
        for j in 1..=n { for i in 1..=m {
            if beta == ZERO { c.s2(i, j, ldc, ZERO) } else { c.s2(i, j, ldc, beta * c.g2(i, j, ldc)) }
        } }
        return;
    }
    if notb {
        if nota {
            for j in 1..=n {
                if beta == ZERO { for i in 1..=m { c.s2(i, j, ldc, ZERO); } }
                else if beta != ONE { for i in 1..=m { c.s2(i, j, ldc, beta * c.g2(i, j, ldc)); } }
                for l in 1..=k {
                    let temp = alpha * b.g2(l, j, ldb);
                    for i in 1..=m { c.s2(i, j, ldc, c.g2(i, j, ldc) + temp * a.g2(i, l, lda)); }
                }
            }
        } else {
            for j in 1..=n { for i in 1..=m {
                let mut temp = ZERO;
                for l in 1..=k { temp += a.g2(l, i, lda) * b.g2(l, j, ldb); }
                if beta == ZERO { c.s2(i, j, ldc, alpha * temp) } else { c.s2(i, j, ldc, alpha * temp + beta * c.g2(i, j, ldc)) }
            } }
        }
    } else if nota {
        for j in 1..=n {
            if beta == ZERO { for i in 1..=m { c.s2(i, j, ldc, ZERO); } }
            else if beta != ONE { for i in 1..=m { c.s2(i, j, ldc, beta * c.g2(i, j, ldc)); } }
            for l in 1..=k {
                let temp = alpha * b.g2(j, l, ldb);
                for i in 1..=m { c.s2(i, j, ldc, c.g2(i, j, ldc) + temp * a.g2(i, l, lda)); }
            }
        }
    } else {
        for j in 1..=n { for i in 1..=m {
            let mut temp = ZERO;
            for l in 1..=k { temp += a.g2(l, i, lda) * b.g2(j, l, ldb); }
            if beta == ZERO { c.s2(i, j, ldc, alpha * temp) } else { c.s2(i, j, ldc, alpha * temp + beta * c.g2(i, j, ldc)) }
        } }
    }
}

/// DTRMV: x := op(A) x for a triangular A.
pub fn dtrmv(uplo: u8, trans: u8, diag: u8, n: isize, a: A, lda: isize, x: A, incx: isize) {
    if n == 0 { return; }
    pos(incx);
    let nounit = diag == b'N';
    let upper = uplo == b'U';
    let xi = |j: isize| 1 + (j - 1) * incx;
    if trans == b'N' {
        if upper {
            for j in 1..=n {
                if x.g(xi(j)) != ZERO {
                    let temp = x.g(xi(j));
                    for i in 1..j { x.s(xi(i), x.g(xi(i)) + temp * a.g2(i, j, lda)); }
                    if nounit { x.s(xi(j), x.g(xi(j)) * a.g2(j, j, lda)); }
                }
            }
        } else {
            for j in (1..=n).rev() {
                if x.g(xi(j)) != ZERO {
                    let temp = x.g(xi(j));
                    for i in (j + 1..=n).rev() { x.s(xi(i), x.g(xi(i)) + temp * a.g2(i, j, lda)); }
                    if nounit { x.s(xi(j), x.g(xi(j)) * a.g2(j, j, lda)); }
                }
            }
        }
    } else if upper {
        for j in (1..=n).rev() {
            let mut temp = x.g(xi(j));
            if nounit { temp *= a.g2(j, j, lda); }
            for i in (1..j).rev() { temp += a.g2(i, j, lda) * x.g(xi(i)); }
            x.s(xi(j), temp);
        }
    } else {
        for j in 1..=n {
            let mut temp = x.g(xi(j));
            if nounit { temp *= a.g2(j, j, lda); }
            for i in j + 1..=n { temp += a.g2(i, j, lda) * x.g(xi(i)); }
            x.s(xi(j), temp);
        }
    }
}

/// DTRMM: B := alpha op(A) B or alpha B op(A) for a triangular A.
pub fn dtrmm(side: u8, uplo: u8, transa: u8, diag: u8, m: isize, n: isize, alpha: f64, a: A, lda: isize, b: A, ldb: isize) {
    let lside = side == b'L';
    let nounit = diag == b'N';
    let upper = uplo == b'U';
    if m == 0 || n == 0 { return; }
    if alpha == ZERO {
        for j in 1..=n { for i in 1..=m { b.s2(i, j, ldb, ZERO); } }
        return;
    }
    let bg = |i, j| b.g2(i, j, ldb);
    let bs = |i, j, v| b.s2(i, j, ldb, v);
    let ag = |i, j| a.g2(i, j, lda);
    if lside {
        if transa == b'N' {
            if upper {
                for j in 1..=n { for k in 1..=m {
                    if bg(k, j) != ZERO {
                        let mut temp = alpha * bg(k, j);
                        for i in 1..k { bs(i, j, bg(i, j) + temp * ag(i, k)); }
                        if nounit { temp *= ag(k, k); }
                        bs(k, j, temp);
                    }
                } }
            } else {
                for j in 1..=n { for k in (1..=m).rev() {
                    if bg(k, j) != ZERO {
                        let temp = alpha * bg(k, j);
                        bs(k, j, temp);
                        if nounit { bs(k, j, bg(k, j) * ag(k, k)); }
                        for i in k + 1..=m { bs(i, j, bg(i, j) + temp * ag(i, k)); }
                    }
                } }
            }
        } else if upper {
            for j in 1..=n { for i in (1..=m).rev() {
                let mut temp = bg(i, j);
                if nounit { temp *= ag(i, i); }
                for k in 1..i { temp += ag(k, i) * bg(k, j); }
                bs(i, j, alpha * temp);
            } }
        } else {
            for j in 1..=n { for i in 1..=m {
                let mut temp = bg(i, j);
                if nounit { temp *= ag(i, i); }
                for k in i + 1..=m { temp += ag(k, i) * bg(k, j); }
                bs(i, j, alpha * temp);
            } }
        }
    } else if transa == b'N' {
        if upper {
            for j in (1..=n).rev() {
                let mut temp = alpha;
                if nounit { temp *= ag(j, j); }
                for i in 1..=m { bs(i, j, temp * bg(i, j)); }
                for k in 1..j {
                    if ag(k, j) != ZERO {
                        let temp = alpha * ag(k, j);
                        for i in 1..=m { bs(i, j, bg(i, j) + temp * bg(i, k)); }
                    }
                }
            }
        } else {
            for j in 1..=n {
                let mut temp = alpha;
                if nounit { temp *= ag(j, j); }
                for i in 1..=m { bs(i, j, temp * bg(i, j)); }
                for k in j + 1..=n {
                    if ag(k, j) != ZERO {
                        let temp = alpha * ag(k, j);
                        for i in 1..=m { bs(i, j, bg(i, j) + temp * bg(i, k)); }
                    }
                }
            }
        }
    } else if upper {
        for k in 1..=n {
            for j in 1..k {
                if ag(j, k) != ZERO {
                    let temp = alpha * ag(j, k);
                    for i in 1..=m { bs(i, j, bg(i, j) + temp * bg(i, k)); }
                }
            }
            let mut temp = alpha;
            if nounit { temp *= ag(k, k); }
            if temp != ONE { for i in 1..=m { bs(i, k, temp * bg(i, k)); } }
        }
    } else {
        for k in (1..=n).rev() {
            for j in k + 1..=n {
                if ag(j, k) != ZERO {
                    let temp = alpha * ag(j, k);
                    for i in 1..=m { bs(i, j, bg(i, j) + temp * bg(i, k)); }
                }
            }
            let mut temp = alpha;
            if nounit { temp *= ag(k, k); }
            if temp != ONE { for i in 1..=m { bs(i, k, temp * bg(i, k)); } }
        }
    }
}

/// DTRSM: B := alpha inv(op(A)) B or alpha B inv(op(A)) for a triangular A.
pub fn dtrsm(side: u8, uplo: u8, transa: u8, diag: u8, m: isize, n: isize, alpha: f64, a: A, lda: isize, b: A, ldb: isize) {
    let lside = side == b'L';
    let nounit = diag == b'N';
    let upper = uplo == b'U';
    if m == 0 || n == 0 { return; }
    if alpha == ZERO {
        for j in 1..=n { for i in 1..=m { b.s2(i, j, ldb, ZERO); } }
        return;
    }
    let bg = |i, j| b.g2(i, j, ldb);
    let bs = |i, j, v| b.s2(i, j, ldb, v);
    let ag = |i, j| a.g2(i, j, lda);
    if lside {
        if transa == b'N' {
            if upper {
                for j in 1..=n {
                    if alpha != ONE { for i in 1..=m { bs(i, j, alpha * bg(i, j)); } }
                    for k in (1..=m).rev() {
                        if bg(k, j) != ZERO {
                            if nounit { bs(k, j, bg(k, j) / ag(k, k)); }
                            for i in 1..k { bs(i, j, bg(i, j) - bg(k, j) * ag(i, k)); }
                        }
                    }
                }
            } else {
                for j in 1..=n {
                    if alpha != ONE { for i in 1..=m { bs(i, j, alpha * bg(i, j)); } }
                    for k in 1..=m {
                        if bg(k, j) != ZERO {
                            if nounit { bs(k, j, bg(k, j) / ag(k, k)); }
                            for i in k + 1..=m { bs(i, j, bg(i, j) - bg(k, j) * ag(i, k)); }
                        }
                    }
                }
            }
        } else if upper {
            for j in 1..=n { for i in 1..=m {
                let mut temp = alpha * bg(i, j);
                for k in 1..i { temp -= ag(k, i) * bg(k, j); }
                if nounit { temp /= ag(i, i); }
                bs(i, j, temp);
            } }
        } else {
            for j in 1..=n { for i in (1..=m).rev() {
                let mut temp = alpha * bg(i, j);
                for k in i + 1..=m { temp -= ag(k, i) * bg(k, j); }
                if nounit { temp /= ag(i, i); }
                bs(i, j, temp);
            } }
        }
    } else if transa == b'N' {
        if upper {
            for j in 1..=n {
                if alpha != ONE { for i in 1..=m { bs(i, j, alpha * bg(i, j)); } }
                for k in 1..j {
                    if ag(k, j) != ZERO { for i in 1..=m { bs(i, j, bg(i, j) - ag(k, j) * bg(i, k)); } }
                }
                if nounit { let temp = ONE / ag(j, j); for i in 1..=m { bs(i, j, temp * bg(i, j)); } }
            }
        } else {
            for j in (1..=n).rev() {
                if alpha != ONE { for i in 1..=m { bs(i, j, alpha * bg(i, j)); } }
                for k in j + 1..=n {
                    if ag(k, j) != ZERO { for i in 1..=m { bs(i, j, bg(i, j) - ag(k, j) * bg(i, k)); } }
                }
                if nounit { let temp = ONE / ag(j, j); for i in 1..=m { bs(i, j, temp * bg(i, j)); } }
            }
        }
    } else if upper {
        for k in (1..=n).rev() {
            if nounit { let temp = ONE / ag(k, k); for i in 1..=m { bs(i, k, temp * bg(i, k)); } }
            for j in 1..k {
                if ag(j, k) != ZERO { let temp = ag(j, k); for i in 1..=m { bs(i, j, bg(i, j) - temp * bg(i, k)); } }
            }
            if alpha != ONE { for i in 1..=m { bs(i, k, alpha * bg(i, k)); } }
        }
    } else {
        for k in 1..=n {
            if nounit { let temp = ONE / ag(k, k); for i in 1..=m { bs(i, k, temp * bg(i, k)); } }
            for j in k + 1..=n {
                if ag(j, k) != ZERO { let temp = ag(j, k); for i in 1..=m { bs(i, j, bg(i, j) - temp * bg(i, k)); } }
            }
            if alpha != ONE { for i in 1..=m { bs(i, k, alpha * bg(i, k)); } }
        }
    }
}
