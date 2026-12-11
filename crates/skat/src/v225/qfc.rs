// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! Davies' algorithm for the distribution of a linear combination of chi-squared variables:
//! follows src/qfc.cpp of SKAT 2.2.5 (R. B. Davies' `qfc`, Applied Statistics algorithm
//! AS 155), operation for operation, as the package's shared library runs it: no fused
//! multiply-adds, and glibc 2.31's `exp`, `log`, `sin`, `atan` and `pow`.
use fast_libm::Glibc;

const PI: f64 = 3.14159265358979;
const LOG28: f64 = 0.0866;

/// The count of calls went over `lim`: the original leaves by `longjmp`.
struct Limit;

struct Qfc<'a> {
    sigsq: f64,
    lmax: f64,
    lmin: f64,
    mean: f64,
    c: f64,
    intl: f64,
    ersm: f64,
    count: i32,
    r: usize,
    lim: i32,
    ndtsrt: bool,
    fail: bool,
    n: &'a [i32],
    th: Vec<usize>,
    lb: &'a [f64],
    nc: &'a [f64],
}

fn exp1(x: f64) -> f64 { if x < -50.0 { 0.0 } else { x.glibc_exp() } }
fn square(x: f64) -> f64 { x * x }
fn cube(x: f64) -> f64 { x * x * x }
/// C's conversion of a double to int on x86-64: the "indefinite integer" where it does not fit.
fn c_int(x: f64) -> i32 { if x.is_nan() || x >= 2147483648.0 || x <= -2147483649.0 { i32::MIN } else { x as i32 } }

fn log1(x: f64, first: bool) -> f64 {
    if x.abs() > 0.1 {
        if first { (1.0 + x).glibc_ln() } else { (1.0 + x).glibc_ln() - x }
    } else {
        let mut y = x / (2.0 + x);
        let mut term = 2.0 * cube(y);
        let mut k = 3.0;
        let mut s = (if first { 2.0 } else { -x }) * y;
        y = square(y);
        let mut s1 = s + term / k;
        while s1 != s {
            k += 2.0;
            term *= y;
            s = s1;
            s1 = s + term / k;
        }
        s
    }
}

impl Qfc<'_> {
    fn counter(&mut self) -> Result<(), Limit> {
        self.count += 1;
        if self.count > self.lim { Err(Limit) } else { Ok(()) }
    }

    fn order(&mut self) {
        for j in 0..self.r {
            let lj = self.lb[j].abs();
            let mut k = j as isize - 1;
            let mut placed = false;
            while k >= 0 {
                if lj > self.lb[self.th[k as usize]].abs() { self.th[k as usize + 1] = self.th[k as usize]; } else { placed = true; break; }
                k -= 1;
            }
            if !placed { k = -1; }
            self.th[(k + 1) as usize] = j;
        }
        self.ndtsrt = false;
    }

    fn errbd(&mut self, u: f64, cx: &mut f64) -> Result<f64, Limit> {
        self.counter()?;
        let mut xconst = u * self.sigsq;
        let mut sum1 = u * xconst;
        let u = 2.0 * u;
        for j in (0..self.r).rev() {
            let nj = self.n[j] as f64;
            let lj = self.lb[j];
            let ncj = self.nc[j];
            let x = u * lj;
            let y = 1.0 - x;
            xconst = xconst + lj * (ncj / y + nj) / y;
            sum1 = sum1 + ncj * square(x / y) + nj * (square(x) / y + log1(-x, false));
        }
        *cx = xconst;
        Ok(exp1(-0.5 * sum1))
    }

    fn ctff(&mut self, accx: f64, upn: &mut f64) -> Result<f64, Limit> {
        let mut u2 = *upn;
        let mut u1 = 0.0;
        let mut c1 = self.mean;
        let mut c2 = 0.0;
        let mut xconst = 0.0;
        let rb = 2.0 * (if u2 > 0.0 { self.lmax } else { self.lmin });
        let mut u = u2 / (1.0 + u2 * rb);
        while self.errbd(u, &mut c2)? > accx {
            u1 = u2;
            c1 = c2;
            u2 = 2.0 * u2;
            u = u2 / (1.0 + u2 * rb);
        }
        u = (c1 - self.mean) / (c2 - self.mean);
        while u < 0.9 {
            u = (u1 + u2) / 2.0;
            if self.errbd(u / (1.0 + u * rb), &mut xconst)? > accx {
                u1 = u;
                c1 = xconst;
            } else {
                u2 = u;
                c2 = xconst;
            }
            u = (c1 - self.mean) / (c2 - self.mean);
        }
        *upn = u2;
        Ok(c2)
    }

    fn truncation(&mut self, u: f64, tausq: f64) -> Result<f64, Limit> {
        self.counter()?;
        let (mut sum1, mut prod2, mut prod3, mut s) = (0.0, 0.0, 0.0, 0i32);
        let sum2 = (self.sigsq + tausq) * square(u);
        let mut prod1 = 2.0 * sum2;
        let u = 2.0 * u;
        for j in 0..self.r {
            let lj = self.lb[j];
            let ncj = self.nc[j];
            let nj = self.n[j];
            let x = square(u * lj);
            sum1 = sum1 + ncj * x / (1.0 + x);
            if x > 1.0 {
                prod2 = prod2 + nj as f64 * x.glibc_ln();
                prod3 = prod3 + nj as f64 * log1(x, true);
                s = s.wrapping_add(nj);
            } else {
                prod1 = prod1 + nj as f64 * log1(x, true);
            }
        }
        sum1 = 0.5 * sum1;
        prod2 = prod1 + prod2;
        prod3 = prod1 + prod3;
        let x = exp1(-sum1 - 0.25 * prod2) / PI;
        let y = exp1(-sum1 - 0.25 * prod3) / PI;
        let mut err1 = if s == 0 { 1.0 } else { x * 2.0 / s as f64 };
        let mut err2 = if prod3 > 1.0 { 2.5 * y } else { 1.0 };
        if err2 < err1 { err1 = err2; }
        let x = 0.5 * sum2;
        err2 = if x <= y { 1.0 } else { y / x };
        Ok(if err1 < err2 { err1 } else { err2 })
    }

    fn findu(&mut self, utx: &mut f64, accx: f64) -> Result<(), Limit> {
        const DIVIS: [f64; 4] = [2.0, 1.4, 1.2, 1.1];
        let mut ut = *utx;
        let mut u = ut / 4.0;
        if self.truncation(u, 0.0)? > accx {
            u = ut;
            while self.truncation(u, 0.0)? > accx {
                ut *= 4.0;
                u = ut;
            }
        } else {
            ut = u;
            u /= 4.0;
            while self.truncation(u, 0.0)? <= accx {
                ut = u;
                u /= 4.0;
            }
        }
        for d in DIVIS {
            u = ut / d;
            if self.truncation(u, 0.0)? <= accx { ut = u; }
        }
        *utx = ut;
        Ok(())
    }

    fn integrate(&mut self, nterm: i32, interv: f64, tausq: f64, mainx: bool) {
        let inpi = interv / PI;
        let mut k = nterm;
        while k >= 0 {
            let u = (k as f64 + 0.5) * interv;
            let mut sum1 = -2.0 * u * self.c;
            let mut sum2 = sum1.abs();
            let mut sum3 = -0.5 * self.sigsq * square(u);
            for j in (0..self.r).rev() {
                let nj = self.n[j] as f64;
                let x = 2.0 * self.lb[j] * u;
                let mut y = square(x);
                sum3 = sum3 - 0.25 * nj * log1(y, true);
                y = self.nc[j] * x / (1.0 + y);
                let z = nj * fast_libm::v231::atan(x) + y;
                sum1 = sum1 + z;
                sum2 = sum2 + z.abs();
                sum3 = sum3 - 0.5 * x * y;
            }
            let mut x = inpi * exp1(sum3) / u;
            if !mainx { x = x * (1.0 - exp1(-0.5 * tausq * square(u))); }
            sum1 = (0.5 * sum1).glibc_sin() * x;
            sum2 = 0.5 * sum2 * x;
            self.intl = self.intl + sum1;
            self.ersm = self.ersm + sum2;
            k -= 1;
        }
    }

    fn cfe(&mut self, x: f64) -> Result<f64, Limit> {
        self.counter()?;
        if self.ndtsrt { self.order(); }
        let mut axl = x.abs();
        let sxl = if x > 0.0 { 1.0 } else { -1.0 };
        let mut sum1 = 0.0;
        for j in (0..self.r).rev() {
            let t = self.th[j];
            if self.lb[t] * sxl > 0.0 {
                let lj = self.lb[t].abs();
                let axl1 = axl - lj * (self.n[t] as f64 + self.nc[t]);
                let axl2 = lj / LOG28;
                if axl1 > axl2 {
                    axl = axl1;
                } else {
                    if axl > axl2 { axl = axl2; }
                    sum1 = (axl - axl1) / lj;
                    for k in (0..j).rev() { sum1 = sum1 + (self.n[self.th[k]] as f64 + self.nc[self.th[k]]); }
                    break;
                }
            }
        }
        if sum1 > 100.0 {
            self.fail = true;
            Ok(1.0)
        } else {
            Ok(pow2(sum1 / 4.0) / (PI * square(axl)))
        }
    }
}

/// `pow(2.0, x)` as the package's library computes it.
fn pow2(x: f64) -> f64 { fast_libm::pow(2.0, x) }

/// What `qfc` writes into its last three arguments.
#[derive(Clone, Debug, PartialEq)]
pub struct QfcOut {
    /// The seven numbers of `trace`: the absolute sum, the total number of integration terms,
    /// the number of integrations, the integration interval of the main integration, the
    /// truncation point of the initial integration, the standard deviation of the initial
    /// convergence factor, and the number of calls of the counted routines.
    pub trace: [f64; 7],
    /// 0, or 1: the accuracy asked for is not reached; 2: round-off may be significant;
    /// 3: an invalid argument; 4: more than `lim` calls; 5: out of memory (never here).
    pub ifault: i32,
    /// P(Q < c), or -1 where no value was reached (fault 4, and the faults 1 and 3).
    pub res: f64,
}

/// `qfc(lb, nc, n, r, sigma, c, lim, acc, trace, ifault, res)`: the probability that
/// `sum_j lb[j] X_j + sigma X_0` is below `c`, where `X_j` is chi-squared with `n[j]` degrees
/// of freedom and noncentrality `nc[j]` and `X_0` standard normal; at most `lim` terms and an
/// error bound `acc`.
pub fn qfc(lb: &[f64], nc: &[f64], n: &[i32], sigma: f64, c: f64, lim: i32, acc: f64) -> QfcOut {
    let r = lb.len();
    assert!(nc.len() == r && n.len() == r, "qfc: lb, nc and n have the same length");
    let mut q = Qfc { sigsq: 0.0, lmax: 0.0, lmin: 0.0, mean: 0.0, c, intl: 0.0, ersm: 0.0, count: 0, r, lim, ndtsrt: true, fail: false, n, th: vec![0; r], lb, nc };
    let mut trace = [0.0f64; 7];
    let mut ifault = 0;
    let mut qfval = -1.0;
    if body(&mut q, sigma, acc, &mut trace, &mut ifault, &mut qfval).is_err() {
        // the original's qfval is a local that the jump back leaves at -1: every assignment to
        // it is followed by the end of the routine
        ifault = 4;
        qfval = -1.0;
    }
    trace[6] = q.count as f64;
    QfcOut { trace, ifault, res: qfval }
}

fn body(q: &mut Qfc, sigma: f64, acc: f64, trace: &mut [f64; 7], ifault: &mut i32, qfval: &mut f64) -> Result<(), Limit> {
    const RATS: [f64; 4] = [1.0, 2.0, 4.0, 8.0];
    let mut acc1 = acc;
    let mut xlim = q.lim as f64;
    q.sigsq = square(sigma);
    let mut sd = q.sigsq;
    for j in 0..q.r {
        let nj = q.n[j];
        let lj = q.lb[j];
        let ncj = q.nc[j];
        if nj < 0 || ncj < 0.0 { *ifault = 3; return Ok(()); }
        sd = sd + square(lj) * (2i32.wrapping_mul(nj) as f64 + 4.0 * ncj);
        q.mean = q.mean + lj * (nj as f64 + ncj);
        if q.lmax < lj { q.lmax = lj; } else if q.lmin > lj { q.lmin = lj; }
    }
    if sd == 0.0 {
        *qfval = if q.c > 0.0 { 1.0 } else { 0.0 };
        return Ok(());
    }
    if q.lmin == 0.0 && q.lmax == 0.0 && sigma == 0.0 { *ifault = 3; return Ok(()); }
    sd = sd.sqrt();
    let almx = if q.lmax < -q.lmin { -q.lmin } else { q.lmax };
    let mut utx = 16.0 / sd;
    let mut up = 4.5 / sd;
    let mut un = -up;
    q.findu(&mut utx, 0.5 * acc1)?;
    if q.c != 0.0 && almx > 0.07 * sd {
        let tausq = 0.25 * acc1 / q.cfe(q.c)?;
        if q.fail {
            q.fail = false;
        } else if q.truncation(utx, tausq)? < 0.2 * acc1 {
            q.sigsq = q.sigsq + tausq;
            q.findu(&mut utx, 0.25 * acc1)?;
            trace[5] = tausq.sqrt();
        }
    }
    trace[4] = utx;
    acc1 = 0.5 * acc1;
    let (intv, xnt) = loop {
        let d1 = q.ctff(acc1, &mut up)? - q.c;
        if d1 < 0.0 { *qfval = 1.0; return Ok(()); }
        let d2 = q.c - q.ctff(acc1, &mut un)?;
        if d2 < 0.0 { *qfval = 0.0; return Ok(()); }
        let intv = 2.0 * PI / (if d1 > d2 { d1 } else { d2 });
        let xnt = utx / intv;
        let xntm = 3.0 / acc1.sqrt();
        if xnt > xntm * 1.5 {
            if xntm > xlim { *ifault = 1; return Ok(()); }
            let ntm = c_int((xntm + 0.5).floor());
            let intv1 = utx / ntm as f64;
            let x = 2.0 * PI / intv1;
            if x <= q.c.abs() { break (intv, xnt); }
            let tausq = 0.33 * acc1 / (1.1 * (q.cfe(q.c - x)? + q.cfe(q.c + x)?));
            if q.fail { break (intv, xnt); }
            acc1 = 0.67 * acc1;
            q.integrate(ntm, intv1, tausq, false);
            xlim = xlim - xntm;
            q.sigsq = q.sigsq + tausq;
            trace[2] = trace[2] + 1.0;
            trace[1] = trace[1] + ntm as f64 + 1.0;
            q.findu(&mut utx, 0.25 * acc1)?;
            acc1 = 0.75 * acc1;
            continue;
        }
        break (intv, xnt);
    };
    trace[3] = intv;
    if xnt > xlim { *ifault = 1; return Ok(()); }
    let nt = c_int((xnt + 0.5).floor());
    q.integrate(nt, intv, 0.0, true);
    trace[2] = trace[2] + 1.0;
    trace[1] = trace[1] + nt as f64 + 1.0;
    *qfval = 0.5 - q.intl;
    trace[0] = q.ersm;
    let up = q.ersm;
    let x = up + acc / 10.0;
    for rj in RATS { if rj * x == rj * up { *ifault = 2; } }
    Ok(())
}
