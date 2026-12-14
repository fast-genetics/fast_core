// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! CHOLMOD 5.2.0 (Timothy A. Davis; the Cholesky and Utility modules, LGPL-2.1-or-later) as
//! Matrix 1.7-6 bundles and configures it, for a real symmetric matrix of which one triangle
//! is stored: `cholmod_analyze`, `cholmod_factorize` and `cholmod_solve` for the simplicial
//! `L D L'` factorisation with a fill-reducing permutation.
//!
//! **Analysis** (`cholmod_analyze` with the default strategy, `nmethods = 0`, and
//! `postorder = TRUE`): AMD on the pattern of `A + A'` without the diagonal, as
//! `cholmod_copy` lays it out ([`amd`]); then the elimination tree and the column counts of
//! the permuted matrix, and a postorder of the tree weighted by the column counts
//! (`cholmod_postorder`), which is combined with AMD's permutation. The library goes on to
//! try METIS when AMD's ordering needs at least 500 operations per entry of `L` and `L` has
//! at least five times the entries of the triangle of `A`; METIS is not here, and such a
//! matrix is refused ([`Error::Metis`]).
//!
//! **Factorisation** (`cholmod_rowfac`, real, `L D L'`): row by row of `L`, on the permuted
//! upper triangle. The order in which a row's entries are computed is the order in which the
//! elimination tree is walked from the entries of the column of `A`, and that is the order
//! in which `cholmod_ptranspose` left them: sorted when the upper triangle of `A` was given
//! (two transpositions), in the order of the old columns when the lower one was (one). The
//! two therefore give different last bits, as they do in the library. No pivot is refused
//! for its sign; a pivot that is exactly zero stops the factorisation
//! ([`Error::ZeroPivot`]).
//!
//! **Solve** (`cholmod_solve` with `CHOLMOD_A`, as `cholmod_spsolve` calls it): `P' L D L' P
//! x = b`. The forward solve takes one, two or three columns of `L` at a time when the
//! columns after the first have its pattern less the leading rows (and it has at least four
//! entries); the sums inside such a group are in the order of
//! `t_cholmod_lsolve_template.c`. The backward solve (`t_cholmod_ltsolve_template.c`) does
//! the same with up to three columns when the library solves one, two or three right-hand
//! sides at once, and with up to two when it solves four: it takes the columns of `b` four
//! at a time, so that the fifth of five is solved as one alone and the first four are not,
//! and the two forms differ in the last bits.
//!
//! The answer key is `tests/fixtures/solve.txt`, made by `validation/cholmod/make_key.R`
//! from Matrix itself.
pub mod amd;

use amd::EMPTY;

/// Why a matrix is not factorised here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// A pivot of the `L D L'` factorisation is exactly zero: `minor` (counted from 0) is the
    /// row of the permuted matrix. CHOLMOD reports "not positive definite" and Matrix the
    /// error "leading principal minor of order `minor + 1` is zero".
    ZeroPivot { minor: usize },
    /// AMD's ordering is poor by CHOLMOD's measure, where the library would try METIS as
    /// well and keep the better of the two. METIS is not ported.
    Metis,
    /// The input is not a valid matrix (the message says why).
    Invalid(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Error::ZeroPivot { minor } => write!(f, "leading principal minor of order {} is zero", minor + 1),
            Error::Metis => write!(f, "CHOLMOD would try METIS for this matrix, which is not ported"),
            Error::Invalid(m) => write!(f, "{m}"),
        }
    }
}
impl std::error::Error for Error {}

/// One triangle of a symmetric matrix by columns (`cholmod_sparse` with `stype` 1 or -1,
/// packed). Entries outside the triangle are ignored, as the library ignores them. The row
/// indices of a column need not be sorted, but their order is part of the result.
#[derive(Clone, Copy)]
pub struct Sym<'a> {
    pub n: usize,
    /// `true` for `stype = 1` (the upper triangle is stored), `false` for `stype = -1`.
    pub upper: bool,
    pub p: &'a [usize],
    pub i: &'a [usize],
    pub x: &'a [f64],
}

/// The result of `cholmod_analyze`: the permutation and the number of entries of every
/// column of `L`.
#[derive(Debug, Clone)]
pub struct Symbolic {
    pub n: usize,
    /// `L->Perm`: row and column `perm[k]` of `A` is row and column `k` of the factorised matrix.
    pub perm: Vec<usize>,
    /// `L->ColCount`.
    pub colcount: Vec<usize>,
    /// The elimination tree of the permuted matrix (`usize::MAX` for a root).
    pub parent: Vec<usize>,
    /// AMD's estimates, which decide whether METIS is tried: operations, entries of `L`,
    /// entries of the triangle of `A`.
    pub fl: f64,
    pub lnz: f64,
    pub anz: f64,
}

/// A simplicial numeric `L D L'` factor, packed and monotonic as Matrix asks for it
/// (`final_pack`, `final_monotonic`): column `j` of `L` is `i[p[j]..p[j + 1]]` with the rows
/// ascending, its first entry is the diagonal and holds `D[j]`.
#[derive(Debug, Clone)]
pub struct Factor {
    pub n: usize,
    pub perm: Vec<usize>,
    pub colcount: Vec<usize>,
    pub p: Vec<usize>,
    pub i: Vec<u32>,
    pub x: Vec<f64>,
    // workspace of the factorisation, kept for the next one
    flag: Vec<u32>,
    stack: Vec<u32>,
    w: Vec<f64>,
    pinv: Vec<u32>,
    sp: Vec<usize>,
    si: Vec<u32>,
    sx: Vec<f64>,
    tp: Vec<usize>,
    ti: Vec<u32>,
    tx: Vec<f64>,
    wi: Vec<usize>,
    nz: Vec<usize>,
    /// Whether every entry of the factor is finite.
    finite: bool,
}

// ---------------------------------------------------------------------------------------------
// the pattern for AMD

/// `cholmod_copy (A, 0, -2)` of a symmetric matrix: the pattern of both triangles without
/// the diagonal, in the order the library writes it, with room for `nnz / 2 + n` more
/// entries. Returns the column starts (n + 1), the row indices and the number of entries.
fn copy_both_triangles(a: &Sym) -> (Vec<i32>, Vec<i32>, usize) {
    let n = a.n;
    let mut wj = vec![0usize; n];
    let mut cnz = 0usize;
    for j in 0..n {
        for p in a.p[j]..a.p[j + 1] {
            let i = a.i[p];
            if i == j { continue; }
            if (a.upper && i < j) || (!a.upper && i > j) {
                wj[j] += 1;
                wj[i] += 1;
                cnz += 2;
            }
        }
    }
    let cnzmax = cnz + cnz / 2 + n;
    let mut cp = vec![0i32; n + 1];
    let mut s = 0usize;
    for j in 0..n {
        cp[j] = s as i32;
        s += wj[j];
        wj[j] = cp[j] as usize;
    }
    cp[n] = s as i32;
    let mut ci = vec![0i32; cnzmax.max(1)];
    for j in 0..n {
        for p in a.p[j]..a.p[j + 1] {
            let i = a.i[p];
            if a.upper { if i > j { continue; } } else if i < j { continue; }
            if i == j { continue; }
            ci[wj[j]] = i as i32;
            wj[j] += 1;
            ci[wj[i]] = j as i32;
            wj[i] += 1;
        }
    }
    (cp, ci, cnz)
}

/// `cholmod_amd` of a symmetric matrix: the permutation, and `Common->fl`, `lnz`, `anz`.
fn cholmod_amd(a: &Sym) -> (Vec<i32>, f64, f64, f64) {
    let n = a.n;
    let (mut cp, mut ci, cnz) = copy_both_triangles(a);
    let mut len: Vec<i32> = (0..n).map(|j| cp[j + 1] - cp[j]).collect();
    let anz = (cnz / 2 + n) as f64;
    let iwlen = cnz + cnz / 2 + n;
    let mut perm = vec![0i32; n];
    let (mut nv, mut next, mut head, mut elen, mut degree, mut w) = (vec![0i32; n], vec![0i32; n], vec![EMPTY; n + 1], vec![0i32; n], vec![0i32; n], vec![0i32; n]);
    // Common->method [1]: prune_dense = 10, aggressive = TRUE
    let info = amd::amd_2(n as i32, &mut cp, &mut ci, &mut len, iwlen as i32, cnz as i32, &mut nv, &mut next, &mut perm, &mut head, &mut elen, &mut degree, &mut w, 10.0, true);
    let fl = info.ndiv + 2.0 * info.nms_ldl + n as f64;
    let lnz = n as f64 + info.lnz;
    (perm, fl, lnz, anz)
}

// ---------------------------------------------------------------------------------------------
// the permuted upper triangle

/// `cholmod_transpose_sym` with a permutation: `C = A(p,p)'`, where `C` stores the other
/// triangle. The entries of a column of `C` are in the order of the old columns.
#[allow(clippy::too_many_arguments)]
fn transpose_sym_permuted(n: usize, upper: bool, ap: &[usize], ai: &[usize], ax: Option<&[f64]>, pinv: &[u32], cp: &mut Vec<usize>, ci: &mut Vec<u32>, cx: &mut Vec<f64>, wi: &mut Vec<usize>) {
    cp.clear();
    cp.resize(n + 1, 0);
    // the place of an entry: the column of C it goes to
    let place = |jold: usize, iold: usize| -> Option<(usize, usize)> {
        let (jnew, inew) = (pinv[jold] as usize, pinv[iold] as usize);
        if upper {
            if iold > jold { return None; }
            Some(if inew < jnew { (inew, jnew) } else { (jnew, inew) })
        } else {
            if iold < jold { return None; }
            Some(if inew > jnew { (inew, jnew) } else { (jnew, inew) })
        }
    };
    for jold in 0..n {
        for pa in ap[jold]..ap[jold + 1] {
            if let Some((col, _)) = place(jold, ai[pa]) { cp[col + 1] += 1; }
        }
    }
    for j in 0..n { cp[j + 1] += cp[j]; }
    let nz = cp[n];
    ci.clear();
    ci.resize(nz, 0);
    if ax.is_some() { cx.clear(); cx.resize(nz, 0.0); }
    wi.clear();
    wi.extend_from_slice(&cp[..n]);
    for jold in 0..n {
        for pa in ap[jold]..ap[jold + 1] {
            if let Some((col, row)) = place(jold, ai[pa]) {
                let pc = wi[col];
                wi[col] += 1;
                ci[pc] = row as u32;
                if let Some(ax) = ax { cx[pc] = ax[pa]; }
            }
        }
    }
}

/// `cholmod_transpose_sym` without a permutation, of a stored lower triangle: the upper
/// triangle of the same matrix, the rows of every column ascending.
#[allow(clippy::too_many_arguments)]
fn transpose_lower(n: usize, ap: &[usize], ai: &[u32], ax: Option<&[f64]>, cp: &mut Vec<usize>, ci: &mut Vec<u32>, cx: &mut Vec<f64>, wi: &mut Vec<usize>) {
    cp.clear();
    cp.resize(n + 1, 0);
    for j in 0..n {
        for pa in ap[j]..ap[j + 1] {
            let i = ai[pa] as usize;
            if i < j { continue; }
            cp[i + 1] += 1;
        }
    }
    for j in 0..n { cp[j + 1] += cp[j]; }
    let nz = cp[n];
    ci.clear();
    ci.resize(nz, 0);
    if ax.is_some() { cx.clear(); cx.resize(nz, 0.0); }
    wi.clear();
    wi.extend_from_slice(&cp[..n]);
    for j in 0..n {
        for pa in ap[j]..ap[j + 1] {
            let i = ai[pa] as usize;
            if i < j { continue; }
            let pc = wi[i];
            wi[i] += 1;
            ci[pc] = j as u32;
            if let Some(ax) = ax { cx[pc] = ax[pa]; }
        }
    }
}

/// The matrix `S` that `cholmod_factorize` hands to `cholmod_rowfac`: the upper triangle of
/// `A(p,p)`. From a stored lower triangle it is one permuted transposition (the columns
/// unsorted), from a stored upper triangle a permuted transposition and a plain one (sorted).
/// Returns whether the columns are sorted.
#[allow(clippy::too_many_arguments)]
fn permuted_upper(a: &Sym, values: bool, pinv: &[u32], sp: &mut Vec<usize>, si: &mut Vec<u32>, sx: &mut Vec<f64>, tp: &mut Vec<usize>, ti: &mut Vec<u32>, tx: &mut Vec<f64>, wi: &mut Vec<usize>) -> bool {
    let ax = if values { Some(a.x) } else { None };
    if a.upper {
        transpose_sym_permuted(a.n, true, a.p, a.i, ax, pinv, tp, ti, tx, wi);
        transpose_lower(a.n, tp, ti, if values { Some(&tx[..]) } else { None }, sp, si, sx, wi);
        true
    } else {
        transpose_sym_permuted(a.n, false, a.p, a.i, ax, pinv, sp, si, sx, wi);
        false
    }
}

// ---------------------------------------------------------------------------------------------
// the elimination tree, the column counts, the weighted postorder

const ROOT: usize = usize::MAX;

/// `cholmod_etree` of an upper triangle.
fn etree(n: usize, sp: &[usize], si: &[u32]) -> Vec<usize> {
    let mut parent = vec![ROOT; n];
    let mut ancestor = vec![ROOT; n];
    for j in 0..n {
        for p in sp[j]..sp[j + 1] {
            let mut k = si[p] as usize;
            if k >= j { continue; }
            loop {
                let a = ancestor[k];
                if a == j { break; }
                ancestor[k] = j;
                if a == ROOT { parent[k] = j; break; }
                k = a;
            }
        }
    }
    parent
}

/// The number of entries of every column of `L` (what `cholmod_rowcolcounts` returns in
/// `ColCount`), by walking the pattern of every row of `L` in the elimination tree.
fn colcounts(n: usize, sp: &[usize], si: &[u32], parent: &[usize]) -> Vec<usize> {
    let mut count = vec![1usize; n];
    let mut mark = vec![ROOT; n];
    for k in 0..n {
        mark[k] = k;
        for p in sp[k]..sp[k + 1] {
            let mut i = si[p] as usize;
            while i < k && mark[i] != k {
                count[i] += 1;
                mark[i] = k;
                i = parent[i];
            }
        }
    }
    count
}

/// `cholmod_postorder` with weights: the children of a node in ascending order of weight
/// (a bucket sort that keeps, among equal weights, the higher-numbered child first), then a
/// depth-first walk from every root in turn.
fn postorder_weighted(n: usize, parent: &[usize], weight: &[usize]) -> Vec<usize> {
    let e = EMPTY;
    let mut head = vec![e; n];
    let mut next = vec![e; n];
    let mut whead = vec![e; n];
    for j in 0..n {
        if parent[j] != ROOT {
            let w = weight[j].min(n - 1);
            next[j] = whead[w];
            whead[w] = j as i32;
        }
    }
    for w in (0..n).rev() {
        let mut j = whead[w];
        while j != e {
            let nextj = next[j as usize];
            let p = parent[j as usize];
            next[j as usize] = head[p];
            head[p] = j;
            j = nextj;
        }
    }
    let mut post = Vec::with_capacity(n);
    let mut pstack: Vec<usize> = Vec::new();
    for j in 0..n {
        if parent[j] == ROOT {
            pstack.push(j);
            while let Some(&p) = pstack.last() {
                let c = head[p];
                if c == e {
                    pstack.pop();
                    post.push(p);
                } else {
                    head[p] = next[c as usize];
                    pstack.push(c as usize);
                }
            }
        }
    }
    post
}

/// `cholmod_analyze` as Matrix calls it for `Cholesky(A, perm = TRUE, super = FALSE)`.
pub fn analyze(a: &Sym) -> Result<Symbolic, Error> {
    let n = a.n;
    if a.p.len() != n + 1 || a.i.len() < a.p[n] { return Err(Error::Invalid("the column starts and the row indices do not fit".into())); }
    if n > i32::MAX as usize / 8 || a.p[n] > i32::MAX as usize / 4 { return Err(Error::Invalid("problem too large".into())); }
    if a.i[..a.p[n]].iter().any(|&i| i >= n) { return Err(Error::Invalid("a row index is out of range".into())); }
    if n == 0 { return Ok(Symbolic { n, perm: vec![], colcount: vec![], parent: vec![], fl: 0.0, lnz: 0.0, anz: 0.0 }); }
    let (perm_amd, fl, lnz, anz) = cholmod_amd(a);
    // the default strategy stops at AMD when its ordering is good by either measure
    if !(fl < 500.0 * lnz || lnz < 5.0 * anz) { return Err(Error::Metis); }
    let mut pinv = vec![0u32; n];
    for (k, &i) in perm_amd.iter().enumerate() { pinv[i as usize] = k as u32; }
    let (mut sp, mut si, mut sx, mut tp, mut ti, mut tx, mut wi) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    permuted_upper(a, false, &pinv, &mut sp, &mut si, &mut sx, &mut tp, &mut ti, &mut tx, &mut wi);
    let parent = etree(n, &sp, &si);
    let cc = colcounts(n, &sp, &si, &parent);
    let post = postorder_weighted(n, &parent, &cc);
    debug_assert_eq!(post.len(), n);
    let perm: Vec<usize> = post.iter().map(|&k| perm_amd[k] as usize).collect();
    let colcount: Vec<usize> = post.iter().map(|&k| cc[k]).collect();
    let mut invpost = vec![0usize; n];
    for (k, &o) in post.iter().enumerate() { invpost[o] = k; }
    let newparent: Vec<usize> = post.iter().map(|&o| if parent[o] == ROOT { ROOT } else { invpost[parent[o]] }).collect();
    Ok(Symbolic { n, perm, colcount, parent: newparent, fl, lnz, anz })
}

// ---------------------------------------------------------------------------------------------
// the numeric factorisation

impl Factor {
    /// `cholmod_factorize` after [`analyze`], with `final_ll = FALSE`, `final_pack` and
    /// `final_monotonic`: the simplicial `L D L'` factorisation of `A(perm, perm)`.
    pub fn new(sym: &Symbolic, a: &Sym) -> Result<Factor, Error> {
        let n = sym.n;
        let mut p = vec![0usize; n + 1];
        for j in 0..n { p[j + 1] = p[j] + sym.colcount[j]; }
        let nz = p[n];
        let mut pinv = vec![0u32; n];
        for (k, &i) in sym.perm.iter().enumerate() { pinv[i] = k as u32; }
        let mut f = Factor {
            n, perm: sym.perm.clone(), colcount: sym.colcount.clone(), p, i: vec![0u32; nz], x: vec![0.0; nz],
            flag: vec![u32::MAX; n], stack: vec![0u32; n], w: vec![0.0; n], pinv,
            sp: Vec::new(), si: Vec::new(), sx: Vec::new(), tp: Vec::new(), ti: Vec::new(), tx: Vec::new(), wi: Vec::new(), nz: vec![1; n], finite: false,
        };
        f.refactor(a)?;
        Ok(f)
    }

    /// The factorisation again for a matrix with the same pattern (in the same order) and
    /// other values, without the analysis and, after the first time, without allocation:
    /// what analysing and factorising the new matrix gives, since the analysis reads the
    /// pattern only. After an `Err` the factor is not to be used.
    pub fn refactor(&mut self, a: &Sym) -> Result<(), Error> {
        let n = self.n;
        if a.n != n { return Err(Error::Invalid("the matrix has another order than the factor".into())); }
        self.finite = false;
        let sorted = permuted_upper(a, true, &self.pinv, &mut self.sp, &mut self.si, &mut self.sx, &mut self.tp, &mut self.ti, &mut self.tx, &mut self.wi);
        let (sp, si, sx) = (&self.sp, &self.si, &self.sx);
        let (lp, li, lx) = (&self.p, &mut self.i, &mut self.x);
        let (flag, stack, w) = (&mut self.flag, &mut self.stack, &mut self.w);
        for v in flag.iter_mut() { *v = u32::MAX; }
        for v in w.iter_mut() { *v = 0.0; }
        // the entries of every column of L so far; the diagonal is there from the start
        let lnz = &mut self.nz;
        let full = &self.colcount;
        for v in lnz.iter_mut() { *v = 1; }
        let mut minor = n;
        for k in 0..n {
            // the pattern of row k of L: the nodes reached in the elimination tree from the
            // entries of column k of S, each path put before the ones found earlier
            let mut top = n;
            flag[k] = k as u32;
            for p in sp[k]..sp[k + 1] {
                let i0 = si[p] as usize;
                if i0 <= k {
                    w[i0] = sx[p];
                    let mut len = 0usize;
                    let mut i = i0;
                    while i < k && flag[i] != k as u32 {
                        stack[len] = i as u32;
                        len += 1;
                        flag[i] = k as u32;
                        // the parent of i: the row of the first entry below the diagonal
                        i = if lnz[i] > 1 { li[lp[i] + 1] as usize } else { usize::MAX };
                    }
                    while len > 0 {
                        top -= 1;
                        len -= 1;
                        stack[top] = stack[len];
                    }
                } else if sorted {
                    break;
                }
            }
            let mut dk = w[k] + 0.0;
            w[k] = 0.0;
            for s in top..n {
                let i = stack[s] as usize;
                let y = w[i];
                w[i] = 0.0;
                let cnt = lnz[i];
                let p0 = lp[i];
                let pend = p0 + cnt;
                let di = lx[p0];
                let l;
                if i >= minor || di == 0.0 {
                    l = 0.0;
                } else {
                    for q in p0 + 1..pend { w[li[q] as usize] -= lx[q] * y; }
                    l = y / di;
                    dk -= l * y;
                }
                if pend >= lp[i + 1] { return Err(Error::Invalid("the matrix has another pattern than the factor".into())); }
                li[pend] = k as u32;
                lx[pend] = l;
                lnz[i] = cnt + 1;
            }
            let p0 = lp[k];
            li[p0] = k as u32;
            if k >= minor {
                dk = 0.0;
            } else if dk == 0.0 {
                dk = 0.0;
                minor = k;
            }
            lx[p0] = dk;
        }
        if minor < n { return Err(Error::ZeroPivot { minor }); }
        if lnz != full { return Err(Error::Invalid("the matrix has another pattern than the factor".into())); }
        self.finite = lx.iter().all(|v| v.is_finite());
        Ok(())
    }

    /// `D` of `L D L'`.
    pub fn d(&self) -> Vec<f64> { (0..self.n).map(|j| self.x[self.p[j]]).collect() }

    /// `cholmod_solve (CHOLMOD_A, L, b)` for a `b` of one column: `x` with `A x = b`. `y` is
    /// workspace of the same length. `b` and `x` are in the order of `A`. No allocation.
    pub fn solve_into(&self, b: &[f64], x: &mut [f64], y: &mut [f64]) {
        let n = self.n;
        assert!(b.len() == n && x.len() == n && y.len() == n, "solve_into: vectors of the order of the matrix");
        for k in 0..n { y[k] = b[self.perm[k]]; }
        self.solve_permuted(y, false);
        for k in 0..n { x[self.perm[k]] = y[k]; }
    }

    /// The two triangular solves on a vector in the order of the factor: `L D L' y = y`.
    /// `four` says that the library solves this column together with three others (it takes
    /// the columns of `b` four at a time): then the backward solve groups at most two
    /// columns of `L`, otherwise up to three, and the last bits differ.
    pub fn solve_permuted(&self, x: &mut [f64], four: bool) {
        let n = self.n;
        let (lp, li, lx) = (&self.p[..], &self.i[..], &self.x[..]);
        let cnt = |j: usize| lp[j + 1] - lp[j];
        // L y = b (the unit diagonal is not stored: its place holds D). Columns of L whose
        // entries of y are zero change nothing and are passed over: a zero times a finite
        // entry of L is a zero, and taking it from an entry leaves the entry as it is. (An
        // entry of y is never a negative zero here: none comes in, and a difference that is
        // zero is a positive one.) This is where a right-hand side with few entries saves time.
        let skip = self.finite && x.iter().all(|v| !(*v == 0.0 && v.is_sign_negative()));
        let mut j = 0;
        while j < n {
            let p = lp[j];
            let lnz = cnt(j);
            let pend = p + lnz;
            if lnz < 4 || lnz != cnt(j + 1) + 1 || li[p + 1] as usize != j + 1 {
                let y = x[j];
                if !(skip && y == 0.0) { for q in p + 1..pend { x[li[q] as usize] -= lx[q] * y; } }
                j += 1;
            } else if lnz != cnt(j + 2) + 2 || li[p + 2] as usize != j + 2 {
                if skip && x[j] == 0.0 && x[j + 1] == 0.0 { j += 2; continue; }
                let mut q = lp[j + 1];
                let y0 = x[j];
                let y1 = x[j + 1] - lx[p + 1] * y0;
                x[j + 1] = y1;
                q += 1;
                for pp in p + 2..pend {
                    x[li[pp] as usize] -= lx[pp] * y0 + lx[q] * y1;
                    q += 1;
                }
                j += 2;
            } else {
                if skip && x[j] == 0.0 && x[j + 1] == 0.0 && x[j + 2] == 0.0 { j += 3; continue; }
                let mut q = lp[j + 1];
                let mut r = lp[j + 2];
                let y0 = x[j];
                let y1 = x[j + 1] - lx[p + 1] * y0;
                let y2 = x[j + 2] - lx[p + 2] * y0 - lx[q + 1] * y1;
                x[j + 1] = y1;
                x[j + 2] = y2;
                q += 2;
                r += 1;
                for pp in p + 3..pend {
                    x[li[pp] as usize] -= lx[pp] * y0 + lx[q] * y1 + lx[r] * y2;
                    q += 1;
                    r += 1;
                }
                j += 3;
            }
        }
        // D L' x = y
        let mut j = n;
        while j > 0 {
            let c = j - 1;
            let p = lp[c];
            let lnz = cnt(c);
            let pend = p + lnz;
            if c < 4 || lnz + 1 != cnt(c - 1) || li[lp[c - 1] + 1] as usize != c {
                let d = lx[p];
                let mut y = x[c] / d;
                for q in p + 1..pend { y -= lx[q] * x[li[q] as usize]; }
                x[c] = y;
                j -= 1;
            } else if four || lnz + 2 != cnt(c - 2) || li[lp[c - 2] + 2] as usize != c {
                let mut q = lp[c - 1];
                let (d0, d1) = (lx[p], lx[q]);
                let t = lx[q + 1];
                let mut y0 = x[c] / d0;
                let mut y1 = x[c - 1] / d1;
                q += 2;
                for pp in p + 1..pend {
                    let xi = x[li[pp] as usize];
                    y0 -= lx[pp] * xi;
                    y1 -= lx[q] * xi;
                    q += 1;
                }
                y1 -= t * y0;
                x[c] = y0;
                x[c - 1] = y1;
                j -= 2;
            } else {
                let mut q = lp[c - 1];
                let mut r = lp[c - 2];
                let (d0, d1, d2) = (lx[p], lx[q], lx[r]);
                let (t0, t1, t2) = (lx[q + 1], lx[r + 1], lx[r + 2]);
                let mut y0 = x[c] / d0;
                let mut y1 = x[c - 1] / d1;
                let mut y2 = x[c - 2] / d2;
                q += 2;
                r += 3;
                for pp in p + 1..pend {
                    let xi = x[li[pp] as usize];
                    y0 -= lx[pp] * xi;
                    y1 -= lx[q] * xi;
                    y2 -= lx[r] * xi;
                    q += 1;
                    r += 1;
                }
                y1 -= t0 * y0;
                y2 -= t2 * y0 + t1 * y1;
                x[c - 2] = y2;
                x[c - 1] = y1;
                x[c] = y0;
                j -= 3;
            }
        }
    }
}
