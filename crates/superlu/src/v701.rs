// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE and THIRD_PARTY.md.
//! SuperLU 7.0.1's `dgssv` as Armadillo's `spsolve()` calls it, over OpenBLAS 0.3.34 with the
//! Haswell kernels on one thread ([`fast_openblas::v0334`]).
//!
//! The options are those of `set_default_options` with `Equil = NO`, `SymmetricMode = NO`,
//! `DiagPivotThresh = 1.0` and `ColPerm = COLAMD`: no equilibration, no iterative refinement,
//! partial pivoting that keeps the diagonal element when it is as large as the largest. The
//! tuning values are those of `SRC/sp_ienv.c` (panel of 20 columns, relaxed supernodes of
//! fewer than 10 descendants, at most 200 columns in a supernode, 2-D block updates for
//! supernodes of at least 100 columns with more than 200 rows below).
//!
//! What is followed, file by file: `dgssv.c`, `get_perm_c.c` (`get_colamd`), `colamd.c`,
//! `sp_preorder.c`, `sp_coletree.c` (`sp_coletree`, `TreePostorder`), `relax_snode.c`,
//! `dgstrf.c`, `dsnode_dfs.c`, `dsnode_bmod.c`, `dpanel_dfs.c`, `dpanel_bmod.c`,
//! `dcolumn_dfs.c`, `dcolumn_bmod.c`, `dcopy_to_ucol.c`, `dpivotL.c`, `dpruneL.c`, `util.c`
//! (`fixupL`, `resetrep_col`) and `dgstrs.c`. The library's own memory management
//! (`dmemory.c`) is replaced by vectors that grow; every index and every order of operations
//! is kept. The library as installed is compiled without fused multiply-adds (plain SSE2), so
//! the loops written in C here are products and sums in the order of the source; the dense
//! kernels are the BLAS calls the library makes when built with `USE_VENDOR_BLAS`:
//! `dtrsv('L','N','U')` and `dgemv('N')` in the factorization, `dtrsm('L','L','N','U')`,
//! `dgemm('N','N')` and `dtrsm('L','U','N','N')` in the solve.
//!
//! The answer key is `tests/fixtures/dgssv_key.txt`, from the library itself
//! (`validation/superlu/make_key.sh`).

mod colamd;

use fast_openblas::v0334 as blas;

const EMPTY: i32 = -1;
/// `sp_ienv(1)`: the panel size.
const PANEL_SIZE: usize = 20;
/// `sp_ienv(2)`: the relaxation parameter.
const RELAX: i32 = 10;
/// `sp_ienv(3)`: the largest number of columns of a supernode.
const MAXSUPER: usize = 200;
/// `sp_ienv(4)` and `sp_ienv(5)`: rows and columns from which a 2-D block update is made.
const ROWBLK: usize = 200;
const COLBLK: usize = 100;

/// What `dgssv` gives back.
#[derive(Clone, Debug)]
pub struct Dgssv {
    /// The solution (the right-hand side unchanged when `info != 0`).
    pub x: Vec<f64>,
    /// The column permutation: column `j` of `A` is column `perm_c[j]` of `A Pc` (COLAMD's
    /// order followed by the postorder of the column elimination tree).
    pub perm_c: Vec<i32>,
    /// The row permutation of the partial pivoting: row `i` of `A` is row `perm_r[i]` of `Pr A`.
    pub perm_r: Vec<i32>,
    /// 0, or `i > 0` when `U(i, i)` is exactly zero (the factorization was completed, no
    /// solution was computed).
    pub info: i32,
}

/// `dgssv(&options, &A, perm_c, perm_r, &L, &U, &B, &stat, &info)` for a square matrix `A`
/// of order `n` in compressed-column form (`values` and `row_indices` column after column,
/// `col_ptr` with `n + 1` entries) and one right-hand side `b`, with the options named at the
/// top of this module.
///
/// Panics where the library stops the program: when COLAMD refuses the matrix (a row index
/// outside `0..n`, column pointers that decrease).
pub fn dgssv(n: usize, values: &[f64], row_indices: &[usize], col_ptr: &[usize], b: &[f64]) -> Dgssv {
    assert!(col_ptr.len() > n && b.len() >= n, "dgssv: col_ptr needs n + 1 entries and b n");
    let nnz = col_ptr[n];
    assert!(values.len() >= nnz && row_indices.len() >= nnz, "dgssv: fewer values or row indices than col_ptr[n]");
    assert!(nnz <= i32::MAX as usize / 4 && n < i32::MAX as usize / 64, "dgssv: the library's indices are 32-bit");
    let mut x = b[..n].to_vec();
    if n == 0 {
        return Dgssv { x, perm_c: Vec::new(), perm_r: Vec::new(), info: 0 };
    }
    let colptr: Vec<i32> = col_ptr[..=n].iter().map(|&v| v as i32).collect();
    let rowind: Vec<i32> = row_indices[..nnz].iter().map(|&v| if v > i32::MAX as usize { -1 } else { v as i32 }).collect();

    // get_perm_c with COLAMD: perm_c[p[i]] = i
    let p = colamd::colamd(n, n, &colptr, &rowind).expect("COLAMD failed");
    let mut perm_c = vec![0i32; n];
    for i in 0..n { perm_c[p[i] as usize] = i as i32; }

    let (colbeg, colend, etree) = sp_preorder(n, &colptr, &rowind, &mut perm_c);
    let (glu, perm_r, info) = dgstrf(n, values, &rowind, &colbeg, &colend, &etree, &perm_c);
    if info == 0 {
        dgstrs(n, &glu, &perm_c, &perm_r, &mut x);
    }
    Dgssv { x, perm_c, perm_r, info }
}

// ---------------------------------------------------------------------------------------------
// sp_preorder.c, sp_coletree.c

/// `sp_preorder` with `Fact = DOFACT` and `SymmetricMode = NO`: the columns of `A Pc`, the
/// column elimination tree, its postorder applied to the tree, to the columns and to
/// `perm_c`. Returns the starts and the ends of the columns and the tree (`n` is the root).
fn sp_preorder(n: usize, colptr: &[i32], rowind: &[i32], perm_c: &mut [i32]) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let mut colbeg = vec![0usize; n];
    let mut colend = vec![0usize; n];
    for i in 0..n {
        colbeg[perm_c[i] as usize] = colptr[i] as usize;
        colend[perm_c[i] as usize] = colptr[i + 1] as usize;
    }
    let mut etree = vec![0usize; n];
    sp_coletree(&colbeg, &colend, rowind, n, n, &mut etree);

    let post = tree_postorder(n, &etree);
    let mut iwork = vec![0usize; n + 1];
    // the tree in postorder
    for i in 0..n { iwork[post[i]] = post[etree[i]]; }
    etree.copy_from_slice(&iwork[..n]);
    // A Pc times the postorder
    for i in 0..n { iwork[post[i]] = colbeg[i]; }
    colbeg.copy_from_slice(&iwork[..n]);
    for i in 0..n { iwork[post[i]] = colend[i]; }
    colend.copy_from_slice(&iwork[..n]);
    for i in 0..n { iwork[i] = post[perm_c[i] as usize]; }
    for i in 0..n { perm_c[i] = iwork[i] as i32; }
    (colbeg, colend, etree)
}

/// `find` of the disjoint sets, with path halving.
fn find(mut i: usize, pp: &mut [usize]) -> usize {
    let mut p = pp[i];
    let mut gp = pp[p];
    while gp != p {
        pp[i] = gp;
        i = gp;
        p = pp[i];
        gp = pp[p];
    }
    p
}

/// `sp_coletree`: the elimination tree of `A'A` without forming it (Liu's algorithm with the
/// first column of each row in place of the row).
fn sp_coletree(acolst: &[usize], acolend: &[usize], arow: &[i32], nr: usize, nc: usize, parent: &mut [usize]) {
    let mut root = vec![0usize; nc];
    let mut pp = vec![0usize; nc];
    let mut firstcol = vec![nc; nr];
    for col in 0..nc {
        for p in acolst[col]..acolend[col] {
            let row = arow[p] as usize;
            firstcol[row] = firstcol[row].min(col);
        }
    }
    for col in 0..nc {
        pp[col] = col;
        let mut cset = col;
        root[cset] = col;
        parent[col] = nc;
        for p in acolst[col]..acolend[col] {
            let row = firstcol[arow[p] as usize];
            if row >= col { continue; }
            let rset = find(row, &mut pp);
            let rroot = root[rset];
            if rroot != col {
                parent[rroot] = col;
                pp[cset] = rset;
                cset = rset;
                root[cset] = col;
            }
        }
    }
}

/// `TreePostorder` with the loop of `nr_etdfs`: `post[v]` is the place of vertex `v` in a
/// postorder of the forest (`post[n] = n` for the dummy root). The children of a vertex are
/// taken in ascending order.
fn tree_postorder(n: usize, parent: &[usize]) -> Vec<usize> {
    const NONE: usize = usize::MAX;
    let mut first_kid = vec![NONE; n + 1];
    // as the library leaves it: the entry of the dummy root is 0, not "none"
    let mut next_kid = vec![0usize; n + 1];
    let mut post = vec![0usize; n + 1];
    for v in (0..n).rev() {
        let dad = parent[v];
        next_kid[v] = first_kid[dad];
        first_kid[dad] = v;
    }
    let mut postnum = 0usize;
    let mut current = n;
    while postnum != n {
        let first = first_kid[current];
        if first == NONE {
            post[current] = postnum;
            postnum += 1;
            let mut next = next_kid[current];
            while next == NONE {
                current = parent[current];
                post[current] = postnum;
                postnum += 1;
                next = next_kid[current];
            }
            if postnum == n + 1 { return post; }
            current = next;
        } else {
            current = first;
        }
    }
    post
}

// ---------------------------------------------------------------------------------------------
// relax_snode.c

/// `relax_snode`: `relax_end[j]` is the last column of the relaxed supernode that starts at
/// `j` (a subtree of the postordered tree with fewer than `relax_columns` descendants), or
/// `EMPTY`.
fn relax_snode(n: usize, et: &[usize], relax_columns: i32) -> Vec<i32> {
    let mut relax_end = vec![EMPTY; n];
    let mut descendants = vec![0i32; n + 1];
    for j in 0..n {
        let parent = et[j];
        if parent != n { descendants[parent] += descendants[j] + 1; }
    }
    let mut j = 0;
    while j < n {
        let mut parent = et[j];
        let snode_start = j;
        while parent != n && descendants[parent] < relax_columns {
            j = parent;
            parent = et[j];
        }
        relax_end[snode_start] = j as i32;
        j += 1;
        while j < n && descendants[j] != 0 { j += 1; }
    }
    relax_end
}

// ---------------------------------------------------------------------------------------------
// the factors

/// `GlobalLU_t`: the supernodal `L` (with the diagonal blocks of `U` in it) and the rest of
/// `U` by columns.
struct Glu {
    /// First column of each supernode.
    xsup: Vec<usize>,
    /// Supernode of each column.
    supno: Vec<i32>,
    /// Row subscripts of the supernodes (of `A` during the factorization, of `Pr A` after).
    lsub: Vec<usize>,
    xlsub: Vec<usize>,
    /// The values of the supernodes, column after column, each a full rectangle.
    lusup: Vec<f64>,
    xlusup: Vec<usize>,
    ucol: Vec<f64>,
    usub: Vec<usize>,
    xusub: Vec<usize>,
}

fn put<T: Copy + Default>(v: &mut Vec<T>, i: usize, x: T) {
    if i >= v.len() {
        let len = (2 * v.len()).max(i + 1).max(64);
        v.resize(len, T::default());
    }
    v[i] = x;
}

fn ensure<T: Copy + Default>(v: &mut Vec<T>, len: usize) {
    if v.len() < len {
        let len = len.max(2 * v.len());
        v.resize(len, T::default());
    }
}

/// `dgstrf` with `Fact = DOFACT`, `SymmetricMode = NO`, `DiagPivotThresh = 1.0`, for a square
/// matrix whose columns are already permuted (`xa_begin`, `xa_end`) and whose `etree` is
/// postordered. Returns the factors, `perm_r` and `info`.
fn dgstrf(n: usize, a: &[f64], asub: &[i32], xa_begin: &[usize], xa_end: &[usize], etree: &[usize], perm_c: &[i32]) -> (Glu, Vec<i32>, i32) {
    let m = n;
    let w_def = PANEL_SIZE;
    let mut glu = Glu {
        xsup: vec![0; n + 2],
        supno: vec![0; n + 2],
        lsub: Vec::new(),
        xlsub: vec![0; n + 2],
        lusup: Vec::new(),
        xlusup: vec![0; n + 2],
        ucol: Vec::new(),
        usub: Vec::new(),
        xusub: vec![0; n + 2],
    };
    let mut segrep = vec![0usize; m + 1];
    let mut parent = vec![EMPTY; m];
    let mut xplore = vec![0usize; m];
    let mut repfnz = vec![EMPTY; w_def * m];
    // panel_lsub (w * m) and behind it the three markers (m each), as they lie in the
    // library's work array
    let mo = w_def * m;
    let mut pm = vec![EMPTY; mo + 3 * m];
    let mut xprune = vec![0usize; n];
    let mut dense = vec![0.0f64; w_def * m];
    let mut tempv = vec![0.0f64; m.max((MAXSUPER + ROWBLK) * w_def)];
    let mut perm_r = vec![EMPTY; m];

    let mut iperm_c = vec![0usize; n];
    for k in 0..n { iperm_c[perm_c[k] as usize] = k; }

    let relax_end = relax_snode(n, etree, RELAX);

    glu.supno[0] = -1;
    let mut iinfo = 0i32;
    // the library's variable is not set before the first pivot is found
    let mut pivrow = 0usize;

    let mut jcol = 0usize;
    while jcol < n {
        if relax_end[jcol] != EMPTY {
            // a relaxed supernode jcol..=kcol
            let kcol = relax_end[jcol] as usize;
            dsnode_dfs(jcol, kcol, asub, xa_begin, xa_end, &mut xprune, &mut pm[mo..], &mut glu);
            let nextu = glu.xusub[jcol];
            let nextlu = glu.xlusup[jcol];
            let jsupno = glu.supno[jcol];
            let fsupc = glu.xsup[jsupno as usize];
            let new_next = nextlu + (glu.xlsub[fsupc + 1] - glu.xlsub[fsupc]) * (kcol - jcol + 1);
            ensure(&mut glu.lusup, new_next);
            for icol in jcol..=kcol {
                glu.xusub[icol + 1] = nextu;
                for k in xa_begin[icol]..xa_end[icol] { dense[asub[k] as usize] = a[k]; }
                dsnode_bmod(icol, fsupc, &mut dense, &mut glu);
                let info = dpivot_l(icol, 1.0, &mut perm_r, &iperm_c, &mut pivrow, &mut glu);
                if info != 0 && iinfo == 0 { iinfo = info; }
            }
            jcol = kcol + 1;
        } else {
            // a panel of at most w_def columns, which must not reach the next relaxed supernode
            let mut panel_size = w_def;
            let lim = (jcol + panel_size).min(n);
            let mut k = jcol + 1;
            while k < lim {
                if relax_end[k] != EMPTY {
                    panel_size = k - jcol;
                    break;
                }
                k += 1;
            }
            if k == n { panel_size = n - jcol; }

            let nseg1 = dpanel_dfs(m, panel_size, jcol, a, asub, xa_begin, xa_end, &perm_r, &mut dense, &mut pm, mo, &mut segrep, &mut repfnz, &xprune, &mut parent, &mut xplore, &glu);
            dpanel_bmod(m, panel_size, jcol, nseg1, &mut dense, &mut tempv, &segrep, &repfnz, &glu);

            for jj in jcol..jcol + panel_size {
                let k = (jj - jcol) * m;
                let mut nseg = nseg1;
                dcolumn_dfs(m, jj, &perm_r, &mut nseg, &mut pm, k, mo, &mut segrep, &mut repfnz[k..k + m], &mut xprune, &mut parent, &mut xplore, &mut glu);
                dcolumn_bmod(jj, nseg - nseg1, &mut dense[k..k + m], &mut tempv, &segrep[nseg1..], &repfnz[k..k + m], jcol, &mut glu);
                dcopy_to_ucol(jj, nseg, &segrep, &repfnz[k..k + m], &perm_r, &mut dense[k..k + m], &mut glu);
                let info = dpivot_l(jj, 1.0, &mut perm_r, &iperm_c, &mut pivrow, &mut glu);
                if info != 0 && iinfo == 0 { iinfo = info; }
                dprune_l(jj, &perm_r, pivrow, nseg, &segrep, &repfnz[k..k + m], &mut xprune, &mut glu);
                // resetrep_col
                for i in 0..nseg { repfnz[k + segrep[i]] = EMPTY; }
            }
            jcol += panel_size;
        }
    }

    // perm_r is completed for a matrix that is not of full rank
    let mut k = if iinfo == 0 { n } else { (iinfo - 1) as usize };
    if m > k {
        let mut i = 0;
        while i < m && k < m {
            if perm_r[i] == EMPTY {
                perm_r[i] = k as i32;
                k += 1;
            }
            i += 1;
        }
    }
    fixup_l(n, &perm_r, &mut glu);
    (glu, perm_r, iinfo)
}

/// `fixupL`: the row subscripts of `L` become those of `Pr A`, and the copies kept for
/// pruning are dropped.
fn fixup_l(n: usize, perm_r: &[i32], glu: &mut Glu) {
    if n <= 1 { return; }
    let mut nextl = 0usize;
    let nsuper = glu.supno[n];
    for i in 0..=(nsuper as usize) {
        let fsupc = glu.xsup[i];
        let jstrt = glu.xlsub[fsupc];
        glu.xlsub[fsupc] = nextl;
        for j in jstrt..glu.xlsub[fsupc + 1] {
            glu.lsub[nextl] = perm_r[glu.lsub[j]] as usize;
            nextl += 1;
        }
        for k in fsupc + 1..glu.xsup[i + 1] { glu.xlsub[k] = nextl; }
    }
    glu.xlsub[n] = nextl;
}

/// `dsnode_dfs`: the union of the row structures of the columns of a relaxed supernode.
#[allow(clippy::too_many_arguments)]
fn dsnode_dfs(jcol: usize, kcol: usize, asub: &[i32], xa_begin: &[usize], xa_end: &[usize], xprune: &mut [usize], marker: &mut [i32], glu: &mut Glu) {
    glu.supno[jcol] += 1;
    let nsuper = glu.supno[jcol];
    let mut nextl = glu.xlsub[jcol];
    for i in jcol..=kcol {
        for k in xa_begin[i]..xa_end[i] {
            let krow = asub[k] as usize;
            if marker[krow] != kcol as i32 {
                marker[krow] = kcol as i32;
                put(&mut glu.lsub, nextl, krow);
                nextl += 1;
            }
        }
        glu.supno[i] = nsuper;
    }
    // more than one column: a copy of the subscripts for pruning
    if jcol < kcol {
        let mut ito = nextl;
        for ifrom in glu.xlsub[jcol]..nextl {
            let v = glu.lsub[ifrom];
            put(&mut glu.lsub, ito, v);
            ito += 1;
        }
        for i in jcol + 1..=kcol { glu.xlsub[i] = nextl; }
        nextl = ito;
    }
    glu.xsup[(nsuper + 1) as usize] = kcol + 1;
    glu.supno[kcol + 1] = nsuper;
    xprune[kcol] = nextl;
    glu.xlsub[kcol + 1] = nextl;
}

/// `dsnode_bmod`: column `jcol` of a relaxed supernode is gathered from `dense` and updated
/// by the columns of the supernode before it.
fn dsnode_bmod(jcol: usize, fsupc: usize, dense: &mut [f64], glu: &mut Glu) {
    let mut nextlu = glu.xlusup[jcol];
    for isub in glu.xlsub[fsupc]..glu.xlsub[fsupc + 1] {
        let irow = glu.lsub[isub];
        glu.lusup[nextlu] = dense[irow];
        dense[irow] = 0.0;
        nextlu += 1;
    }
    glu.xlusup[jcol + 1] = nextlu;

    if fsupc < jcol {
        let luptr = glu.xlusup[fsupc];
        let nsupr = glu.xlsub[fsupc + 1] - glu.xlsub[fsupc];
        let nsupc = jcol - fsupc;
        let ufirst = glu.xlusup[jcol];
        let nrow = nsupr - nsupc;
        let (mat, col) = glu.lusup.split_at_mut(ufirst);
        blas::dtrsv(b'L', b'N', b'U', nsupc, &mat[luptr..], nsupr, &mut col[..nsupc]);
        let (x, y) = col.split_at_mut(nsupc);
        blas::dgemv(b'N', nrow, nsupc, -1.0, &mat[luptr + nsupc..], nsupr, x, 1.0, &mut y[..nrow]);
    }
}

/// `dpivotL` without a given pivot sequence: the pivot of column `jcol` is the diagonal
/// element when its absolute value is at least `u` times the largest of the column, else the
/// first largest; its row is exchanged with the first row below the triangle in the whole
/// supernode and the column is scaled by the reciprocal of the pivot. Returns 0, or
/// `jcol + 1` when the column is exactly zero (nothing is changed then).
fn dpivot_l(jcol: usize, u: f64, perm_r: &mut [i32], iperm_c: &[usize], pivrow: &mut usize, glu: &mut Glu) -> i32 {
    let fsupc = glu.xsup[glu.supno[jcol] as usize];
    let nsupc = jcol - fsupc;
    let lptr = glu.xlsub[fsupc];
    let nsupr = glu.xlsub[fsupc + 1] - lptr;
    let sup = glu.xlusup[fsupc];
    let col = glu.xlusup[jcol];
    let lsub = &mut glu.lsub;
    let lusup = &mut glu.lusup;

    let diagind = iperm_c[jcol];
    let mut pivmax = 0.0f64;
    let mut pivptr = nsupc;
    let mut diag: Option<usize> = None;
    for isub in nsupc..nsupr {
        let rtemp = lusup[col + isub].abs();
        if rtemp > pivmax {
            pivmax = rtemp;
            pivptr = isub;
        }
        if lsub[lptr + isub] == diagind { diag = Some(isub); }
    }
    if pivmax == 0.0 { return (jcol + 1) as i32; }
    let thresh = u * pivmax;
    if let Some(d) = diag {
        let rtemp = lusup[col + d].abs();
        if rtemp != 0.0 && rtemp >= thresh { pivptr = d; }
    }
    *pivrow = lsub[lptr + pivptr];
    perm_r[*pivrow] = jcol as i32;

    if pivptr != nsupc {
        lsub.swap(lptr + pivptr, lptr + nsupc);
        for icol in 0..=nsupc {
            lusup.swap(sup + pivptr + icol * nsupr, sup + nsupc + icol * nsupr);
        }
    }
    let temp = 1.0 / lusup[col + nsupc];
    for k in nsupc + 1..nsupr { lusup[col + k] *= temp; }
    0
}

/// `dpanel_dfs`: the symbolic factorization of a panel of `w` columns. The values of the
/// panel go into `dense`, the rows not yet pivotal into `panel_lsub` (the front of `pm`), and
/// a depth-first search from the pivotal rows finds the supernodes that update each column
/// (`repfnz`) in topological order (`segrep`). Returns the number of segments.
#[allow(clippy::too_many_arguments)]
fn dpanel_dfs(m: usize, w: usize, jcol: usize, a: &[f64], asub: &[i32], xa_begin: &[usize], xa_end: &[usize], perm_r: &[i32], dense: &mut [f64], pm: &mut [i32], mo: usize, segrep: &mut [usize], repfnz: &mut [i32], xprune: &[usize], parent: &mut [i32], xplore: &mut [usize], glu: &Glu) -> usize {
    let (xsup, supno, lsub, xlsub) = (&glu.xsup, &glu.supno, &glu.lsub, &glu.xlsub);
    let (panel_lsub, marker) = pm.split_at_mut(mo);
    let (marker, rest) = marker.split_at_mut(m);
    let marker1 = &mut rest[..m];
    let mut nseg = 0usize;
    for jj in jcol..jcol + w {
        let off = (jj - jcol) * m;
        let repfnz_col = &mut repfnz[off..off + m];
        let dense_col = &mut dense[off..off + m];
        let mut nextl_col = off;
        let jmark = jj as i32;

        for k in xa_begin[jj]..xa_end[jj] {
            let krow = asub[k] as usize;
            dense_col[krow] = a[k];
            if marker[krow] == jmark { continue; }
            marker[krow] = jmark;
            let kperm = perm_r[krow];
            if kperm == EMPTY {
                panel_lsub[nextl_col] = krow as i32;
                nextl_col += 1;
            } else {
                // krow is in U: its supernode's representative
                let mut krep = xsup[(supno[kperm as usize] + 1) as usize] - 1;
                let myfnz = repfnz_col[krep];
                if myfnz != EMPTY {
                    if myfnz > kperm { repfnz_col[krep] = kperm; }
                } else {
                    parent[krep] = EMPTY;
                    repfnz_col[krep] = kperm;
                    let mut xdfs = xlsub[krep];
                    let mut maxdfs = xprune[krep];
                    loop {
                        while xdfs < maxdfs {
                            let kchild = lsub[xdfs];
                            xdfs += 1;
                            if marker[kchild] != jmark {
                                marker[kchild] = jmark;
                                let chperm = perm_r[kchild];
                                if chperm == EMPTY {
                                    panel_lsub[nextl_col] = kchild as i32;
                                    nextl_col += 1;
                                } else {
                                    let chrep = xsup[(supno[chperm as usize] + 1) as usize] - 1;
                                    let myfnz = repfnz_col[chrep];
                                    if myfnz != EMPTY {
                                        if myfnz > chperm { repfnz_col[chrep] = chperm; }
                                    } else {
                                        // deeper
                                        xplore[krep] = xdfs;
                                        let oldrep = krep;
                                        krep = chrep;
                                        parent[krep] = oldrep as i32;
                                        repfnz_col[krep] = chperm;
                                        xdfs = xlsub[krep];
                                        maxdfs = xprune[krep];
                                    }
                                }
                            }
                        }
                        // krep is finished: into the postorder, if seen for the first time
                        if marker1[krep] < jcol as i32 {
                            segrep[nseg] = krep;
                            nseg += 1;
                            marker1[krep] = jmark;
                        }
                        let kpar = parent[krep];
                        if kpar == EMPTY { break; }
                        krep = kpar as usize;
                        xdfs = xplore[krep];
                        maxdfs = xprune[krep];
                    }
                }
            }
        }
    }
    nseg
}

/// The three unrolled updates of a column by a segment of one, two or three columns of a
/// supernode (`dense_col[irow] -= ...` over the rows below the supernode's triangle).
/// `luptr` points at the start of the supernode's block taken, `krep_ind` at the subscript
/// of the representative, `first..last` are the subscripts of the rows below.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn small_segment(segsze: usize, dense_col: &mut [f64], lsub: &[usize], lusup: &[f64], mut luptr: usize, nsupr: usize, nsupc: usize, krep_ind: usize, first: usize, last: usize) {
    if segsze == 1 {
        let ukj = dense_col[lsub[krep_ind]];
        luptr += nsupr * (nsupc - 1) + nsupc;
        for i in first..last {
            let irow = lsub[i];
            dense_col[irow] -= ukj * lusup[luptr];
            luptr += 1;
        }
    } else {
        let mut ukj = dense_col[lsub[krep_ind]];
        luptr += nsupr * (nsupc - 1) + nsupc - 1;
        let mut ukj1 = dense_col[lsub[krep_ind - 1]];
        let mut luptr1 = luptr - nsupr;
        if segsze == 2 {
            ukj -= ukj1 * lusup[luptr1];
            dense_col[lsub[krep_ind]] = ukj;
            for i in first..last {
                let irow = lsub[i];
                luptr += 1;
                luptr1 += 1;
                dense_col[irow] -= ukj * lusup[luptr] + ukj1 * lusup[luptr1];
            }
        } else {
            let ukj2 = dense_col[lsub[krep_ind - 2]];
            let mut luptr2 = luptr1 - nsupr;
            ukj1 -= ukj2 * lusup[luptr2 - 1];
            ukj = ukj - ukj1 * lusup[luptr1] - ukj2 * lusup[luptr2];
            dense_col[lsub[krep_ind]] = ukj;
            dense_col[lsub[krep_ind - 1]] = ukj1;
            for i in first..last {
                let irow = lsub[i];
                luptr += 1;
                luptr1 += 1;
                luptr2 += 1;
                dense_col[irow] -= ukj * lusup[luptr] + ukj1 * lusup[luptr1] + ukj2 * lusup[luptr2];
            }
        }
    }
}

/// `dpanel_bmod`: the numeric updates of the panel's columns by the supernodes before the
/// panel, in topological order, into `dense`.
#[allow(clippy::too_many_arguments)]
fn dpanel_bmod(m: usize, w: usize, jcol: usize, nseg: usize, dense: &mut [f64], tempv: &mut [f64], segrep: &[usize], repfnz: &[i32], glu: &Glu) {
    let (xsup, supno, lsub, xlsub, lusup, xlusup) = (&glu.xsup, &glu.supno, &glu.lsub, &glu.xlsub, &glu.lusup, &glu.xlusup);
    let maxsuper = MAXSUPER; // max(sp_ienv(3), sp_ienv(7))
    let rowblk = ROWBLK;
    let colblk = COLBLK;
    let lda_tmp = maxsuper + rowblk;
    let _ = jcol;

    for ksub in 0..nseg {
        let krep = segrep[nseg - 1 - ksub];
        let fsupc = xsup[supno[krep] as usize];
        let nsupc = krep - fsupc + 1;
        let nsupr = xlsub[fsupc + 1] - xlsub[fsupc];
        let nrow = nsupr - nsupc;
        let lptr = xlsub[fsupc];
        let krep_ind = lptr + nsupc - 1;

        if nsupc >= colblk && nrow > rowblk {
            // 2-D block update: the triangular solves of all columns first
            for jw in 0..w {
                let kfnz = repfnz[jw * m + krep];
                if kfnz == EMPTY { continue; }
                let kfnz = kfnz as usize;
                let dense_col = &mut dense[jw * m..(jw + 1) * m];
                let segsze = krep - kfnz + 1;
                let mut luptr = xlusup[fsupc];
                if segsze <= 3 {
                    small_segment(segsze, dense_col, lsub, lusup, luptr, nsupr, nsupc, krep_ind, lptr + nsupc, xlsub[fsupc + 1]);
                } else {
                    let tri = &mut tempv[jw * lda_tmp..jw * lda_tmp + segsze];
                    let no_zeros = kfnz - fsupc;
                    let mut isub = lptr + no_zeros;
                    for t in tri.iter_mut() {
                        *t = dense_col[lsub[isub]];
                        isub += 1;
                    }
                    luptr += nsupr * no_zeros + no_zeros;
                    blas::dtrsv(b'L', b'N', b'U', segsze, &lusup[luptr..], nsupr, tri);
                }
            }
            // the block rows
            let mut r_ind = 0;
            while r_ind < nrow {
                let r_hi = nrow.min(r_ind + rowblk);
                let block_nrow = rowblk.min(r_hi - r_ind);
                let luptr = xlusup[fsupc] + nsupc + r_ind;
                let isub1 = lptr + nsupc + r_ind;
                for jw in 0..w {
                    let kfnz = repfnz[jw * m + krep];
                    if kfnz == EMPTY { continue; }
                    let kfnz = kfnz as usize;
                    let segsze = krep - kfnz + 1;
                    if segsze <= 3 { continue; }
                    let dense_col = &mut dense[jw * m..(jw + 1) * m];
                    let no_zeros = kfnz - fsupc;
                    let luptr1 = luptr + nsupr * no_zeros;
                    let (tri, matvec) = tempv[jw * lda_tmp..(jw + 1) * lda_tmp].split_at_mut(maxsuper);
                    blas::dgemv(b'N', block_nrow, segsze, 1.0, &lusup[luptr1..], nsupr, &tri[..segsze], 0.0, &mut matvec[..block_nrow]);
                    let mut isub = isub1;
                    for v in matvec[..block_nrow].iter_mut() {
                        let irow = lsub[isub];
                        dense_col[irow] -= *v;
                        *v = 0.0;
                        isub += 1;
                    }
                }
                r_ind += rowblk;
            }
            // the triangular solves go into dense
            for jw in 0..w {
                let kfnz = repfnz[jw * m + krep];
                if kfnz == EMPTY { continue; }
                let kfnz = kfnz as usize;
                let segsze = krep - kfnz + 1;
                if segsze <= 3 { continue; }
                let dense_col = &mut dense[jw * m..(jw + 1) * m];
                let no_zeros = kfnz - fsupc;
                let mut isub = lptr + no_zeros;
                for t in tempv[jw * lda_tmp..jw * lda_tmp + segsze].iter_mut() {
                    let irow = lsub[isub];
                    dense_col[irow] = *t;
                    *t = 0.0;
                    isub += 1;
                }
            }
        } else {
            // 1-D block update
            for jw in 0..w {
                let kfnz = repfnz[jw * m + krep];
                if kfnz == EMPTY { continue; }
                let kfnz = kfnz as usize;
                let dense_col = &mut dense[jw * m..(jw + 1) * m];
                let segsze = krep - kfnz + 1;
                let mut luptr = xlusup[fsupc];
                if segsze <= 3 {
                    small_segment(segsze, dense_col, lsub, lusup, luptr, nsupr, nsupc, krep_ind, lptr + nsupc, xlsub[fsupc + 1]);
                } else {
                    let no_zeros = kfnz - fsupc;
                    let mut isub = lptr + no_zeros;
                    for t in tempv[..segsze].iter_mut() {
                        *t = dense_col[lsub[isub]];
                        isub += 1;
                    }
                    luptr += nsupr * no_zeros + no_zeros;
                    let (tv, tv1) = tempv.split_at_mut(segsze);
                    blas::dtrsv(b'L', b'N', b'U', segsze, &lusup[luptr..], nsupr, tv);
                    luptr += segsze;
                    blas::dgemv(b'N', nrow, segsze, 1.0, &lusup[luptr..], nsupr, tv, 0.0, &mut tv1[..nrow]);
                    let mut isub = lptr + no_zeros;
                    for t in tv.iter_mut() {
                        let irow = lsub[isub];
                        dense_col[irow] = *t;
                        *t = 0.0;
                        isub += 1;
                    }
                    for t in tv1[..nrow].iter_mut() {
                        let irow = lsub[isub];
                        dense_col[irow] -= *t;
                        *t = 0.0;
                        isub += 1;
                    }
                }
            }
        }
    }
}

/// `dcolumn_dfs`: the symbolic factorization of column `jcol` within its panel: the search
/// goes on from the rows `dpanel_dfs` left in `panel_lsub` (at `lcol` in `pm`), new segments
/// are appended to `segrep`, the structure of `L[*, jcol]` goes into `lsub`, and the column
/// joins the supernode of the column before it when their structures agree.
#[allow(clippy::too_many_arguments)]
fn dcolumn_dfs(m: usize, jcol: usize, perm_r: &[i32], nseg: &mut usize, pm: &mut [i32], lcol: usize, mo: usize, segrep: &mut [usize], repfnz: &mut [i32], xprune: &mut [usize], parent: &mut [i32], xplore: &mut [usize], glu: &mut Glu) {
    let jmark = jcol as i32;
    let jcolm1 = jcol as i32 - 1;
    let mut nsuper = glu.supno[jcol];
    let mut jsuper = nsuper;
    let mut nextl = glu.xlsub[jcol];
    let m2 = mo + 2 * m; // marker2

    let mut k = lcol;
    while pm[k] != EMPTY {
        let krow = pm[k] as usize;
        pm[k] = EMPTY;
        k += 1;
        let kmark = pm[m2 + krow];
        if kmark == jmark { continue; }
        pm[m2 + krow] = jmark;
        let kperm = perm_r[krow];
        if kperm == EMPTY {
            put(&mut glu.lsub, nextl, krow);
            nextl += 1;
            if kmark != jcolm1 { jsuper = EMPTY; }
        } else {
            let mut krep = glu.xsup[(glu.supno[kperm as usize] + 1) as usize] - 1;
            let myfnz = repfnz[krep];
            if myfnz != EMPTY {
                if myfnz > kperm { repfnz[krep] = kperm; }
            } else {
                parent[krep] = EMPTY;
                repfnz[krep] = kperm;
                let mut xdfs = glu.xlsub[krep];
                let mut maxdfs = xprune[krep];
                loop {
                    while xdfs < maxdfs {
                        let kchild = glu.lsub[xdfs];
                        xdfs += 1;
                        let chmark = pm[m2 + kchild];
                        if chmark != jmark {
                            pm[m2 + kchild] = jmark;
                            let chperm = perm_r[kchild];
                            if chperm == EMPTY {
                                put(&mut glu.lsub, nextl, kchild);
                                nextl += 1;
                                if chmark != jcolm1 { jsuper = EMPTY; }
                            } else {
                                let chrep = glu.xsup[(glu.supno[chperm as usize] + 1) as usize] - 1;
                                let myfnz = repfnz[chrep];
                                if myfnz != EMPTY {
                                    if myfnz > chperm { repfnz[chrep] = chperm; }
                                } else {
                                    xplore[krep] = xdfs;
                                    let oldrep = krep;
                                    krep = chrep;
                                    parent[krep] = oldrep as i32;
                                    repfnz[krep] = chperm;
                                    xdfs = glu.xlsub[krep];
                                    maxdfs = xprune[krep];
                                }
                            }
                        }
                    }
                    segrep[*nseg] = krep;
                    *nseg += 1;
                    let kpar = parent[krep];
                    if kpar == EMPTY { break; }
                    krep = kpar as usize;
                    xdfs = xplore[krep];
                    maxdfs = xprune[krep];
                }
            }
        }
    }

    // does jcol belong to the supernode of jcol - 1?
    if jcol == 0 {
        glu.supno[0] = 0;
        nsuper = 0;
    } else {
        let fsupc = glu.xsup[nsuper as usize];
        let jptr = glu.xlsub[jcol];
        let jm1ptr = glu.xlsub[jcol - 1];
        // T2_SUPER (defined at the top of dcolumn_dfs.c): the column must also have exactly
        // one row fewer than the column before it
        if (nextl - jptr) as i64 != jptr as i64 - jm1ptr as i64 - 1 { jsuper = EMPTY; }
        if jcol - fsupc >= MAXSUPER { jsuper = EMPTY; }
        if jsuper == EMPTY {
            // a new supernode starts; of the one before, with three columns or more, only the
            // subscripts of the first and of the last column are kept
            if fsupc + 2 < jcol {
                let mut ito = glu.xlsub[fsupc + 1];
                glu.xlsub[jcol - 1] = ito;
                let istop = ito + jptr - jm1ptr;
                xprune[jcol - 1] = istop;
                glu.xlsub[jcol] = istop;
                for ifrom in jm1ptr..nextl {
                    glu.lsub[ito] = glu.lsub[ifrom];
                    ito += 1;
                }
                nextl = ito;
            }
            nsuper += 1;
            glu.supno[jcol] = nsuper;
        }
    }
    glu.xsup[(nsuper + 1) as usize] = jcol + 1;
    glu.supno[jcol + 1] = nsuper;
    xprune[jcol] = nextl;
    glu.xlsub[jcol + 1] = nextl;
}

/// `dcolumn_bmod`: the numeric updates of column `jcol` by the supernodes inside its panel
/// (`segrep`, in topological order from the end), then the column is gathered from `dense`
/// into its supernode and updated by the columns of that supernode before it.
#[allow(clippy::too_many_arguments)]
fn dcolumn_bmod(jcol: usize, nseg: usize, dense: &mut [f64], tempv: &mut [f64], segrep: &[usize], repfnz: &[i32], fpanelc: usize, glu: &mut Glu) {
    let jsupno = glu.supno[jcol];
    {
        let (xsup, supno, lsub, xlsub, lusup, xlusup) = (&glu.xsup, &glu.supno, &glu.lsub, &glu.xlsub, &glu.lusup, &glu.xlusup);
        for ksub in 0..nseg {
            let krep = segrep[nseg - 1 - ksub];
            let ksupno = supno[krep];
            if jsupno == ksupno { continue; }
            let fsupc = xsup[ksupno as usize];
            let fst_col = fsupc.max(fpanelc);
            // distance from the supernode's first column to the panel's
            let d_fsupc = fst_col - fsupc;
            let mut luptr = xlusup[fst_col] + d_fsupc;
            let lptr = xlsub[fsupc] + d_fsupc;
            let kfnz = repfnz[krep].max(fpanelc as i32) as usize;
            let segsze = krep - kfnz + 1;
            let nsupc = krep - fst_col + 1;
            let nsupr = xlsub[fsupc + 1] - xlsub[fsupc];
            let nrow = nsupr - d_fsupc - nsupc;
            let krep_ind = lptr + nsupc - 1;

            if segsze <= 3 {
                small_segment(segsze, dense, lsub, lusup, luptr, nsupr, nsupc, krep_ind, lptr + nsupc, xlsub[fsupc + 1]);
            } else {
                let no_zeros = kfnz - fst_col;
                let mut isub = lptr + no_zeros;
                for t in tempv[..segsze].iter_mut() {
                    *t = dense[lsub[isub]];
                    isub += 1;
                }
                luptr += nsupr * no_zeros + no_zeros;
                let (tv, tv1) = tempv.split_at_mut(segsze);
                blas::dtrsv(b'L', b'N', b'U', segsze, &lusup[luptr..], nsupr, tv);
                luptr += segsze;
                blas::dgemv(b'N', nrow, segsze, 1.0, &lusup[luptr..], nsupr, tv, 0.0, &mut tv1[..nrow]);
                let mut isub = lptr + no_zeros;
                for t in tv.iter_mut() {
                    let irow = lsub[isub];
                    dense[irow] = *t;
                    *t = 0.0;
                    isub += 1;
                }
                for t in tv1[..nrow].iter_mut() {
                    let irow = lsub[isub];
                    dense[irow] -= *t;
                    *t = 0.0;
                    isub += 1;
                }
            }
        }
    }

    // the supernodal part of L\U[*, jcol]
    let mut nextlu = glu.xlusup[jcol];
    let fsupc = glu.xsup[jsupno as usize];
    let new_next = nextlu + glu.xlsub[fsupc + 1] - glu.xlsub[fsupc];
    ensure(&mut glu.lusup, new_next);
    for isub in glu.xlsub[fsupc]..glu.xlsub[fsupc + 1] {
        let irow = glu.lsub[isub];
        glu.lusup[nextlu] = dense[irow];
        dense[irow] = 0.0;
        nextlu += 1;
    }
    glu.xlusup[jcol + 1] = nextlu;

    // the updates within the panel and within the supernode start at the later of the two
    let fst_col = fsupc.max(fpanelc);
    if fst_col < jcol {
        let d_fsupc = fst_col - fsupc;
        let luptr = glu.xlusup[fst_col] + d_fsupc;
        let nsupr = glu.xlsub[fsupc + 1] - glu.xlsub[fsupc];
        let nsupc = jcol - fst_col;
        let nrow = nsupr - d_fsupc - nsupc;
        let split = glu.xlusup[jcol];
        let (mat, col) = glu.lusup.split_at_mut(split);
        let col = &mut col[d_fsupc..];
        blas::dtrsv(b'L', b'N', b'U', nsupc, &mat[luptr..], nsupr, &mut col[..nsupc]);
        let (x, y) = col.split_at_mut(nsupc);
        blas::dgemv(b'N', nrow, nsupc, -1.0, &mat[luptr + nsupc..], nsupr, x, 1.0, &mut y[..nrow]);
    }
}

/// `dcopy_to_ucol`: the segments of column `jcol` above its supernode go from `dense` into
/// `ucol`, with the row numbers of `Pr A`.
fn dcopy_to_ucol(jcol: usize, nseg: usize, segrep: &[usize], repfnz: &[i32], perm_r: &[i32], dense: &mut [f64], glu: &mut Glu) {
    let jsupno = glu.supno[jcol];
    let mut nextu = glu.xusub[jcol];
    for ksub in 0..nseg {
        let krep = segrep[nseg - 1 - ksub];
        let ksupno = glu.supno[krep];
        if ksupno != jsupno {
            let kfnz = repfnz[krep];
            if kfnz != EMPTY {
                let kfnz = kfnz as usize;
                let fsupc = glu.xsup[ksupno as usize];
                let mut isub = glu.xlsub[fsupc] + kfnz - fsupc;
                let segsze = krep - kfnz + 1;
                for _ in 0..segsze {
                    let irow = glu.lsub[isub];
                    put(&mut glu.usub, nextu, perm_r[irow] as usize);
                    put(&mut glu.ucol, nextu, dense[irow]);
                    dense[irow] = 0.0;
                    nextu += 1;
                    isub += 1;
                }
            }
        }
    }
    glu.xusub[jcol + 1] = nextu;
}

/// `dpruneL`: the structure of a supernode that has a nonzero in the pivot row of column
/// `jcol` is pruned: the rows already pivotal come first, and later searches stop there.
#[allow(clippy::too_many_arguments)]
fn dprune_l(jcol: usize, perm_r: &[i32], pivrow: usize, nseg: usize, segrep: &[usize], repfnz: &[i32], xprune: &mut [usize], glu: &mut Glu) {
    let jsupno = glu.supno[jcol];
    for i in 0..nseg {
        let irep = segrep[i];
        let irep1 = irep + 1;
        if repfnz[irep] == EMPTY { continue; }
        // a supernode that goes on into this panel is pruned at its last column
        if glu.supno[irep] == glu.supno[irep1] { continue; }
        if glu.supno[irep] != jsupno {
            let mut do_prune = false;
            let mut kmin = 0i64;
            let mut kmax = 0i64;
            if xprune[irep] >= glu.xlsub[irep1] {
                kmin = glu.xlsub[irep] as i64;
                kmax = glu.xlsub[irep1] as i64 - 1;
                let mut krow = kmin;
                while krow <= kmax {
                    if glu.lsub[krow as usize] == pivrow {
                        do_prune = true;
                        break;
                    }
                    krow += 1;
                }
            }
            if do_prune {
                // a supernode of one column keeps one set of subscripts: its values move too
                let movnum = irep == glu.xsup[glu.supno[irep] as usize];
                while kmin <= kmax {
                    if perm_r[glu.lsub[kmax as usize]] == EMPTY {
                        kmax -= 1;
                    } else if perm_r[glu.lsub[kmin as usize]] != EMPTY {
                        kmin += 1;
                    } else {
                        glu.lsub.swap(kmin as usize, kmax as usize);
                        if movnum {
                            let minloc = glu.xlusup[irep] + (kmin as usize - glu.xlsub[irep]);
                            let maxloc = glu.xlusup[irep] + (kmax as usize - glu.xlsub[irep]);
                            glu.lusup.swap(minloc, maxloc);
                        }
                        kmin += 1;
                        kmax -= 1;
                    }
                }
                xprune[irep] = kmin as usize;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// dgstrs.c

/// `dgstrs(NOTRANS, L, U, perm_c, perm_r, B, ...)` for one right-hand side, in place.
fn dgstrs(n: usize, glu: &Glu, perm_c: &[i32], perm_r: &[i32], rhs: &mut [f64]) {
    let (lval, uval) = (&glu.lusup, &glu.ucol);
    let mut work = vec![0.0f64; n];
    let mut soln = vec![0.0f64; n];
    let nsuper = glu.supno[n] as usize;

    // Pr b
    for k in 0..n { soln[perm_r[k] as usize] = rhs[k]; }
    rhs[..n].copy_from_slice(&soln);

    // forward: L y = Pr b
    for k in 0..=nsuper {
        let fsupc = glu.xsup[k];
        let istart = glu.xlsub[fsupc];
        let nsupr = glu.xlsub[fsupc + 1] - istart;
        let nsupc = glu.xsup[k + 1] - fsupc;
        let nrow = nsupr - nsupc;
        if nsupc == 1 {
            let mut luptr = glu.xlusup[fsupc];
            for iptr in istart + 1..glu.xlsub[fsupc + 1] {
                let irow = glu.lsub[iptr];
                luptr += 1;
                rhs[irow] -= rhs[fsupc] * lval[luptr];
            }
        } else {
            let luptr = glu.xlusup[fsupc];
            blas::dtrsm_left(b'L', b'N', b'U', nsupc, 1, 1.0, &lval[luptr..], nsupr, &mut rhs[fsupc..], n);
            blas::dgemm(b'N', b'N', nrow, 1, nsupc, 1.0, &lval[luptr + nsupc..], nsupr, &rhs[fsupc..], n, 1.0, &mut work, n);
            let mut iptr = istart + nsupc;
            for w in work[..nrow].iter_mut() {
                let irow = glu.lsub[iptr];
                rhs[irow] -= *w;
                *w = 0.0;
                iptr += 1;
            }
        }
    }

    // backward: U x = y
    for k in (0..=nsuper).rev() {
        let fsupc = glu.xsup[k];
        let istart = glu.xlsub[fsupc];
        let nsupr = glu.xlsub[fsupc + 1] - istart;
        let nsupc = glu.xsup[k + 1] - fsupc;
        let luptr = glu.xlusup[fsupc];
        if nsupc == 1 {
            rhs[fsupc] /= lval[luptr];
        } else {
            blas::dtrsm_left(b'U', b'N', b'N', nsupc, 1, 1.0, &lval[luptr..], nsupr, &mut rhs[fsupc..], n);
        }
        for jcol in fsupc..fsupc + nsupc {
            for i in glu.xusub[jcol]..glu.xusub[jcol + 1] {
                let irow = glu.usub[i];
                rhs[irow] -= rhs[jcol] * uval[i];
            }
        }
    }

    // x = Pc x
    for k in 0..n { soln[k] = rhs[perm_c[k] as usize]; }
    rhs[..n].copy_from_slice(&soln);
}
