// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! AMD 3.3.1 (Timothy A. Davis, Patrick R. Amestoy, Iain S. Duff; BSD-3-Clause): the
//! approximate minimum degree ordering, `amd_2` with `amd_postorder` and `amd_post_tree`
//! (AMD/Source), statement for statement with 32-bit integers, as CHOLMOD's `cholmod_amd`
//! calls it. The permutation depends on the order of the entries of the input, on every
//! tie between nodes of equal degree and on the 32-bit hash of a node's pattern, so nothing
//! here is rearranged.
use std::ops::{Index, IndexMut};

pub(crate) const EMPTY: i32 = -1;
#[inline(always)]
fn flip(i: i32) -> i32 { -i - 2 }

/// An array of the C code, indexed by its 32-bit integers.
pub(crate) struct A<'a>(pub &'a mut [i32]);
impl Index<i32> for A<'_> {
    type Output = i32;
    #[inline(always)]
    fn index(&self, i: i32) -> &i32 { &self.0[i as usize] }
}
impl IndexMut<i32> for A<'_> {
    #[inline(always)]
    fn index_mut(&mut self, i: i32) -> &mut i32 { &mut self.0[i as usize] }
}

/// What `amd_2` reports in `Info` and CHOLMOD reads.
pub(crate) struct Info { pub lnz: f64, pub ndiv: f64, pub nms_ldl: f64 }

fn clear_flag(wflg: i32, wbig: i32, w: &mut A, n: i32) -> i32 {
    if wflg < 2 || wflg >= wbig {
        for x in 0..n { if w[x] != 0 { w[x] = 1; } }
        return 2;
    }
    wflg
}

/// `amd_2`: on input `pe[j]` is the start of the pattern of column `j` in `iw`, `len[j]` its
/// length, `pfree` the first free place of `iw` (of length `iwlen`). On output `last` is the
/// permutation. `alpha` is `Control [AMD_DENSE]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn amd_2(n: i32, pe: &mut [i32], iw: &mut [i32], len: &mut [i32], iwlen: i32, mut pfree: i32,
    nv: &mut [i32], next: &mut [i32], last: &mut [i32], head: &mut [i32], elen: &mut [i32], degree: &mut [i32], w: &mut [i32],
    alpha: f64, aggressive: bool) -> Info {
    let (mut pe, mut iw, mut len, mut nv, mut next, mut last, mut head, mut elen, mut degree, mut w) =
        (A(pe), A(iw), A(len), A(nv), A(next), A(last), A(head), A(elen), A(degree), A(w));
    let (mut lnz, mut ndiv, mut nms_lu, mut nms_ldl, mut dmax) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 1.0f64);
    let mut me = EMPTY;
    let mut mindeg = 0i32;
    let mut ncmpa = 0i32;
    let mut nel = 0i32;
    let mut lemax = 0i32;
    let mut dense: i32 = if alpha < 0.0 { n - 2 } else { (alpha * (n as f64).sqrt()) as i32 };
    dense = dense.max(16);
    dense = dense.min(n);
    for i in 0..n {
        last[i] = EMPTY;
        head[i] = EMPTY;
        next[i] = EMPTY;
        nv[i] = 1;
        w[i] = 1;
        elen[i] = 0;
        degree[i] = len[i];
    }
    let wbig = i32::MAX - n;
    let mut wflg = clear_flag(0, wbig, &mut w, n);
    let mut ndense = 0i32;
    for i in 0..n {
        let deg = degree[i];
        if deg == 0 {
            elen[i] = flip(1);
            nel += 1;
            pe[i] = EMPTY;
            w[i] = 0;
        } else if deg > dense {
            ndense += 1;
            nv[i] = 0;
            elen[i] = EMPTY;
            nel += 1;
            pe[i] = EMPTY;
        } else {
            let inext = head[deg];
            if inext != EMPTY { last[inext] = i; }
            next[i] = inext;
            head[deg] = i;
        }
    }
    while nel < n {
        // the pivot: a node of least approximate degree
        let mut deg = mindeg;
        while deg < n {
            me = head[deg];
            if me != EMPTY { break; }
            deg += 1;
        }
        mindeg = deg;
        let mut inext = next[me];
        if inext != EMPTY { last[inext] = EMPTY; }
        head[deg] = inext;
        let elenme = elen[me];
        let mut nvpiv = nv[me];
        nel += nvpiv;
        nv[me] = -nvpiv;
        let mut degme = 0i32;
        let mut pme1;
        let mut pme2;
        if elenme == 0 {
            pme1 = pe[me];
            pme2 = pme1 - 1;
            let mut p = pme1;
            while p <= pme1 + len[me] - 1 {
                let i = iw[p];
                let nvi = nv[i];
                if nvi > 0 {
                    degme += nvi;
                    nv[i] = -nvi;
                    pme2 += 1;
                    iw[pme2] = i;
                    let ilast = last[i];
                    inext = next[i];
                    if inext != EMPTY { last[inext] = ilast; }
                    if ilast != EMPTY { next[ilast] = inext; } else { let d = degree[i]; head[d] = inext; }
                }
                p += 1;
            }
        } else {
            let mut p = pe[me];
            pme1 = pfree;
            let slenme = len[me] - elenme;
            let mut knt1 = 1;
            while knt1 <= elenme + 1 {
                let e;
                let mut pj;
                let ln;
                if knt1 > elenme {
                    e = me;
                    pj = p;
                    ln = slenme;
                } else {
                    e = iw[p];
                    p += 1;
                    pj = pe[e];
                    ln = len[e];
                }
                let mut knt2 = 1;
                while knt2 <= ln {
                    let i = iw[pj];
                    pj += 1;
                    let nvi = nv[i];
                    if nvi > 0 {
                        if pfree >= iwlen {
                            // no room: the patterns are packed to the front of iw
                            pe[me] = p;
                            len[me] -= knt1;
                            if len[me] == 0 { pe[me] = EMPTY; }
                            pe[e] = pj;
                            len[e] = ln - knt2;
                            if len[e] == 0 { pe[e] = EMPTY; }
                            ncmpa += 1;
                            for j in 0..n {
                                let pn = pe[j];
                                if pn >= 0 {
                                    pe[j] = iw[pn];
                                    iw[pn] = flip(j);
                                }
                            }
                            let mut psrc = 0i32;
                            let mut pdst = 0i32;
                            let pend = pme1 - 1;
                            while psrc <= pend {
                                let j = flip(iw[psrc]);
                                psrc += 1;
                                if j >= 0 {
                                    iw[pdst] = pe[j];
                                    pe[j] = pdst;
                                    pdst += 1;
                                    let lenj = len[j];
                                    let mut knt3 = 0;
                                    while knt3 <= lenj - 2 {
                                        iw[pdst] = iw[psrc];
                                        pdst += 1;
                                        psrc += 1;
                                        knt3 += 1;
                                    }
                                }
                            }
                            let p1 = pdst;
                            psrc = pme1;
                            while psrc <= pfree - 1 {
                                iw[pdst] = iw[psrc];
                                pdst += 1;
                                psrc += 1;
                            }
                            pme1 = p1;
                            pfree = pdst;
                            pj = pe[e];
                            p = pe[me];
                        }
                        degme += nvi;
                        nv[i] = -nvi;
                        iw[pfree] = i;
                        pfree += 1;
                        let ilast = last[i];
                        inext = next[i];
                        if inext != EMPTY { last[inext] = ilast; }
                        if ilast != EMPTY { next[ilast] = inext; } else { let d = degree[i]; head[d] = inext; }
                    }
                    knt2 += 1;
                }
                if e != me {
                    pe[e] = flip(me);
                    w[e] = 0;
                }
                knt1 += 1;
            }
            pme2 = pfree - 1;
        }
        degree[me] = degme;
        pe[me] = pme1;
        len[me] = pme2 - pme1 + 1;
        elen[me] = flip(nvpiv + degme);
        wflg = clear_flag(wflg, wbig, &mut w, n);
        // the external degrees of the elements next to the pivot's variables
        for pme in pme1..=pme2 {
            let i = iw[pme];
            let eln = elen[i];
            if eln > 0 {
                let nvi = -nv[i];
                let wnvi = wflg - nvi;
                let p0 = pe[i];
                for p in p0..=p0 + eln - 1 {
                    let e = iw[p];
                    let mut we = w[e];
                    if we >= wflg { we -= nvi; } else if we != 0 { we = degree[e] + wnvi; }
                    w[e] = we;
                }
            }
        }
        // the degrees of the variables, and their hashes
        for pme in pme1..=pme2 {
            let i = iw[pme];
            let p1 = pe[i];
            let p2 = p1 + elen[i] - 1;
            let mut pn = p1;
            let mut hash = 0u32;
            let mut deg = 0i32;
            if aggressive {
                for p in p1..=p2 {
                    let e = iw[p];
                    let we = w[e];
                    if we != 0 {
                        let dext = we - wflg;
                        if dext > 0 {
                            deg += dext;
                            iw[pn] = e;
                            pn += 1;
                            hash = hash.wrapping_add(e as u32);
                        } else {
                            pe[e] = flip(me);
                            w[e] = 0;
                        }
                    }
                }
            } else {
                for p in p1..=p2 {
                    let e = iw[p];
                    let we = w[e];
                    if we != 0 {
                        let dext = we - wflg;
                        deg += dext;
                        iw[pn] = e;
                        pn += 1;
                        hash = hash.wrapping_add(e as u32);
                    }
                }
            }
            elen[i] = pn - p1 + 1;
            let p3 = pn;
            let p4 = p1 + len[i];
            for p in p2 + 1..p4 {
                let j = iw[p];
                let nvj = nv[j];
                if nvj > 0 {
                    deg += nvj;
                    iw[pn] = j;
                    pn += 1;
                    hash = hash.wrapping_add(j as u32);
                }
            }
            if elen[i] == 1 && p3 == pn {
                // mass elimination
                pe[i] = flip(me);
                let nvi = -nv[i];
                degme -= nvi;
                nvpiv += nvi;
                nel += nvi;
                nv[i] = 0;
                elen[i] = EMPTY;
            } else {
                degree[i] = degree[i].min(deg);
                iw[pn] = iw[p3];
                iw[p3] = iw[p1];
                iw[p1] = me;
                len[i] = pn - p1 + 1;
                let hash = (hash % n as u32) as i32;
                let j = head[hash];
                if j <= EMPTY {
                    next[i] = flip(j);
                    head[hash] = flip(i);
                } else {
                    next[i] = last[j];
                    last[j] = i;
                }
                last[i] = hash;
            }
        }
        degree[me] = degme;
        lemax = lemax.max(degme);
        wflg += lemax;
        wflg = clear_flag(wflg, wbig, &mut w, n);
        // supervariables: variables with the same pattern
        for pme in pme1..=pme2 {
            let mut i = iw[pme];
            if nv[i] < 0 {
                let hash = last[i];
                let j = head[hash];
                if j == EMPTY {
                    i = EMPTY;
                } else if j < EMPTY {
                    i = flip(j);
                    head[hash] = EMPTY;
                } else {
                    i = last[j];
                    last[j] = EMPTY;
                }
                while i != EMPTY && next[i] != EMPTY {
                    let ln = len[i];
                    let eln = elen[i];
                    let p0 = pe[i];
                    for p in p0 + 1..=p0 + ln - 1 { let v = iw[p]; w[v] = wflg; }
                    let mut jlast = i;
                    let mut j = next[i];
                    while j != EMPTY {
                        let mut ok = len[j] == ln && elen[j] == eln;
                        let pj0 = pe[j];
                        let mut p = pj0 + 1;
                        while ok && p <= pj0 + ln - 1 {
                            if w[iw[p]] != wflg { ok = false; }
                            p += 1;
                        }
                        if ok {
                            pe[j] = flip(i);
                            nv[i] += nv[j];
                            nv[j] = 0;
                            elen[j] = EMPTY;
                            j = next[j];
                            next[jlast] = j;
                        } else {
                            jlast = j;
                            j = next[j];
                        }
                    }
                    wflg += 1;
                    i = next[i];
                }
            }
        }
        // the variables back into the degree lists, the new element
        let mut p = pme1;
        let nleft = n - nel;
        for pme in pme1..=pme2 {
            let i = iw[pme];
            let nvi = -nv[i];
            if nvi > 0 {
                nv[i] = nvi;
                let mut deg = degree[i] + degme - nvi;
                deg = deg.min(nleft - nvi);
                inext = head[deg];
                if inext != EMPTY { last[inext] = i; }
                next[i] = inext;
                last[i] = EMPTY;
                head[deg] = i;
                mindeg = mindeg.min(deg);
                degree[i] = deg;
                iw[p] = i;
                p += 1;
            }
        }
        nv[me] = nvpiv;
        len[me] = p - pme1;
        if len[me] == 0 {
            pe[me] = EMPTY;
            w[me] = 0;
        }
        if elenme != 0 { pfree = p; }
        {
            let f = nvpiv as f64;
            let r = (degme + ndense) as f64;
            dmax = dmax.max(f + r);
            let lnzme = f * r + (f - 1.0) * f / 2.0;
            lnz += lnzme;
            ndiv += lnzme;
            let s = f * r * r + r * (f - 1.0) * f + (f - 1.0) * f * (2.0 * f - 1.0) / 6.0;
            nms_lu += s;
            nms_ldl += (s + lnzme) / 2.0;
        }
    }
    {
        let f = ndense as f64;
        let lnzme = (f - 1.0) * f / 2.0;
        lnz += lnzme;
        ndiv += lnzme;
        let s = (f - 1.0) * f * (2.0 * f - 1.0) / 6.0;
        nms_lu += s;
        nms_ldl += (s + lnzme) / 2.0;
    }
    let _ = (nms_lu, dmax, ncmpa);
    for i in 0..n { pe[i] = flip(pe[i]); }
    for i in 0..n { elen[i] = flip(elen[i]); }
    // every absorbed variable points at its element
    for i in 0..n {
        if nv[i] == 0 {
            let mut j = pe[i];
            if j == EMPTY { continue; }
            while nv[j] == 0 { j = pe[j]; }
            let e = j;
            j = i;
            while nv[j] == 0 {
                let jnext = pe[j];
                pe[j] = e;
                j = jnext;
            }
        }
    }
    postorder(n, &pe, &nv, &elen, &mut w, &mut head, &mut next, &mut last);
    for k in 0..n {
        head[k] = EMPTY;
        next[k] = EMPTY;
    }
    for e in 0..n {
        let k = w[e];
        if k != EMPTY { head[k] = e; }
    }
    nel = 0;
    for k in 0..n {
        let e = head[k];
        if e == EMPTY { break; }
        next[e] = nel;
        nel += nv[e];
    }
    for i in 0..n {
        if nv[i] == 0 {
            let e = pe[i];
            if e != EMPTY {
                next[i] = next[e];
                next[e] += 1;
            } else {
                next[i] = nel;
                nel += 1;
            }
        }
    }
    for i in 0..n {
        let k = next[i];
        last[k] = i;
    }
    Info { lnz, ndiv, nms_ldl }
}

/// `amd_postorder`: the assembly tree in postorder, the largest child of every node last.
#[allow(clippy::too_many_arguments)]
fn postorder(nn: i32, parent: &A, nv: &A, fsize: &A, order: &mut A, child: &mut A, sibling: &mut A, stack: &mut A) {
    for j in 0..nn {
        child[j] = EMPTY;
        sibling[j] = EMPTY;
    }
    for j in (0..nn).rev() {
        if nv[j] > 0 {
            let p = parent[j];
            if p != EMPTY {
                sibling[j] = child[p];
                child[p] = j;
            }
        }
    }
    for i in 0..nn {
        if nv[i] > 0 && child[i] != EMPTY {
            let mut fprev = EMPTY;
            let mut maxfrsize = EMPTY;
            let mut bigfprev = EMPTY;
            let mut bigf = EMPTY;
            let mut f = child[i];
            while f != EMPTY {
                let frsize = fsize[f];
                if frsize >= maxfrsize {
                    maxfrsize = frsize;
                    bigfprev = fprev;
                    bigf = f;
                }
                fprev = f;
                f = sibling[f];
            }
            let fnext = sibling[bigf];
            if fnext != EMPTY {
                if bigfprev == EMPTY { child[i] = fnext; } else { sibling[bigfprev] = fnext; }
                sibling[bigf] = EMPTY;
                sibling[fprev] = bigf;
            }
        }
    }
    for i in 0..nn { order[i] = EMPTY; }
    let mut k = 0;
    for i in 0..nn {
        if parent[i] == EMPTY && nv[i] > 0 { k = post_tree(i, k, child, sibling, order, stack); }
    }
}

/// `amd_post_tree`, without recursion.
fn post_tree(root: i32, mut k: i32, child: &mut A, sibling: &A, order: &mut A, stack: &mut A) -> i32 {
    let mut head = 0i32;
    stack[0] = root;
    while head >= 0 {
        let i = stack[head];
        if child[i] != EMPTY {
            let mut f = child[i];
            while f != EMPTY {
                head += 1;
                f = sibling[f];
            }
            let mut h = head;
            f = child[i];
            while f != EMPTY {
                stack[h] = f;
                h -= 1;
                f = sibling[f];
            }
            child[i] = EMPTY;
        } else {
            head -= 1;
            order[i] = k;
            k += 1;
        }
    }
    k
}
