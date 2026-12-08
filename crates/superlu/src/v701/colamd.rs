// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE and THIRD_PARTY.md.
//! COLAMD 2.9.1 as SuperLU 7.0.1 carries it (`SRC/colamd.c`, built with 32-bit integers):
//! the approximate minimum degree ordering of the columns of a sparse matrix, with the
//! default knobs (dense rows and columns above `max(16, 10 sqrt(n))` entries are set aside,
//! aggressive absorption is on).
//!
//! Only integers are involved, but the order that comes out decides every number of the
//! factorization after it, so the routine is followed statement by statement: the workspace
//! `A` of the length `colamd_recommended` gives (which decides when the garbage is collected),
//! the degree lists with a new column put at the head, the hash buckets that share the heads
//! of the degree lists, and the fields of the row and column records that the C code overlays
//! in unions (one field here for each union, named after its place).

const EMPTY: i32 = -1;
/// Column status: dead and ordered, or dead and absorbed into another column.
const DEAD_PRINCIPAL: i32 = -1;
const DEAD_NON_PRINCIPAL: i32 = -2;

/// `Colamd_Col`. `shared1` is the thickness (alive) or the parent (dead); `shared2` the score
/// (alive) or the order (dead); `shared3` the head of a hash bucket, the hash, or the previous
/// column of a degree list; `shared4` the next column of a degree list or of a hash bucket.
#[derive(Clone, Copy, Default)]
struct Col {
    start: i32,
    length: i32,
    shared1: i32,
    shared2: i32,
    shared3: i32,
    shared4: i32,
}

/// `Colamd_Row`. `shared1` is the degree (or a pointer while the row form is made);
/// `shared2` the mark (or the first column during garbage collection).
#[derive(Clone, Copy, Default)]
struct Row {
    start: i32,
    length: i32,
    shared1: i32,
    shared2: i32,
}

#[inline(always)]
fn u(i: i32) -> usize { i as usize }

/// `colamd(n_row, n_col, Alen, A, p, knobs, stats)` with `Alen = colamd_recommended(nnz,
/// n_row, n_col)` and the default knobs, as `get_colamd` of SuperLU calls it. `colptr` has
/// `n_col + 1` entries, `rowind` the row indices. Returns the permutation `p`
/// (`p[k]` is the column ordered `k`-th), or `None` where the library reports an error
/// (a column pointer that decreases, a row index out of range).
pub(super) fn colamd(n_row: usize, n_col: usize, colptr: &[i32], rowind: &[i32]) -> Option<Vec<i32>> {
    let nnz = colptr[n_col];
    if nnz < 0 || colptr[0] != 0 { return None; }
    let (nr, nc) = (n_row as i32, n_col as i32);
    // colamd_recommended: 2 nnz + the column records (6 integers each, n_col + 1 of them) +
    // the row records (4 integers each, n_row + 1) + n_col + nnz / 5; the records are cut
    // off the end of A, which leaves:
    let alen = 2 * nnz + nc + nnz / 5;
    let mut a = vec![0i32; u(alen)];
    a[..u(nnz)].copy_from_slice(&rowind[..u(nnz)]);
    let mut p: Vec<i32> = colptr[..=n_col].to_vec();
    let mut col = vec![Col::default(); n_col + 1];
    let mut row = vec![Row::default(); n_row + 1];

    if !init_rows_cols(nr, nc, &mut row, &mut col, &mut a, &mut p) { return None; }
    let (n_col2, max_deg) = init_scoring(nr, nc, &mut row, &mut col, &mut a, &mut p);
    find_ordering(nr, nc, alen, &mut row, &mut col, &mut a, &mut p, n_col2, max_deg, 2 * nnz, true);
    order_children(nc, &mut col, &mut p);
    p.truncate(n_col);
    Some(p)
}

/// `init_rows_cols`: the column records, the row degrees, and the row form of the matrix
/// behind the column form in `A`. `false` for an invalid matrix.
fn init_rows_cols(n_row: i32, n_col: i32, row: &mut [Row], col: &mut [Col], a: &mut [i32], p: &mut [i32]) -> bool {
    for c in 0..n_col {
        let cc = u(c);
        col[cc].start = p[cc];
        col[cc].length = p[cc + 1] - p[cc];
        if col[cc].length < 0 { return false; }
        col[cc].shared1 = 1;
        col[cc].shared2 = 0;
        col[cc].shared3 = EMPTY;
        col[cc].shared4 = EMPTY;
    }
    let mut jumbled = false;
    for r in 0..u(n_row) {
        row[r].length = 0;
        row[r].shared2 = -1;
    }
    for c in 0..n_col {
        let mut last_row = -1;
        let mut cp = u(p[u(c)]);
        let cp_end = u(p[u(c) + 1]);
        while cp < cp_end {
            let r = a[cp];
            cp += 1;
            if r < 0 || r >= n_row { return false; }
            if r <= last_row || row[u(r)].shared2 == c {
                // unsorted or repeated row indices: a notice, not an error
                jumbled = true;
            }
            if row[u(r)].shared2 != c {
                row[u(r)].length += 1;
            } else {
                // a repeated entry of the column, which will be removed
                col[u(c)].length -= 1;
            }
            row[u(r)].shared2 = c;
            last_row = r;
        }
    }
    // the row form starts directly after the column form
    row[0].start = p[u(n_col)];
    row[0].shared1 = row[0].start;
    row[0].shared2 = -1;
    for r in 1..u(n_row) {
        row[r].start = row[r - 1].start + row[r - 1].length;
        row[r].shared1 = row[r].start;
        row[r].shared2 = -1;
    }
    if jumbled {
        for c in 0..n_col {
            let mut cp = u(p[u(c)]);
            let cp_end = u(p[u(c) + 1]);
            while cp < cp_end {
                let r = u(a[cp]);
                cp += 1;
                if row[r].shared2 != c {
                    a[u(row[r].shared1)] = c;
                    row[r].shared1 += 1;
                    row[r].shared2 = c;
                }
            }
        }
    } else {
        for c in 0..n_col {
            let mut cp = u(p[u(c)]);
            let cp_end = u(p[u(c) + 1]);
            while cp < cp_end {
                let r = u(a[cp]);
                cp += 1;
                a[u(row[r].shared1)] = c;
                row[r].shared1 += 1;
            }
        }
    }
    for r in 0..u(n_row) {
        row[r].shared2 = 0;
        row[r].shared1 = row[r].length;
    }
    if jumbled {
        // the column form is made again from the row form, without the repeated entries
        col[0].start = 0;
        p[0] = col[0].start;
        for c in 1..u(n_col) {
            col[c].start = col[c - 1].start + col[c - 1].length;
            p[c] = col[c].start;
        }
        for r in 0..n_row {
            let mut rp = u(row[u(r)].start);
            let rp_end = rp + u(row[u(r)].length);
            while rp < rp_end {
                let c = u(a[rp]);
                rp += 1;
                a[u(p[c])] = r;
                p[c] += 1;
            }
        }
    }
    true
}

/// `DENSE_DEGREE(alpha, n)` with `alpha = 10`: `(Int) MAX (16.0, alpha * sqrt ((double) n))`.
fn dense_degree(n: i32) -> i32 {
    let v = 10.0 * (n as f64).sqrt();
    (if 16.0 > v { 16.0 } else { v }) as i32
}

/// `init_scoring`: kills the empty and the dense columns and rows, gives every column its
/// first score and puts the columns into the degree lists (`head`). Returns `n_col2` (the
/// columns left to order) and the largest row degree.
fn init_scoring(n_row: i32, n_col: i32, row: &mut [Row], col: &mut [Col], a: &mut [i32], head: &mut [i32]) -> (i32, i32) {
    let dense_row_count = dense_degree(n_col);
    let dense_col_count = dense_degree(n_row.min(n_col));
    let mut max_deg = 0;
    let mut n_col2 = n_col;

    // empty columns go last, in their natural order
    for c in (0..u(n_col)).rev() {
        if col[c].length == 0 {
            n_col2 -= 1;
            col[c].shared2 = n_col2;
            col[c].start = DEAD_PRINCIPAL;
        }
    }
    // dense columns go last, in their natural order
    for c in (0..u(n_col)).rev() {
        if col[c].start < 0 { continue; }
        if col[c].length > dense_col_count {
            n_col2 -= 1;
            col[c].shared2 = n_col2;
            let mut cp = u(col[c].start);
            let cp_end = cp + u(col[c].length);
            while cp < cp_end {
                row[u(a[cp])].shared1 -= 1;
                cp += 1;
            }
            col[c].start = DEAD_PRINCIPAL;
        }
    }
    // dense and empty rows
    for r in 0..u(n_row) {
        let deg = row[r].shared1;
        if deg > dense_row_count || deg == 0 {
            row[r].shared2 = -1;
        } else {
            max_deg = max_deg.max(deg);
        }
    }
    // the first score of each column
    for c in (0..u(n_col)).rev() {
        if col[c].start < 0 { continue; }
        let mut score = 0;
        let start = u(col[c].start);
        let mut cp = start;
        let mut new_cp = cp;
        let cp_end = cp + u(col[c].length);
        while cp < cp_end {
            let r = a[cp];
            cp += 1;
            if row[u(r)].shared2 < 0 { continue; }
            a[new_cp] = r;
            new_cp += 1;
            score += row[u(r)].shared1 - 1;
            score = score.min(n_col);
        }
        let col_length = (new_cp - start) as i32;
        if col_length == 0 {
            // every row of the column was dense and is dead
            n_col2 -= 1;
            col[c].shared2 = n_col2;
            col[c].start = DEAD_PRINCIPAL;
        } else {
            col[c].length = col_length;
            col[c].shared2 = score;
        }
    }
    // the degree lists; in reverse, so that low column indices come first in a list
    for h in head[..=u(n_col)].iter_mut() { *h = EMPTY; }
    for c in (0..n_col).rev() {
        if col[u(c)].start >= 0 {
            let score = col[u(c)].shared2;
            let next_col = head[u(score)];
            col[u(c)].shared3 = EMPTY;
            col[u(c)].shared4 = next_col;
            if next_col != EMPTY { col[u(next_col)].shared3 = c; }
            head[u(score)] = c;
        }
    }
    (n_col2, max_deg)
}

/// `find_ordering`: orders the principal columns. Returns the number of garbage collections.
#[allow(clippy::too_many_arguments)]
fn find_ordering(n_row: i32, n_col: i32, alen: i32, row: &mut [Row], col: &mut [Col], a: &mut [i32], head: &mut [i32], n_col2: i32, mut max_deg: i32, mut pfree: i32, aggressive: bool) -> i32 {
    let max_mark = i32::MAX - n_col;
    let mut tag_mark = clear_mark(0, max_mark, n_row, row);
    let mut min_score: i32 = 0;
    let mut ngarbage = 0;

    let mut k = 0;
    while k < n_col2 {
        // === the pivot column: the head of the list of the smallest score ===
        while head[u(min_score)] == EMPTY && min_score < n_col { min_score += 1; }
        let pivot_col = head[u(min_score)];
        let pc = u(pivot_col);
        let mut next_col = col[pc].shared4;
        head[u(min_score)] = next_col;
        if next_col != EMPTY { col[u(next_col)].shared3 = EMPTY; }
        let pivot_col_score = col[pc].shared2;
        col[pc].shared2 = k;
        let pivot_col_thickness = col[pc].shared1;
        k += pivot_col_thickness;

        // === garbage collection, if needed ===
        let needed_memory = pivot_col_score.min(n_col - k);
        if pfree + needed_memory >= alen {
            pfree = garbage_collection(n_row, n_col, row, col, a, pfree);
            ngarbage += 1;
            tag_mark = clear_mark(0, max_mark, n_row, row);
        }

        // === the pattern of the pivot row: the union of the rows of the pivot column ===
        let pivot_row_start = pfree;
        let mut pivot_row_degree = 0;
        col[pc].shared1 = -pivot_col_thickness;
        let mut cp = u(col[pc].start);
        let mut cp_end = cp + u(col[pc].length);
        while cp < cp_end {
            let r = u(a[cp]);
            cp += 1;
            if row[r].shared2 >= 0 {
                let mut rp = u(row[r].start);
                let rp_end = rp + u(row[r].length);
                while rp < rp_end {
                    let c = a[rp];
                    rp += 1;
                    let col_thickness = col[u(c)].shared1;
                    if col_thickness > 0 && col[u(c)].start >= 0 {
                        col[u(c)].shared1 = -col_thickness;
                        a[u(pfree)] = c;
                        pfree += 1;
                        pivot_row_degree += col_thickness;
                    }
                }
            }
        }
        col[pc].shared1 = pivot_col_thickness;
        max_deg = max_deg.max(pivot_row_degree);

        // === kill the rows the pivot row was made of ===
        cp = u(col[pc].start);
        cp_end = cp + u(col[pc].length);
        while cp < cp_end {
            let r = u(a[cp]);
            cp += 1;
            row[r].shared2 = -1;
        }

        // === the row index that names the new pivot row ===
        let pivot_row_length = pfree - pivot_row_start;
        let pivot_row = if pivot_row_length > 0 { a[u(col[pc].start)] } else { EMPTY };

        // === set differences ===
        let mut rp = u(pivot_row_start);
        let mut rp_end = rp + u(pivot_row_length);
        while rp < rp_end {
            let c = u(a[rp]);
            rp += 1;
            let col_thickness = -col[c].shared1;
            col[c].shared1 = col_thickness;
            // remove the column from its degree list
            let cur_score = col[c].shared2;
            let prev_col = col[c].shared3;
            next_col = col[c].shared4;
            if prev_col == EMPTY { head[u(cur_score)] = next_col; } else { col[u(prev_col)].shared4 = next_col; }
            if next_col != EMPTY { col[u(next_col)].shared3 = prev_col; }
            // scan the column
            let mut cp = u(col[c].start);
            let cp_end = cp + u(col[c].length);
            while cp < cp_end {
                let r = u(a[cp]);
                cp += 1;
                let row_mark = row[r].shared2;
                if row_mark < 0 { continue; }
                let mut set_difference = row_mark - tag_mark;
                if set_difference < 0 { set_difference = row[r].shared1; }
                set_difference -= col_thickness;
                if set_difference == 0 && aggressive {
                    row[r].shared2 = -1;
                } else {
                    row[r].shared2 = set_difference + tag_mark;
                }
            }
        }

        // === add up the set differences of each column ===
        rp = u(pivot_row_start);
        rp_end = rp + u(pivot_row_length);
        while rp < rp_end {
            let c = a[rp];
            let cc = u(c);
            rp += 1;
            let mut hash: u32 = 0;
            let mut cur_score = 0;
            let start = u(col[cc].start);
            let mut cp = start;
            let mut new_cp = cp;
            let cp_end = cp + u(col[cc].length);
            while cp < cp_end {
                let r = a[cp];
                cp += 1;
                let row_mark = row[u(r)].shared2;
                if row_mark < 0 { continue; }
                a[new_cp] = r;
                new_cp += 1;
                hash = hash.wrapping_add(r as u32);
                cur_score += row_mark - tag_mark;
                cur_score = cur_score.min(n_col);
            }
            col[cc].length = (new_cp - start) as i32;

            if col[cc].length == 0 {
                // nothing left but the pivot row: mass elimination
                col[cc].start = DEAD_PRINCIPAL;
                pivot_row_degree -= col[cc].shared1;
                col[cc].shared2 = k;
                k += col[cc].shared1;
            } else {
                col[cc].shared2 = cur_score;
                hash %= (n_col + 1) as u32;
                let head_column = head[hash as usize];
                let first_col;
                if head_column > EMPTY {
                    // the degree list `hash` is not empty: the bucket hangs on its first column
                    first_col = col[u(head_column)].shared3;
                    col[u(head_column)].shared3 = c;
                } else {
                    first_col = -(head_column + 2);
                    head[hash as usize] = -(c + 2);
                }
                col[cc].shared4 = first_col;
                col[cc].shared3 = hash as i32;
            }
        }

        // === supercolumns ===
        detect_super_cols(col, a, head, pivot_row_start, pivot_row_length);

        // === kill the pivot column ===
        col[pc].start = DEAD_PRINCIPAL;

        tag_mark = clear_mark(tag_mark + max_deg + 1, max_mark, n_row, row);

        // === the new pivot row and the scores of its columns ===
        rp = u(pivot_row_start);
        let mut new_rp = rp;
        rp_end = rp + u(pivot_row_length);
        while rp < rp_end {
            let c = a[rp];
            let cc = u(c);
            rp += 1;
            if col[cc].start < 0 { continue; }
            a[new_rp] = c;
            new_rp += 1;
            // the new pivot row joins the column
            a[u(col[cc].start + col[cc].length)] = pivot_row;
            col[cc].length += 1;
            let mut cur_score = col[cc].shared2 + pivot_row_degree;
            let max_score = n_col - k - col[cc].shared1;
            cur_score -= col[cc].shared1;
            cur_score = cur_score.min(max_score);
            col[cc].shared2 = cur_score;
            // back into a degree list, at its head
            next_col = head[u(cur_score)];
            col[cc].shared4 = next_col;
            col[cc].shared3 = EMPTY;
            if next_col != EMPTY { col[u(next_col)].shared3 = c; }
            head[u(cur_score)] = c;
            min_score = min_score.min(cur_score);
        }

        // === the pivot row lives again ===
        if pivot_row_degree > 0 {
            let pr = u(pivot_row);
            row[pr].start = pivot_row_start;
            row[pr].length = (new_rp - u(pivot_row_start)) as i32;
            row[pr].shared1 = pivot_row_degree;
            row[pr].shared2 = 0;
        }
    }
    ngarbage
}

/// `order_children`: gives the absorbed columns their place after the column that absorbed
/// them, and writes the permutation into `p`.
fn order_children(n_col: i32, col: &mut [Col], p: &mut [i32]) {
    for i in 0..u(n_col) {
        if col[i].start != DEAD_PRINCIPAL && col[i].shared2 == EMPTY {
            let mut parent = i;
            loop {
                parent = u(col[parent].shared1);
                if col[parent].start == DEAD_PRINCIPAL { break; }
            }
            let mut c = i;
            let mut order = col[parent].shared2;
            loop {
                col[c].shared2 = order;
                order += 1;
                col[c].shared1 = parent as i32;
                c = u(col[c].shared1);
                if col[c].shared2 != EMPTY { break; }
            }
            col[parent].shared2 = order;
        }
    }
    for c in 0..u(n_col) {
        p[u(col[c].shared2)] = c as i32;
    }
}

/// `detect_super_cols`: among the columns of the pivot row, which are in the hash buckets,
/// a column identical to an earlier one of its bucket is absorbed into it.
fn detect_super_cols(col: &mut [Col], a: &[i32], head: &mut [i32], row_start: i32, row_length: i32) {
    let mut rp = u(row_start);
    let rp_end = rp + u(row_length);
    while rp < rp_end {
        let c0 = u(a[rp]);
        rp += 1;
        if col[c0].start < 0 { continue; }
        let hash = u(col[c0].shared3);
        let head_column = head[hash];
        let first_col = if head_column > EMPTY { col[u(head_column)].shared3 } else { -(head_column + 2) };

        let mut super_c = first_col;
        while super_c != EMPTY {
            let sc = u(super_c);
            let length = col[sc].length;
            let mut prev_c = super_c;
            let mut c = col[sc].shared4;
            while c != EMPTY {
                let cc = u(c);
                if col[cc].length != length || col[cc].shared2 != col[sc].shared2 {
                    prev_c = c;
                    c = col[cc].shared4;
                    continue;
                }
                let cp1 = u(col[sc].start);
                let cp2 = u(col[cc].start);
                let mut i = 0;
                while i < u(length) {
                    if a[cp1 + i] != a[cp2 + i] { break; }
                    i += 1;
                }
                if i != u(length) {
                    prev_c = c;
                    c = col[cc].shared4;
                    continue;
                }
                // the two columns are identical
                col[sc].shared1 += col[cc].shared1;
                col[cc].shared1 = super_c;
                col[cc].start = DEAD_NON_PRINCIPAL;
                col[cc].shared2 = EMPTY;
                col[u(prev_c)].shared4 = col[cc].shared4;
                c = col[cc].shared4;
            }
            super_c = col[sc].shared4;
        }

        // empty the bucket
        if head_column > EMPTY { col[u(head_column)].shared3 = EMPTY; } else { head[hash] = EMPTY; }
    }
}

/// `garbage_collection`: packs the live columns and rows to the front of `A`. Returns the
/// new first free index.
fn garbage_collection(n_row: i32, n_col: i32, row: &mut [Row], col: &mut [Col], a: &mut [i32], pfree: i32) -> i32 {
    let pfree = u(pfree);
    let mut pdest = 0usize;
    for c in 0..u(n_col) {
        if col[c].start >= 0 {
            let mut psrc = u(col[c].start);
            col[c].start = pdest as i32;
            let length = col[c].length;
            for _ in 0..length {
                let r = a[psrc];
                psrc += 1;
                if row[u(r)].shared2 >= 0 {
                    a[pdest] = r;
                    pdest += 1;
                }
            }
            col[c].length = (pdest - u(col[c].start)) as i32;
        }
    }
    for r in 0..n_row {
        let rr = u(r);
        if row[rr].shared2 < 0 || row[rr].length == 0 {
            row[rr].shared2 = -1;
        } else {
            // the first column is kept in the record and the start of the row is flagged
            let psrc = u(row[rr].start);
            row[rr].shared2 = a[psrc];
            a[psrc] = -r - 1;
        }
    }
    let mut psrc = pdest;
    while psrc < pfree {
        let v = a[psrc];
        psrc += 1;
        if v < 0 {
            psrc -= 1;
            let r = u(-a[psrc] - 1);
            a[psrc] = row[r].shared2;
            row[r].start = pdest as i32;
            let length = row[r].length;
            for _ in 0..length {
                let c = a[psrc];
                psrc += 1;
                if col[u(c)].start >= 0 {
                    a[pdest] = c;
                    pdest += 1;
                }
            }
            row[r].length = (pdest - u(row[r].start)) as i32;
        }
    }
    pdest as i32
}

/// `clear_mark`: the marks of the live rows are set to zero when the tag has run out.
fn clear_mark(mut tag_mark: i32, max_mark: i32, n_row: i32, row: &mut [Row]) -> i32 {
    if tag_mark <= 0 || tag_mark >= max_mark {
        for r in row[..u(n_row)].iter_mut() {
            if r.shared2 >= 0 { r.shared2 = 0; }
        }
        tag_mark = 1;
    }
    tag_mark
}
