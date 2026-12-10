// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//
// The cases of dstebz and dstein and what they call, for gen_v039_stemr.c.
extern int idamax_(int *, double *, int *);

static void k_idamax(void) {
    for (int n = 1; n <= 300; n += (n < 70 ? 1 : 23)) for (int v = 0; v < 6; v++) {
        u64 s = fresh(); double *x = al(n + 3); int off = v % 2, one = 1;
        for (int i = 0; i < n; i++) x[off + i] = v < 2 ? rd() : (v < 4 ? (double)((long)(next() % 5) - 2) : (i % 2 ? -3.0 : 3.0) * (double)(next() % 2));
        int r = idamax_(&n, x + off, &one);
        fprintf(OUT, "idamax n=%d variant=%d seed=%llu | %016llx\n", n, v, s, (u64)(long long)r); free(x);
    }
}

static void k_lagtf(void) {
    for (int k = 0; k < NKIND; k++) for (int a = 0; a < 46; a++) for (int v = 0; v < 4; v++) {
        int n = SIZES[a]; if (DENSE(k) || (n > 34 && v > 1) || (a > 10 && a % 2) || (n > 12 && k % 2)) continue;
        u64 s = fresh(); double *d = al(n), *e = al(n); tri(k, n, d, e);
        double *aa = al(n), *b = al(n), *c = al(n), *dd = al(n), *y0 = al(n), *y = al(n); int *in = ali(n), info;
        for (int i = 0; i < n; i++) { aa[i] = d[i]; b[i] = e[i]; c[i] = v == 3 ? rd() : e[i]; }
        double lambda = v == 0 ? d[(int)(next() % (u64)n)] : (v == 1 ? rd() : (v == 2 ? 0.0 : d[0])), tol = 0.0;
        for (int i = 0; i < n; i++) y0[i] = rd();
        dlagtf_(&n, aa, &lambda, b, c, &tol, dd, in, &info);
        fprintf(OUT, "dlagtf kind=%d n=%d variant=%d seed=%llu |", k, n, v, s); o_reset(); o_d(aa, n); o_d(b, n - 1); o_d(c, n - 1); o_d(dd, n - 2); o_i(in, n); o_end();
        for (int j = 0; j < 4; j++) {
            static const int JOB[4] = {-1, 1, -2, 2};
            int job = JOB[j]; double t = 0.0;
            if (j > 0 && n > 34) continue;
            for (int i = 0; i < n; i++) y[i] = y0[i];
            dlagts_(&job, &n, aa, b, c, dd, in, y, &t, &info);
            fprintf(OUT, "dlagts kind=%d n=%d variant=%d job=%d seed=%llu |", k, n, v, j, s); o_reset(); o_n(info); o_1(t); if (info == 0) o_d(y, n); o_end();
        }
        free(d); free(e); free(aa); free(b); free(c); free(dd); free(y0); free(y); free(in);
    }
}

static void k_laebz(void) {
    for (int k = 0; k < NKIND; k++) for (int a = 0; a < NSIZES; a++) for (int v = 0; v < 6; v++) {
        int n = SIZES[a]; if (!leaf_kind(k) || !reps(k, n) || n > 300 || n < 2 || (a > 10 && a % 2) || (n > 34 && (v == 1 || v == 4)) || (n > 12 && k % 2)) continue;
        u64 s = fresh(); double *d = al(n), *e = al(n), *e2 = al(n); tri(k, n, d, e);
        for (int i = 0; i + 1 < n; i++) e2[i] = e[i] * e[i];
        double gl = d[0], gu = d[0], emax = 0.0, eold = 0.0;
        for (int i = 0; i < n; i++) { double ea = dabs(e[i]), t = ea + eold; if (ea > emax) emax = ea; if (d[i] - t < gl) gl = d[i] - t; if (d[i] + t > gu) gu = d[i] + t; eold = ea; }
        double pivmin = 2.2250738585072014e-308 * (emax * emax > 1.0 ? emax * emax : 1.0), eps = 2.220446049250313e-16;
        gl = gl - pw2(-40) * dabs(gl) - pivmin; gu = gu + pw2(-40) * dabs(gu) + pivmin;
        double abstol = v % 3 == 0 ? 1.0e-7 : (v % 3 == 1 ? 0.0 : pw2(-30) * (gu - gl)), reltol = 2.0 * eps;
        int nbmin = v >= 3 ? 1 : 0, info, mout = 0;
        if (v != 5) {
            int mmax = n, minp = 1, ijob = 1, nitmax = 0, idum[1] = {0};
            double *ab = al(2L * n), *c = al(n), *work = al(n); int *nab = ali(2L * n), *iwork = ali(n);
            ab[0] = gl; ab[n] = gu;
            dlaebz_(&ijob, &nitmax, &n, &mmax, &minp, &nbmin, &abstol, &reltol, &pivmin, d, e, e2, idum, ab, c, &mout, nab, work, iwork, &info);
            fprintf(OUT, "dlaebz kind=%d n=%d variant=%d ijob=1 seed=%llu |", k, n, v, s); o_reset(); o_n(info); o_n(mout); o_n(nab[0]); o_n(nab[n]); o_end();
            ijob = 2; nitmax = v == 2 ? 6 : 80;
            dlaebz_(&ijob, &nitmax, &n, &mmax, &minp, &nbmin, &abstol, &reltol, &pivmin, d, e, e2, idum, ab, c, &mout, nab, work, iwork, &info);
            fprintf(OUT, "dlaebz kind=%d n=%d variant=%d ijob=2 seed=%llu |", k, n, v, s); o_reset(); o_n(info); o_n(mout);
            if (info <= n) { o_d(ab, mout); o_d(ab + n, mout); o_i(nab, mout); o_i(nab + n, mout); }
            o_end(); free(ab); free(c); free(work); free(nab); free(iwork);
        } else {
            int mmax = 2, minp = 2, ijob = 3, nitmax = 70, nval[2] = {n / 3, n - 1 - n / 4}, nab[4] = {-1, -1, n + 1, n + 1}, iwork[2] = {0, 0};
            double ab[4] = {gl, gl, gu, gu}, c[2] = {gl, gu}, work[2] = {0.0, 0.0};
            nbmin = (int)(s % 2);
            dlaebz_(&ijob, &nitmax, &n, &mmax, &minp, &nbmin, &abstol, &reltol, &pivmin, d, e, e2, nval, ab, c, &mout, nab, work, iwork, &info);
            fprintf(OUT, "dlaebz kind=%d n=%d variant=%d ijob=3 seed=%llu |", k, n, v, s); o_reset(); o_n(info); o_n(mout); o_d(ab, 4); o_i(nab, 4); o_i(nval, 2); o_d(c, 2); o_end();
        }
        free(d); free(e); free(e2);
    }
}

static void k_stebz(const char *w) {
    int vec = streq(w, "dstein");
    for (int k = 0; k < NKIND; k++) for (int a = 0; a < NSIZES; a++) {
        int n = SIZES[a];
        for (int r = 0; r < reps(k, n); r++) for (int v = 0; v < (vec ? 2 : 3); v++) {
            if (vec && n > 1000) continue;
            if ((v == 2 && n > 34) || (!vec && v == 1 && n > 130)) continue;
            u64 s = fresh(); double *d = al(n), *e = al(n); tri(k, n, d, e);
            double abstol = v == 0 ? 1.0e-7 * (k == 9 ? pw2(600) : (k == 10 ? pw2(-600) : 1.0)) : (v == 1 ? 0.0 : pw2(-80)), vl = 0.0, vu = 0.0;
            double *wv = al(n), *work = al(5L * n); int *iblock = ali(n), *isplit = ali(n), *iwork = ali(3L * n), il = 0, iu = 0, m = 0, nsplit = 0, info = 0;
            char range = 'A', order = 'B';
            dstebz_(&range, &order, &n, &vl, &vu, &il, &iu, &abstol, d, e, &m, &nsplit, wv, iblock, isplit, work, iwork, &info, 1, 1);
            if (!vec) {
                fprintf(OUT, "dstebz kind=%d n=%d variant=%d seed=%llu |", k, n, v, s); o_reset(); o_n(info); o_n(m); o_n(nsplit); o_d(wv, m); o_i(iblock, m); o_i(isplit, nsplit); o_end();
            } else if (info == 0) {
                double *z = al((long)n * m); int *ifail = ali(n), ldz = n, inf2 = 0;
                dstein_(&n, d, e, &m, wv, iblock, isplit, z, &ldz, work, iwork, ifail, &inf2);
                fprintf(OUT, "dstein kind=%d n=%d variant=%d seed=%llu |", k, n, v, s); o_reset(); o_n(inf2); o_i(ifail, m); o_d(z, (long)n * m); o_end();
                free(z); free(ifail);
            }
            free(d); free(e); free(wv); free(work); free(iblock); free(isplit); free(iwork);
        }
    }
}

static void fallback(const char *w) {
    if (streq(w, "idamax")) k_idamax();
    else if (streq(w, "dlagtf")) k_lagtf();
    else if (streq(w, "dlaebz")) k_laebz();
    else if (streq(w, "dstebz") || streq(w, "dstein")) k_stebz(w);
    else fprintf(OUT, "# no such routine: %s\n", w);
}
