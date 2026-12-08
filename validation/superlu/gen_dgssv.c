// SPDX-License-Identifier: GPL-3.0-or-later
// The answer key of fast_superlu::v701::dgssv, from SuperLU 7.0.1 itself, called as
// Armadillo's spsolve() calls it (column ordering COLAMD, partial pivoting with threshold 1,
// no equilibration, no refinement).
//
//   cc -O1 gen_dgssv.c -o gen_dgssv -I<superlu include> -L<lib> -lsuperlu -lopenblas -lm && ./gen_dgssv > key.txt
//
// A line: dgssv kind=<k> n=<n> seed=<s> info=<i> | perm_c ... | perm_r ... | the bits of x ...
// The matrices are made from the seed with the generator below, which the test repeats:
//   fam  symmetric, blocks of relatives on the diagonal and a few links between blocks
//        (the shape of a sparse relationship matrix plus a diagonal)
//   gen  unsymmetric, a random pattern, a strong diagonal
//   piv  unsymmetric, a weak diagonal, so that rows are exchanged
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "slu_ddefs.h"

static uint64_t st;
static uint64_t nxt(void) {
    st += 0x9E3779B97F4A7C15ULL;
    uint64_t z = st;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static double uni(void) { return (double)(nxt() >> 11) * (1.0 / 9007199254740992.0); }

static void one(const char *kind, int n, uint64_t seed) {
    st = 0x1234567ULL + 7919ULL * seed;
    double *d = calloc((size_t)n * n, sizeof(double));   // d[i + j*n]
    if (!strcmp(kind, "fam")) {
        int bs = 2 + (int)(seed % 7);
        for (int j = 0; j < n; j++) for (int i = 0; i < j; i++) if (i / bs == j / bs) { double v = 0.05 + 0.5 * uni(); d[i + j * n] = v; d[j + i * n] = v; }
        for (int e = 0; e < n / 3; e++) {
            int i = (int)(nxt() % (uint64_t)n), j = (int)(nxt() % (uint64_t)n);
            double v = 0.02 + 0.1 * uni();
            if (i != j) { d[i + j * n] = v; d[j + i * n] = v; }
        }
        for (int i = 0; i < n; i++) d[i + i * n] = 1.0 + 2.0 * uni();
    } else {
        double dens = 0.02 + 0.2 * uni();
        for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) if (i != j) { double u = uni(); double v = 2.0 * uni() - 1.0; if (u < dens) d[i + j * n] = v; }
        for (int i = 0; i < n; i++) d[i + i * n] = !strcmp(kind, "gen") ? 0.5 * n + uni() : 0.05 * (uni() + 0.01);
    }
    int nnz = 0;
    for (int k = 0; k < n * n; k++) if (d[k] != 0.0) nnz++;
    double *a = doubleMalloc(nnz);
    int_t *asub = intMalloc(nnz), *xa = intMalloc(n + 1);
    int at = 0;
    for (int j = 0; j < n; j++) { xa[j] = at; for (int i = 0; i < n; i++) if (d[i + j * n] != 0.0) { a[at] = d[i + j * n]; asub[at] = i; at++; } }
    xa[n] = at;
    double *b = doubleMalloc(n);
    for (int i = 0; i < n; i++) b[i] = 2.0 * uni() - 1.0;
    SuperMatrix A, L, U, B;
    dCreate_CompCol_Matrix(&A, n, n, nnz, a, asub, xa, SLU_NC, SLU_D, SLU_GE);
    dCreate_Dense_Matrix(&B, n, 1, b, n, SLU_DN, SLU_D, SLU_GE);
    int *perm_c = int32Malloc(n + 1), *perm_r = int32Malloc(n + 1);
    superlu_options_t options;
    set_default_options(&options);
    options.Equil = NO;
    options.SymmetricMode = NO;
    options.DiagPivotThresh = 1.0;
    options.ColPerm = COLAMD;
    SuperLUStat_t stat;
    StatInit(&stat);
    int_t info = 0;
    dgssv(&options, &A, perm_c, perm_r, &L, &U, &B, &stat, &info);
    printf("dgssv kind=%s n=%d seed=%llu info=%d |", kind, n, (unsigned long long)seed, (int)info);
    for (int i = 0; i < n; i++) printf(" %d", perm_c[i]);
    printf(" |");
    for (int i = 0; i < n; i++) printf(" %d", perm_r[i]);
    printf(" |");
    for (int i = 0; i < n; i++) { uint64_t w; memcpy(&w, &b[i], 8); printf(" %016llx", (unsigned long long)w); }
    printf("\n");
    StatFree(&stat);
    if (info == 0 || info > n || 1) { Destroy_SuperNode_Matrix(&L); Destroy_CompCol_Matrix(&U); }
    Destroy_CompCol_Matrix(&A);
    Destroy_SuperMatrix_Store(&B);
    SUPERLU_FREE(b); SUPERLU_FREE(perm_c); SUPERLU_FREE(perm_r);
    free(d);
}

int main(void) {
    printf("# SuperLU 7.0.1 dgssv as Armadillo's spsolve calls it; panel size %d, relaxation %d\n", sp_ienv(1), sp_ienv(2));
    uint64_t seed = 0;
    int sizes[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 19, 20, 21, 25, 31, 40, 50, 64, 80, 100, 128, 150, 200, 257, 300, 400, 600, 1000};
    const char *kinds[] = {"fam", "gen", "piv"};
    for (int k = 0; k < 3; k++)
        for (unsigned s = 0; s < sizeof(sizes) / sizeof(int); s++) {
            int n = sizes[s];
            if (k > 0 && n > 400) continue;
            int reps = n <= 50 ? 6 : (n <= 200 ? 3 : 2);
            for (int r = 0; r < reps; r++) one(kinds[k], n, ++seed);
        }
    return 0;
}
