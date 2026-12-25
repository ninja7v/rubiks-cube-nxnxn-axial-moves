/* The first word of a row, chosen exactly. first SETS SEQFILE LINE SECONDS SEED
 * SETS.1.raw, SETS.2.raw (sets.py): the states of phases 1 and 3 that the words from the second on solve. Looks for
 * first words that solve the states that the one in place leaves, and prints for each what it leaves in all, in job 1
 * and in job 2. */
#include "general.h"
enum { BATCH = 960, POOL = 1 << 16 };
static BSet *S[2];
static const int F[2] = {F1, F3};
static BSet *load(const char *path, const Phase *f) {
    FILE *fp = fopen(path, "rb");
    CHECK(fp);
    int64_t na, nb;
    CHECK(fread(&na, 8, 1, fp) == 1 && fread(&nb, 8, 1, fp) == 1 && (double)na * nb == f->N);
    int64_t *s0 = malloc(8 * na), *s1 = malloc(8 * nb);
    u8 *row = malloc(nb);
    CHECK(fread(s0, 8, na, fp) == na && fread(s1, 8, nb, fp) == nb);
    BSet *b = new_bset(f);
    u32 *col = malloc(4 * nb);
    for (long y = 0; y < nb; y++) col[y] = number_of(f, (u64)s0[0] | (u64)s1[y] << 24) % nb;
    for (long a = 0; a < na; a++) {
        const u64 r = number_of(f, (u64)s0[a] | (u64)s1[0] << 24) / nb * nb;
        CHECK(fread(row, 1, nb, fp) == nb);
        for (long y = 0; y < nb; y++)
            if (row[y]) mark(f, b->W, r + col[y]);
    }
    fclose(fp);
    b->n = count(f, b->W);
    return b;
}
/* the states that no option takes into S, exactly, unless there are more than stop; the first `most` of them */
static long left_of(int j, const GOptions *o, long stop, u64 *list, long most) {
    const Phase *f = &ph[F[j]];
    long lost = 0;
    const int nb = f->NS[1];
    const BSet *b = S[j];
#pragma omp parallel for schedule(dynamic, 8)
    for (int a = 0; a < f->NS[0]; a++) {
        if (__atomic_load_n(&lost, __ATOMIC_RELAXED) > stop) continue;
        for (int e = 0; e < f->NW[1]; e++)
            for (u64 x = ~b->W[(size_t)a * f->NW[1] + e]; x; x &= x - 1) {
                const int y = e * 64 + __builtin_ctzll(x);
                if (y >= nb) break;
                const u64 s = mask48(f, f->maskof[0][a], f->maskof[1][y]);
                int ok = 0;
                for (int k = 0; k < o->n && !ok; k++) ok = in(f, b->W, number_of(f, image48(o->inv[k], s)));
                if (!ok) {
                    const long i = __atomic_fetch_add(&lost, 1, __ATOMIC_RELAXED);
                    if (i < most) list[i] = s;
                }
            }
    }
    return lost;
}
int main(int argc, char **argv) {
    CHECK(argc == 6);
    start(atoi(argv[5]));
    const double limit = atof(argv[4]), t0 = omp_get_wtime();
    int K = 0;
    static LWord w[16];
    FILE *fp = fopen(argv[2], "r");
    static char text[1 << 14];
    for (int i = 0; i < atoi(argv[3]); i++) CHECK(fp && fgets(text, sizeof text, fp));
    fclose(fp);
    for (const char *p = text; (p = read_lword(p, &w[K]));) K++;
    static u64 bad[2][POOL], list[POOL];
    long n[2];
    const int cost = row_moves(w, K);
    for (int j = 0; j < 2; j++) {
        char p[512];
        snprintf(p, sizeof p, "%s.%d.raw", argv[1], j + 1);
        S[j] = load(p, &ph[F[j]]);
        GOptions o = goptions(&w[0], &ph[F[j]], 1 << 17);
        n[j] = left_of(j, &o, 1l << 40, bad[j], POOL);
        free_goptions(&o);
        printf("job %d leaves %ld\n", j + 1, n[j]);
    }
    for (int j = 0; j < 2; j++)
        for (long i = 0; i < n[j] && i < 6; i++) printf("  %012lx\n", (unsigned long)bad[j][i]);
    long tried = 0, pass = 0;
    const LWord top = w[0];
#pragma omp parallel for schedule(dynamic, 1)
    for (int t = 0; t < 1 << 30; t++) {
        if (omp_get_wtime() - t0 > limit) continue;
        LWord g;
        int good = 1;
#pragma omp critical
        {
            g = rnd() % 4 ? any_word(2) : top;
            if (!memcmp(&g, &top, sizeof g))
                for (int k = 1 + r_(3); k--;) change_word(&g);
            LWord v[16];
            memcpy(v, w, sizeof v);
            v[0] = g;
            if (row_moves(v, K) > cost || !cancels(&g) || v[0].ax == v[K - 1].ax) good = 0;
            tried++;
        }
        if (!good) continue;
        for (int j = 0; j < 2 && good; j++) {
            const Phase *f = &ph[F[j]];
            GOptions o = goptions(&g, f, 1 << 17);
            for (long y = 0; y < n[j] && good; y++) {
                int ok = 0;
                for (int e = 0; e < o.n && !ok; e++) ok = in(f, S[j]->W, number_of(f, image48(o.inv[e], bad[j][y])));
                good = ok;
            }
            int lost = 0;
            for (int y = 0; y < 3000 && good; y++) {
                const u64 s = labels_of(f, y * 0x9E3779B97F4A7C15ull % f->N);
                int ok = in(f, S[j]->W, number_of(f, s));
                for (int e = 0; e < o.n && !ok; e++) ok = in(f, S[j]->W, number_of(f, image48(o.inv[e], s)));
                lost += !ok;
                if (lost > 1) good = 0;
            }
            free_goptions(&o);
        }
        if (!good) continue;
#pragma omp critical(full)
        if (omp_get_wtime() - t0 < limit) {
            pass++;
            long c[2];
            for (int j = 0; j < 2; j++) {
                GOptions o = goptions(&g, &ph[F[j]], 1 << 17);
                c[j] = left_of(j, &o, 20000, list, POOL);
                free_goptions(&o);
            }
            printf("%ld %ld %ld ", c[0] + c[1], c[0], c[1]);
            print_lword(stdout, &g);
            printf("\n");
            fflush(stdout);
        }
    }
    printf("%ld words, %ld solve the special ones\n", tried, pass);
    return 0;
}
