/* What improve.c and pairs.c share: a row sequence of general words with the sets that it solves in the two jobs, the
 * estimate of what it leaves, and the measures by which the candidates for a word are compared. */
#pragma once
#include "handover.h"
/* s[j][k]: what the words from k on solve in job j */
typedef struct {
    LWord w[16];
    BSet *s[2][17];
    double left[2], x;
    int moves;
} Seq;
static char act[2][32];
static int phase[2][32], K, most_moves, PART = 3;
static long SAMPLES = 20000000;
static u64 seeds[2];
static Entry *LB[2][8];
static long LN[2][8];
static double t0;
static const double REF[2] = {7e5, 1.2e5};
static int NEAR_ONLY; /* NEAR_ONLY: only the near states count, REF of them wanted in the two jobs */

/* ---------------------------------------------------------------- what a sequence leaves */
static inline u64 sampled(int j, long i) {
    const Phase *f = &ph[phase[j][0]];
    return labels_of(f, mix(seeds[j] + i * 0x9E3779B97F4A7C15ull) % f->N);
}
/* states that recent sequences left: first words are compared on them once few random states are left */
enum { POOL = 6000 };
static u64 hard[2][POOL];
static long nhard[2];
/* the share of the sampled states that the first word, and the second one when second is given, leaves outside b */
static double left_out(int j, const BSet *b, const GOptions *second, const GOptions *o) {
    const Phase *f = &ph[phase[j][0]];
    if (b->n < 1 || !o->n) return 1;
    __m512i *q = aligned_alloc(64, o->n * 64ul);
    CHECK(q);
    int m = 0;
    for (int e = 0; e < o->n; e++)
        if (hash48(o->p[e]) % PART == 0) q[m++] = o->inv[e];
    const int m2 = second ? (int)fmin(second->n, 24 * f->N / b->n + 64) : 0;
    long lost = 0, seen = 0;
#pragma omp parallel for schedule(dynamic, 64)
    for (long i = 0; i < SAMPLES; i++) {
        const long l = __atomic_load_n(&lost, __ATOMIC_RELAXED), n = __atomic_load_n(&seen, __ATOMIC_RELAXED);
        if (l >= 80 && (n - l >= 80 || n > 6000)) continue; /* enough */
        const u64 s = sampled(j, i);
        int ok = 0;
        for (int e = -1; e < m && !ok; e++) {
            const u64 t = e < 0 ? s : image48(q[e], s);
            ok = in(f, b->W, number_of(f, t));
            if (ok || !second) continue;
            const int from = rnd() % second->n;
            for (int c = 0; c < m2 && !ok; c++)
                ok = in(f, b->W, number_of(f, image48(second->inv[(from + c) % second->n], t)));
        }
        if (!ok) {
            __atomic_add_fetch(&lost, 1, __ATOMIC_RELAXED);
            hard[j][__atomic_fetch_add(&nhard[j], 1, __ATOMIC_RELAXED) % POOL] = s;
        }
        __atomic_add_fetch(&seen, 1, __ATOMIC_RELAXED);
    }
    free(q);
    return lost == seen ? 1 - 0.5 / seen : (double)lost / seen;
}
/* a set grown by a word, estimated from below; the small phases take more options */
static BSet *next_set(int F, const BSet *b, const GOptions *o) {
    const Phase *f = &ph[F];
    const int small = f->N < 30000000;
    BSet *r = ggrown(f, b, o, small && EVERY ? 3e9 / b->n + 3000 : 1e8 / b->n + 3000,
                     small ? fmin(6000, 60 * f->N / b->n + 1500) : fmin(1500, 6 * f->N / b->n + 160), 0);
    sample_set(f, r, 4096);
    return r;
}
/* are the first two words tried together? */
static int together(const Seq *z, int j) {
    return !EVERY && act[j][0] == 'g' && act[j][1] == 'g' && z->s[j][2]->n > 0.02 * ph[phase[j][1]].N;
}
/* job j again from word k to the first */
static int only_one;
static void evaluate(Seq *z, int j, int k) {
    for (int first = k; k >= 0 && (k == first || !only_one); k--) {
        const int F = phase[j][k];
        const Phase *f = &ph[F];
        let_go(z->s[j][k]);
        z->s[j][k] = NULL;
        if (act[j][k] == 'h') {
            z->s[j][k] = hold(z->s[j][k + 1]);
            continue;
        }
        if (act[j][k] == 'H') {
            WORDS_END = z->w + K;
            z->s[j][k] = handed_over(F, z->s[j][k + 1], &z->w[k], &z->w[k + 1]);
            if (NEAR_ONLY) {
                z->left[j] = exp(-z->s[j][k]->n / REF[j]);
                break;
            }
            continue;
        }
        if (k == 1 && together(z, j)) continue; /* made only when the first word is looked at */
        GOptions o = goptions(&z->w[k], f, MOSTG);
        if (k) {
            z->s[j][k] = next_set(F, z->s[j][k + 1], &o);
            free_goptions(&o);
            continue;
        }
        if (z->s[j][1]) z->left[j] = left_out(j, z->s[j][1], NULL, &o);
        else {
            GOptions o2 = goptions(&z->w[1], f, MOSTG);
            z->left[j] = left_out(j, z->s[j][2], &o2, &o);
            free_goptions(&o2);
        }
        free_goptions(&o);
    }
}
static double measure(double left) { return log2(fmax(-log(fmin(left, 1) + 2e-8), 1e-5)); }
static void judge(Seq *z) {
    const double a = -measure(z->left[0]), b = -measure(z->left[1]);
    z->moves = row_moves(z->w, K);
    z->x = fmax(a, b) + 0.25 * fmin(a, b) + 3 * fmax(0, z->moves - most_moves);
}
/* evaluate from word k, the job that is behind first; 0: worse than allowed */
static int better(Seq *z, int k, double allowed) {
    const int j = z->left[1] >= z->left[0];
    const double other = z->left[!j];
    evaluate(z, j, k);
    const double mine = z->left[j];
    z->left[!j] = 0;
    judge(z);
    if (z->x > allowed) {
        z->left[!j] = other;
        return 0;
    }
    z->left[j] = mine;
    evaluate(z, !j, k);
    judge(z);
    return z->x <= allowed;
}
static Seq copy(const Seq *a) {
    Seq z = *a;
    for (int j = 0; j < 2; j++)
        for (int k = 0; k <= K; k++) hold(z.s[j][k]);
    return z;
}
static void drop_seq(Seq *z) {
    for (int j = 0; j < 2; j++)
        for (int k = 0; k <= K; k++) let_go(z->s[j][k]);
}
static void report(const Seq *z, const char *what, const char *out) {
    printf("%6.0f s  %s: %d a row, job 1 leaves %.3g, job 2 %.3g\n", omp_get_wtime() - t0, what, z->moves, z->left[0],
           z->left[1]);
    fflush(stdout);
    FILE *f = fopen(out, "w");
    CHECK(f);
    fprintf(f, "%d a row; job 1 leaves %.3g, job 2 %.3g;", z->moves, z->left[0], z->left[1]);
    for (int k = 0; k < K; k++) print_lword(f, &z->w[k]);
    fprintf(f, "\n");
    fclose(f);
}

/* ---------------------------------------------------------------- changes */
/* a word of the libraries that is good for the phases of place k: the better of a few, in a mixture of what matters
 * there */
static LWord library_word(int k, int r) {
    const int second = phase[0][k] == F2 || phase[0][k] == F4, q = phase[0][k] > phase[1][k];
    const Entry *e = LB[second][r], *b = NULL;
    const long n = LN[second][r];
    CHECK(n > 0);
    double x = -1e9;
    const int last = k + 1 == K || phase[0][k + 1] != phase[0][k];
    const double w = 0.25 + 0.5 * (rnd() >> 11) * 0x1p-53;
    (void)q;
    for (int t = 0; t < 12; t++) {
        const Entry *y = &e[rnd() % n];
        const double v = last ? w * y->m[0] + (1 - w) * y->m[1] + 0.3 * (w * y->m[2] + (1 - w) * y->m[3])
                              : w * y->m[2] + (1 - w) * y->m[3];
        if (v > x) {
            x = v;
            b = y;
        }
    }
    return b->w;
}
/* a letter more or less */
static void change_letters(LWord *w) {
    for (int t = 0; t < 40; t++) {
        LWord y = *w;
        const int more = rnd() >> 20 & 1, r = w->nl;
        if (more ? r >= 5 : r <= 2) continue;
        if (more) {
            const int e = r_(r), to = r_(r + 1);
            const int d = 1 + r_(15), a = add4(y.l[e].a, neg4(d));
            if (!a) continue;
            y.l[e].a = a;
            for (int k = r; k > to; k--) y.l[k] = y.l[k - 1];
            y.l[to] = w->l[e];
            y.l[to].a = d;
            y.nl = r + 1;
        } else {
            const int e = r_(r), g = r_(r);
            if (e == g || y.l[e].s != y.l[g].s || y.l[e].c != y.l[g].c || y.l[e].cx != y.l[g].cx) continue;
            const int a = add4(y.l[e].a, y.l[g].a);
            if (!a) continue;
            y.l[g].a = a;
            for (int k = e; k + 1 < r; k++) y.l[k] = y.l[k + 1];
            y.nl = r - 1;
            memset(&y.l[r - 1], 0, sizeof y.l[0]);
        }
        if (cancels(&y)) {
            *w = y;
            return;
        }
    }
}
static LWord changed(const LWord *w) {
    LWord g = *w;
    change_word(&g);
    if (r_(8) == 0) turn_axes(&g);
    if (r_(5) == 0) change_letters(&g);
    return g;
}
/* what word w does at place k, in log2 of a number of states; for the first word, what it leaves of a few samples */
static double local(const Seq *z, int k, int j, const LWord *w, const GOptions *before, const GLast *after) {
    const int F = phase[j][k];
    const Phase *f = &ph[F];
    const BSet *b = z->s[j][k + 1];
    double r;
    if (b->n < 1) return 0;
    if (act[j][k] == 'h') {
        GLast l = glast_word(w, f, 1 << 15);
        r = with_ways(f, before, &l, needed(F, b->n / ph[F + 1].N), 32);
        free_glast(&l);
        return log2(r + 1);
    }
    GOptions o = goptions(w, f, 1 << 15);
    if (act[j][k] == 'H') r = with_ways(f, &o, after, needed(F, b->n / ph[F + 1].N), 32);
    else if (k) r = growth(f, b, &o, 96, 8192);
    else {
        int lost = 0, n = 0;
        for (; o.n && n < 3000 && lost < 40; n++) {
            const u64 s = sampled(j, n);
            int ok = in(f, b->W, number_of(f, s));
            for (int e = 0; e < o.n && !ok; e++) ok = in(f, b->W, number_of(f, image48(o.inv[e], s)));
            lost += !ok;
        }
        double r2 = 0;
        const long np = nhard[j] < POOL ? nhard[j] : POOL;
        if (lost < 20 && np >= 100 && o.n) { /* the hard ones: all, or 1500 of them */
            const int m = np < 1500 ? np : 1500;
            int l2 = 0;
            for (int i = 0; i < m; i++) {
                const u64 s = hard[j][(long)i * np / m];
                int ok = in(f, b->W, number_of(f, s));
                for (int e = 0; e < o.n && !ok; e++) ok = in(f, b->W, number_of(f, image48(o.inv[e], s)));
                l2 += !ok;
            }
            r2 = -2 * log2((l2 + 0.5) / (m + 1));
        }
        free_goptions(&o);
        return -log2((lost + 0.3) / (n + 1)) + r2;
    }
    free_goptions(&o);
    return log2(r + 1);
}
static void locals(const Seq *z, int k, const LWord *c, int n, double (*L)[2]) {
    GOptions before[2] = {0};
    GLast after[2] = {0};
    for (int j = 0; j < 2; j++) {
        const Phase *f = &ph[phase[j][k]];
        if (act[j][k] == 'h') before[j] = goptions(&z->w[k - 1], f, 1 << 15);
        if (act[j][k] == 'H') after[j] = glast_word(&z->w[k + 1], f, 1 << 15);
    }
#pragma omp parallel for schedule(dynamic, 1) collapse(2)
    for (int i = 0; i < n; i++)
        for (int j = 0; j < 2; j++) L[i][j] = local(z, k, j, &c[i], &before[j], &after[j]);
    for (int j = 0; j < 2; j++) {
        if (act[j][k] == 'h') free_goptions(&before[j]);
        if (act[j][k] == 'H') free_glast(&after[j]);
    }
}
/* a sequence from the libraries, from the last word to the first, each the best of a menu by its local measure in both
 * jobs */
static void from_library(Seq *z, const char *letters) {
    enum { N = 72 };
    static LWord c[N];
    static double L[N][2];
    for (int k = K - 1; k >= 0; k--) {
        const int r = letters[K - 1 - k] - '0';
        for (int i = 0; i < N; i++) c[i] = library_word(k, r);
        for (int i = 0; i < K; i++)
            if (i < k) z->w[i] = library_word(i, letters[K - 1 - i] - '0'); /* the words before it, for the handovers */
        if (!k)
            for (int j = 0; j < 2; j++)
                if (!z->s[j][1]) {
                    GOptions o = goptions(&z->w[1], &ph[phase[j][1]], MOSTG);
                    z->s[j][1] = next_set(phase[j][1], z->s[j][2], &o);
                    free_goptions(&o);
                }
        locals(z, k, c, N, L);
        int b = 0;
        double bx = -1e18;
        const double tilt = exp(((rnd() >> 11) * 0x1p-53 - 0.5) * 1.6);
        for (int i = 0; i < N; i++) {
            const double x = L[i][0] * tilt + L[i][1] / tilt - 0.8 * (k + 1 < K && c[i].ax != z->w[k + 1].ax);
            if (x > bx) {
                bx = x;
                b = i;
            }
        }
        z->w[k] = c[b];
        only_one = 1;
        for (int j = 0; j < 2; j++) evaluate(z, j, k);
        only_one = 0;
    }
}
