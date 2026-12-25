/* Estimates for the search of the row sequence (row.h): what a word gains, and what a handover through two
 * words gives. */
#pragma once
#include "general.h"
/* the number of states that some option of o takes into b: from random states outside, or when b is small from random
 * links into it, each counted by the number of links that its state has. A window of at most `most` options is used. */
static double growth(const Phase *f, const BSet *b, const GOptions *o, int samples, int most) {
    if (!o->n || b->n < 1) return 0;
    const int m = o->n < most ? o->n : most;
    double sum = 0, n;
    if (b->n / f->N * m >= 2) {
        for (int i = 0; i < samples; i++) {
            const u64 s = labels_of(f, rnd() % f->N);
            const int from = rnd() % o->n;
            int ok = in(f, b->W, number_of(f, s));
            for (int e = 0; e < m && !ok; e++) ok = in(f, b->W, number_of(f, image48(o->inv[(from + e) % o->n], s)));
            sum += ok;
        }
        n = sum / samples * f->N;
    } else {
        for (int i = 0; i < samples; i++) {
            const int from = rnd() % o->n;
            const u64 s = image48(o->p[(from + rnd() % m) % o->n], b->smp[rnd() % b->ns]);
            int links = 0;
            for (int e = 0; e < m; e++) links += in(f, b->W, number_of(f, image48(o->inv[(from + e) % o->n], s)));
            sum += 1.0 / (links ? links : 1);
        }
        n = fmin(sum / samples * b->n * m, f->N);
    }
    return f->N * -expm1(fmin(o->total / m, 16) * log1p(-fmin(n / f->N, 0.9999)));
}
/* the number of states with at least `need` ways through an option of a and then the last word b, from random ways */
static double with_ways(const Phase *f, const GOptions *a, const GLast *b, double need, int samples) {
    if (!a->n || !b->n) return 0;
    const u64 goal = mask48(f, f->goal[0], f->goal[1]);
    const int m = a->n < 8192 ? a->n : 8192;
    need *= m / a->total * b->o.n / b->o.total;
    if (need < 1) need = 1;
    double sum = 0;
    for (int i = 0; i < samples; i++) {
        const u64 s = image48(a->p[rnd() % m], image48(b->o.p[rnd() % b->o.n], goal));
        long ways = 0;
        for (int e = 0; e < m; e++) {
            const u32 z = look(&b->t, image48(a->inv[e], s));
            if (z) ways += b->mult[z - 1];
        }
        if (ways >= need) sum += 1.0 / ways;
    }
    return sum / samples * m * b->o.n;
}
/* the share of the states of the next phase q that all of (at most `most`) ways of state s take outside V, on some
 * random ones; 1: far too many */
static double missed_share(const GOptions *a, const GLast *b, u64 s, const Phase *q, const BSet *V, int most) {
    enum { TESTS = 6000 };
    __m512i *g = aligned_alloc(64, (most + 1) * 64ul);
    CHECK(g);
    const int ng = gpick_ways(a, b, s, most, g, NULL);
    int lost = 0, i = 0;
    for (int e = 0; e < ng; e++) g[e] = inverse(g[e]);
    for (; ng && i < TESTS && !(lost >= 6 && lost * 300 > i); i++) {
        const u64 t = labels_of(q, rnd() % q->N);
        int ok = 0;
        for (int e = 0; e < ng && !ok; e++) ok = in(q, V->W, number_of(q, image48(g[e], t)));
        lost += !ok;
    }
    free(g);
    return i < TESTS ? 1 : (double)lost / TESTS;
}
/* The states of phase F that the words w1, w2 before its goal hand over to V: by the number of their ways, at the rate
 * at which such states miss nothing on the samples, or at a quarter of it when they miss at most 0.06 %. BUDGET: the
 * near states that a check looks at when V is small. */
static double BUDGET = 1e15;
static int USE = 1 << 14;
static double EVERY;           /* when set, every near state is looked at, about so many of them */
static const LWord *WORDS_END; /* the end of the row that w1, w2 are in */
static u64 sum_of(const void *p, size_t n, u64 h) {
    const unsigned char *c = p;
    for (size_t i = 0; i < n; i++) h = (h ^ c[i]) * 1099511628211ull;
    return h;
}
/* with EVERY set, the sets are kept in the folder near/ */
static BSet *handed_over(int F, const BSet *V, const LWord *w1, const LWord *w2) {
    static _Thread_local char kept[128];
    if (EVERY) {
        u64 h = 14695981039346656037ull;
        (void)w2;
        for (const LWord *x = w1; x < WORDS_END; x++) {
            char *t;
            size_t n;
            FILE *m = open_memstream(&t, &n);
            print_lword(m, x);
            fclose(m);
            h = sum_of(t, n, h);
            free(t);
        }
        snprintf(kept, sizeof kept, "near/%d-%016llx", F + 1, (unsigned long long)h);
        FILE *in_ = fopen(kept, "rb");
        if (in_) {
            BSet *r = new_bset(&ph[F]);
            const size_t n = (size_t)ph[F].NS[0] * ph[F].NW[1];
            CHECK(fread(r->W, 8, n, in_) == n);
            fclose(in_);
            r->n = count(&ph[F], r->W);
            sample_set(&ph[F], r, 4096);
            return r;
        }
    }
    const Phase *f = &ph[F], *q = &ph[F + 1];
    static int from[4] = {10, 10, 10, 10}; /* the threshold of the last call */
    GOptions o = goptions(w1, f, MOSTG);
    GLast b = glast_word(w2, f, 1 << 16);
    double scale;
    BSet *r = new_bset(f);
    double worth[16] = {0}, rate[16] = {0};
    long h[16] = {0};
    if (!o.n || !b.n || V->n < 1) {
        free_goptions(&o);
        free_glast(&b);
        sample_set(f, r, 1);
        return r;
    }
    uint16_t *ways = gcount_ways(f, &o, &b, USE, &scale);
    const int full = V->n >= q->N;
    int lo = 16, hi = -1;
#pragma omp parallel for reduction(+ : h[ : 16])
    for (u64 s = 0; s < f->N; s++)
        if (ways[s]) h[31 - __builtin_clz(ways[s])]++;
    /* down from the threshold, then up */
    for (int dir = full ? 0 : -1; dir; dir = dir < 0 ? 1 : 0)
        for (int e = from[F] + (dir > 0); e >= 0 && e < 16; e += dir) { /* TRY states with about 2^e ways */
            enum { TRY = 240 };
            u64 l[TRY];
            int n = 0, few = 0, none = 0;
            if (e < lo) lo = e;
            if (e > hi) hi = e;
            u64 s = rnd() % f->N;
            for (u64 z = 0; h[e] >= 24 && n < TRY && n < h[e] && z < 2 * f->N; z++, s = s + 1 < f->N ? s + 1 : 0)
                if (ways[s] >> e == 1) {
                    l[n++] = s;
                    if (h[e] > 20000) s = rnd() % f->N;
                    else if (z > f->N) break;
                }
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : few, none)
            for (int i = 0; i < n; i++) {
                const double x = missed_share(&o, &b, labels_of(f, l[i]), q, V, V->n > 0.8 * q->N ? 512 : 4096);
                few += x <= 0.0006;
                none += x == 0;
            }
            rate[e] = n ? (double)few / n : dir > 0;
            worth[e] = n ? (none + 0.25 * (few - none)) / n : dir > 0;
            if (dir < 0 ? rate[e] < 0.1 : rate[e] > 0.95) break;
        }
    for (int e = 0; e < 16; e++) {
        if (full || e > hi) worth[e] = 1;
        else if (e < lo) worth[e] = 0;
    }
    if (!full) {
        for (int e = 15; e >= 0; e--)
            if (e <= hi && rate[e] < 0.5) {
                from[F] = e;
                break;
            }
        const double budget = BUDGET / (1.02 - V->n / q->N);
        double sum = 0;
        for (int e = 15; e >= 0; sum += h[e--])
            if (sum + h[e] > budget) {
                worth[e] *= fmax(0, budget - sum) / h[e];
                for (int g = 0; g < e; g++) worth[g] = 0;
                break;
            }
    }
    if (EVERY && !full) { /* every state with enough ways is looked at itself: usable ones come in clusters */
        int e0 = 0;
        while (e0 < 15 && worth[e0] < 0.03) e0++;
        double all = 0;
        int e1 = 15;
        while (e1 > e0 && all + h[e1] < EVERY) all += h[e1--];
        long looked = 0;
#pragma omp parallel for schedule(dynamic, 4096) reduction(+ : looked)
        for (u64 s = 0; s < f->N; s++)
            if (ways[s] >> e0) {
                looked++;
                if (missed_share(&o, &b, labels_of(f, s), q, V, V->n > 0.8 * q->N ? 512 : 4096) == 0) mark(f, r->W, s);
            }
        {
            FILE *to = fopen(kept, "wb");
            CHECK(to);
            fwrite(r->W, 8, (size_t)f->NS[0] * f->NW[1], to);
            fclose(to);
        }
        r->n = count(f, r->W);
        fprintf(stderr, "  F%d: %ld states with %d ways or more looked at, %.0f usable\n", F + 1, looked, 1 << e0,
                r->n);
        sample_set(f, r, 4096);
        free(ways);
        free_goptions(&o);
        free_glast(&b);
        return r;
    }
#pragma omp parallel for schedule(static)
    for (u64 s = 0; s < f->N; s++)
        if (ways[s] && (mix(s + 99) & 0xfffff) < worth[31 - __builtin_clz(ways[s])] * 0x100000) mark(f, r->W, s);
    r->n = count(f, r->W);
    sample_set(f, r, 4096);
    free(ways);
    free_goptions(&o);
    free_glast(&b);
    return r;
}
/* about how many ways a state needs to hand over from phase F to a share of the next one */
static double needed(int F, double share) { return (F == F3 ? 300 : 250) / share; }
