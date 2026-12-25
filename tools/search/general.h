/* The options of a word for a phase, the moves of a row, how a set of states grows, and the ways through two words. */
#pragma once
#include "library.h"
enum { MOSTG = 1 << 17 };
typedef struct {
    __m512i *p, *inv;
    int n;
    double total;
} GOptions;
static GOptions goptions(const LWord *w, const Phase *f, int most) {
    LOptions o = soptions(w, f, most);
    return (GOptions){o.p, o.inv, o.n, o.total};
}
static void free_goptions(GOptions *o) {
    free(o->p);
    free(o->inv);
    o->p = o->inv = NULL;
}
static int first_axis_of(const LWord *w) { return w->ax; }
/* the moves of a row when K words are used for one row after the other: neighbours about one axis merge */
static int row_moves(const LWord *w, int K) {
    int m = 0;
    for (int k = 0; k < K; k++) m += 2 * w[k].nl + (w[k].ax != w[k].v ? 3 : 1) - (w[k].ax == w[(k + 1) % K].ax);
    return m;
}
static int read_row(const char *path, LWord *w, int most) {
    static char text[1 << 14];
    FILE *f = fopen(path, "r");
    CHECK(f && fgets(text, sizeof text, f));
    fclose(f);
    int n = 0;
    LWord g;
    for (const char *c = text; (c = read_lword(c, &g));) {
        CHECK(n < most);
        w[n++] = g;
    }
    return n;
}
/* the states that some option takes into b. From a small set: the images of its states under `few` inverse options at
 * most. From a large one, by whole tables of bits: `many` random options, and with exact every option for the states
 * that are left. All threads. */
static BSet *ggrown(const Phase *f, const BSet *b, const GOptions *o, double few, double many, int exact) {
    BSet *r = new_bset(f);
    const int na = f->NS[0], nb = f->NS[1], w1 = f->NW[1];
    memcpy(r->W, b->W, (size_t)na * w1 * 8);
    if (b->n < 1 || !o->n) {
        r->n = b->n;
        return r;
    }
    if (b->n < f->N / 300) {
        const int m = o->n < few ? o->n : (int)few;
#pragma omp parallel for schedule(dynamic, 8)
        EACH(f, b->W, a, y, ) {
            u64 s = labels_of(f, a * (u64)nb + y);
            for (int k = 0; k < m; k++) mark(f, r->W, number_of(f, image48(o->p[k], s)));
        }
        r->n = count(f, r->W);
        return r;
    }
    const int m = o->n < many ? o->n : (int)many;
#pragma omp parallel
    {
        u64 *tr = zeros(nb, f->NW[0]);
        u32 *ta = malloc(4ul * (na + 64)), *tb = malloc(4ul * (nb + 64));
        CHECK(ta && tb);
#pragma omp for schedule(dynamic, 2)
        for (int k = 0; k < m; k++) {
            for (int a = 0; a < na; a++)
                ta[a] = number_of(f, image48(o->inv[k], mask48(f, f->maskof[0][a], f->maskof[1][0]))) / nb;
            for (int y = 0; y < nb; y++)
                tb[number_of(f, image48(o->inv[k], mask48(f, f->maskof[0][0], f->maskof[1][y]))) % nb] = y;
            gather_transpose(b->W, ta, na, w1, tr, tb, nb, f->NW[0]);
        }
#pragma omp critical
        gather_transpose(tr, NULL, nb, f->NW[0], r->W, NULL, na, w1);
        free(tr);
        free(ta);
        free(tb);
    }
    if (exact) {
#pragma omp parallel for schedule(dynamic, 4)
        EACH(f, r->W, a, y, ~) {
            u64 s = labels_of(f, a * (u64)nb + y);
            int ok = 0;
            for (int k = 0; k < o->n && !ok; k++) ok = in(f, b->W, number_of(f, image48(o->inv[k], s)));
            if (ok) mark(f, r->W, a * (u64)nb + y);
        }
    }
    r->n = count(f, r->W);
    return r;
}

/* the states that an option of the last word completes: how many options do, and which */
typedef struct {
    Table t;
    int *mult, *group, *begin, n;
    u64 *key;
    GOptions o;
} GLast;
static GLast glast_word(const LWord *w, const Phase *f, int most) {
    GLast r = {.o = goptions(w, f, most)};
    const u64 goal = mask48(f, f->goal[0], f->goal[1]);
    const int n = r.o.n;
    Key *k = malloc((n + 1) * sizeof *k);
    CHECK(k);
    for (int i = 0; i < n; i++) k[i] = (Key){image48(r.o.p[i], goal), i};
    qsort(k, n, sizeof *k, by_keym);
    r.key = malloc(8ul * n + 8);
    r.mult = malloc(4ul * n + 4);
    r.group = malloc(4ul * n + 4);
    r.begin = malloc(4ul * n + 8);
    CHECK(r.key && r.mult && r.group && r.begin);
    for (int i = 0; i < n; i++) {
        if (!r.n || r.key[r.n - 1] != k[i].m) {
            r.key[r.n] = k[i].m;
            r.mult[r.n] = 0;
            r.begin[r.n++] = i;
        }
        r.mult[r.n - 1]++;
        r.group[i] = k[i].i;
    }
    r.begin[r.n] = n;
    free(k);
    r.t = make_table(r.key, r.n);
    return r;
}
static void free_glast(GLast *r) {
    free(r->t.k);
    free(r->t.m);
    free(r->mult);
    free(r->key);
    free(r->group);
    free(r->begin);
    free_goptions(&r->o);
}
/* the ways of every state through both words, up to 65535, from at most `use` options of the first word: *scale is the
 * factor to all */
static uint16_t *gcount_ways(const Phase *f, const GOptions *a, const GLast *b, int use, double *scale) {
    uint16_t *w = calloc(f->N, 2);
    CHECK(w);
    const int n = a->n < use ? a->n : use;
    *scale = n && b->o.n ? a->total / n * b->o.total / b->o.n : 1;
#pragma omp parallel for schedule(dynamic, 64)
    for (int i = 0; i < n; i++)
        for (int e = 0; e < b->n; e++) {
            uint16_t *x = &w[number_of(f, image48(a->p[i], b->key[e]))];
            u32 y = __atomic_load_n(x, __ATOMIC_RELAXED) + b->mult[e];
            __atomic_store_n(x, y > 65535 ? 65535 : y, __ATOMIC_RELAXED);
        }
    return w;
}
/* ways of state s, spread evenly over all of them, in random order: at most `most`; g[0] is made the identity by
 * undoing the first, r0 */
static int gpick_ways(const GOptions *a, const GLast *b, u64 s, int most, __m512i *g, __m512i *r0) {
    static _Thread_local int (*hit)[2];
    static _Thread_local long *upto;
    if (!hit) {
        hit = malloc((1048576 + 1) * sizeof *hit);
        upto = malloc((1048576 + 1) * sizeof *upto);
        CHECK(hit && upto);
    }
    int nh = 0, at = 0;
    long total = 0;
    for (int e = 0; e < a->n; e++) {
        u32 z = look(&b->t, image48(a->inv[e], s));
        if (z) {
            hit[nh][0] = e;
            hit[nh][1] = z - 1;
            upto[nh++] = total;
            total += b->mult[z - 1];
        }
    }
    const int m = total < most ? (int)total : most;
    if (!m) return 0;
    for (int e = 0; e < m; e++) {
        long y = total == m ? e : (long)((e + (rnd() >> 11) * 0x1p-53) * total / m);
        while (at + 1 < nh && upto[at + 1] <= y) at++;
        g[e] = THEN(a->p[hit[at][0]], b->o.p[b->group[b->begin[hit[at][1]] + y - upto[at]]]);
    }
    for (int e = m - 1; e > 0; e--) {
        int j = rnd() % (e + 1);
        __m512i t = g[e];
        g[e] = g[j];
        g[j] = t;
    }
    const __m512i first = g[0], back = inverse(first);
    for (int e = 0; e < m; e++) g[e] = THEN(back, g[e]);
    if (r0) *r0 = first;
    return m;
}
