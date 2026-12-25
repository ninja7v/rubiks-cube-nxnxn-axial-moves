/* Long words: letters with their own axis, shared turn C and amount, whose X's cancel in blocks; a wrap O Q. */
#pragma once
#include "rows.h"
enum { MOSTL = 12 };
typedef struct {
    u8 v, ax, o, x, nl;
    struct {
        u8 s, c, cx, a;
    } l[MOSTL];
} LWord;
static void print_lword(FILE *f, const LWord *w) {
    fprintf(f, " [%d; %d:%d:%d;", w->v, w->ax, w->o, w->x);
    for (int e = 0; e < w->nl; e++) fprintf(f, " %d:%d:%d:%d", w->l[e].c, w->l[e].cx, w->l[e].s, w->l[e].a);
    fprintf(f, "]");
}
static const char *read_lword(const char *c, LWord *g) {
    int v, a, b, d, e, u;
    memset(g, 0, sizeof *g);
    c = strchr(c, '[');
    if (!c) return NULL;
    CHECK(sscanf(c, "[%d; %d:%d:%d;%n", &v, &a, &b, &d, &u) == 4);
    c += u;
    g->v = v;
    g->ax = a;
    g->o = b;
    g->x = d;
    while (sscanf(c, " %d:%d:%d:%d%n", &a, &b, &d, &e, &u) == 4) {
        CHECK(g->nl < MOSTL);
        g->l[g->nl].c = a;
        g->l[g->nl].cx = b;
        g->l[g->nl].s = d;
        g->l[g->nl++].a = e;
        c += u;
    }
    CHECK(*c == ']');
    return c + 1;
}
static int r_(int n) { return (int)((rnd() >> 20) % n); }
/* a random cancelling block of len letters with one s and C, at place at */
static void random_block(LWord *w, const int *at, int len, int shared) {
    int s = 1 + r_(2), c = r_(16), cx = shared && r_(3) == 0 ? r_(16) : 0;
    for (;;) {
        int sum = 0;
        for (int e = 0; e < len; e++) {
            int a = e + 1 < len ? 1 + r_(15) : neg4(sum);
            w->l[at[e]].s = s;
            w->l[at[e]].c = c;
            w->l[at[e]].cx = cx;
            w->l[at[e]].a = a;
            sum = add4(sum, a);
        }
        if (w->l[at[len - 1]].a) return;
    }
}
/* r letters: blocks one after the other, or one inside another */
static LWord random_lword(int r, int shared) {
    LWord w = {.v = 0, .ax = 1 + r_(2), .o = r_(16), .x = shared && r_(3) == 0 ? r_(16) : 0, .nl = r};
    int at[MOSTL], b = r < 4 ? 1 : r < 6 ? 1 + r_(2) : 1 + r_(3);
    if (b == 1) {
        for (int e = 0; e < r; e++) at[e] = e;
        random_block(&w, at, r, shared);
        return w;
    }
    if (b == 2) {
        const int k = 2 + r_(r - 3), from = r_(3) ? 0 : r_(r - k + 1),
                  first = r_(2) ? from : r_(2) * (r - k); /* the first block: k letters in a run; the rest around it */
        int n = 0;
        for (int e = 0; e < k; e++) at[e] = first + e;
        random_block(&w, at, k, shared);
        for (int e = 0; e < r; e++)
            if (e < first || e >= first + k) at[n++] = e;
        random_block(&w, at, n, shared);
        return w;
    }
    for (int k = 0; k < 3; k++) {
        const int len = k < 2 ? 2 : r - 4;
        for (int e = 0; e < len; e++) at[e] = 2 * k + e;
        random_block(&w, at, len, shared);
    }
    return w;
}

/* the different valid options of a word for phase f, a random part of them when there are more than `most`; total:
 * about how many there are. from_goal, if given: the states (labels) that some option completes, all of them. buf: 16^5
 * permutations */
typedef struct {
    __m512i *p, *inv;
    int n;
    double total;
} LOptions;
typedef struct {
    u64 *m;
    long n;
} StateList;
static void free_loptions(LOptions *o) {
    free(o->p);
    free(o->inv);
}

/* a set of states given by their labels: a small filter, then a table of the states */
typedef struct {
    u64 *bloom, *k;
    int bb, bits;
    long n;
} LSet;
static inline int lset_has(const LSet *s, u64 m) {
    const u64 x = m * 0x9E3779B97F4A7C15ull;
    if (!(s->bloom[x >> (64 - s->bb) >> 6] >> (x >> (64 - s->bb) & 63) & 1)) return 0;
    for (u64 h = mix(x) & ((1ull << s->bits) - 1); s->k[h] != ~0ull; h = (h + 1) & ((1ull << s->bits) - 1))
        if (s->k[h] == m) return 1;
    return 0;
}
static u64 random_state(const Phase *f) { return labels_of(f, rnd() % f->N); }
/* the options are tried until one leads into the set: how many it took; 0 when none does */
static inline int tries(const LOptions *o, int n, const LSet *s, u64 m) {
    for (int e = 0; e < n; e++)
        if (lset_has(s, image48(o->inv[e], m))) return e + 1;
    return 0;
}
