/* Rated long words. */
#pragma once
#include "join.h"
#include "change.h"
typedef struct {
    LWord w;
    float m[4];
} Entry; /* bits from the goal in two phases, then from random states in the same two */
/* the axes of a word turned: P about another axis */
static void turn_axes(LWord *w) {
    const int V = r_(3), from = w->v;
    if (V == from) return;
    int to[3];
    to[from] = V;
    const int a = (from + 1) % 3, b = (from + 2) % 3, c = (V + 1) % 3, d = (V + 2) % 3;
    if (r_(2)) {
        to[a] = c;
        to[b] = d;
    } else {
        to[a] = d;
        to[b] = c;
    }
    w->v = V;
    w->ax = to[w->ax];
    for (int e = 0; e < w->nl; e++) w->l[e].s = to[w->l[e].s];
}
static LWord any_word(int r) {
    LWord w = r >= 4 && r_(2) ? random_nested(r) : random_lword(r, 1);
    if (r_(2)) turn_axes(&w);
    return w;
}
/* how many different states the options make of state s: about, from the repeats when only a part of the options is
 * there */
static double images_of(const LOptions *o, u64 s, int from_the_goal, Set *seen) {
    long k = 0;
    set_clear(seen);
    for (int e = 0; e < o->n; e++) k += set_add(seen, image48(o->p[e], s) + 1);
    (void)from_the_goal;
    if (o->n >= o->total) return k;
    const double D = number_from_repeats(o->n, k);
    return D < o->total ? D : o->total;
}
static void rate_word(Entry *z, const int F[2]) {
    static _Thread_local Set seen;
    if (!seen.k) set_init(&seen, 18);
    for (int j = 0; j < 2; j++) {
        const Phase *f = &ph[F[j]];
        LOptions o = soptions(&z->w, f, 1 << 16);
        z->m[j] = log2(images_of(&o, mask48(f, f->goal[0], f->goal[1]), 1, &seen));
        z->m[2 + j] =
            (log2(images_of(&o, random_state(f), 0, &seen)) + log2(images_of(&o, random_state(f), 0, &seen))) / 2;
        free_loptions(&o);
    }
}
static Entry *read_library(const char *path, long *n) {
    FILE *f = fopen(path, "rb");
    CHECK(f);
    fseek(f, 0, SEEK_END);
    *n = ftell(f) / sizeof(Entry);
    rewind(f);
    Entry *r = malloc(*n * sizeof *r + 1);
    CHECK(r && fread(r, sizeof *r, *n, f) == (size_t)*n);
    fclose(f);
    return r;
}
