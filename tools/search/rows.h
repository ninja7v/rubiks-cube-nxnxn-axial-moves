/* What the programs for the row sequence share (library.c, improve.c, pairs.c, first.c): the phases, the plan,
 * the moves of a type, and sets of states.
 *
 * The phases, named as in the paper: F1 the colour of face L, F2 that of R, F3 those of U and D onto U and D, F4 U and
 * D, and F and B, separated. A plan says what each word does in a job, from the last word to the first: gP grows the
 * set of phase P, hP and HP are the last word of phase P and the one before it, which hand over to the set that the
 * job has solved of phase P + 1.
 *
 * A word is written [v; w:o:x; o:x:s:a ...]: the axis v of the P's; the wrap about axis w, with the outer amounts o and
 * the row's amounts x of the shared turn O (the type also turns its own layers); then each letter, with the same amounts of
 * its shared turn C, and its X about axis s by a. */
#pragma once
#include "centres.h"
enum { F1, F2, F3, F4 };
/* a set of states as bits, and some of its elements at random */
typedef struct { u64 *W; double n; u64 *smp; int ns, ref; } BSet;
static u32 REG[4][2][6];                                                /* the labels of the regions of each phase */
static u8 MV[3][16][16][16][64];      /* the move about an axis by outer, row's and own amounts */

/* ---------------------------------------------------------------- start */
static void start(int seed)
{
    static const char *reg[4] = {"aaaaaa", "-aaaaa", "-aaaa-", "-abba-"}, *mark[4] = {"100000", "000001", "010010",
        "011000"};
    FILE *fp = fopen("turns-row.bin", "rb");
    CHECK(fp && fread(T, 1, sizeof T, fp) == sizeof T && fread(face, 1, 48, fp) == 48); fclose(fp);
    seed0 = mix(seed + 5); nph = 4;
    for (int f = 0; f < 4; f++) {
        init_phase(&ph[f], reg[f], mark[f], 1);
        for (int o = 0; o < 2; o++) for (int e = 0; e < ph[f].NR[o]; e++) for (int x = 0; x < 24; x++) {
            const int c = ph[f].comp[24 * o + x];
            if (c >= ph[f].reg0[o][e] && c < ph[f].reg0[o][e] + ph[f].regn[o][e]) REG[f][o][e] |= 1u << x;
        }
    }
    for (int ax = 0; ax < 3; ax++) for (int o = 0; o < 16; o++) for (int x = 0; x < 16; x++) for (int p = 0; p < 16; p++) {
        u8 a[48], b[48], c[48]; turn(ax, 0, 5, o, a); turn(ax, 1, 4, x, b); turn(ax, 2, 3, p, c);
        for (int e = 0; e < 64; e++) MV[ax][o][x][p][e] = e < 48 ? c[b[a[e]]] : e;
    }
}
/* the plan by word, from the first; the number of words */
static int read_plan(const char *text, char *act, int *phase)
{
    char a[32], *s = strdup(text), *t = strtok(s, " "); int p[32], n = 0;
    for (; t; t = strtok(NULL, " ")) { CHECK(strlen(t) == 2 && n < 32); a[n] = t[0]; p[n++] = t[1] - '1'; }
    for (int k = 0; k < n; k++) { act[k] = a[n - 1 - k]; phase[k] = p[n - 1 - k]; } free(s); return n;
}
/* a state as its marked labels, and back */
static inline u64 labels_of(const Phase *f, u64 s) {
    return mask48(f, f->maskof[0][s / f->NS[1]], f->maskof[1][s % f->NS[1]]);
}
static inline u64 number_of(const Phase *f, u64 m) { return fast_state(f, REG[f - ph], m); }

#define MOVE(ax, o, x, p) _mm512_loadu_si512(MV[ax][o][x][p])
#define THEN(a, b) _mm512_permutexvar_epi8(a, b)                        /* first a, then b */
static inline u64 hash48(__m512i p)
{
    const __m512i k = _mm512_setr_epi64(0x9E3779B97F4A7C15ull, 0xC2B2AE3D27D4EB4Full, 0x165667B19E3779F9ull,
        0x27D4EB2F165667C5ull, 0x85EBCA77C2B2AE63ull, 0xFF51AFD7ED558CCDull, 0, 0);
    __m512i m = _mm512_mullo_epi64(_mm512_add_epi64(p, _mm512_set1_epi64(0x1234567)), k);
    return mix(_mm512_reduce_add_epi64(_mm512_xor_si512(m, _mm512_srli_epi64(m, 29))));
}

/* ---------------------------------------------------------------- sets */
static BSet *new_bset(const Phase *f) { BSet *r = calloc(1, sizeof *r); CHECK(r); r->W = new_set(f); r->ref = 1; return r; }
static BSet *hold(BSet *s) { if (s) s->ref++; return s; }
static void let_go(BSet *s) { if (s && !--s->ref) { free(s->W); free(s->smp); free(s); } }
static BSet *goal_bset(const Phase *f) {
    BSet *r = new_bset(f); put(f, r->W, state(f, f->goal[0], f->goal[1])); r->n = 1; r->smp = malloc(8);
    r->smp[0] = mask48(f, f->goal[0], f->goal[1]); r->ns = 1; return r;
}
static inline void mark(const Phase *f, u64 *W, u64 s) {
    u64 *w = &W[s / f->NS[1] * f->NW[1] + (s % f->NS[1] >> 6)], bit = 1ull << (s % f->NS[1] & 63);
    if (!(*w & bit)) __atomic_fetch_or(w, bit, __ATOMIC_RELAXED);
}
/* the elements of a set, one after the other: a row and the numbers in it */
#define EACH(f, W, a, b, sign) \
    for (int a = 0; a < (f)->NS[0]; a++) for (int e_ = 0; e_ < (f)->NW[1]; e_++) \
        for (u64 x_ = sign(W)[(size_t)a * (f)->NW[1] + e_], b; x_ && (b = e_ * 64 + __builtin_ctzll(x_)) < (u64)(f)->NS[1]; x_ &= x_ - 1)
/* k random elements, as labels */
static void sample_set(const Phase *f, BSet *b, int k)
{
    b->smp = malloc(k * 8 + 8); b->ns = 0; u64 seen = 0; if (b->n < 1) return;
    if (b->n > f->N / 1000) {
        while (b->ns < k) { u64 s = rnd() % f->N; if (in(f, b->W, s)) b->smp[b->ns++] = labels_of(f, s); }
        return;
    }
    EACH(f, b->W, a, y, ) {
        u64 j = seen++ < (u64)k ? (u64)b->ns++ : rnd() % seen;
        if (j < (u64)k) b->smp[j] = labels_of(f, a * (u64)f->NS[1] + y);
    }
}
