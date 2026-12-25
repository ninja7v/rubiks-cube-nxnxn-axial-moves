/* What the searches for the centres share. centres.c uses all of it: phases and their states, words and their options,
 * sets of states, and handovers; the programs for the rows (rows.h) use the phases and some tools.
 *
 * A phase REG:MARK gives, for each face 0..5 (0/5, 1/4 and 2/3 are opposite), '-' when the face is filled or a letter:
 * the labels of the faces with one letter form a region. MARK says which colours are marked: the state of an orbit is
 * the set of labels that hold marked colours, and in the goal they are on their own faces. Both may be A/B, one for
 * each orbit. An option of a word is valid when it keeps every filled face and every region.
 *
 * A word is a product of 2-4 letters C P X P^-1 C^-1 about one axis v whose shared part cancels, plain, wrapped as
 * O w O^-1 (O a turn of the outer layers about another axis), or wrapped as O Q w Q^-1 O^-1 where the type also chooses
 * Q, a turn of its own layers about the axis of O. The code of a wrap is axis << 4 | amounts of O, + 64 with Q. For
 * x-centres the letters come in pairs whose amounts of X the type chooses, written as 0. */
#pragma once
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <immintrin.h>
#include <math.h>
#include <omp.h>
typedef uint64_t u64; typedef uint32_t u32; typedef unsigned char u8;
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "failed: %s (%s:%d)\n", #x, __FILE__, __LINE__); exit(1); } } while (0)

/* ---------------------------------------------------------------- phases */
typedef struct { u8 (*fwd)[32], (*inv)[32]; int n, cap, *hash, hcap; } Acts;
typedef struct {
    int comp[48], cls[48], NR[2], reg0[2][6], regn[2][6], regk[2][6], regN[2][6], NS[2], NW[2];
    u32 *maskof[2], goal[2]; u64 N; double L, speed, mincut; __m512i vcls; Acts act[2]; omp_lock_t lock; char name[32];
} Phase;
enum { MAXPH = 6 };
static Phase ph[MAXPH]; static int nph, maxNS;
static u8 T[3][6][4][48], face[48];
static u32 rk[3][9][256];

static inline int rank_region(u32 x)
{
    int a = __builtin_popcount(x & 255), b = a + __builtin_popcount(x >> 8 & 255);
    return rk[0][0][x & 255] + rk[1][a][x >> 8 & 255] + rk[2][b][x >> 16];
}
static inline int rank(const Phase *f, int o, u32 x)
{
    int r = 0;
    for (int e = 0; e < f->NR[o]; e++)
        r = r * f->regN[o][e] + rank_region(x >> f->reg0[o][e] & ((1u << f->regn[o][e]) - 1));
    return r;
}
static int number_states(Phase *f, int o, int e, u32 m)
{
    if (e == f->NR[o]) {
        int r = rank(f, o, m); CHECK(r >= 0 && r < f->NS[o] && f->maskof[o][r] == ~0u); f->maskof[o][r] = m; return 1;
    }
    if (!f->regk[o][e]) return number_states(f, o, e + 1, m);
    int n = 0;
    for (u32 x = (1u << f->regk[o][e]) - 1; x < 1u << f->regn[o][e]; ) {
        n += number_states(f, o, e + 1, m | x << f->reg0[o][e]); u32 c = x & -x, r = x + c; x = (((r ^ x) >> 2) / c) | r;
    }
    return n;
}
static void init_phase(Phase *f, const char *reg, const char *mark, double speed)
{
    CHECK((strlen(reg) == 6 || strlen(reg) == 13) && strlen(mark) == strlen(reg));
    int C[25][10] = {{0}};
    for (int a = 0; a < 25; a++) {
        C[a][0] = 1;
        for (int b = 1; b < 10; b++) C[a][b] = a ? C[a - 1][b - 1] + C[a - 1][b] : 0;
    }
    for (int t = 0; t < 3; t++) for (int k = 0; k < 9; k++) for (int b = 0; b < 256; b++) {
        int z = k, r = 0;
        for (int q = 0; q < 8; q++) if (b >> q & 1) { z++; if (z < 10) r += C[8 * t + q][z]; }
        rk[t][k][b] = r;
    }
    memset(f, 0, sizeof *f); snprintf(f->name, sizeof f->name, "%s", reg); f->speed = speed; omp_init_lock(&f->lock);
    u8 c64[64]; memset(c64, 99, 64);
    for (int o = 0; o < 2; o++) {
        const char *rg = strlen(reg) == 13 && o ? reg + 7 : reg, *mk = strlen(mark) == 13 && o ? mark + 7 : mark;
        int pos = 0;
        for (int x = 24 * o; x < 24 * o + 24; x++) if (rg[face[x]] == '-') { f->comp[x] = -1; f->cls[x] = 10 + face[x]; }
        for (char ch = 'a'; ch <= 'f'; ch++) {
            int faces = 0, marked = 0; for (int c = 0; c < 6; c++) if (rg[c] == ch) { faces++; marked += mk[c] == '1'; }
            if (!faces) continue;
            int e = f->NR[o]++;
            f->reg0[o][e] = pos; f->regn[o][e] = 4 * faces; f->regk[o][e] = 4 * marked;
            f->regN[o][e] = C[4 * faces][4 * marked]; CHECK(f->regk[o][e] <= 8);
            for (int x = 24 * o; x < 24 * o + 24; x++) if (rg[face[x]] == ch) {
                f->comp[x] = pos++; f->cls[x] = e;
                if (mk[face[x]] == '1') f->goal[o] |= 1u << f->comp[x];
            }
        }
        f->NS[o] = 1; for (int e = 0; e < f->NR[o]; e++) f->NS[o] *= f->regN[o][e];
        f->NW[o] = (f->NS[o] + 511) / 512 * 8; if (f->NS[o] > maxNS) maxNS = f->NS[o];
        f->maskof[o] = malloc(f->NS[o] * 4ul); CHECK(f->maskof[o]); memset(f->maskof[o], 255, f->NS[o] * 4ul);
        CHECK(number_states(f, o, 0, 0) == f->NS[o]);
    }
    for (int x = 0; x < 48; x++) c64[x] = f->cls[x];
    f->vcls = _mm512_loadu_si512(c64); f->N = (u64)f->NS[0] * f->NS[1]; f->L = log((double)f->N);
}
static inline u64 state(const Phase *f, u32 a, u32 b) { return (u64)rank(f, 0, a) * f->NS[1] + rank(f, 1, b); }

/* ---------------------------------------------------------------- hashing */
static u64 mix(u64 x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull; return x ^ x >> 33;
}
static u64 seed0 = 88172645463325252ull;
static u64 rnd(void) {
    static _Thread_local u64 r;
    if (!r) r = mix(seed0 + 0x9E3779B97F4A7C15ull * (omp_get_thread_num() + 1)) | 1;
    r ^= r << 13; r ^= r >> 7; r ^= r << 17; return r;
}
typedef struct { u64 *k; int bits; u32 stamp, *st; } Set;
static void set_init(Set *s, int bits) {
    s->bits = bits; s->k = malloc(8ull << bits); s->st = calloc(1ull << bits, 4); s->stamp = 0; CHECK(s->k && s->st);
}
static void set_clear(Set *s) { if (!++s->stamp) { memset(s->st, 0, 4ull << s->bits); s->stamp = 1; } }
static inline int set_add(Set *s, u64 key)
{
    u64 h = mix(key) >> (64 - s->bits);
    while (s->st[h] == s->stamp) { if (s->k[h] == key) return 0; h = (h + 1) & ((1ull << s->bits) - 1); }
    s->st[h] = s->stamp; s->k[h] = key; return 1;
}
static u64 hash32(const u8 *p) { u64 a[4]; memcpy(a, p, 32); return mix(a[0] ^ mix(a[1] ^ mix(a[2] ^ mix(a[3])))); }
static int act_id(Acts *a, const u8 *perm)
{
    if (2 * a->n >= a->hcap) {
        a->hcap = a->hcap ? 2 * a->hcap : 1 << 12; free(a->hash); a->hash = malloc(a->hcap * sizeof(int)); CHECK(a->hash);
        memset(a->hash, 255, a->hcap * sizeof(int));
        for (int k = 0; k < a->n; k++) {
            u64 h = hash32(a->fwd[k]) & (a->hcap - 1);
            while (a->hash[h] >= 0) h = (h + 1) & (a->hcap - 1);
            a->hash[h] = k;
        }
    }
    u64 h = hash32(perm) & (a->hcap - 1);
    while (a->hash[h] >= 0) { if (!memcmp(a->fwd[a->hash[h]], perm, 32)) return a->hash[h]; h = (h + 1) & (a->hcap - 1); }
    if (a->n == a->cap) {
        a->cap = a->cap ? 2 * a->cap : 1024; a->fwd = realloc(a->fwd, 32 * (size_t)a->cap);
        a->inv = realloc(a->inv, 32 * (size_t)a->cap); CHECK(a->fwd && a->inv);
    }
    memcpy(a->fwd[a->n], perm, 32); for (int x = 0; x < 32; x++) a->inv[a->n][perm[x]] = x;
    a->hash[h] = a->n; return a->n++;
}
static inline u32 image(const u8 *inv, u32 m) {
    return _mm256_movepi8_mask(_mm256_permutexvar_epi8(_mm256_loadu_si256((const void *)inv), _mm256_movm_epi8(m)));
}

/* ---------------------------------------------------------------- words */
/* letters L[v][s][c][a][p]; wraps O Q and their inverses [axis][outer][own] */
static u8 L[3][3][16][16][16][64], W0[3][16][16][64], W1[3][16][16][64];
static int neg4(int a) { return (4 - (a & 3)) % 4 | (4 - (a >> 2)) % 4 << 2; }
static int add4(int a, int b) { return ((a & 3) + (b & 3)) % 4 | (((a >> 2) + (b >> 2)) % 4) << 2; }
static void turn(int ax, int l1, int l2, int amt, u8 *q) {
    for (int x = 0; x < 48; x++) q[x] = T[ax][l2][amt >> 2][T[ax][l1][amt & 3][x]];
}
static void init_letters(void)
{
    for (int v = 0; v < 3; v++) for (int c = 0; c < 16; c++) for (int p = 0; p < 16; p++) {
        u8 q[48], t[48], cp[48], icp[48], x[48]; turn(v, 0, 5, c, q); turn(v, 2, 3, p, t);
        for (int e = 0; e < 48; e++) cp[e] = t[q[e]];
        for (int e = 0; e < 48; e++) icp[cp[e]] = e;
        for (int e = 0; e < 64; e++) { W0[v][c][p][e] = e < 48 ? cp[e] : e; W1[v][c][p][e] = e < 48 ? icp[e] : e; }
        for (int s = 0; s < 3; s++) if (s != v) for (int a = 0; a < 16; a++) {
            turn(s, 1, 4, a, x);
            for (int e = 0; e < 64; e++) L[v][s][c][a][p][e] = e < 48 ? icp[x[cp[e]]] : e;
        }
    }
}
typedef struct { u8 s, c, a; } Letter;
typedef struct { int n; u32 *o; } Opts;      /* (action on orbit A, on orbit B), sorted by the second */
/* g: growth in bits; o: axis << 4 | outer amounts, + 64 own turns too */
typedef struct { int v, o, nl; Letter l[4]; float g[MAXPH]; Opts op[MAXPH]; } Word;
static int optmax = 1500;
static int wrapped(int o) { return (o & 15) || (o & 64); }
static int cost(const Word *w) { return 2 * w->nl + 1; }
/* moves between word 1 and word 2 beyond their own 2L+1 each; v2 < 0: nothing follows */
static int junction(int v1, int o1, int v2, int o2)
{
    int a = wrapped(o1), b = wrapped(o2), x1 = o1 >> 4 & 3, x2 = o2 >> 4 & 3;
    if (v2 < 0) return a;
    if ((!a && !b) || (a && b && o1 == o2 && !(o1 & 64))) return v1 == v2 ? -1 : 0;
    if (a && b) return x1 == x2 ? 1 : 2;
    return (a ? x1 == v2 : x2 == v1) ? 0 : 1;
}
/* all options of a word as permutations of the 48 labels */
static int all_options(int v, int o, int nl, const Letter *l, __m512i *out)
{
    static _Thread_local __m512i A[256], B[256], *mid; if (!mid) { mid = aligned_alloc(64, 65536 * 64); CHECK(mid); }
#define LET(k, p) _mm512_loadu_si512(L[v][l[k].s][l[k].c][l[k].a][p])
    int n = 0, m = nl == 2 ? 1 : nl == 3 ? 16 : 256; __m512i *dst = wrapped(o) ? mid : out;
    if (!l[0].a) {                                                      /* a block X, X^-1 whose amounts the type chooses */
        CHECK(nl == 2);
        for (int a = 1; a < 16; a++)
            for (int i = 0; i < 256; i++)
                dst[n++] = _mm512_permutexvar_epi8(_mm512_loadu_si512(L[v][l[0].s][l[0].c][a][i & 15]),
                    _mm512_loadu_si512(L[v][l[1].s][l[1].c][neg4(a)][i >> 4]));
        goto wraps;
    }
    for (int i = 0; i < 256; i++) A[i] = _mm512_permutexvar_epi8(LET(0, i & 15), LET(1, i >> 4));
    if (nl > 2) for (int j = 0; j < m; j++) {
        B[j] = LET(2, j & 15);
        if (nl == 4) B[j] = _mm512_permutexvar_epi8(B[j], LET(3, j >> 4));
    }
    if (nl == 2) for (int i = 0; i < 256; i++) dst[n++] = A[i];
    else for (int i = 0; i < 256; i++) for (int j = 0; j < m; j++) dst[n++] = _mm512_permutexvar_epi8(A[i], B[j]);
wraps:
    if (!wrapped(o)) return n;
    int k = 0, own = o & 64 ? 16 : 1; CHECK(n * own <= 65536);
    for (int q = 0; q < own; q++) {
        __m512i w = _mm512_loadu_si512(W0[o >> 4 & 3][o & 15][q]), wi = _mm512_loadu_si512(W1[o >> 4 & 3][o & 15][q]);
        for (int i = 0; i < n; i++) out[k++] = _mm512_permutexvar_epi8(_mm512_permutexvar_epi8(w, mid[i]), wi);
    }
    return k;
}
static const __mmask64 all48 = (1ull << 48) - 1;
static inline int valid(const Phase *f, __m512i p) {
    return (_mm512_cmpeq_epi8_mask(_mm512_permutexvar_epi8(p, f->vcls), f->vcls) & all48) == all48;
}
/* the valid options, at most max of them at random: indices */
static int valid_options(const Phase *f, const __m512i *opt, int n, int max, u32 *idx)
{
    int k = 0; for (int i = 0; i < n; i++) if (valid(f, opt[i])) idx[k++] = i;
    if (k > max) {
        for (int i = 0; i < max; i++) { int j = i + rnd() % (k - i); u32 t = idx[i]; idx[i] = idx[j]; idx[j] = t; }
        k = max;
    }
    return k;
}
static int by_second(const void *x, const void *y) {
    const u32 *a = x, *b = y; return a[1] != b[1] ? (a[1] > b[1]) - (a[1] < b[1]) : (a[0] > b[0]) - (a[0] < b[0]);
}
static void build(Word *w)                                             /* the options, as actions on the regions' labels */
{
    static _Thread_local __m512i *buf; static _Thread_local u32 *idx; static _Thread_local u8 (*r)[2][32];
    static _Thread_local Set seen;
    if (!buf) {
        buf = aligned_alloc(64, 65536 * 64); idx = malloc(65536 * 4); r = malloc(65537 * 64); CHECK(buf && idx && r);
        set_init(&seen, 17);
    }
    int n = all_options(w->v, w->o, w->nl, w->l, buf);
    for (int p = 0; p < nph; p++) {
        Phase *f = &ph[p]; int m = valid_options(f, buf, n, 1 << 30, idx), k = 0; set_clear(&seen);
        for (int i = 0; i < m; i++) {
            u8 q[64]; _mm512_storeu_si512(q, buf[idx[i]]); int id = 1;
            for (int x = 0; x < 32; x++) r[k][0][x] = r[k][1][x] = x;
            for (int x = 0; x < 48; x++) if (f->comp[x] >= 0 && f->NS[x / 24] > 1) {
                int y = f->comp[q[x]]; r[k][x / 24][f->comp[x]] = y; id &= y == f->comp[x];
            }
            if (!id && set_add(&seen, hash32(r[k][0]) * 31 + hash32(r[k][1]))) k++;
        }
        if (k > optmax) {
            for (int i = 0; i < optmax; i++) {
                int j = i + rnd() % (k - i); u8 t[64]; memcpy(t, r[i], 64); memcpy(r[i], r[j], 64); memcpy(r[j], t, 64);
            }
            k = optmax;
        }
        w->op[p] = (Opts){k, malloc(8ul * k + 8)}; CHECK(w->op[p].o);
        omp_set_lock(&f->lock);
        for (int i = 0; i < k; i++) for (int o = 0; o < 2; o++) w->op[p].o[2 * i + o] = act_id(&f->act[o], r[i][o]);
        omp_unset_lock(&f->lock);
        qsort(w->op[p].o, k, 8, by_second);
    }
}

/* ---------------------------------------------------------------- sets of states */
enum { HEAD, BITS, TAIL, DONE };
enum { HEADMAX = 3000, TAILMAX = 20000 };
typedef struct NearSet NearSet; static void free_near(NearSet *);
/* a way to complete a state: the inverse of what it does to the labels of the phase */
typedef struct { u8 inv[2][32]; } Way;
enum { NWAY = 64, MAXWAYS = 1024 };
typedef struct States {
    /* n: solved states; in a handover, the sum of how good the states of the list are */
    int ref, kind, len; u64 *W, *list; double n; u64 h;
    /* a handover: the set of the phase q after this one, the words since, and for every state its ways and NWAY of them;
     * after two words -ln of the share missed */
    struct States *V; const Phase *q; int nj; u32 *mul; Way *way; float *lam; NearSet *near;
} States;
static States *new_states(int kind) { States *s = calloc(1, sizeof *s); CHECK(s); s->ref = 1; s->kind = kind; return s; }
static void release(States *s) {
    if (s && !--s->ref) {
        release(s->V); free(s->W); free(s->list); free(s->mul); free(s->way); free(s->lam); free_near(s->near); free(s);
    }
}
static u64 *zeros(size_t rows, size_t words) {
    size_t z = (rows + 64) * words * 8; u64 *w = aligned_alloc(64, z); CHECK(w); memset(w, 0, z); return w;
}
static u64 *new_set(const Phase *f) { return zeros(f->NS[0], f->NW[1]); }
static inline int in(const Phase *f, const u64 *W, u64 s) {
    u64 a = s / f->NS[1], b = s % f->NS[1]; return W[a * f->NW[1] + (b >> 6)] >> (b & 63) & 1;
}
static inline void put(const Phase *f, u64 *W, u64 s) {
    u64 a = s / f->NS[1], b = s % f->NS[1]; W[a * f->NW[1] + (b >> 6)] |= 1ull << (b & 63);
}
static u64 count(const Phase *f, const u64 *W) {
    u64 n = 0;
    for (size_t k = 0; k < (size_t)f->NS[0] * f->NW[1]; k++) n += __builtin_popcountll(W[k]);
    return n;
}
static u64 hash_set(const Phase *f, const u64 *W) {
    u64 h = 0;
    for (size_t k = 0; k < (size_t)f->NS[0] * f->NW[1]; k++) h = (h ^ W[k]) * 0x9E3779B97F4A7C15ull, h ^= h >> 29;
    return h;
}
static u64 list_hash(const u64 *l, int n) { u64 h = 0; for (int i = 0; i < n; i++) h += mix(l[i] + 0x1234567); return h; }

/* out[idy[b]][a] |= in[idx[a]][b] for a < nin, b < nout; no index: the identity */
static void gather_transpose(const u64 *in, const u32 *idx, int nin, int win, u64 *out, const u32 *idy, int nout, int wout)
{
    for (int r = 0; r < nin; r += 64) {
        int nr = nin - r < 64 ? nin - r : 64;
        for (int w = 0; w < win; w += 8) {
            u64 a[64][8] __attribute__((aligned(64)));
            for (int k = 0; k < nr; k++) memcpy(a[k], in + (size_t)(idx ? idx[r + k] : (u32)(r + k)) * win + w, 64);
            for (int k = nr; k < 64; k++) memset(a[k], 0, 64);
            u64 mk = 0x00000000ffffffffull;
            for (int j = 32; j; j >>= 1, mk ^= mk << j)
                for (int k = 0; k < 64; k = (k + j + 1) & ~j) for (int e = 0; e < 8; e++) {
                u64 t = (a[k][e] >> j ^ a[k + j][e]) & mk; a[k][e] ^= t << j; a[k + j][e] ^= t;
            }
            for (int e = 0; e < 8; e++) for (int b = 0; b < 64; b++) {
                int row = (w + e) * 64 + b;
                if (row < nout) out[(size_t)(idy ? idy[row] : (u32)row) * wout + (r >> 6)] |= a[b][e];
            }
        }
    }
}
/* W and the states that an option takes into it; when W is large, a random part of the options is enough */
static void grow(const Phase *f, const u64 *W, double n, const Opts *w, u64 *out)
{
    int p = f - ph; static _Thread_local u64 *acc[MAXPH], *outT[MAXPH]; static _Thread_local u32 *ta, *tb;
    if (!ta) { ta = malloc(4ul * (maxNS + 64)); tb = malloc(4ul * (maxNS + 64)); CHECK(ta && tb); }
    if (!acc[p] && f->NS[0] > 1) { acc[p] = new_set(f); outT[p] = zeros(f->NS[1], f->NW[0]); }
    double part = (6.0 * f->N / n + 150) / (w->n + 1);
    if (n < f->N / 600) {                                               /* few states: from each of them */
        memcpy(out, W, (size_t)f->NS[0] * f->NW[1] * 8);
        for (int a = 0; a < f->NS[0]; a++)
            for (int e = 0; e < f->NW[1]; e++) for (u64 y = W[(size_t)a * f->NW[1] + e]; y; y &= y - 1) {
            const u32 ma = f->maskof[0][a], mb = f->maskof[1][e * 64 + __builtin_ctzll(y)]; enum { B = 32 };
            for (int k = 0; k < w->n; k += B) {
                size_t at[B]; u64 bit[B]; int m = w->n - k < B ? w->n - k : B;
                for (int i = 0; i < m; i++) {
                    int a2 = rank(f, 0, image(f->act[0].fwd[w->o[2 * (k + i)]], ma)), b2 = rank(f, 1,
                        image(f->act[1].fwd[w->o[2 * (k + i) + 1]], mb));
                    at[i] = (size_t)a2 * f->NW[1] + (b2 >> 6); bit[i] = 1ull << (b2 & 63);
                    __builtin_prefetch(out + at[i], 1);
                }
                for (int i = 0; i < m; i++) out[at[i]] |= bit[i];
            }
        }
        return;
    }
    if (f->NS[0] == 1) {
        memcpy(out, W, f->NW[1] * 8ul);
        for (int k = 0; k < w->n; k++) {
            if (part < 1 && rnd() % 1000000 >= part * 1000000) continue;
            const u8 *inv = f->act[1].inv[w->o[2 * k + 1]];
            for (int b = 0; b < f->NS[1]; b += 64) {
                u64 y = ~out[b >> 6]; int m = f->NS[1] - b < 64 ? f->NS[1] - b : 64;
                if (m < 64) y &= (1ull << m) - 1;
                for (; y; y &= y - 1) {
                    int e = __builtin_ctzll(y); u32 t = rank(f, 1, image(inv, f->maskof[1][b + e]));
                    if (W[t >> 6] >> (t & 63) & 1) out[b >> 6] |= 1ull << e;
                }
            }
        }
        return;
    }
    memset(outT[p], 0, (size_t)f->NS[1] * f->NW[0] * 8);
    for (int k = 0; k < w->n; ) {
        u32 ob = w->o[2 * k + 1]; int e = k, m = 0, one = -1; while (e < w->n && w->o[2 * e + 1] == ob) e++;
        /* the options with this action on orbit B: OR of W's rows moved by their actions on A */
        for (int i = k; i < e; i++) {
            if (part < 1 && rnd() % 1000000 >= part * 1000000) continue;
            if (!m++) { one = i; continue; }
            for (int first = m == 2; first >= 0; first--) {
                u32 id = w->o[2 * (first ? one : i)];
                for (int a = 0; a < f->NS[0]; a++) {
                    const u64 *s = W + (size_t)rank(f, 0, image(f->act[0].inv[id], f->maskof[0][a])) * f->NW[1];
                    u64 *d = acc[p] + (size_t)a * f->NW[1];
                    if (first) memcpy(d, s, f->NW[1] * 8ul);
                    else for (int x = 0; x < f->NW[1]; x++) d[x] |= s[x];
                }
            }
        }
        k = e; if (!m) continue;
        for (int b = 0; b < f->NS[1]; b++) tb[rank(f, 1, image(f->act[1].inv[ob], f->maskof[1][b]))] = b;
        if (m == 1)
            for (int a = 0; a < f->NS[0]; a++) ta[a] = rank(f, 0, image(f->act[0].inv[w->o[2 * one]], f->maskof[0][a]));
        gather_transpose(m == 1 ? W : acc[p], m == 1 ? ta : NULL, f->NS[0], f->NW[1], outT[p], tb, f->NS[1], f->NW[0]);
    }
    memcpy(out, W, (size_t)f->NS[0] * f->NW[1] * 8);
    gather_transpose(outT[p], NULL, f->NS[1], f->NW[0], out, NULL, f->NS[0], f->NW[1]);
}

typedef struct { u64 *k; u32 *m; int bits; } Table;                      /* the numbers of the listed states, from 1 */
static Table make_table(const u64 *list, int len)
{
    Table t = {0}; t.bits = 1; while ((1ul << t.bits) < 4ul * len + 4) t.bits++;
    t.k = malloc(8ul << t.bits); t.m = malloc(4ul << t.bits); CHECK(t.k && t.m); memset(t.k, 255, 8ul << t.bits);
    for (int i = 0; i < len; i++) {
        u64 h = mix(list[i]) >> (64 - t.bits);
        while (t.k[h] != ~0ull) h = (h + 1) & ((1ull << t.bits) - 1);
        t.k[h] = list[i]; t.m[h] = i + 1;
    }
    return t;
}
static inline u32 look(const Table *t, u64 s) {
    for (u64 h = mix(s) >> (64 - t->bits); t->k[h] != ~0ull; h = (h + 1) & ((1ull << t->bits) - 1))
        if (t->k[h] == s) return t->m[h];
    return 0;
}
enum { NBAD = 512 };
typedef struct {
    /* a set, for membership; and samples of it or of its complement */
    const Phase *f; const States *p; Table t; u64 *smp; int ns, inside;
    /* in a handover: states of q outside V, in this phase's labels; where q's regions are there; their share */
    Table tq; int nbad; u32 bad[NBAD][2], reg[2][6]; double fbad;
} View;
static void drop(View *v) { free(v->t.k); free(v->t.m); free(v->tq.k); free(v->tq.m); free(v->smp); }
static inline int member(const Phase *f, const States *p, const Table *t, u64 s) {
    return p->kind == BITS ? in(f, p->W, s) : p->kind == HEAD ? look(t, s) > 0 : !look(t, s);
}
static inline int inW(const View *v, u64 s) { return member(v->f, v->p, &v->t, s); }
static View view(const Phase *f, const States *p, int k)
{
    View v = {.f = f, .p = p, .smp = malloc(k * 8ul + 8)}; CHECK(v.smp);
    v.inside = p->kind == HEAD || (p->kind == BITS && p->n < f->N / 1000);
    if (p->V) {
        const Phase *q = p->q; const States *V = p->V; u8 to[2][32]; v.fbad = 1 - V->n / q->N;
        if (V->kind != BITS) v.tq = make_table(V->list, V->len);
        for (int x = 0; x < 48; x++) if (q->comp[x] >= 0) { CHECK(f->comp[x] >= 0); to[x / 24][q->comp[x]] = f->comp[x]; }
        for (int o = 0; o < 2; o++) for (int e = 0; e < q->NR[o]; e++) for (int y = 0; y < q->regn[o][e]; y++) {
            int z = to[o][q->reg0[o][e] + y]; CHECK(!y || z > to[o][q->reg0[o][e] + y - 1]); v.reg[o][e] |= 1u << z;
        }
        while (v.nbad < NBAD) {
            u64 s = V->kind == TAIL ? V->list[rnd() % V->len] : rnd() % q->N;
            if (V->kind != TAIL && member(q, V, &v.tq, s)) continue;
            for (int o = 0; o < 2; o++) {
                u32 m = q->maskof[o][o ? s % q->NS[1] : s / q->NS[1]];
                for (; m; m &= m - 1) v.bad[v.nbad][o] |= 1u << to[o][__builtin_ctz(m)];
            }
            v.nbad++;
        }
    }
    if (p->kind != BITS) {
        v.t = make_table(p->list, p->len); v.ns = k;
        for (int i = 0; i < v.ns; i++) v.smp[i] = p->len ? p->list[rnd() % p->len] : 0;
        return v;
    }
    u64 src = v.inside ? p->n : f->N - p->n, seen = 0;
    if (src > f->N / 256) {
        while (v.ns < k) { u64 s = rnd() % f->N; if (in(f, p->W, s) == v.inside) v.smp[v.ns++] = s; }
        return v;
    }
    for (int a = 0; a < f->NS[0] && k; a++) for (int e = 0; e < f->NW[1]; e++) {      /* a reservoir of the few */
        u64 x = p->W[(size_t)a * f->NW[1] + e]; if (!v.inside) x = ~x;
        for (; x; x &= x - 1) {
            int b = e * 64 + __builtin_ctzll(x);
            if (b >= f->NS[1]) break;
            u64 s = (u64)a * f->NS[1] + b, j = seen++ < (u64)k ? (u64)v.ns++ : rnd() % seen;
            if (j < (u64)k) v.smp[j] = s;
        }
    }
    return v;
}
static inline u64 act_on(const Phase *f, const Opts *w, int o, u64 s, int back)
{
    const u8 (*x)[32] = back ? f->act[0].fwd : f->act[0].inv, (*y)[32] = back ? f->act[1].fwd : f->act[1].inv;
    return state(f, image(x[w->o[2 * o]], f->maskof[0][s / f->NS[1]]), image(y[w->o[2 * o + 1]],
        f->maskof[1][s % f->NS[1]]));
}
/* after two words, a state that misses more than e^-LMIN of the t counts for nothing: the options after it would miss
 * the same ones */
static double LMIN = 6.2, LCAP = 7, MARGIN = 3;
/* what a state with -ln(share missed) = lam is worth in a handover: 1 when less than e^-MARGIN states are missed */
static double worth(double lam, const Phase *q) {
    double x = lam / (q->L + MARGIN); return x >= 1 ? 1 : x <= 0 ? 0 : x * x;
}
/* tried on nb states of q outside V: the ways one by one until one brings the state into V. A state that needed k of
 * them would be missed by `ways` random ones with probability (1 - 1/(k + 1))^ways */
static double goodness(const View *v, const Way *c, int n, double ways, int nb)
{
    const Phase *q = v->p->q; if (n < 2) return -log(v->fbad);
    u8 fwd0[2][32]; for (int o = 0; o < 2; o++) for (int x = 0; x < 32; x++) fwd0[o][c[0].inv[o][x]] = x;
    double sum = 0; int from = rnd() % NBAD, lost = 0;
    for (int k = 0; k < nb; k++) {
        if (lost >= 3 && 8 * lost > k) return -log(v->fbad * sum / k);      /* hopeless: many are missed */
        const u32 *g = v->bad[(k + from) % NBAD]; int i = 1, hit = 0;
        u32 t[2] = {image(fwd0[0], g[0]), image(fwd0[1], g[1])};        /* the state that c[0] takes outside V */
        for (; i < n && !hit; i++) {
            u32 r[2] = {0, 0};
            for (int o = 0; o < 2; o++) {
                u32 m = image(c[i].inv[o], t[o]);
                for (int e = 0; e < q->NR[o]; e++) r[o] |= _pext_u32(m, v->reg[o][e]) << q->reg0[o][e];
            }
            hit = member(q, v->p->V, &v->tq, state(q, r[0], r[1]));
        }
        sum += hit ? exp((ways - 1) * log1p(-1.0 / (i + 1))) : 1; lost += !hit;
    }
    return -log(v->fbad * sum / nb + 1e-300);
}
/* the way that does option o of w (or nothing, for o < 0) and then y */
static void compose(Way *z, const Way *y, const Phase *f, const Opts *w, int o)
{
    if (o < 0) { *z = *y; return; }
    for (int e = 0; e < 2; e++) {
        const __m256i back = _mm256_loadu_si256((const void *)y->inv[e]),
            first = _mm256_loadu_si256((const void *)f->act[e].inv[w->o[2 * o + e]]);
        _mm256_storeu_si256((void *)z->inv[e], _mm256_permutexvar_epi8(back, first));
    }
}
/* the ways of state s before word w, and up to max of them; *deg: the options (and staying) that lead to a state in
 * reach */
static double ways_of(const View *v, const Opts *w, u64 s, Way *c, int max, int *n, int *deg)
{
    const Phase *f = v->f; const States *p = v->p; static _Thread_local int *to, *by; static _Thread_local double *cum;
    if (!to) { to = malloc(4 * 8200); by = malloc(4 * 8200); cum = malloc(8 * 8200); CHECK(to && by && cum); }
    double tot = 0; int d = 0; long kept = 0;
    for (int o = -1; o < w->n; o++) {
        u32 i = look(&v->t, o < 0 ? s : act_on(f, w, o, s, 0));
        if (i) {
            to[d] = i - 1; by[d] = o; tot += p->mul[i - 1]; cum[d++] = tot;
            kept += p->mul[i - 1] < NWAY ? p->mul[i - 1] : NWAY;
        }
    }
    *deg = d; *n = 0;
    if (kept <= max) for (int e = 0; e < d; e++) {
        int m = p->mul[to[e]] < NWAY ? p->mul[to[e]] : NWAY;
        for (int k = 0; k < m; k++) compose(&c[(*n)++], &p->way[(size_t)to[e] * NWAY + k], f, w, by[e]);
    }
    else for (int k = 0; k < max; k++) {
        double x = (rnd() >> 11) * 0x1p-53 * tot; int lo = 0, hi = d - 1;
        while (lo < hi) { int m = (lo + hi) / 2; if (cum[m] > x) hi = m; else lo = m + 1; }
        u32 y = p->mul[to[lo]] < NWAY ? p->mul[to[lo]] : NWAY;
        compose(&c[(*n)++], &p->way[(size_t)to[lo] * NWAY + rnd() % y], f, w, by[lo]);
    }
    /* in random order */
    for (int k = *n - 1; k > 0; k--) { int e = rnd() % (k + 1); Way t = c[k]; c[k] = c[e]; c[e] = t; }
    return tot;
}
/* does an option of w take s into the set? In batches: the table is read at random places */
static int escapes(const View *v, const Opts *w, u64 s)
{
    enum { B = 24 }; const Phase *f = v->f; const int n = w->n; int from = rnd() % n, first = 6; const u64 *W = v->p->W;
    if (v->p->kind != BITS) {
        for (int o = 0; o < n; o++) if (inW(v, act_on(f, w, o + from < n ? o + from : o + from - n, s, 0))) return 1;
        return 0;
    }
    for (int o = 0; o < n; o += first, first = B) {
        size_t at[B]; int bit[B], m = n - o < first ? n - o : first;
        for (int e = 0; e < m; e++) {
            int i = o + e + from; u64 t = act_on(f, w, i < n ? i : i - n, s, 0), a = t / f->NS[1], b = t % f->NS[1];
            at[e] = a * f->NW[1] + (b >> 6); bit[e] = b & 63; __builtin_prefetch(W + at[e]);
        }
        for (int e = 0; e < m; e++) if (W[at[e]] >> bit[e] & 1) return 1;
    }
    return 0;
}
/* the size of the set after a word, estimated on k samples */
static double estimate(const View *v, const Opts *w, int k)
{
    const Phase *f = v->f; const States *p = v->p; if (k > v->ns) k = v->ns;
    if (!k || !w->n) return p->n;
    if (v->inside) {      /* a random link s' -> s into the set, weighed by the number of links of s' */
        double sum = 0, elements = p->kind == HEAD ? p->len : p->n; k = k / 3 + 1;
        for (int x = 0; x < k; x++) {
            int o = rnd() % (w->n + 1), deg = 0; u64 s = o == w->n ? v->smp[x] : act_on(f, w, o, v->smp[x], 1);
            if (p->V && p->nj == 2) {
                double lam = 0; u32 i = look(&v->t, s); if (i) { deg++; lam += p->lam[i - 1]; }
                for (int e = 0; e < w->n; e++) if ((i = look(&v->t, act_on(f, w, e, s, 0)))) {
                    deg++; lam += p->lam[i - 1];
                }
                sum += worth(lam, p->q) / deg; continue;
            }
            if (p->V) {
                Way c[MAXWAYS]; int n;
                double ways = ways_of(v, w, s, c, MAXWAYS, &n, &deg), lam = goodness(v, c, n, ways, 48);
                if (p->nj) lam = lam < LMIN - 1 ? 0.1 * lam : fmin(lam, LCAP);
                sum += worth(lam, p->q) / deg; continue;
            }
            deg = inW(v, s); for (int e = 0; e < w->n; e++) deg += inW(v, act_on(f, w, e, s, 0));
            sum += 1.0 / deg;
        }
        return sum / k * elements * (w->n + 1);
    }
    long hits = 0;
    for (int x = 0; x < k; x++) hits += escapes(v, w, v->smp[x]);
    return p->n + hits * (f->N - p->n) / k;
}
typedef struct { u64 s; u32 m; float g; } Item;
static int by_ways(const void *a, const void *b) {
    u32 x = ((const Item *)a)->m, y = ((const Item *)b)->m; return x < y ? 1 : x > y ? -1 : 0;
}
static int by_good(const void *a, const void *b) {
    const Item *x = a, *y = b; return x->g != y->g ? (x->g < y->g ? 1 : -1) : x->m < y->m ? 1 : x->m > y->m ? -1 : 0;
}
static States *listed(const Phase *f, const Item *it, long n)            /* a plain set of n states */
{
    States *q = new_states(n > HEADMAX ? BITS : HEAD); q->n = n;
    if (q->kind == BITS) {
        q->W = new_set(f);
        for (long i = 0; i < n; i++) put(f, q->W, it[i].s);
        q->h = hash_set(f, q->W); return q;
    }
    q->list = malloc(n * 8 + 8); CHECK(q->list); q->len = n;
    for (long i = 0; i < n; i++) q->list[i] = it[i].s;
    q->h = list_hash(q->list, n); return q;
}
/* the set after a word */
static States *after(const View *v, const Opts *w)
{
    const Phase *f = v->f; const States *p = v->p; States *q;
    if (p->kind == HEAD) {                                              /* add up the ways of every state one option away */
        size_t slots = 1ul << 12, load = 0; int bits = 12; u64 *key = malloc(slots * 8); u32 *m = malloc(slots * 4);
        CHECK(key && m); memset(key, 255, slots * 8);
        for (int i = 0; i < p->len; i++) for (int o = -1; o < w->n; o++) {
            u64 s = o < 0 ? p->list[i] : act_on(f, w, o, p->list[i], 1), h = mix(s) >> (64 - bits);
            u32 y = p->nj == 2 ? (u32)(p->lam[i] * 1000) : p->V ? p->mul[i] : 1;
            while (key[h] != ~0ull && key[h] != s) h = (h + 1) & (slots - 1);
            if (key[h] == s) { if (m[h] < 100000000) m[h] += y; continue; }
            key[h] = s; m[h] = y;
            if (++load * 2 > slots) {
                size_t big = 2 * slots; u64 *k2 = malloc(big * 8); u32 *m2 = malloc(big * 4); CHECK(k2 && m2);
                memset(k2, 255, big * 8); bits++;
                for (size_t e = 0; e < slots; e++) if (key[e] != ~0ull) {
                    u64 g = mix(key[e]) >> (64 - bits);
                    while (k2[g] != ~0ull) g = (g + 1) & (big - 1);
                    k2[g] = key[e]; m2[g] = m[e];
                }
                free(key); free(m); key = k2; m = m2; slots = big;
            }
        }
        Item *all = malloc(load * sizeof *all); CHECK(all); long n = 0;
        for (size_t e = 0; e < slots; e++) if (key[e] != ~0ull) all[n++] = (Item){key[e], m[e], 1};
        free(key); free(m);
        if (!p->V) { q = listed(f, all, n); free(all); return q; }
        if (p->nj == 2) {      /* the start of the phase: the states that no t should escape */
            long good = 0; for (long i = 0; i < n; i++) if (all[i].m >= 1000 * (p->q->L + MARGIN)) all[good++] = all[i];
            q = listed(f, all, good); free(all); return q;
        }
        enum { JUDGED = 8000 }; qsort(all, n, sizeof *all, by_ways);
        if (n > JUDGED) n = JUDGED;      /* the states with the most ways */
        double sum = 0; Way c[MAXWAYS]; int nc, deg;
        for (long i = 0; i < n; i++) {
            double x = ways_of(v, w, all[i].s, c, MAXWAYS, &nc, &deg), lam = goodness(v, c, nc, x, 32);
            if (p->nj && lam > 3) lam = goodness(v, c, nc, x, NBAD);
            if (p->nj) lam = lam < LMIN ? 0 : fmin(lam, LCAP);
            all[i].g = lam; sum += worth(lam, p->q);
        }
        qsort(all, n, sizeof *all, by_good); if (n > HEADMAX) n = HEADMAX;
        q = new_states(HEAD); q->n = sum; q->V = p->V; q->V->ref++; q->q = p->q; q->nj = p->nj + 1; q->len = n;
        q->list = malloc(n * 8 + 8); CHECK(q->list);
        for (long i = 0; i < n; i++) { q->list[i] = all[i].s; q->h += mix(all[i].s * 31 + all[i].m); }
        if (q->nj == 2) { q->lam = malloc(n * 4 + 4); CHECK(q->lam); for (long i = 0; i < n; i++) q->lam[i] = all[i].g; }
        else {
            q->mul = malloc(n * 4 + 4); q->way = malloc((n * NWAY + 1) * sizeof(Way)); CHECK(q->mul && q->way);
            for (long i = 0; i < n; i++) q->mul[i] = ways_of(v, w, all[i].s, q->way + i * NWAY, NWAY, &nc, &deg);
        }
        free(all); return q;
    }
    q = new_states(p->kind);
    if (p->kind == BITS) {
        q->W = new_set(f); grow(f, p->W, p->n, w, q->W); q->n = count(f, q->W); CHECK(q->n >= p->n && q->n <= f->N);
        if (f->N - q->n <= 4 * TAILMAX) {                                 /* the states left, with all the options */
            q->list = malloc((f->N - q->n + 1) * 8); CHECK(q->list);
            for (int a = 0; a < f->NS[0]; a++)
                for (int e = 0; e < f->NW[1]; e++) for (u64 y = ~q->W[(size_t)a * f->NW[1] + e]; y; y &= y - 1) {
                int b = e * 64 + __builtin_ctzll(y); if (b >= f->NS[1]) break; u64 s = (u64)a * f->NS[1] + b; int ok = 0;
                ok = escapes(v, w, s);
                if (!ok) q->list[q->len++] = s; else put(f, q->W, s);
            }
            q->n = f->N - q->len;
            if (q->len <= TAILMAX) { free(q->W); q->W = NULL; q->kind = TAIL; q->h = list_hash(q->list, q->len); }
            else { free(q->list); q->list = NULL; q->len = 0; q->h = hash_set(f, q->W); }
        } else q->h = hash_set(f, q->W);
    } else {
        q->list = malloc((p->len + 1) * 8ul); CHECK(q->list);
        for (int i = 0; i < p->len; i++) {
            int ok = 0;
            for (int o = 0; o < w->n && !ok; o++) ok = inW(v, act_on(f, w, o, p->list[i], 0));
            if (!ok) q->list[q->len++] = p->list[i];
        }
        q->n = f->N - q->len; q->h = list_hash(q->list, q->len);
    }
    return q;
}
/* what the goal alone is worth, as a number of states, at a handover to a share: three words later there are e^-6 times
 * fewer states than without one */
static double entry(double share) { return share >= 1 ? 1 : exp(-6 + 1.5 * (share - 0.5)); }
/* the start of a phase: its goal, to be reached together with V when the phase q after it has only V solved */
static States *goal_set(const Phase *f, const Phase *q, States *V)
{
    States *s = new_states(HEAD); s->len = 1; s->list = malloc(8); CHECK(s->list);
    s->list[0] = state(f, f->goal[0], f->goal[1]); s->h = list_hash(s->list, 1); s->n = 1;
    if (!V || V->n >= q->N) return s;
    s->V = V; V->ref++; s->q = q; s->mul = malloc(4); s->way = malloc(NWAY * sizeof(Way)); CHECK(s->mul && s->way);
    s->mul[0] = 1;
    for (int o = 0; o < 2; o++) for (int x = 0; x < 32; x++) s->way[0].inv[o][x] = x;
    s->n = entry(V->n / q->N); s->h += V->h; return s;
}

/* ---------------------------------------------------------------- handovers, exactly */
typedef struct { __m512i *p; int n; } Perms;
/* the different valid options, on the 48 labels, at most max of them at random */
static Perms valid_perms(const Word *w, const Phase *f, int max)
{
    static __m512i *buf; static Set seen;
    if (!buf) { buf = aligned_alloc(64, 65536 * 64); CHECK(buf); set_init(&seen, 18); }
    int n = all_options(w->v, w->o, w->nl, w->l, buf); Perms r = {aligned_alloc(64, n * 64ul + 64), 0}; CHECK(r.p);
    set_clear(&seen);
    for (int i = 0; i < n; i++) if (valid(f, buf[i])) {
        u8 q[64]; _mm512_storeu_si512(q, buf[i]);
        if (set_add(&seen, hash32(q) * 31 + hash32(q + 32))) r.p[r.n++] = buf[i];
    }
    if (r.n > max) {
        for (int i = 0; i < max; i++) { int j = i + rnd() % (r.n - i); __m512i t = r.p[i]; r.p[i] = r.p[j]; r.p[j] = t; }
        r.n = max;
    }
    return r;
}
static __m512i inverse(__m512i p) {
    u8 q[64], r[64]; _mm512_storeu_si512(q, p);
    for (int x = 0; x < 64; x++) r[q[x]] = x;
    return _mm512_loadu_si512(r);
}
static __m512i bytes48(u64 m) { return _mm512_movm_epi8(m); }
/* image of a set of labels under p, given the inverse of p */
static inline u64 image48(__m512i inv, u64 m) {
    return _mm512_movepi8_mask(_mm512_permutexvar_epi8(inv, bytes48(m))) & all48;
}
static u64 mask48(const Phase *f, u32 a, u32 b) {
    u64 m = 0;
    for (int x = 0; x < 48; x++) if (f->comp[x] >= 0 && ((x < 24 ? a : b) >> f->comp[x] & 1)) m |= 1ull << x;
    return m;
}
static u64 state_of(const Phase *f, u64 m) {
    u32 c[2] = {0, 0};
    for (int x = 0; x < 48; x++) if (f->comp[x] >= 0 && (m >> x & 1)) c[x / 24] |= 1u << f->comp[x];
    return state(f, c[0], c[1]);
}

/* the states of q that none of the permutations g (which keep q's regions; g[0] the identity) takes into V, sorted;
 * NULL when more than max */
static u32 *missed(const Phase *q, const u64 *V, const __m512i *g, int ng, long max, int *count_)
{
    enum { BLOCK = 24 }; const int na = q->NS[0], nb = q->NS[1]; CHECK(q->N < 1ull << 32);
    /* small tables, that stay in the cache: 16 bits for two orbits, 32 for the many states of a single one */
    static _Thread_local uint16_t *ta, *tb, *list; static _Thread_local u32 *tw, *wide;
    if (!ta) {
        ta = malloc(2ul * BLOCK * 65536); tb = malloc(2ul * BLOCK * 65536); list = malloc(2ul * 65600);
        tw = malloc(4ul * 8 * (maxNS + 64)); wide = malloc(4ul * (maxNS + 64)); CHECK(ta && tb && list && tw && wide);
    }
    CHECK(na == 1 || (na < 65536 && nb < 65536));
    u8 (*inv)[2][32] = malloc(ng * sizeof *inv); CHECK(inv); int fail = 0;
    for (int i = 0; i < ng; i++) {
        u8 p[64]; _mm512_storeu_si512(p, g[i]);
        for (int o = 0; o < 2; o++) for (int x = 0; x < 32; x++) inv[i][o][x] = x;
        for (int x = 0; x < 48; x++) if (q->comp[x] >= 0) inv[i][x / 24][q->comp[p[x]]] = q->comp[x];
    }
    for (int i = 0; i < 1000 && fail < 8; i++) {                          /* hopeless ones are left early */
        u64 t = rnd() % q->N; u32 a = q->maskof[0][t / nb], b = q->maskof[1][t % nb]; int ok = 0;
        for (int e = 0; e < ng && !ok; e++) ok = in(q, V, state(q, image(inv[e][0], a), image(inv[e][1], b)));
        fail += !ok;
    }
    if (fail >= 8) { free(inv); return NULL; }
    u32 *rest = malloc(4096 * 4); long nr = 0, cap = 4096; CHECK(rest);
    for (int k = 0, m; k < ng && (!k || nr); k += m) {
        m = na == 1 ? 8 : BLOCK; if (m > ng - k) m = ng - k;
        if (k && na == 1) {      /* one orbit: large tables, few states left: one by one */
            long z = 0;
            for (long i = 0; i < nr; i++) {
                const u32 b = q->maskof[1][rest[i]]; int ok = 0;
                for (int e = k; e < ng && !ok; e++) {
                    u32 c = rank(q, 1, image(inv[e][1], b)); ok = V[c >> 6] >> (c & 63) & 1;
                }
                if (!ok) rest[z++] = rest[i];
            }
            nr = z; break;
        }
        if (na == 1) {      /* the first few ways for all states of the only orbit */
            for (int e = 0; e < m; e++)
                for (int b = 0; b < nb; b++) tw[(size_t)e * nb + b] = rank(q, 1, image(inv[k + e][1], q->maskof[1][b]));
            int n = 0; for (int b = 0; b < nb; b++) if (!(V[b >> 6] >> (b & 63) & 1)) wide[n++] = b;
            for (int e = 1; e < m && n; e++) {
                const u32 *t = tw + (size_t)e * nb; int z = 0;
                for (int i = 0; i < n; i++) { u32 b = wide[i], c = t[b]; wide[z] = b; z += !(V[c >> 6] >> (c & 63) & 1); }
                n = z;
            }
            if (n > cap) { cap = n; rest = realloc(rest, cap * 4); CHECK(rest); }
            memcpy(rest, wide, n * 4ul); nr = n; continue;
        }
        for (int e = 0; e < m; e++) {
            for (int a = 0; a < na; a++) ta[e * na + a] = rank(q, 0, image(inv[k + e][0], q->maskof[0][a]));
            for (int b = 0; b < nb; b++) tb[e * nb + b] = rank(q, 1, image(inv[k + e][1], q->maskof[1][b]));
        }
        if (!k) {
            for (int a = 0; a < na; a++) {
                /* g[0] is the identity: start from the states outside V */
                int n = 0; const u64 *own = V + (size_t)a * q->NW[1];
                for (int e = 0; e < q->NW[1]; e++) for (u64 y = ~own[e]; y; y &= y - 1) {
                    int b = e * 64 + __builtin_ctzll(y);
                    if (b >= nb) break;
                    list[n++] = b;
                }
                for (int e = 1; e < m && n; e++) {
                    const u64 *row = V + (size_t)ta[e * na + a] * q->NW[1]; const uint16_t *t = tb + e * nb; int z = 0;
                    for (int i = 0; i < n; i++) {
                        int b = list[i], c = t[b]; list[z] = b; z += !(row[c >> 6] >> (c & 63) & 1);
                    }
                    n = z;
                }
                if (nr + n > cap) { cap = 2 * (nr + n); rest = realloc(rest, cap * 4); CHECK(rest); }
                for (int i = 0; i < n; i++) rest[nr++] = (u32)a * nb + list[i];
            }
        }
        else {
            long z = 0;
            for (long i = 0; i < nr; i++) {
                int a = rest[i] / nb, b = rest[i] % nb, ok = 0;
                for (int e = 0; e < m && !ok; e++) {
                    int c = tb[e * nb + b]; ok = V[(size_t)ta[e * na + a] * q->NW[1] + (c >> 6)] >> (c & 63) & 1;
                }
                if (!ok) rest[z++] = rest[i];
            }
            nr = z;
        }
    }
    free(inv); *count_ = nr; if (nr > max) { free(rest); return NULL; }
    return realloc(rest, nr * 4 + 4);
}
typedef struct { u64 m; int i; } Key;
static int by_keym(const void *a, const void *b) {
    u64 x = ((const Key *)a)->m, y = ((const Key *)b)->m; return (x > y) - (x < y);
}
/* a state after two words, one of its ways r0, and the states of q, as they are after r0, that all its ways miss */
typedef struct { u64 m; __m512i r0; u32 *miss; int n; } Near;
typedef struct { u64 m; int s, o; } Link;
static int by_m(const void *a, const void *b) { const Link *x = a, *y = b; return (x->m > y->m) - (x->m < y->m); }
static u64 fast_state(const Phase *f, const u32 reg[2][6], u64 m) {
    u32 c[2] = {0, 0};
    for (int o = 0; o < 2; o++)
        for (int e = 0; e < f->NR[o]; e++) c[o] |= _pext_u32((u32)(m >> 24 * o) & 0xffffff, reg[o][e]) << f->reg0[o][e];
    return state(f, c[0], c[1]);
}
static int maxways = 800;                                               /* ways of a near state that are tried */
enum { MANY = 4096 };                                                   /* options of a word that are used */
static int listed_in(const Near *s, u32 t) {
    int lo = 0, hi = s->n - 1;
    while (lo <= hi) {
        int k = (lo + hi) / 2;
        if (s->miss[k] == t) return 1;
        if (s->miss[k] < t) lo = k + 1;
        else hi = k - 1;
    }
    return 0;
}
struct NearSet { Near *s; long n; };
static void free_near(NearSet *z) { if (z) { for (long i = 0; i < z->n; i++) free(z->s[i].miss); free(z->s); free(z); } }
/* the last two words w1, w2 of a handover: the nc given near states, and what each misses */
static NearSet *near_set(const Phase *p, const Word *w1, const Word *w2, const Phase *q, const u64 *V,
    const u64 *given, long nc)
{
    Perms L1 = valid_perms(w1, p, MANY), L2 = valid_perms(w2, p, MANY);
    u64 goal = mask48(p, p->goal[0], p->goal[1]); Key *k2 = malloc(L2.n * sizeof *k2), *u = malloc(L2.n * sizeof *u);
    CHECK(k2 && u);
    /* the state that option i completes: the goal's preimage */
    for (int i = 0; i < L2.n; i++) k2[i] = (Key){image48(L2.p[i], goal), i};
    qsort(k2, L2.n, sizeof *k2, by_keym); int nk = 0;
    for (int i = 0; i < L2.n; i++) if (!i || k2[i].m != k2[i - 1].m) u[nk++] = (Key){k2[i].m, i};
    int *mult = malloc((nk + 1) * sizeof *mult); CHECK(mult);
    for (int e = 0; e < nk; e++) mult[e] = (e + 1 < nk ? u[e + 1].i : L2.n) - u[e].i;
    __m512i *inv1 = aligned_alloc(64, L1.n * 64ul + 64); CHECK(inv1);
    for (int i = 0; i < L1.n; i++) inv1[i] = inverse(L1.p[i]);
    Near *nearly = aligned_alloc(64, (nc + 1) * sizeof *nearly); CHECK(nearly);
    #pragma omp parallel for schedule(dynamic, 1)
    for (long i = 0; i < nc; i++) {
        const u64 s = mask48(p, p->maskof[0][given[i] / p->NS[1]], p->maskof[1][given[i] % p->NS[1]]);
        __m512i *g = NULL; int ng = 0, capg = 0;
        for (int a = 0; a < L1.n; a++) {
            Key kx = {image48(inv1[a], s), 0}, *hit = bsearch(&kx, u, nk, sizeof *u, by_keym); if (!hit) continue;
            int e = hit - u; for (int b = u[e].i; b < u[e].i + mult[e]; b++) {
                if (ng == capg) {
                    capg = capg ? 2 * capg : 64; __m512i *g2 = aligned_alloc(64, capg * 64ul); CHECK(g2);
                    if (g) memcpy(g2, g, ng * 64ul);
                    free(g); g = g2;
                }
                g[ng++] = _mm512_permutexvar_epi8(L1.p[a], L2.p[k2[b].i]);              /* first word, then second */
            }
        }
        /* no way among the options used */
        if (!ng) { nearly[i] = (Near){s, _mm512_setzero_si512(), NULL, 0}; continue; }
        for (int e = ng - 1; e > 0; e--) { int j = rnd() % (e + 1); __m512i t = g[e]; g[e] = g[j]; g[j] = t; }
        if (ng > maxways) ng = maxways;
        __m512i r0 = g[0], back = inverse(r0);
        /* first undo r0, then do r: keeps p's goal */
        for (int e = 0; e < ng; e++) g[e] = _mm512_permutexvar_epi8(back, g[e]);
        nearly[i] = (Near){s, r0, NULL, 0}; nearly[i].miss = missed(q, V, g, ng, 100000, &nearly[i].n); free(g);
    }
    long kept = 0; for (long i = 0; i < nc; i++) if (nearly[i].miss) nearly[kept++] = nearly[i];
    free(k2); free(u); free(mult); free(inv1); free(L1.p); free(L2.p);
    NearSet *z = malloc(sizeof *z); CHECK(z); *z = (NearSet){nearly, kept}; return z;
}
/* the word before them: the states of p that the three words take to its goal together with every state of q into V */
static States *third_word(const Phase *p, const Word *w0, const Phase *q, const NearSet *z)
{
    Perms L0 = valid_perms(w0, p, MANY); const Near *nearly = z->s; const long kept = z->n;
    u32 reg[2][6];
    for (int o = 0; o < 2; o++) for (int e = 0; e < q->NR[o]; e++) {
        reg[o][e] = 0;
        for (int x = 0; x < 24; x++)
            if (q->comp[24 * o + x] >= q->reg0[o][e] && q->comp[24 * o + x] < q->reg0[o][e] + q->regn[o][e])
                reg[o][e] |= 1u << x;
    }
    __m512i *inv0 = aligned_alloc(64, L0.n * 64ul + 64); CHECK(inv0);
    for (int i = 0; i < L0.n; i++) inv0[i] = inverse(L0.p[i]);
    long nl = kept * L0.n; Link *l = malloc((nl + 1) * sizeof *l); CHECK(l);
    /* the state that option o takes to nearly[i] */
    #pragma omp parallel for
    for (long i = 0; i < kept; i++)
        for (int o = 0; o < L0.n; o++) l[i * L0.n + o] = (Link){image48(L0.p[o], nearly[i].m), i, o};
    qsort(l, nl, sizeof *l, by_m); long *at = malloc((nl + 1) * sizeof *at), ns = 0; CHECK(at);
    for (long i = 0; i < nl; i++) if (!i || l[i].m != l[i - 1].m) at[ns++] = i;
    at[ns] = nl; States *f = new_states(BITS); f->W = new_set(p); long good = 0;
    #pragma omp parallel for schedule(dynamic, 256) reduction(+ : good)
    for (long x = 0; x < ns; x++) {
        long lo = at[x], hi = at[x + 1], b = lo;
        for (long i = lo; i < hi; i++) if (nearly[l[i].s].n < nearly[l[b].s].n) b = i;
        /* option, then r0 */
        const Near *s = &nearly[l[b].s]; __m512i all_ = _mm512_permutexvar_epi8(L0.p[l[b].o], s->r0); int bad = 0;
        for (int k = 0; k < s->n && !bad; k++) {
            /* t: the missed state before the option, its image under the inverse */
            u32 st = s->miss[k]; u64 t = image48(all_, mask48(q, q->maskof[0][st / q->NS[1]], q->maskof[1][st % q->NS[1]]));
            int esc = 1;
            for (long i = lo; i < hi && esc; i++) if (i != b) {
                const Near *s2 = &nearly[l[i].s]; __m512i back = _mm512_permutexvar_epi8(inverse(s2->r0), inv0[l[i].o]);
                esc = listed_in(s2, fast_state(q, reg, image48(back, t)));
            }
            bad = esc;
        }
        if (!bad) {
            good++; u64 z = state_of(p, l[lo].m); u64 a = z / p->NS[1], c2 = z % p->NS[1];
            #pragma omp atomic
            f->W[a * p->NW[1] + (c2 >> 6)] |= 1ull << (c2 & 63);
        }
    }
    f->n = good; CHECK(count(p, f->W) == (u64)good);
    f->h = hash_set(p, f->W);
    free(l); free(at); free(inv0); free(L0.p); return f;
}
