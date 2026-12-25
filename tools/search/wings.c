/* Wings of one depth k by words. An axial move about axis a turns the outer layers 0, n-1 by shared amounts c
 * and the inner layers k, n-1-k by amounts p that every type chooses (16 options). A word M1 ... Mm (axes of
 * neighbours different) must have its shared part C1 ... Cm cancel, so that corners, midges and the other
 * pieces see nothing of it; the types may differ in all their p's. Wings are placed six at a time: a phase's
 * state is where its six wings are, kept as two triples (rows and columns of a bit matrix); every option of a
 * word must leave the wings already placed. The first phase also tracks the parity of the orbit and leaves it
 * even; the later phases use even options only, so the last six wings are always an even arrangement. With
 * nothing placed yet, the first phase is one free word: moves with any shared part, cancelling over the whole
 * phase. Two words about the same axis at their junction merge into one move.
 *
 * gcc -O3 -march=native -fopenmp -o wings wings.c -lm        (AVX-512 with VBMI)
 * wings turns-wing.bin ORDER PHASE WMID WLIST MAXMOVES ANEXT [SEED [MAXLEN [KEEP]]]
 *   ORDER: the 24 labels in the order of placing, as letters a..x; PHASE 0..3; WMID and WLIST: the sequences kept at
 *   each length, with their sets as bitsets and as lists; ANEXT: axis of the move that follows, or -1; MAXLEN: moves of
 *   a word; KEEP: words in the menu. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <immintrin.h>
#include <math.h>
#include <omp.h>
typedef uint64_t u64; typedef uint32_t u32; typedef uint16_t u16; typedef unsigned char u8;
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "failed: %s (%s:%d)\n", #x, __FILE__, __LINE__); exit(1); } } while (0)

static u8 TW[3][2][16][24], M[3][16][16][32];                   /* M[a][c][p]: the move on the 24 labels, for vpermb */
static int NS[2], NW[2], NF, freeof[24], labelof[24], placed_n; /* free labels: compressed index and back */
static u64 NREQ, DC;                                            /* real states, and cells that are not states */
static u32 goal_state[2];
static __mmask32 placed_mask;

static u64 rng = 88172645463325252ull;
static u64 rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
static u64 mix(u64 x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull; return x ^ x >> 33;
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

/* ---------------------------------------------------------------- words and their options */
/* v, o: first and last axis; id: doing nothing is an option */
typedef struct { int v, o, m; u8 ax[6], c[6]; int cost, nopt, id; u32 *opt; u64 key; } Word;
static Word *word; static int nw_, cap_;
/* actions on the free labels: compressed, forward and inverse */
typedef struct { u8 (*fwd)[32], (*inv)[32], *odd; int n, cap, *hash, hcap; } Acts;
static Acts act;
static u64 hash32(const u8 *p) { u64 a[4]; memcpy(a, p, 32); return mix(a[0] ^ mix(a[1] ^ mix(a[2] ^ mix(a[3])))); }
static int even(const u8 *p, int n)
{
    int s = 0; u32 seen = 0;
    for (int x = 0; x < n; x++) if (!(seen >> x & 1)) {
        int l = 0;
        for (int y = x; !(seen >> y & 1); y = p[y]) { seen |= 1u << y; l++; }
        s ^= (l - 1) & 1;
    }
    return !s;
}
static int act_id(const u8 *perm)
{
    Acts *a = &act;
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
        a->inv = realloc(a->inv, 32 * (size_t)a->cap); a->odd = realloc(a->odd, a->cap); CHECK(a->fwd && a->inv && a->odd);
    }
    memcpy(a->fwd[a->n], perm, 32); for (int x = 0; x < 32; x++) a->inv[a->n][perm[x]] = x;
    a->odd[a->n] = !even(perm, NF);
    a->hash[h] = a->n;
    return a->n++;
}
/* the permutation of the free labels, compressed; 0 when an option moves a placed label */
static int restrict_perm(const u8 *p, u8 *q)
{
    for (int x = 0; x < 24; x++) if (freeof[x] < 0 && p[x] != x) return 0;
    for (int x = 0; x < 32; x++) q[x] = x;
    for (int x = 0; x < NF; x++) q[x] = freeof[p[labelof[x]]];
    return 1;
}
/* free product of the three axis groups (Z4)^2: the reduced shared part of a sequence */
static int reduce(int m, const u8 *ax, const u8 *c, u8 *rax, u8 *rc)
{
    int n = 0;
    for (int i = 0; i < m; i++) {
        if (!c[i]) continue;
        if (n && rax[n - 1] == ax[i]) {
            int a = rc[n - 1], b = c[i], s = ((a & 3) + (b & 3)) % 4 | (((a >> 2) + (b >> 2)) % 4) << 2;
            if (s) rc[n - 1] = s;
            else n--;
        }
        else { rax[n] = ax[i]; rc[n++] = c[i]; }
    }
    return n;
}
static void push_word(int m, const u8 *ax, const u8 *c, u32 *opt, int k, u64 key, int id)
{
    if (nw_ == cap_) { cap_ = cap_ ? 2 * cap_ : 1024; word = realloc(word, cap_ * sizeof *word); CHECK(word); }
    Word *w = &word[nw_++]; *w = (Word){ax[0], ax[m - 1], m, {0}, {0}, m, k, id, opt, key}; memcpy(w->ax, ax, m);
    memcpy(w->c, c, m);
}
/* all options of a word of m <= 5 moves that leave the placed wings, distinct on the free labels */
static void add_word(int m, const u8 *ax, const u8 *c, int evenonly)
{
    static _Thread_local Set seen; if (!seen.k) set_init(&seen, 21);
    static _Thread_local __m256i A[256], B[256];
    int na = 1 << 4 * (m < 2 ? m : 2), nb = m > 2 ? 1 << 4 * (m - 2 < 2 ? m - 2 : 2) : 1, nc = m > 4 ? 16 : 1;
    for (int i = 0; i < na; i++) {
        __m256i p = _mm256_loadu_si256((void *)M[ax[0]][c[0]][i & 15]);
        if (m > 1) p = _mm256_permutexvar_epi8(p, _mm256_loadu_si256((void *)M[ax[1]][c[1]][i >> 4]));
        A[i] = p;
    }
    for (int i = 0; i < nb; i++) {
        __m256i p = _mm256_loadu_si256((void *)M[ax[2 % m]][c[2 % m]][i & 15]);
        if (m > 3) p = _mm256_permutexvar_epi8(p, _mm256_loadu_si256((void *)M[ax[3]][c[3]][i >> 4]));
        B[i] = p;
    }
    __m256i id = _mm256_loadu_si256((void *)M[0][0][0]); int none = 0;
    set_clear(&seen); u32 *opt = NULL; int k = 0, cap = 0; u64 key = 0;
    for (int i = 0; i < na; i++) for (int j = 0; j < (m > 2 ? nb : 1); j++) {
        __m256i ab = m > 2 ? _mm256_permutexvar_epi8(A[i], B[j]) : A[i];
        for (int e = 0; e < nc; e++) {
            __m256i p = nc > 1 ? _mm256_permutexvar_epi8(ab, _mm256_loadu_si256((void *)M[ax[4]][c[4]][e])) : ab;
            if ((_mm256_cmpeq_epi8_mask(p, id) & placed_mask) != placed_mask) continue;
            u8 r[32], q[32]; _mm256_storeu_si256((void *)r, p);
            if (!restrict_perm(r, q) || (evenonly && !even(q, NF))) continue;
            u64 h = hash32(q); if (!set_add(&seen, h)) continue;
            int triv = 1; for (int x = 0; x < NF && triv; x++) triv = q[x] == x;
            if (triv) { none = 1; continue; }
            if (k == cap) { cap = cap ? 2 * cap : 64; opt = realloc(opt, cap * 4); CHECK(opt); }
            #pragma omp critical(acts)
            opt[k] = act_id(q);
            key += mix(h); k++;
        }
    }
    if (!k) { free(opt); return; }
    #pragma omp critical(words)
    {
        int dup = 0;
        for (int w = 0; w < nw_ && !dup; w++)
            dup = word[w].nopt == k && word[w].key == key && word[w].id == none && word[w].v == ax[0] &&
                word[w].o == ax[m - 1] && word[w].cost <= m;
        if (dup) free(opt); else push_word(m, ax, c, realloc(opt, k * 4), k, key, none);
    }
}
/* ---------------------------------------------------------------- states: positions of six wings, as two triples */
static int PAR;                                                 /* rows carry the parity of the whole orbit too (phase 1) */
static int CUBE;                                                /* NF^3 */
static u64 *DCW;                                                /* the cells that are not states, kept in every W */
static inline int tri(const u8 *p, int x) { return (p[x / NF / NF] * NF + p[x / NF % NF]) * NF + p[x % NF]; }
static int parity_of(const int *q, int n) {
    int s = 0;
    for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) s ^= q[i] > q[j];
    return s;
}
static void init_states(const int *home, int last)             /* home: free indices of the homes of the six wings */
{
    CUBE = NF * NF * NF; NS[0] = CUBE << PAR; NS[1] = CUBE; for (int o = 0; o < 2; o++) NW[o] = (NS[o] + 511) / 512 * 8;
    size_t size = ((size_t)NS[0] + 64) * NW[1] * 8; DCW = aligned_alloc(64, size); CHECK(DCW); memset(DCW, 0, size);
    int hp = parity_of(home, 6);
    #pragma omp parallel for schedule(dynamic, 64) reduction(+:DC)
    for (int r = 0; r < NS[0]; r++) for (int b = 0; b < NS[1]; b++) {
        int a = r % CUBE, q[6] = {a / NF / NF, a / NF % NF, a % NF, b / NF / NF, b / NF % NF, b % NF}, bad = 0;
        for (int i = 0; i < 6; i++) for (int j = 0; j < i; j++) bad |= q[i] == q[j];
        /* the last six: the others are home, so the permutation is even */
        if (!bad && last) bad = parity_of(q, 6) != hp;
        if (bad) { DCW[(size_t)r * NW[1] + (b >> 6)] |= 1ull << (b & 63); DC++; }
    }
    NREQ = (u64)NS[0] * NS[1] - DC;
    goal_state[0] = (home[0] * NF + home[1]) * NF + home[2]; goal_state[1] = (home[3] * NF + home[4]) * NF + home[5];
}
static inline int row(const u8 *p, int odd, int x) {
    return PAR ? ((x / CUBE) ^ odd) * CUBE + tri(p, x % CUBE) : tri(p, x);
}
static void table(int o, int id, u32 *t)
{
    int odd = act.odd[id];
    for (int x = 0; x < NS[o]; x++) t[x] = o ? tri(act.fwd[id], x) : row(act.fwd[id], odd, x);
}
static inline u64 act_on(const Word *w, int o, u64 s, int back)
{
    const u8 *p = back ? act.inv[w->opt[2 * o]] : act.fwd[w->opt[2 * o]];
    return (u64)row(p, act.odd[w->opt[2 * o]], s / NS[1]) * NS[1] + tri(p, s % NS[1]);
}
static u64 random_state(u64 *z)                                 /* a uniformly random real state */
{
    for (;;) {
        *z ^= *z << 13; *z ^= *z >> 7; *z ^= *z << 17; u64 a = *z % NS[0], b = (*z >> 32) % NS[1];
        if (!(DCW[a * NW[1] + (b >> 6)] >> (b & 63) & 1)) return a * NS[1] + b;
    }
}
/* average number of different states that the options of w make of a random state */
static double richness(const Word *w, int K)
{
    static _Thread_local Set seen; if (!seen.k) set_init(&seen, 17);
    u64 z = 88172645463325252ull; long tot = 0;
    for (int k = 0; k < K; k++) {
        u64 s0 = random_state(&z); set_clear(&seen);
        for (int o = 0; o < w->nopt; o++) { u64 s = act_on(w, o, s0, 0); if (s != s0) tot += set_add(&seen, s + 1); }
    }
    return (double)tot / K;
}
static int goal_preimages(const Word *w)
{
    static _Thread_local Set seen; if (!seen.k) set_init(&seen, 17);
    set_clear(&seen); int n = 0; u64 g = (u64)goal_state[0] * NS[1] + goal_state[1];
    for (int o = 0; o < w->nopt; o++) n += set_add(&seen, act_on(w, o, g, 1) + 1);
    return n;
}
/* ---------------------------------------------------------------- sets of states: NS[0] rows (orbit A) of NW[1] words */
static u64 *zeros(int rows, int words) {
    size_t z = ((size_t)rows + 64) * words * 8; u64 *w = aligned_alloc(64, z); CHECK(w); memset(w, 0, z); return w;
}
static u64 *new_set(void) { return zeros(NS[0], NW[1]); }
/* out[b][a] |= in[idx[a]][b] for a < nin, b < nout; rows of in have win words, rows of out wout */
static void gather_transpose(const u64 *in, const u32 *idx, int nin, int win, u64 *out, int nout, int wout)
{
    for (int r = 0; r < nin; r += 64) {
        int nr = nin - r < 64 ? nin - r : 64;
        for (int w = 0; w < win; w += 8) {
            u64 a[64][8] __attribute__((aligned(64)));
            for (int k = 0; k < nr; k++) memcpy(a[k], in + (size_t)idx[r + k] * win + w, 64);
            for (int k = nr; k < 64; k++) memset(a[k], 0, 64);
            u64 mk = 0x00000000ffffffffull;
            for (int j = 32; j; j >>= 1, mk ^= mk << j)
                for (int k = 0; k < 64; k = (k + j + 1) & ~j)
                    for (int e = 0; e < 8; e++) {
                        u64 t = (a[k][e] >> j ^ a[k + j][e]) & mk; a[k][e] ^= t << j; a[k + j][e] ^= t;
                    }
            for (int e = 0; e < 8; e++) for (int b = 0; b < 64; b++) {
                int row = (w + e) * 64 + b;
                if (row < nout) out[(size_t)row * wout + (r >> 6)] |= a[b][e];
            }
        }
    }
}

/* out = W and the states that some option of the word takes into W; exact */
static void grow(const u64 *W, const Word *w, u64 *out)
{
    static _Thread_local u64 *acc, *tmp; static _Thread_local u32 *t[2], *ident;
    if (!t[0]) {
        for (int o = 0; o < 2; o++) { t[o] = malloc((NS[o] + 64) * 4ul); CHECK(t[o]); }
        if (NS[0] > 1) {
            acc = new_set(); tmp = zeros(NS[1], NW[0]); ident = malloc((NS[0] + 64) * 4ul); CHECK(ident);
            for (int k = 0; k < NS[0] + 64; k++) ident[k] = k;
        }
    }
    size_t size = (size_t)NS[0] * NW[1] * 8;
    memcpy(out, w->id ? W : DCW, size);
    for (int k = 0; k < w->nopt; ) {
        u32 ob = w->opt[2 * k + 1];
        if (NS[0] == 1) {
            while (k < w->nopt && w->opt[2 * k + 1] == ob) k++;
            table(1, ob, t[1]);
            for (int b = 0; b < NS[1]; b += 64) {
                u64 x = 0; int m = NS[1] - b < 64 ? NS[1] - b : 64;
                for (int e = 0; e < m; e++) { u32 y = t[1][b + e]; x |= (W[y >> 6] >> (y & 63) & 1) << e; }
                out[b >> 6] |= x;
            }
            continue;
        }
        memset(acc, 0, size);      /* acc[a][.] = OR of W[tA(a)][.] over the options with this action on B */
        for (; k < w->nopt && w->opt[2 * k + 1] == ob; k++) {
            table(0, w->opt[2 * k], t[0]);
            for (int a = 0; a < NS[0]; a++) {
                const u64 *src = W + (size_t)t[0][a] * NW[1]; u64 *dst = acc + (size_t)a * NW[1];
                for (int e = 0; e < NW[1]; e++) dst[e] |= src[e];
            }
        }
        memset(tmp, 0, (size_t)NS[1] * NW[0] * 8);
        gather_transpose(acc, ident, NS[0], NW[1], tmp, NS[1], NW[0]);      /* tmp[b][a] = acc[a][b] */
        table(1, ob, t[1]); gather_transpose(tmp, t[1], NS[1], NW[0], out, NS[0], NW[1]);   /* out[a][b] |= tmp[tB(b)][a] */
    }
}
static u64 count(const u64 *W) {
    u64 n = 0;
    for (size_t k = 0; k < (size_t)NS[0] * NW[1]; k++) n += __builtin_popcountll(W[k]);
    return n - DC;
}
static u64 hash_set(const u64 *W) {
    u64 h = 0;
    for (size_t k = 0; k < (size_t)NS[0] * NW[1]; k++) h = (h ^ W[k]) * 0x9E3779B97F4A7C15ull, h ^= h >> 29;
    return h;
}
static inline int in(const u64 *W, int a, int b) { return W[(size_t)a * NW[1] + (b >> 6)] >> (b & 63) & 1; }

typedef struct { double x; int w; } Rank;
static int by_rank(const void *a, const void *b) {
    double x = ((const Rank *)a)->x, y = ((const Rank *)b)->x; return x < y ? 1 : x > y ? -1 : 0;
}
/* growth per move that word w can bring, in bits: from a random state, and from the goal (at least 2 bits, for the head) */
static double rate(const Word *w, int K) {
    double a = log2(1 + richness(w, K)), b = log2(1 + goal_preimages(w)); return fmax(a, b > 2 ? b : 0) / w->m;
}
/* the keep words with the most growth per move */
static void prune(int keep)
{
    if (nw_ <= keep) return;
    int n = nw_; Rank *r = malloc(n * sizeof *r); CHECK(r);
    #pragma omp parallel for schedule(dynamic, 8)
    for (int w = 0; w < n; w++) r[w] = (Rank){rate(&word[w], 60), w};
    qsort(r, n, sizeof *r, by_rank);
    Word *kept = malloc(keep * sizeof *kept); CHECK(kept);
    for (int k = 0; k < n; k++) { if (k < keep) kept[k] = word[r[k].w]; else free(word[r[k].w].opt); }
    memcpy(word, kept, keep * sizeof *kept); nw_ = keep;
    printf("kept %d of %d words, growth per move %.2f to %.2f\n", keep, n, r[0].x, r[keep - 1].x);
    free(r); free(kept);
}

/* ---------------------------------------------------------------- the search */
enum { HEAD, BITS, TAIL };                                      /* a node's W: its states, a bitset, the states outside */
static int headmax = 3000, tailmax = 20000;      /* sizes up to which W, or its complement, is a list */
/* rax, rc: shared part still to cancel */
typedef struct { int kind, len; u64 *W, *list, n, h; int moves, parent, v, w, o, rn; u8 rax[4], rc[4]; } Node;
typedef struct { int parent, w, moves; double est; } Cand;
static int by_est(const void *a, const void *b) {
    double x = ((const Cand *)a)->est, y = ((const Cand *)b)->est; return x < y ? 1 : x > y ? -1 : 0;
}

/* up to k states of the bitset W (inside) or of its complement, at random */
static int sample(const u64 *W, u64 n, int inside, int k, u64 *s)
{
    const u64 N = NREQ; u64 src = inside ? n : N - n; int q = 0;
    if (src > N / 64) {
        while (q < k) {
            u64 a = rnd() % NS[0], b = rnd() % NS[1];
            if (in(W, a, b) == inside && !in(DCW, a, b)) s[q++] = a * NS[1] + b;
        }
        return k;
    }
    u64 *idx = malloc(src * 8 + 8), c = 0; CHECK(idx);
    for (int a = 0; a < NS[0]; a++) for (int w = 0; w < NW[1]; w++) {
        const size_t at = (size_t)a * NW[1] + w;
        for (u64 x = inside ? W[at] & ~DCW[at] : ~W[at]; x; x &= x - 1) {
            int b = w * 64 + __builtin_ctzll(x);
            if (b < NS[1]) idx[c++] = (u64)a * NS[1] + b;
        }
    }
    CHECK(c == src);
    for (; q < k && (u64)q < src; q++) { u64 j = q + rnd() % (src - q), t = idx[j]; idx[j] = idx[q]; idx[q] = t; s[q] = t; }
    free(idx);
    return q;
}

/* an open-addressing table of states, for membership in a list */
typedef struct { u64 *k; int bits; } Table;
static Table make_table(const u64 *list, int len)
{
    Table t; t.bits = 1; while ((1ul << t.bits) < 4ul * len + 4) t.bits++;
    t.k = malloc(8ul << t.bits); CHECK(t.k); memset(t.k, 255, 8ul << t.bits);
    for (int i = 0; i < len; i++) {
        u64 h = mix(list[i]) >> (64 - t.bits);
        while (t.k[h] != ~0ull) h = (h + 1) & ((1ull << t.bits) - 1);
        t.k[h] = list[i];
    }
    return t;
}
static inline int has(const Table *t, u64 s) {
    for (u64 h = mix(s) >> (64 - t->bits); t->k[h] != ~0ull; h = (h + 1) & ((1ull << t->bits) - 1))
        if (t->k[h] == s) return 1;
    return 0;
}

/* a node, with what membership of a state in its W needs */
typedef struct { const Node *p; Table t; } View;
static View view(const Node *p) { View v = {p, {0}}; if (p->kind != BITS) v.t = make_table(p->list, p->len); return v; }
static inline int inW(const View *v, u64 s)
{
    if (v->p->kind == BITS) return in(v->p->W, s / NS[1], s % NS[1]);
    return has(&v->t, s) == (v->p->kind == HEAD);
}
static int LETTERS;                                             /* phase 1: single moves, whose sets are not nested */
/* the size of W after each letter: preimages of a sample of W, or the solved share of random states */
static void score_letters(const View *v, int k, Cand *c, int nc)
{
    const Node *p = v->p; int inside = p->kind == HEAD || p->n < NREQ / 1000;
    u64 *s = malloc(k * 8 + 8); CHECK(s);
    if (p->kind == BITS) {
        if (inside) k = sample(p->W, p->n, 1, k, s);
        else { u64 z = rnd() | 1; for (int i = 0; i < k; i++) s[i] = random_state(&z); }
    }
    else {
        int m = p->len < k ? p->len : k;
        for (int i = 0; i < m; i++) s[i] = p->list[p->len <= k ? (u64)i : rnd() % p->len];
        k = m;
    }
    #pragma omp parallel for schedule(dynamic, 4)
    for (int e = 0; e < nc; e++) {
        const Word *w = &word[c[e].w]; long hits = 0;
        if (inside) {
            static _Thread_local Set seen; if (!seen.k) set_init(&seen, 19);
            set_clear(&seen);
            for (int x = 0; x < k; x++) {
                if (w->id) hits += set_add(&seen, s[x] + 1);
                for (int o = 0; o < w->nopt; o++) hits += set_add(&seen, act_on(w, o, s[x], 1) + 1);
            }
            c[e].est = hits * (double)p->n / (k ? k : 1);
        } else {
            for (int x = 0; x < k; x++) {
                int ok = w->id && inW(v, s[x]);
                for (int o = 0; o < w->nopt && !ok; o++) ok = inW(v, act_on(w, o, s[x], 0));
                hits += ok;
            }
            c[e].est = hits * (double)NREQ / k;
        }
    }
    free(s);
}

/* the size of W after each listed word, estimated on at most k states of p */
static void score(const View *v, int k, Cand *c, int nc)
{
    if (LETTERS) { score_letters(v, k, c, nc); return; }
    const Node *p = v->p; const u64 N = NREQ;
    int inside = p->kind == HEAD || (p->kind == BITS && p->n < N / 1000); u64 src = inside ? p->n : N - p->n;
    u64 *s = malloc(k * 8 + 8); CHECK(s);
    if (p->kind == BITS) k = sample(p->W, p->n, inside, k, s);
    else {
        int m = p->len < k ? p->len : k;
        for (int i = 0; i < m; i++) s[i] = p->list[p->len <= k ? (u64)i : rnd() % p->len];
        k = m;
    }
    #pragma omp parallel for schedule(dynamic, 4)
    for (int e = 0; e < nc; e++) {
        const Word *w = &word[c[e].w]; long hits = 0; int ke = k;
        if (inside) {                                           /* distinct new states that the options take into W */
            static _Thread_local Set seen; if (!seen.k) set_init(&seen, 19);
            set_clear(&seen);
            if ((long)ke * w->nopt > 1 << 16) ke = (1 << 16) / w->nopt > 0 ? (1 << 16) / w->nopt : 1;
            for (int x = 0; x < ke; x++) for (int o = 0; o < w->nopt; o++) {
                u64 t = act_on(w, o, s[x], 1);
                if (!inW(v, t) && set_add(&seen, t + 1)) hits++;
            }
        }
        else for (int x = 0; x < k; x++) for (int o = 0; o < w->nopt; o++) if (inW(v, act_on(w, o, s[x], 0))) {
            hits++; break;
        }
        c[e].est = p->n + (ke ? hits * (double)src / ke : 0);
    }
    free(s);
}

static u64 list_hash(const u64 *l, int n) { u64 h = 0; for (int i = 0; i < n; i++) h += mix(l[i] + 0x1234567); return h; }
/* the node that word w leads to from p, exact */
static Node child(const View *v, int w)
{
    const Node *p = v->p; const u64 N = NREQ; const Word *x = &word[w];
    Node q = {p->kind, 0, NULL, NULL, 0, 0, 0, 0, x->v, w, x->o, 0, {0}, {0}};
    if (p->kind == HEAD) {
        size_t cap = p->len + 64; q.list = malloc(cap * 8); CHECK(q.list);
        Table t = make_table(p->list, p->len); size_t slots = 1ul << t.bits, load = p->len;
        if (x->id) for (int i = 0; i < p->len; i++) q.list[q.len++] = p->list[i];
        else { free(t.k); t = make_table(NULL, 0); slots = 1ul << t.bits; load = 0; }
        for (int i = 0; i < p->len; i++) for (int o = 0; o < x->nopt; o++) {
            u64 s = act_on(x, o, p->list[i], 1), h = mix(s) >> (64 - t.bits);
            while (t.k[h] != ~0ull && t.k[h] != s) h = (h + 1) & (slots - 1);
            if (t.k[h] == s) continue;
            t.k[h] = s;
            if ((size_t)q.len == cap) { cap *= 2; q.list = realloc(q.list, cap * 8); CHECK(q.list); }
            q.list[q.len++] = s;
            if (++load * 2 > slots) { free(t.k); t = make_table(q.list, q.len); slots = 1ul << t.bits; }
        }
        free(t.k); q.n = q.len;
        if (q.len > headmax) {
            q.W = new_set(); memcpy(q.W, DCW, (size_t)NS[0] * NW[1] * 8);
            for (int i = 0; i < q.len; i++) {
                u64 s = q.list[i]; q.W[(s / NS[1]) * NW[1] + (s % NS[1] >> 6)] |= 1ull << (s % NS[1] & 63);
            }
            free(q.list); q.list = NULL; q.len = 0; q.kind = BITS; q.h = hash_set(q.W); CHECK(count(q.W) == q.n);
        } else q.h = list_hash(q.list, q.len);
    } else if (p->kind == BITS) {
        q.W = new_set(); grow(p->W, x, q.W); q.n = count(q.W);
        if (!LETTERS && N - q.n <= (u64)tailmax) {
            q.list = malloc((N - q.n + 1) * 8); CHECK(q.list);
            for (int a = 0; a < NS[0]; a++)
                for (int e = 0; e < NW[1]; e++) for (u64 y = ~q.W[(size_t)a * NW[1] + e]; y; y &= y - 1) {
                    int b = e * 64 + __builtin_ctzll(y);
                    if (b < NS[1]) q.list[q.len++] = (u64)a * NS[1] + b;
                }
            CHECK((u64)q.len == N - q.n); free(q.W); q.W = NULL; q.kind = TAIL; q.h = list_hash(q.list, q.len);
        } else q.h = hash_set(q.W);
    } else {
        q.list = malloc((p->len + 1) * 8ul); CHECK(q.list);
        for (int i = 0; i < p->len; i++) {
            int ok = 0;
            for (int o = 0; o < x->nopt && !ok; o++) ok = inW(v, act_on(x, o, p->list[i], 0));
            if (!ok) q.list[q.len++] = p->list[i];
        }
        q.n = N - q.len; q.h = list_hash(q.list, q.len);
    }
    return q;
}

enum { MAXREST = 2 };                                        /* shared turns that a free word may leave to cancel */
/* the shared part left after a letter is put before a node's suffix; its length */
static int rest(const Word *w, const Node *p, u8 *ra, u8 *rc)
{
    u8 ax[8], c[8]; int m = 0; ax[m] = w->ax[0]; c[m++] = w->c[0];
    for (int e = 0; e < p->rn; e++) { ax[m] = p->rax[e]; c[m++] = p->rc[e]; }
    return reduce(m, ax, c, ra, rc);
}

int main(int argc, char **argv)
{
    CHECK(argc >= 8);
    FILE *f = fopen(argv[1], "rb"); CHECK(f && fread(TW, 1, sizeof TW, f) == sizeof TW); fclose(f);
    int phase = atoi(argv[3]), wmid = atoi(argv[4]), wlist = atoi(argv[5]), maxmoves = atoi(argv[6]), anext = atoi(argv[7]);
    if (argc > 8) rng ^= (u64)atoll(argv[8]) * 0x9E3779B97F4A7C15ull;
    int maxlen = argc > 9 ? atoi(argv[9]) : 4, keep = argc > 10 ? atoi(argv[10]) : 600;
    double t0 = omp_get_wtime();
    CHECK(strlen(argv[2]) == 24 && phase >= 0 && phase < 4 && maxlen <= 5);
    int order[24], seen[24] = {0};
    for (int i = 0; i < 24; i++) {
        order[i] = argv[2][i] - 'a'; CHECK(order[i] >= 0 && order[i] < 24 && !seen[order[i]]++);
    }
    /* moves: outer part c and inner part p about one axis */
    for (int a = 0; a < 3; a++)
        for (int c = 0; c < 16; c++)
            for (int p = 0; p < 16; p++)
                for (int x = 0; x < 32; x++) M[a][c][p][x] = x < 24 ? TW[a][1][p][TW[a][0][c][x]] : x;
    for (int i = 0; i < 24; i++) freeof[i] = -1;
    for (int i = 6 * phase; i < 24; i++) { freeof[order[i]] = -2; }
    for (int x = 0; x < 24; x++) if (freeof[x] == -2) { labelof[NF] = x; freeof[x] = NF++; }
    else placed_mask |= 1u << x, placed_n++;
    int home[6]; for (int i = 0; i < 6; i++) home[i] = freeof[order[6 * phase + i]];
    PAR = LETTERS = !phase; init_states(home, phase == 3);                  /* phase 1 ends with every orbit even */
    /* menu */
    if (!phase) for (int a = 0; a < 3; a++) for (int c = 0; c < 16; c++) add_word(1, (u8[]){a}, (u8[]){c}, 0);
    else for (int m = 3; m <= maxlen; m++) {
        int seqs = 3; for (int i = 1; i < m; i++) seqs *= 2;
        #pragma omp parallel for schedule(dynamic, 1)
        for (int q = 0; q < seqs; q++) {
            u8 ax[6], c[6], rax[6], rc[6]; ax[0] = q % 3;
            for (int i = 1, z = q / 3; i < m; i++, z /= 2) ax[i] = (ax[i - 1] + 1 + z % 2) % 3;
            for (int z = 0; z < 1 << 4 * m; z++) {
                int nz = 0; for (int i = 0; i < m; i++) { c[i] = z >> 4 * i & 15; nz |= c[i]; }
                if (!nz || reduce(m, ax, c, rax, rc)) continue;
                add_word(m, ax, c, 1);                              /* later phases keep it even */
            }
        }
        printf("words up to %d moves: %d, actions %d  (%.0f s)\n", m, nw_, act.n, omp_get_wtime() - t0); fflush(stdout);
    }
    if (phase) prune(keep);
    for (int w = 0; w < nw_; w++) {
        u32 *o = malloc(word[w].nopt * 8ul); CHECK(o);
        for (int k = 0; k < word[w].nopt; k++) o[2 * k] = o[2 * k + 1] = word[w].opt[k];
        free(word[w].opt); word[w].opt = o;
    }
    long tot = 0; int maxopt = 0;
    for (int w = 0; w < nw_; w++) { tot += word[w].nopt; if (word[w].nopt > maxopt) maxopt = word[w].nopt; }
    printf("phase %d: %d free labels, %llu states, %d words, %ld options (max %d)  (%.0f s)\n", phase + 1, NF,
        (unsigned long long)NREQ, nw_, tot, maxopt, omp_get_wtime() - t0);
    fflush(stdout);
    CHECK(nw_ > 0);

    enum { MAXNODES = 1 << 20, BATCH = 64 };
    int batch = phase ? BATCH : 12;                              /* sets built at once: the first phase's are 48 MB each */
    int maxdelta = phase ? maxlen : 1;
    Node *node = calloc(MAXNODES, sizeof *node); CHECK(node); int nn = 1;
    node[0] = (Node){HEAD, 1, NULL, malloc(8), 1, 0, 0, -1, anext, -1, 0, 0, {0}, {0}};
    node[0].list[0] = (u64)goal_state[0] * NS[1] + goal_state[1];
    Cand **pool = calloc(maxmoves + 64, sizeof *pool);
    int *np = calloc(maxmoves + 64, sizeof(int)), *pc = calloc(maxmoves + 64, sizeof(int)); CHECK(pool && np && pc);
    Cand *all = malloc(nw_ * sizeof *all); CHECK(all);
    for (int moves = 0; moves <= maxmoves; moves++) {
        int lo = nn, found = 0;
        if (!moves) lo = 0;
        else if (np[moves]) {
            Cand *pm = pool[moves]; int n = np[moves];
            qsort(pm, n, sizeof(Cand), by_est);
            int lim[3] = {wlist, wmid, wlist}, kept[3][MAXREST + 1] = {{0}}, tried[3][MAXREST + 1] = {{0}};
            int tot[3] = {0, 0, 0};
            for (int i = 0; i < n; ) {
                Cand *b[BATCH]; Node q[BATCH]; int nc = 0;
                for (; i < n && nc < batch; i++) {
                    int kind = node[pm[i].parent].kind, r = 0;
                    if (!phase) { u8 a[8], c[8]; r = rest(&word[pm[i].w], &node[pm[i].parent], a, c); }
                    if (tried[kind][r] >= 2 * lim[kind] || kept[kind][r] >= lim[kind]) continue;
                    if (i && pm[i].parent == pm[i - 1].parent && pm[i].w == pm[i - 1].w) continue;
                    tried[kind][r]++; b[nc++] = &pm[i];
                }
                if (!nc) break;
                #pragma omp parallel for schedule(dynamic, 1)
                for (int k = 0; k < nc; k++) { View v = view(&node[b[k]->parent]); q[k] = child(&v, b[k]->w); free(v.t.k); }
                for (int k = 0; k < nc; k++) {
                    Node *z = &q[k], *p = &node[b[k]->parent]; Word *w = &word[b[k]->w];
                    if (!phase) {
                        u8 ra[8], rc[8]; int r = rest(w, p, ra, rc); CHECK(r <= MAXREST); z->rn = r; memcpy(z->rax, ra, r);
                        memcpy(z->rc, rc, r);
                    }
                    int dup = kept[z->kind][z->rn] >= lim[z->kind];
                    for (int e = lo; e < nn && !dup; e++)
                        dup = node[e].kind == z->kind && node[e].v == z->v && node[e].n == z->n && node[e].h == z->h &&
                            node[e].rn == z->rn && !memcmp(node[e].rax, z->rax, z->rn) && !memcmp(node[e].rc, z->rc, z->rn);
                    if (dup) { free(z->W); free(z->list); continue; }
                    CHECK(nn < MAXNODES); z->moves = moves; z->parent = b[k]->parent; kept[z->kind][z->rn]++;
                    tot[z->kind]++; node[nn++] = *z;
                }
            }
            free(pm); pool[moves] = NULL; np[moves] = 0;
            u64 best = 0, bc = 0;
            for (int k = lo; k < nn; k++) {
                if (node[k].n > best) best = node[k].n;
                if (!node[k].rn && node[k].n > bc) bc = node[k].n;
            }
            printf("%2d moves: %d+%d+%d nodes, best %llu of %llu, %llu left (%.2e); closed %.2e left  (%.0f s)\n", moves,
                tot[HEAD], tot[BITS], tot[TAIL], (unsigned long long)best, (unsigned long long)NREQ,
                (unsigned long long)(NREQ - best), 1 - (double)best / NREQ, 1 - (double)bc / NREQ, omp_get_wtime() - t0);
            fflush(stdout);
            for (int k = lo; k < nn && !found; k++) if (node[k].n == NREQ && !node[k].rn) {
                found = 1; printf("universal: %d moves; words in order (axis outer, ...):", moves);
                for (int x = k; node[x].parent >= 0; x = node[x].parent) {
                    Word *w = &word[node[x].w]; printf(" (");
                    for (int e = 0; e < w->m; e++) printf("%d %d%s", w->ax[e], w->c[e], e + 1 < w->m ? ", " : ")");
                }
                printf("\n"); fflush(stdout);
            }
        }
        if (found) break;
        for (int x = lo; x < nn; x++) {
            Node *p = &node[x]; View v = view(p); int used[16] = {0}, m = 0, na = 0;
            for (int w = 0; w < nw_; w++) {
                /* a letter about the axis of the next one would merge with it */
                if (!phase) { u8 a[8], c[8]; if (word[w].o == p->v || rest(&word[w], p, a, c) > MAXREST) continue; }
                int l = moves + word[w].cost - (word[w].o == p->v);
                all[na++] = (Cand){x, w, l, 0};
            }
            score(&v, p->kind == BITS ? 256 : 512, all, na);
            qsort(all, na, sizeof *all, by_est);
            for (int w = 0; w < na && m < 400; w++) { int c = all[w].moves - moves; if (used[c]++ < 48) all[m++] = all[w]; }
            score(&v, p->kind == BITS ? 8192 : 20000, all, m);
            free(v.t.k);
            qsort(all, m, sizeof *all, by_est);
            memset(used, 0, sizeof used);
            for (int w = 0; w < m; w++) {
                int c = all[w].moves - moves, l = all[w].moves;
                if (used[c]++ >= (phase ? 8 : 24) || l > maxmoves || (phase && all[w].est <= p->n)) continue;
                if (np[l] == pc[l]) {
                    pc[l] = pc[l] ? 2 * pc[l] : 256; pool[l] = realloc(pool[l], pc[l] * sizeof(Cand)); CHECK(pool[l]);
                }
                pool[l][np[l]++] = all[w];
            }
        }
        for (int k = 0; k < nn; k++) if (node[k].moves < moves + 1 - maxdelta) {
            free(node[k].W); free(node[k].list); node[k].W = NULL; node[k].list = NULL;
        }
    }
    return 0;
}
