/* The inner loops of phases.py. The states of a phase form a na x nb table (rows: states of the first orbit, columns:
 * of the second), and a set of states is a table of bytes, 1 for the states in it.
 * gcc -O3 -march=native -fopenmp -shared -fPIC -o kernel.so kernel.c */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Several threads may mark the same byte. It only changes from 0 to 1, and
 * the OpenMP barrier precedes any use of the completed table. */
static inline void mark(uint8_t *cell) {
    if (!__atomic_load_n(cell, __ATOMIC_RELAXED)) __atomic_store_n(cell, 1, __ATOMIC_RELAXED);
}

/* ---------------------------------------------------------------- growth */
/* mark in out the states that some option takes to a state marked in W; option k takes state (a, b) to
 * (ta[k*na+a], tb[k*nb+b]) */
void preimages(const uint8_t *W, uint8_t *out, const int32_t *ta, const int32_t *tb, long nopt, long na, long nb)
{
    enum { B = 1 << 14 }; const long blocks = (nb + B - 1) / B;
    #pragma omp parallel for collapse(2) schedule(dynamic, 16)
    for (long a = 0; a < na; a++) for (long z = 0; z < blocks; z++) {
        const long lo = z * B, hi = lo + B < nb ? lo + B : nb; uint8_t *o = out + a * nb; long left = 0;
        for (long b = lo; b < hi; b++) left += !o[b];
        long k = 0;
        for (; k < nopt && left > (hi - lo) / 4; k++) {
            const uint8_t *row = W + (long)ta[k * na + a] * nb; const int32_t *t = tb + k * nb;
            for (long b = lo; b < hi; b++) if (!o[b] && row[t[b]]) { o[b] = 1; left--; }
        }
        if (!left || k == nopt) continue;
        int32_t some[B / 4 + 1]; left = 0;                             /* few are left: a list of them */
        for (long b = lo; b < hi; b++) if (!o[b]) some[left++] = b;
        for (; k < nopt && left; k++) {
            const uint8_t *row = W + (long)ta[k * na + a] * nb; const int32_t *t = tb + k * nb; long m = 0;
            for (long e = 0; e < left; e++) {
                const int32_t b = some[e]; const uint8_t in = row[t[b]]; o[b] = in; some[m] = b; m += !in;
            }
            left = m;
        }
    }
}
/* the same from the other side, for a small set: mark the images of the n listed states; the tables are those of the
 * inverse options */
void images(const uint32_t *list, long n, uint8_t *out, const int32_t *ta, const int32_t *tb, long nopt,
            long na, long nb)
{
    #pragma omp parallel for schedule(dynamic, 4)
    for (long k = 0; k < nopt; k++) for (long i = 0; i < n; i++) {
        mark(&out[(long)ta[k * na + list[i] / nb] * nb + tb[k * nb + list[i] % nb]]);
    }
}

/* ---------------------------------------------------------------- handover */
/* The parts of a state are sets of 24 labels, those with given numbers of labels in some regions. They are numbered back
 * by two small tables: the set m is order[base[m >> 12] + rank[m & 4095]], where rank counts the lower halves that
 * have the same number of labels in every region, those that go with the same upper halves. */
typedef struct { const int64_t *set; long n; int32_t base[4096], rank[4096], *order; } Part;
static int by_half(const void *a, const void *b) {
    const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b; return (x > y) - (x < y);
}
static Part *part_of(const int64_t *set, long n) {
    Part *p = calloc(1, sizeof *p); uint64_t *s = malloc(n * sizeof *s); p->set = set; p->n = n; p->order = malloc(n * sizeof *p->order);
    for (long i = 0; i < n; i++) s[i] = (uint64_t)set[i] << 32 | i;                                   /* by set */
    qsort(s, n, sizeof *s, by_half);
    for (long i = 0, first = 0; i < n; i++) {
        const uint32_t m = s[i] >> 32; if (!i || m >> 12 != s[i - 1] >> 44) p->base[m >> 12] = first = i;
        p->rank[m & 4095] = i - first; p->order[i] = (uint32_t)s[i];
    }
    for (long i = 0; i < n; i++) if (p->order[p->base[set[i] >> 12] + p->rank[set[i] & 4095]] != i) abort();
    free(s); return p;
}
/* A state is also a set of labels, up to 48 bits: sa[a] | sb[b] << shift. */
typedef struct { const int64_t *sa, *sb; long na, nb, shift, size; const Part *a, *b; } Phase;
static Phase phase_of(const int64_t *sa, const int64_t *sb, long na, long nb, long shift) {
    return (Phase){sa, sb, na, nb, shift, shift + 24, part_of(sa, na), part_of(sb, nb)};
}
static void done_with(Phase *p) { free(p->a->order); free((void *)p->a); free(p->b->order); free((void *)p->b); }
static inline int32_t place_in(const Part *p, uint32_t m) { return p->base[m >> 12] + p->rank[m & 4095]; }
static inline uint64_t labels(const Phase *p, uint32_t s) {
    return (uint64_t)p->sa[s / p->nb] | (uint64_t)p->sb[s % p->nb] << p->shift;
}
static inline uint32_t number(const Phase *p, uint64_t m) {
    return (uint32_t)(p->shift ? p->a->order[place_in(p->a, m & 0xffffff)] : 0) * p->nb + p->b->order[place_in(p->b, m >> p->shift)];
}
/* the image of a set of labels under a permutation, and the set that it takes to m */
static inline uint64_t image(const uint8_t *p, uint64_t m) {
    uint64_t r = 0;
    for (; m; m &= m - 1) r |= 1ull << p[__builtin_ctzll(m)];
    return r;
}
/* The images of one set under many permutations, 16 at a time. col holds, for each 16 permutations, a row
 * for every label x: the bits of its images, in the first or the second part of a state. */
enum { AT_ONCE = 16 };
static uint32_t *columns(const Phase *p, const uint8_t *perm, long stride, long size, long n, uint32_t *col) {
    const long room = (n + AT_ONCE - 1) / AT_ONCE * AT_ONCE; if (!col) col = malloc((size * room + 1) * sizeof *col);
    for (long x = 0; x < size; x++) for (long k = 0; k < room; k++)
        col[k / AT_ONCE * AT_ONCE * size + x * AT_ONCE + k % AT_ONCE] = 1u << (perm[(k < n ? k : n - 1) * stride + x] - (x < p->shift ? 0 : p->shift));
    return col;
}
/* the images of m under the permutations k to k + 15: the places of the two parts */
static inline void places(const Phase *p, const uint32_t *col, long k, uint64_t m, int32_t *a, int32_t *b) {
    const uint32_t *row = col + k * p->size; uint32_t lo[AT_ONCE] = {0}, hi[AT_ONCE] = {0};
    const uint64_t first = m & ((1ull << p->shift) - 1);
    for (uint64_t y = first; y; y &= y - 1) {
        const uint32_t *c = row + __builtin_ctzll(y) * AT_ONCE; for (int e = 0; e < AT_ONCE; e++) lo[e] |= c[e];
    }
    for (uint64_t y = m ^ first; y; y &= y - 1) {
        const uint32_t *c = row + __builtin_ctzll(y) * AT_ONCE; for (int e = 0; e < AT_ONCE; e++) hi[e] |= c[e];
    }
    for (int e = 0; e < AT_ONCE; e++) a[e] = place_in(p->a, lo[e]);
    for (int e = 0; e < AT_ONCE; e++) b[e] = place_in(p->b, hi[e]);
}
static inline void numbers(const Phase *p, const uint32_t *col, long k, uint64_t m, uint32_t *out) {
    int32_t a[AT_ONCE], b[AT_ONCE]; places(p, col, k, m, a, b);
    for (int e = 0; e < AT_ONCE; e++) out[e] = (uint32_t)p->a->order[a[e]] * p->nb + p->b->order[b[e]];
}
/* T[e][m] = the image under p of the labels that the bits of m, byte e of a set of 24 labels from label `at` on, name */
static void images_of_bytes(const uint8_t *p, long at, uint32_t T[3][256]) {
    for (int e = 0; e < 3; e++) {
        T[e][0] = 0;
        for (int b = 0; b < 8; b++) for (int y = 0; y < 1 << b; y++) T[e][y | 1 << b] = T[e][y] | 1u << (p[at + 8 * e + b] - at);
    }
}
/* t[i] = the place of the image under p of the set in place i, 24 labels from label `at` on */
static void image_table(const uint8_t *p, long at, const Part *q, int32_t *t) {
    uint32_t T[3][256]; images_of_bytes(p, at, T);
    for (long i = 0; i < q->n; i++) {
        const int64_t m = q->set[q->order[i]]; t[i] = place_in(q, T[0][m & 255] | T[1][m >> 8 & 255] | T[2][m >> 16 & 255]);
    }
}
static void invert(const uint8_t *p, uint8_t *q, long size) { for (long x = 0; x < size; x++) q[p[x]] = x; }
static uint32_t next(uint64_t *r) { *r ^= *r << 13; *r ^= *r >> 7; *r ^= *r << 17; return *r >> 32; }

/* a state before the last two words, one way r0 to complete it, and the states of Q, numbered as they are after r0,
 * that no way brings into V */
typedef struct { uint32_t s; int n; uint8_t r0[48]; uint32_t *miss; } Near;
/* a state that an option of the last word completes */
typedef struct { uint64_t set; int32_t option; } Done;
static int by_set(const void *a, const void *b) {
    const Done *x = a, *y = b; return x->set != y->set ? (x->set > y->set) - (x->set < y->set) : x->option - y->option;
}
static int by_number(const void *a, const void *b) {
    const uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b; return (x > y) - (x < y);
}
/* a table of the states that the last word completes: place[h] is 1 + the number of a state, 0 for none */
static inline uint64_t mixed(uint64_t x) { x *= 0x9E3779B97F4A7C15ull; return x ^ x >> 32; }
static long find(const uint64_t *key, const int32_t *place, uint64_t mask, uint64_t set) {
    for (uint64_t h = mixed(set) & mask; place[h]; h = (h + 1) & mask)
        if (key[place[h] - 1] == set) return place[h] - 1;
    return -1;
}

/* 64 rows of 512 bits, turned over in eight blocks of 64 x 64: bit r of lane l of a[b] was bit b of lane l of a[r] */
typedef uint64_t Row __attribute__((vector_size(64)));
static void turn_over(Row *a)
{
    uint64_t m = 0xffffffffull;
    for (int j = 32; j; j >>= 1, m ^= m << j) for (int k = 0; k < 64; k = (k + j + 1) & ~j) {
        const Row t = ((a[k] >> j) ^ a[k + j]) & m; a[k] ^= t << j; a[k + j] ^= t;
    }
}
/* to[64 r] = lane r of from[0], from[64], ..., from[448] */
static inline void turn_lanes(const Row *from, Row *to)
{
    typedef int64_t Lanes __attribute__((vector_size(64))); Row x[8], y[8];
    const Lanes lo1 = {0, 8, 2, 10, 4, 12, 6, 14}, hi1 = {1, 9, 3, 11, 5, 13, 7, 15};
    const Lanes lo2 = {0, 1, 8, 9, 4, 5, 12, 13}, hi2 = {2, 3, 10, 11, 6, 7, 14, 15};
    const Lanes lo4 = {0, 1, 2, 3, 8, 9, 10, 11}, hi4 = {4, 5, 6, 7, 12, 13, 14, 15};
    for (int i = 0; i < 8; i += 2) {
        const Row a = from[64 * i], b = from[64 * i + 64]; x[i] = __builtin_shuffle(a, b, lo1); x[i + 1] = __builtin_shuffle(a, b, hi1);
    }
    for (int i = 0; i < 8; i++) if (!(i & 2)) {
        y[i] = __builtin_shuffle(x[i], x[i + 2], lo2); y[i + 2] = __builtin_shuffle(x[i], x[i + 2], hi2);
    }
    for (int i = 0; i < 4; i++) {
        to[64 * i] = __builtin_shuffle(y[i], y[i + 4], lo4); to[64 * i + 256] = __builtin_shuffle(y[i], y[i + 4], hi4);
    }
}
/* the first way from k on that takes the state t into V, ng when none does; V: one bit for each state, rows of vb bytes,
 * both parts in the order of their places */
static long first_way(const Phase *q, const uint8_t *V, long vb, const uint32_t *col, long ng, long k, uint64_t t)
{
    for (long at = k / AT_ONCE * AT_ONCE; at < ng; at += AT_ONCE) {
        int32_t a[AT_ONCE], b[AT_ONCE]; uint32_t in = 0; places(q, col, at, t, a, b);
        for (int e = 0; e < AT_ONCE; e++) in |= (uint32_t)(V[a[e] * vb + (b[e] >> 3)] >> (b[e] & 7) & 1) << e;
        if (at < k) in &= ~0u << (k - at);
        if (in) return at + __builtin_ctz(in) < ng ? at + __builtin_ctz(in) : ng;
    }
    return ng;
}
/* the states of Q outside V (out, nout of them) that none of the ng permutations g takes into V; g[0] is the identity.
 * Returns their number, -1 when more than most; list holds them, sorted. T: V turned over, rows of tw blocks of 512
 * bits. col, space: room for the columns of g and for the tables. */
enum { TABLES = 256, FEW = 200 };
static long escape(const Phase *q, const uint8_t *V, long vb, const Row *T, long tw, Row *space, const uint32_t *out,
    long nout, const uint8_t (*g)[48], long ng, long size, long most, uint32_t *list, uint32_t *col, uint64_t *r)
{
    const long na = q->na, nb = q->nb; int fail = 0; long n = 0; columns(q, g[0], 48, size, ng, col);
    /* a sample first: hopeless ones are left early */
    for (int i = 0; i < 400 && fail < 5; i++) fail += first_way(q, V, vb, col, ng, 1, labels(q, out[next(r) % nout])) == ng;
    if (fail >= 5 && nout / 100 > most) return -1;
    /* then a longer one: out when it shows more than some four times `most` */
    const long tests = fail || nout / 4000 > most / 8 ? 3 * nout / (4 * most) : 0;
    for (long i = fail = 0; i < tests && i < 40000 && fail < 6; i++)
        fail += first_way(q, V, vb, col, ng, 1, labels(q, out[next(r) % nout])) == ng;
    if (fail >= 6) return -1;
    if (na == 1) {
        for (long i = 0; i < nout && n <= most; i++) if (first_way(q, V, vb, col, ng, 1, labels(q, out[i])) == ng) list[n++] = out[i];
        return n > most ? -1 : n;
    }
    /* By whole tables of bits: a state (a, b) stays when V does not hold (ta[a], tb[b]) for a way. 512 columns b at a time,
     * so that everything stays in the cache, until few states are left; these look for a way one by one. */
    Row *table = space, *alive = space + tw * 512; int32_t *ta = (int32_t *)(alive + na), *tb = ta + TABLES * na; long made = 0;
    for (long first = 0; first < nb; first += 512) {
        const long cols = nb - first < 512 ? nb - first : 512; long k = 0, left = 0;
        for (long a = 0; a < na; a++) alive[a] = (Row){0} - 1;
        for (; k < ng && k < TABLES; k++) {
            if (k == made) {
                image_table(g[k], 0, q->a, ta + k * na); image_table(g[k], q->shift, q->b, tb + k * nb); made++;
            }
            /* table[c]: row c of V, its columns moved by the way */
            for (long w = 0; w < tw; w++) {
                Row t[512];
                for (long y = 0; y < 512; y++) t[y] = y < cols ? T[tb[k * nb + first + y] * tw + w] : (Row){0};
                for (long y = 0; y < 512; y += 64) turn_over(t + y);
                for (long b = 0; b < 64; b++) turn_lanes(t + b, table + w * 512 + b);
            }
            for (long a = 0; a < na; a++) alive[a] &= ~table[ta[k * na + a]];
            if (k % 4 == 3) {
                left = 0; for (long a = 0; a < na; a++) for (int l = 0; l < 8; l++) left += __builtin_popcountll(alive[a][l]);
                if (left < na * 512 / FEW) { k++; break; }
            }
        }
        for (long a = 0; a < na; a++) for (long l = 0; l < 8; l++) for (uint64_t y = alive[a][l]; y; y &= y - 1) {
            const long b = l * 64 + __builtin_ctzll(y); if (b >= cols) continue;
            const uint32_t s = (uint32_t)q->a->order[a] * nb + q->b->order[first + b];
            if (first_way(q, V, vb, col, ng, k, labels(q, s)) == ng) { if (n == most) return -1; list[n++] = s; }
        }
    }
    qsort(list, n, sizeof *list, by_number); return n;
}

/* Is a state s good, whose links are given: options a of A (rows of size labels) that take it to near states i? It is
 * when no state of Q is on the lists of all of them. link[best] has the shortest list; alive: space for it. */
typedef struct { uint32_t near; int32_t option; } Link;
static long common(const Phase *Q, const Near *z, const uint8_t *A, long size, const Link *link, long nl, long best,
    uint64_t *alive, long left)
{
    uint8_t p[48], back[48];
    /* the states on the shortest list, as they are before the option and r0 */
    if (left < 0) {
        const Near *z0 = &z[link[best].near]; const uint8_t *o = A + (long)link[best].option * size;
        for (long e = 0; e < size; e++) p[e] = z0->r0[o[e]];
        invert(p, back, size); left = z0->n;
        for (long e = 0; e < left; e++) alive[e] = image(back, labels(Q, z0->miss[e]));
    }
    for (long l = 0; l < nl && left; l++) if (l != best) {
        const Near *y = &z[link[l].near]; const uint8_t *o = A + (long)link[l].option * size; long m = 0;
        for (long e = 0; e < size; e++) p[e] = y->r0[o[e]];
        if (y->n) for (long e = 0; e < left; e++) {
            const uint32_t t = number(Q, image(p, alive[e]));
            if (bsearch(&t, y->miss, y->n, sizeof t, by_number)) alive[m++] = alive[e];
        }
        left = m;
    }
    return left;
}
/* ---------------------------------------------------------------- the three steps of a handover */
/* the states that the last word C completes: d, sorted by state, and first[x] the first option of the x-th state */
typedef struct { Done *d; long *first, nx; uint64_t *key, mask; int32_t *place; } Last;
static Last completed(const uint8_t *C, long nC, long size, int64_t goal)
{
    Last l = {malloc((nC + 1) * sizeof(Done)), malloc((nC + 1) * sizeof(long)), 0, NULL, 1, NULL}; uint8_t back[48];
    for (long c = 0; c < nC; c++) { invert(C + c * size, back, size); l.d[c] = (Done){image(back, goal), c}; }
    qsort(l.d, nC, sizeof *l.d, by_set);
    for (long c = 0; c < nC; c++) if (!c || l.d[c].set != l.d[c - 1].set) l.first[l.nx++] = c;
    l.first[l.nx] = nC; while (l.mask < 4 * l.nx) l.mask *= 2;
    l.key = malloc((l.nx + 1) * sizeof *l.key); l.place = calloc(l.mask, sizeof *l.place); l.mask--;
    for (long x = 0; x < l.nx; x++) {
        l.key[x] = l.d[l.first[x]].set; uint64_t h = mixed(l.key[x]) & l.mask;
        while (l.place[h]) h = (h + 1) & l.mask;
        l.place[h] = x + 1;
    }
    return l;
}
static void drop(Last *l) { free(l->d); free(l->first); free(l->key); free(l->place); }
#define PHASE(x) const int64_t *x##sa, const int64_t *x##sb, long x##na, long x##nb, long x##shift
/* w[s]: the number of ways of every state s of P through an option of B and one of C to the goal, up to 65535 */
void count_ways(const uint8_t *B, long nB, const uint8_t *C, long nC, long size, int64_t goal, PHASE(p), uint16_t *w)
{
    Phase P = phase_of(psa, psb, pna, pnb, pshift); Last l = completed(C, nC, size, goal);
    #pragma omp parallel for schedule(dynamic, 16)
    for (long b = 0; b < nB; b++) {
        uint8_t back[48]; invert(B + b * size, back, size);
        for (long x = 0; x < l.nx; x++) {
            uint16_t *e = &w[number(&P, image(back, l.d[l.first[x]].set))]; const long more = l.first[x + 1] - l.first[x];
            uint16_t old = __atomic_load_n(e, __ATOMIC_RELAXED), new_;
            do new_ = old + more > 65535 ? 65535 : old + more;
            while (!__atomic_compare_exchange_n(e, &old, new_, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
        }
    }
    drop(&l); done_with(&P);
}
/* The near states that were looked at: those that are used, in the order of their numbers. */
typedef struct { Near *z; long n; } Table;
static int by_state(const void *a, const void *b) {
    const uint32_t x = ((const Near *)a)->s, y = ((const Near *)b)->s; return (x > y) - (x < y);
}
/* Look at the n listed states before B: which states of Q does every way (at most `ways` of them, at random) bring
 * outside V? Those that miss at most `most` states of Q are put into the table, which is made when it is NULL. */
Table *look(const uint8_t *B, long nB, const uint8_t *C, long nC, long size, int64_t goal, PHASE(p), PHASE(q),
            const uint8_t *V, const uint32_t *state, long n, long ways, long most, Table *table)
{
    Phase P = phase_of(psa, psb, pna, pnb, pshift), Q = phase_of(qsa, qsb, qna, qnb, qshift);
    const long NQ = qna * qnb, vb = (qnb + 7) / 8; long nout = 0; Last last = completed(C, nC, size, goal);
    const Done *d = last.d; const long *first = last.first; const uint64_t *key = last.key, mask = last.mask;
    const int32_t *place = last.place; Near *z = malloc((n + 1) * sizeof *z); for (long i = 0; i < n; i++) z[i].s = state[i];
    /* V as bits, in the order of the places, the same turned over, and the states outside V */
    uint8_t *bits = calloc(qna, vb);
    for (long a = 0; a < qna; a++) for (long b = 0; b < qnb; b++) {
        if (V[Q.a->order[a] * qnb + Q.b->order[b]]) bits[a * vb + (b >> 3)] |= 1 << (b & 7); else nout++;
    }
    const long tw = (qna + 511) / 512; Row *T = aligned_alloc(64, (qnb + 1) * tw * sizeof *T);
    memset(T, 0, (qnb + 1) * tw * sizeof *T);
    for (long a = 0; a < qna; a++) for (long b = 0; b < qnb; b++)
        if (bits[a * vb + (b >> 3)] >> (b & 7) & 1) ((uint64_t *)&T[b * tw])[a >> 6] |= 1ull << (a & 63);
    uint32_t *out = malloc((nout + 1) * sizeof *out); nout = 0;
    for (long s = 0; s < NQ; s++) if (!V[s]) out[nout++] = s;
    #pragma omp parallel
    {
        uint8_t (*g)[48] = malloc((ways + 1) * sizeof *g), back[48]; long (*hit)[3] = malloc((nB + 1) * sizeof *hit);
        uint32_t *list = malloc(((nout < most ? nout : most) + 2) * sizeof *list);
        uint32_t *col = malloc((size * (ways + AT_ONCE) + 1) * sizeof *col);
        Row *space = aligned_alloc(64, (tw * 512 + qna + 1 + TABLES * (qna + qnb) / 16) * sizeof *space);
        #pragma omp for schedule(dynamic, 1)
        for (long i = 0; i < n; i++) {
            uint64_t r = 88172645463325252ull ^ (z[i].s * 0x9E3779B97F4A7C15ull); const uint64_t s = labels(&P, z[i].s);
            long total = 0, nh = 0, ng = 0, at = 0;
            for (long b = 0; b < nB; b++) {
                const long f = find(key, place, mask, image(B + b * size, s));
                if (f >= 0) {
                    hit[nh][0] = b; hit[nh][1] = first[f]; hit[nh++][2] = total; total += first[f + 1] - first[f];
                }
            }
            /* its ways, an option of B and then one of C: all, or a random one of every m-th part */
            for (long e = 0, m = total < ways ? total : ways; e < m; e++) {
                const long y = total == m ? e : (e * total + (long)(next(&r) / 4294967296. * total)) / m;
                while (at + 1 < nh && hit[at + 1][2] <= y) at++;
                const uint8_t *b = B + hit[at][0] * size, *o = C + (long)d[hit[at][1] + y - hit[at][2]].option * size;
                for (long h = 0; h < size; h++) g[ng][h] = o[b[h]];
                ng++;
            }
            /* in random order, and then as permutations that follow r0 */
            for (long e = ng - 1; e > 0; e--) {
                const long h = next(&r) % (e + 1); uint8_t t[48]; memcpy(t, g[e], 48); memcpy(g[e], g[h], 48);
                memcpy(g[h], t, 48);
            }
            z[i].n = -1; z[i].miss = NULL; if (!ng) continue;
            memcpy(z[i].r0, g[0], 48); invert(g[0], back, size);
            for (long e = 0; e < ng; e++) {
                uint8_t h[48];
                for (long y = 0; y < size; y++) h[y] = g[e][back[y]];
                memcpy(g[e], h, 48);
            }
            const uint8_t (*all)[48] = (const uint8_t (*)[48])g;
            z[i].n = nout ? escape(&Q, bits, vb, T, tw, space, out, nout, all, ng, size, most, list, col, &r) : 0;
            if (z[i].n > 0) {
                z[i].miss = malloc(z[i].n * sizeof *list); memcpy(z[i].miss, list, z[i].n * sizeof *list);
            }
        }
        free(g); free(hit); free(list); free(col); free(space);
    }
    free(bits); free(out); free(T); drop(&last); done_with(&P); done_with(&Q);
    if (!table) table = calloc(1, sizeof *table);
    table->z = realloc(table->z, (table->n + n + 1) * sizeof *z);
    for (long i = 0; i < n; i++) if (z[i].n >= 0) table->z[table->n++] = z[i];
    free(z); qsort(table->z, table->n, sizeof *z, by_state); return table;
}
/* used[s]: 2 for the states s of the table that miss nothing, 1 for its other ones */
void in_table(const Table *t, uint8_t *used) { for (long i = 0; i < t->n; i++) used[t->z[i].s] = 1 + !t->z[i].n; }
void forget(Table *t) { for (long i = 0; i < t->n; i++) free(t->z[i].miss); free(t->z); free(t); }
/* good[s] = 1 for the states s of P that an option of A, and then a way of a near state of the table, take to P's goal
 * together with EVERY state of Q into V: s is good when A takes it to a near state that misses nothing, or when no state
 * of Q is on the lists of all the near states that A takes it to. near: as in_table gives it. info: their
 * number, those that miss nothing, the states missed in all, the states in reach of A. */
void combine(const uint8_t *A, long nA, long size, PHASE(p), PHASE(q), const Table *table, long most,
             const uint8_t *near, uint8_t *good, int64_t *info)
{
    Phase P = phase_of(psa, psb, pna, pnb, pshift), Q = phase_of(qsa, qsb, qna, qnb, qshift);
    const long N = pna * pnb, n = table->n; const Near *z = table->z; info[0] = n; info[1] = info[2] = 0;
    uint32_t *num = malloc((n + 1) * sizeof *num);
    for (long i = 0; i < n; i++) { num[i] = z[i].s; info[1] += !z[i].n; info[2] += z[i].n; }
    uint8_t (*ia)[48] = malloc(nA * sizeof *ia), *reach = calloc(N, 1);
    for (long a = 0; a < nA; a++) invert(A + a * size, ia[a], size);
    uint32_t *back = columns(&P, ia[0], 48, size, nA, NULL), *col = columns(&P, A, size, size, nA, NULL);
    #pragma omp parallel for schedule(dynamic, 4)
    for (long i = 0; i < n; i++) {
        const uint64_t s = labels(&P, z[i].s);
        for (long a = 0; a < nA; a += AT_ONCE) {
            uint32_t y[AT_ONCE]; numbers(&P, back, a, s, y);
            for (int e = 0; e < AT_ONCE; e++) {
                mark(&reach[y[e]]);
                if (!z[i].n) mark(&good[y[e]]);
            }
        }
    }
    long total = 0; for (long y = 0; y < N; y++) total += reach[y];
    /* few links: collected from the near states, for one part of the states after another */
    if (n * nA < 40 * N) {
        const long part = N / 8 + 1; uint32_t *begin = malloc((part + 2) * sizeof *begin);
        for (long lo = 0; lo < N; lo += part) {
            const long hi = lo + part < N ? lo + part : N; memset(begin, 0, (part + 2) * sizeof *begin);
            Link *link = NULL;
            for (int pass = 0; pass < 2; pass++) {                      /* count them, then put them in their places */
                #pragma omp parallel for schedule(dynamic, 16)
                for (long i = 0; i < n; i++) if (z[i].n) {
                    const uint64_t s = labels(&P, z[i].s);
                    uint32_t at[AT_ONCE];
                    for (long a = 0; a < nA; a++) {
                        if (a % AT_ONCE == 0) numbers(&P, back, a, s, at);
                        const long y = at[a % AT_ONCE]; if (y < lo || y >= hi || good[y]) continue;
                        if (!pass) { __atomic_add_fetch(&begin[y - lo + 2], 1, __ATOMIC_RELAXED); continue; }
                        link[__atomic_fetch_add(&begin[y - lo + 1], 1, __ATOMIC_RELAXED)] = (Link){i, a};
                    }
                }
                if (!pass) {
                    for (long y = 0; y < part; y++) begin[y + 2] += begin[y + 1];
                    link = malloc((begin[part + 1] + 1l) * sizeof *link);
                }
            }
            #pragma omp parallel
            {
                uint64_t *alive = malloc((most + 1) * sizeof *alive);
                #pragma omp for schedule(dynamic, 256)
                for (long y = lo; y < hi; y++) {
                    const Link *l = link + begin[y - lo]; const long nl = begin[y - lo + 1] - begin[y - lo];
                    long best = 0;
                    if (!nl) continue;
                    for (long e = 1; e < nl; e++) if (z[l[e].near].n < z[l[best].near].n) best = e;
                    good[y] = !common(&Q, z, A, size, l, nl, best, alive, -1);
                }
                free(alive);
            }
            free(link);
        }
        free(begin);
    } else
    /* many links: every state looks for as many as it needs */
    #pragma omp parallel
    {
        uint64_t *alive = malloc((most + 1) * sizeof *alive);
        #pragma omp for schedule(dynamic, 64)
        for (long y = 0; y < N; y++) if (reach[y] && !good[y]) {
            const uint64_t s = labels(&P, y); const long start = (y * 2654435761u) % nA;
            long left = -1, best = 0, nl = 0, have = -1; Link link[16]; uint32_t at[AT_ONCE];
            for (long k = 0; k < nA && left; k++) {
                const long a = (start + k) % nA;
                if (a / AT_ONCE != have) numbers(&P, col, (have = a / AT_ONCE) * AT_ONCE, s, at);
                const uint32_t t = at[a % AT_ONCE];
                if (near[t]) {
                    link[nl] = (Link){(uint32_t *)bsearch(&t, num, n, sizeof t, by_number) - num, a};
                    if (left < 0 && z[link[nl].near].n < z[link[best].near].n) best = nl;
                    nl++;
                }
                if (nl == 16 || (nl && k == nA - 1)) {
                    left = common(&Q, z, A, size, link, nl, left < 0 ? best : -1, alive, left); nl = 0;
                }
            }
            good[y] = !left;
        }
        free(alive);
    }
    info[3] = total; free(back); free(col); free(ia); free(reach); free(num); done_with(&P); done_with(&Q);
}
static int by_ways(const void *a, const void *b) {               /* the most ways first; the state in the low half */
    const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b; return (x < y) - (x > y);
}
/* want[t] = 1 for near states t that the listed states can reach by an option of the word `one` and then one of A: for
 * each of them the `most` with the most ways w[t] among those not seen before */
void reached(const uint32_t *state, long n, const uint8_t *one, long n1, const uint8_t *A, long nA, long size, PHASE(p),
             const uint16_t *w, const uint8_t *seen, long most, uint8_t *want)
{
    Phase P = phase_of(psa, psb, pna, pnb, pshift); uint32_t *col = columns(&P, A, size, size, nA, NULL);
    #pragma omp parallel
    {
        uint32_t *s1 = malloc((n1 + 1) * sizeof *s1); uint64_t *t = malloc((n1 * nA + 1) * sizeof *t);
        #pragma omp for schedule(dynamic, 1)
        for (long i = 0; i < n; i++) {
            const uint64_t s = labels(&P, state[i]); long k = 0, m = 0;
            for (long e = 0; e < n1; e++) s1[e] = number(&P, image(one + e * size, s));
            qsort(s1, n1, sizeof *s1, by_number);
            for (long e = 0; e < n1; e++) if (!e || s1[e] != s1[e - 1]) {
                const uint64_t x = labels(&P, s1[e]);
                for (long a = 0; a < nA; a += AT_ONCE) {
                    uint32_t y[AT_ONCE]; numbers(&P, col, a, x, y);
                    for (int f = 0; f < AT_ONCE && a + f < nA; f++) if (w[y[f]] && !seen[y[f]]) t[k++] = (uint64_t)w[y[f]] << 32 | y[f];
                }
            }
            qsort(t, k, sizeof *t, by_ways);
            for (long e = 0; e < k && m < most; e++) if (!e || t[e] != t[e - 1]) { mark(&want[(uint32_t)t[e]]); m++; }
        }
        free(s1); free(t);
    }
    free(col); done_with(&P);
}
/* The same for the n listed states and two words, `one` and then A: solved[i] = 1 when no state of Q is on the lists of
 * all the near states that these two words take state i to. The choice at the word `one`, too, may then depend on the
 * state of Q. */
void combine_two(const uint32_t *state, long n, const uint8_t *one, long n1, const uint8_t *A, long nA, long size, PHASE(p),
                 PHASE(q), const Table *table, long most, const uint8_t *near, uint8_t *solved)
{
    Phase P = phase_of(psa, psb, pna, pnb, pshift), Q = phase_of(qsa, qsb, qna, qnb, qshift);
    const Near *z = table->z; uint32_t *num = malloc((table->n + 1) * sizeof *num);
    for (long i = 0; i < table->n; i++) num[i] = z[i].s;
    uint32_t *col = columns(&P, A, size, size, nA, NULL);
    #pragma omp parallel
    {
        uint64_t *alive = malloc((most + 1) * sizeof *alive); long room = 1024; Link *link = malloc(room * sizeof *link);
        uint8_t *both = malloc(room * size); uint32_t *s1 = malloc((n1 + 1) * sizeof *s1);
        #pragma omp for schedule(dynamic, 1)
        for (long i = 0; i < n; i++) {
            const uint64_t s = labels(&P, state[i]); long nl = 0, best = 0; uint32_t at[AT_ONCE]; int clean = 0;
            /* does it reach a near state that misses nothing? */
            for (long e = 0; e < n1; e++) s1[e] = number(&P, image(one + e * size, s));
            qsort(s1, n1, sizeof *s1, by_number);
            for (long e = 0; e < n1 && !clean; e++) if (!e || s1[e] != s1[e - 1]) {
                const uint64_t x = labels(&P, s1[e]);
                for (long a = 0; a < nA && !clean; a += AT_ONCE) {
                    numbers(&P, col, a, x, at); for (int f = 0; f < AT_ONCE; f++) clean |= near[at[f]] == 2;
                }
            }
            if ((solved[i] = clean)) continue;
            for (long e = 0; e < n1; e++) {
                const uint8_t *o = one + e * size; const uint64_t x = image(o, s);
                for (long a = 0; a < nA; a++) {
                    if (a % AT_ONCE == 0) numbers(&P, col, a, x, at);
                    const uint32_t t = at[a % AT_ONCE]; if (!near[t]) continue;
                    if (nl == room) { room *= 2; link = realloc(link, room * sizeof *link); both = realloc(both, room * size); }
                    for (long y = 0; y < size; y++) both[nl * size + y] = A[a * size + o[y]];
                    link[nl] = (Link){(uint32_t *)bsearch(&t, num, table->n, sizeof t, by_number) - num, nl};
                    if (z[link[nl].near].n < z[link[best].near].n) best = nl;
                    nl++;
                }
            }
            solved[i] = nl && !common(&Q, z, both, size, link, nl, best, alive, -1);
        }
        free(alive); free(link); free(both); free(s1);
    }
    free(num); free(col); done_with(&P); done_with(&Q);
}
/* t[k][i] = the number of the image of sets[i], sets of 24 labels from label `first` on, under permutation k; -1: none */
void image_tables(const uint8_t *perm, long n, long size, long first, const int64_t *sets, long count, const int32_t *number,
                  int32_t *t)
{
    #pragma omp parallel for schedule(static)
    for (long k = 0; k < n; k++) {
        uint32_t T[3][256]; images_of_bytes(perm + k * size, first, T);
        for (long i = 0; i < count; i++) {
            const int64_t m = sets[i]; t[k * count + i] = number[T[0][m & 255] | T[1][m >> 8 & 255] | T[2][m >> 16 & 255]];
        }
    }
}
