/* The valid options of a long word by matching its halves. x = W U V W^-1, with W the wrap by q, U the first letters
 * and V the others, is valid when cls(x[e]) = cls(e) for every label e, that is when cls W^-1 has the same values along
 * V as along U^-1: a hash table of the one is searched for the other. */
#pragma once
#include "lw.h"
static inline u64 hash_vec(__m512i p) {
    const __m512i k = _mm512_setr_epi64(0x9E3779B97F4A7C15ull, 0xC2B2AE3D27D4EB4Full, 0x165667B19E3779F9ull,
                                        0x27D4EB2F165667C5ull, 0x85EBCA77C2B2AE63ull, 0xFF51AFD7ED558CCDull, 0, 0);
    __m512i m = _mm512_mullo_epi64(_mm512_xor_si512(p, _mm512_srli_epi64(p, 31)), k);
    m = _mm512_xor_si512(m, _mm512_srli_epi64(m, 29));
    m = _mm512_mullo_epi64(m, _mm512_set1_epi64(0xff51afd7ed558ccdull));
    return mix(_mm512_reduce_add_epi64(m));
}
typedef struct {
    int nu, nv, cap;
    __m512i *u, *ui, *v;
    u64 *hu;
    int *next, *head;
} Halves;
static void half_products(const LWord *w, int from, int to, __m512i *P, __m512i *I) {
    long n = 1;
    P[0] = MOVE(0, 0, 0, 0);
    if (I) I[0] = P[0];
    for (int e = from; e < to; e++, n *= 16) {
        __m512i A[16], B[16];
        for (int p = 0; p < 16; p++) {
            const __m512i cp = MOVE(w->v, w->l[e].c, w->l[e].cx, p),
                          back = MOVE(w->v, neg4(w->l[e].c), neg4(w->l[e].cx), neg4(p));
            A[p] = THEN(THEN(cp, MOVE(w->l[e].s, 0, w->l[e].a, 0)), back);
            B[p] = THEN(THEN(cp, MOVE(w->l[e].s, 0, neg4(w->l[e].a), 0)), back);
        }
        for (long i = n - 1; i >= 0; i--) {
            const __m512i b = P[i], c = I ? I[i] : b;
            for (int p = 0; p < 16; p++) {
                P[i * 16 + p] = THEN(b, A[p]);
                if (I) I[i * 16 + p] = THEN(B[p], c);
            }
        }
    }
}
static Halves *halves_of(const LWord *w) {
    static _Thread_local Halves h;
    const int a = w->nl / 2, nu = 1 << 4 * a, nv = 1 << 4 * (w->nl - a);
    if (h.cap < nv) {
        free(h.u);
        free(h.ui);
        free(h.v);
        free(h.hu);
        free(h.next);
        free(h.head);
        h.cap = nv;
        h.u = aligned_alloc(64, 64ul * nv);
        h.ui = aligned_alloc(64, 64ul * nv);
        h.v = aligned_alloc(64, 64ul * nv);
        h.hu = malloc(8ul * nv);
        h.next = malloc(4ul * nv);
        h.head = malloc(4ul * 4 * nv);
        CHECK(h.u && h.ui && h.v && h.hu && h.next && h.head);
    }
    h.nu = nu;
    h.nv = nv;
    half_products(w, 0, a, h.u, h.ui);
    half_products(w, a, w->nl, h.v, NULL);
    return &h;
}
/* m draws among D equally likely things show d different ones: about how many are there? */
static double number_from_repeats(double m, double d) {
    if (d >= m) return 1e18;
    double lo = d, hi = 1e18;
    for (int k = 0; k < 200; k++) {
        const double D = sqrt(lo * hi);
        if (D * -expm1(-m / D) > d) hi = D;
        else lo = D;
    }
    return lo;
}
/* a random sample of the different valid options, without going through all pairs: at most `most`. total: about how
 * many different ones there are, from the repeats */
static LOptions soptions(const LWord *w, const Phase *f, int most) {
    static _Thread_local Set seen;
    if (!seen.k) set_init(&seen, 21);
    CHECK(most <= 1 << 20);
    LOptions o = {aligned_alloc(64, (most + 1) * 64ul), NULL, 0, 0};
    CHECK(o.p);
    set_clear(&seen);
    const int wrapped_ = w->ax != w->v, r = w->nl, Q = wrapped_ ? 16 : 1;
    double drawn = 0;
    int all = 0;
    if (f == &ph[F1] && 4 * (r + wrapped_) > 17) { /* every option is valid: random choices */
        __m512i A[MOSTL][16];
        for (int e = 0; e < r; e++)
            for (int p = 0; p < 16; p++)
                A[e][p] = THEN(THEN(MOVE(w->v, w->l[e].c, w->l[e].cx, p), MOVE(w->l[e].s, 0, w->l[e].a, 0)),
                               MOVE(w->v, neg4(w->l[e].c), neg4(w->l[e].cx), neg4(p)));
        for (; o.n < most && drawn < 2. * most; drawn++) {
            u64 z = rnd() >> 8;
            const int q = z & 15;
            z >>= 4;
            __m512i x = wrapped_ ? MOVE(w->ax, w->o, w->x, q) : MOVE(0, 0, 0, 0);
            for (int e = 0; e < r; e++, z >>= 4) x = THEN(x, A[e][z & 15]);
            if (wrapped_) x = THEN(x, MOVE(w->ax, neg4(w->o), neg4(w->x), neg4(q)));
            if (set_add(&seen, hash_vec(x))) o.p[o.n++] = x;
        }
    } else {
        Halves *h = halves_of(w);
        int bits = 4;
        while (1 << bits < 2 * h->nu) bits++;
        __m512i W[16], Wi[16], cw[16];
        static _Thread_local u64 *hu[16];
        static _Thread_local int *nx[16], *hd[16], cap;
        if (cap < h->nu) {
            for (int q = 0; q < 16; q++) {
                free(hu[q]);
                free(nx[q]);
                free(hd[q]);
                hu[q] = malloc(8ul * h->nu);
                nx[q] = malloc(4ul * h->nu);
                hd[q] = malloc(4ul << bits);
                CHECK(hu[q] && nx[q] && hd[q]);
            }
            cap = h->nu;
        }
        for (int q = 0; q < Q; q++) {
            W[q] = wrapped_ ? MOVE(w->ax, w->o, w->x, q) : MOVE(0, 0, 0, 0);
            Wi[q] = wrapped_ ? MOVE(w->ax, neg4(w->o), neg4(w->x), neg4(q)) : W[q];
            cw[q] = THEN(Wi[q], f->vcls);
            memset(hd[q], 255, 4ul << bits);
            for (int i = 0; i < h->nu; i++) {
                hu[q][i] = hash_vec(_mm512_permutexvar_epi8(h->ui[i], cw[q]));
                int *b = &hd[q][hu[q][i] >> (64 - bits)];
                nx[q][i] = *b;
                *b = i;
            }
        }
        const long nqj = (long)Q * h->nv;
        const long probe = nqj < 4096 ? nqj : 4096;
        double matches = 0;
        for (long z = 0; z < probe; z++) {
            const long y = probe == nqj ? z : rnd() % nqj;
            const int q = y % Q, j = y / Q;
            const u64 k = hash_vec(_mm512_permutexvar_epi8(h->v[j], cw[q]));
            for (int i = hd[q][k >> (64 - bits)]; i >= 0; i = nx[q][i]) matches += hu[q][i] == k;
        }
        const double pairs = matches / probe * nqj, keep = pairs > 3. * most ? 3. * most / pairs : 1, root = sqrt(keep);
        const u64 level = keep >= 1 ? ~0ull : (u64)(root * 18446744073709551615.);
        all = keep >= 1;
        for (long y = 0; y < nqj && o.n < most; y++) {
            if (level != ~0ull && rnd() > level) continue;
            const int q = y % Q, j = y / Q;
            const u64 k = hash_vec(_mm512_permutexvar_epi8(h->v[j], cw[q]));
            for (int i = hd[q][k >> (64 - bits)]; i >= 0 && o.n < most; i = nx[q][i])
                if (hu[q][i] == k && (level == ~0ull || rnd() <= level)) {
                    drawn++;
                    const __m512i x = THEN(THEN(THEN(W[q], h->u[i]), h->v[j]), Wi[q]);
                    if (set_add(&seen, hash_vec(x))) o.p[o.n++] = x;
                }
        }
        if (o.n >= most) all = 0;
        if (!all) {
            const double D = number_from_repeats(drawn, o.n);
            o.total = D < pairs ? D : pairs;
        } else o.total = o.n;
    }
    if (!o.total)
        o.total = number_from_repeats(drawn, o.n) < pow(16, r + wrapped_) ? number_from_repeats(drawn, o.n)
                                                                          : pow(16, r + wrapped_);
    o.inv = aligned_alloc(64, (o.n + 1) * 64ul);
    CHECK(o.inv);
    for (int e = o.n - 1; e > 0; e--) {
        int j = r_(e + 1);
        __m512i t = o.p[e];
        o.p[e] = o.p[j];
        o.p[j] = t;
    }
    for (int e = 0; e < o.n; e++) o.inv[e] = inverse(o.p[e]);
    return o;
}
