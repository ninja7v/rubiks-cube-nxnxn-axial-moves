/* Search of a universal sequence for the x-centres or the t-centres: a chain of phases, listed from its last one back.
 *
 * Backward beam by number of moves. A node has the set of the states solved so far: a list near the goal, a bitset, or
 * the list of the states left near the end. A phase q may hand over early, with only a share V of its states solved:
 * then the last three words of the phase p before it must take a state s of p to p's goal and, whatever the state t of
 * q, bring t into V. After two of them the search tries the ways (choices at these words) to complete s on states t
 * outside V, to estimate the share that is missed; when a sequence is kept after the third, the states from which no t
 * is missed are computed exactly, through the NEAR best states before the last two words.
 *
 * Nodes are ranked by the moves that seem to be left: the logits still to go over the phase's usual speed (logits per
 * move). Sets may miss states, since only a part of the options of a word is used. OUT.txt gets the best sequence of
 * every length.
 *
 * gcc -O3 -march=native -fopenmp -o centres centres.c -lm        (AVX-512 with VBMI)
 * centres turns-KIND.bin K MAXMOVES SEED OPTMAX KEEP FUSED OUT PHASES
 *   K sequences kept at each length; OPTMAX options of a word used; KEEP words in a menu; FUSED random words of four
 *     letters tried; PHASES = REG:MARK:SPEED:SHARE,... with SHARE the least share at which the phase may hand over.
 * Environment: AMAX = 3 for t-centres, 0 for x-centres; NEAR. */
#include "centres.h"

/* growth of a word in every phase, in bits: the mean of what it makes of the goal and of random states */
enum { PROBES = 4 };
static __m512i probe[MAXPH][PROBES + 1];
static void init_probes(void)
{
    for (int f = 0; f < nph; f++) for (int k = 0; k <= PROBES; k++) {
        u8 b[64] = {0}; u32 m[2];
        for (int o = 0; o < 2; o++)
            m[o] = k ? ph[f].maskof[o][(k * 7919u + o * 104729u + 31u) % ph[f].NS[o]] : ph[f].goal[o];
        for (int x = 0; x < 48; x++) if (ph[f].comp[x] >= 0) b[x] = m[x / 24] >> ph[f].comp[x] & 1;
        probe[f][k] = _mm512_loadu_si512(b);
    }
}
static void growth(Word *w)
{
    static _Thread_local __m512i *buf; static _Thread_local u32 *idx; static _Thread_local Set seen;
    if (!buf) { buf = aligned_alloc(64, 65536 * 64); idx = malloc(65536 * 4); CHECK(buf && idx); set_init(&seen, 14); }
    int n = all_options(w->v, w->o, w->nl, w->l, buf);
    for (int f = 0; f < nph; f++) {
        int m = valid_options(&ph[f], buf, n, optmax, idx); double g = 0;
        for (int k = 0; k <= PROBES; k++) {
            set_clear(&seen); int c = 0;
            for (int i = 0; i < m; i++)
                c += set_add(&seen, (_mm512_cmpgt_epi8_mask(_mm512_permutexvar_epi8(buf[idx[i]], probe[f][k]),
                    _mm512_setzero_si512()) & all48) + 1);
            g += log2(c ? c : 1) * (k ? 0.5 / PROBES : 0.5);
        }
        w->g[f] = g;
    }
}
/* the menus: for each phase the best words of every kind, in the shares below, and VARIANTS random outer amounts of
 * every wrap */
enum { KINDS = 6, VARIANTS = 5 };
/* two letters: plain, wrapped, rich wrap; three letters: plain, rich wrap; four letters */
static const double kindshare[KINDS] = {0.15, 0.08, 0.42, 0.08, 0.22, 0.05};
static int kind_of(const Word *w) { return w->nl == 4 ? 5 : w->nl == 3 ? (w->o ? 4 : 3) : w->o & 64 ? 2 : w->o ? 1 : 0; }
static Word *word; static int nw, *menu[MAXPH], menulen[MAXPH];
static double effcost(const Word *w) { return 2 * w->nl + (w->o & 64 ? 2.2 : w->o & 15 ? 1.8 : 0.6); }
typedef struct { double x; int w; } Rank;
static int by_rank(const void *a, const void *b) {
    double x = ((const Rank *)a)->x, y = ((const Rank *)b)->x;
    return x < y ? 1 : x > y ? -1 : ((const Rank *)a)->w - ((const Rank *)b)->w;
}
static void make_words(int keep, int fused)
{
    double t0 = omp_get_wtime(); init_probes(); CHECK(optmax <= 8000);
    /* amounts of X: 15 for rows, 3 for the middle layer of t-centres, 0 when the type chooses them (x-centres) */
    const int amax = getenv("AMAX") ? atoi(getenv("AMAX")) : 15;
    long cap = 7200 + 3 * 20160 + fused, n = 0; Word *c = malloc(cap * sizeof *c); CHECK(c);
#define ADD(V, O, NL, ...) c[n++] = (Word){V, O, NL, {__VA_ARGS__}}
    for (int v = 0; v < 3; v++)
        for (int q = 1; q < 3; q++) for (int cc = 0; cc < 16; cc++) for (int a = amax > 0; a <= amax; a++) {
        u8 S = (v + q) % 3, C = cc, A = a, NA = neg4(a);
        ADD(v, 0, 2, {S, C, A}, {S, C, NA});
        /* a plain and a rich wrap; other outer amounts later */
        for (int x = 1; x < 3; x++) {
            ADD(v, (v + x) % 3 << 4 | 1, 2, {S, C, A}, {S, C, NA}); ADD(v, (v + x) % 3 << 4 | 64, 2, {S, C, A}, {S, C, NA});
        }
        for (int b = 1; b <= amax; b++) {
            u8 B = b, D = neg4(add4(a, b));
            if (!D) continue;
            ADD(v, 0, 3, {S, C, A}, {S, C, B}, {S, C, D});
            for (int x = 1; x < 3; x++) ADD(v, (v + x) % 3 << 4 | 64, 3, {S, C, A}, {S, C, B}, {S, C, D});
        }
    }
    long nb = n;
    for (long t = 0; t < fused && amax; t++) {                          /* pairs of blocks, in sequence or nested */
        int v = rnd() % 3, nested = rnd() >> 7 & 1;
        u8 s1 = (v + 1 + (rnd() >> 9 & 1)) % 3, s2 = (v + 1 + (rnd() >> 9 & 1)) % 3, c1 = rnd() >> 11 & 15,
            c2 = rnd() >> 11 & 15, a1 = 1 + rnd() % amax, a2 = 1 + rnd() % amax, n1 = neg4(a1), n2 = neg4(a2);
        if (nested && s1 == s2 && c1 == c2) continue;
        if (nested) ADD(v, 0, 4, {s1, c1, a1}, {s2, c2, a2}, {s2, c2, n2}, {s1, c1, n1});
        else ADD(v, 0, 4, {s1, c1, a1}, {s1, c1, n1}, {s2, c2, a2}, {s2, c2, n2});
    }
    CHECK(n <= cap);
    #pragma omp parallel for schedule(dynamic, 64)
    for (long k = 0; k < n; k++) growth(&c[k]);
    double top[MAXPH] = {0};
    for (long k = 0; k < n; k++)
        for (int f = 0; f < nph; f++) if (c[k].g[f] / effcost(&c[k]) > top[f]) top[f] = c[k].g[f] / effcost(&c[k]);
    printf("%ld words (%ld of 4 letters) rated in %.0f s; most bits per move:", n, n - nb, omp_get_wtime() - t0);
    for (int f = 0; f < nph; f++) printf(" %s %.2f", ph[f].name, top[f]);
    printf("\n"); fflush(stdout);
    int *id = malloc(n * sizeof(int)); CHECK(id); memset(id, 255, n * sizeof(int)); int wcap = 0;
    Rank *r = malloc(n * sizeof *r); CHECK(r);
    for (int a = 0; a < nph; a++) {
        int len = 0, *m = malloc((3 * keep + 256) * sizeof(int)), got[KINDS] = {0}; CHECK(m); menu[a] = m;
        #pragma omp parallel for
        for (long k = 0; k < n; k++) r[k] = (Rank){c[k].g[a] / top[a] / effcost(&c[k]), k};
        qsort(r, n, sizeof *r, by_rank);
        printf("menu %s:", ph[a].name);
        for (int k = 0; k < 4; k++) {
            Word *w = &c[r[k * 40].w]; printf("  (%d %d:", w->v, w->o);
            for (int e = 0; e < w->nl; e++)
                printf(" %d %d %d%s", w->l[e].s, w->l[e].c, w->l[e].a, e + 1 < w->nl ? "," : ")");
            printf(" %.1f", w->g[a]);
        }
        printf("\n");
        for (long k = 0; k < n; k++) {
            Word *w = &c[r[k].w]; int kd = kind_of(w), var = w->o ? VARIANTS : 1;
            if (got[kd] >= kindshare[kd] * keep) continue;
            if (id[r[k].w] < 0) {
                if (nw + 16 > wcap) {
                    wcap = wcap ? 2 * wcap : 4096; word = realloc(word, wcap * sizeof *word); CHECK(word);
                }
                id[r[k].w] = nw; int amt[16];
                for (int e = 0; e < 16; e++) amt[e] = e;
                for (int e = 0; e < 15; e++) { int j = e + rnd() % (16 - e), t = amt[e]; amt[e] = amt[j]; amt[j] = t; }
                for (int e = 0, x = 0; e < var; x++) {
                    if (w->o && !(w->o & 64) && !amt[x]) continue;
                    word[nw] = *w;
                    if (w->o) word[nw].o = (w->o & ~15) | amt[x];
                    nw++; e++;
                }
            }
            for (int e = 0; e < var; e++) m[len++] = id[r[k].w] + e;
            got[kd] += var;
        }
        menulen[a] = len;
    }
    free(c); free(r); free(id);
    #pragma omp parallel for schedule(dynamic, 8)
    for (int w = 0; w < nw; w++) build(&word[w]);
    long tot = 0; for (int w = 0; w < nw; w++) for (int f = 0; f < nph; f++) tot += word[w].op[f].n;
    printf("%d words in the menus, %ld options, actions", nw, tot);
    for (int f = 0; f < nph; f++) printf(" %d+%d", ph[f].act[0].n, ph[f].act[1].n);
    printf(" (%.0f s)\n", omp_get_wtime() - t0); fflush(stdout);
}

/* ---------------------------------------------------------------- the search */
/* at: the number of the phase in progress, from the last one; cut: the share solved in the phase that was cut at this
 * node */
typedef struct { int at, moves, parent, v, w, o; States *s; double left, cut; } Node;
typedef struct { int parent, w, moves; double x; } Cand;
static int by_x(const void *a, const void *b) {
    double x = ((const Cand *)a)->x, y = ((const Cand *)b)->x; return x > y ? 1 : x < y ? -1 : 0;
}
static double logit(const Phase *f, double n) {
    double y = f->N - n < 0.3 ? 0.3 : f->N - n; return fmin(log(fmax(n, 1e-9) / y), f->L);
}
static double span(const Phase *f, double x, double y) {
    return y <= x ? 0 : (fmin(y, 0) - fmin(x, 0)) / f->speed + (fmax(y, 0) - fmax(x, 0)) / (1.5 * f->speed);
}
/* the moves that seem to be needed when n states of phase `at` are solved; the next handover is at its least share or a
 * word from here */
static double remaining(int at, double n)
{
    if (at >= nph) return 0;
    const Phase *f = &ph[at]; double x = logit(f, n);
    if (at + 1 == nph) return span(f, x, f->L);
    double y = fmin(fmax(x + 4, log(f->mincut / (1 - f->mincut)) + 0.5), f->L), share = 1 / (1 + exp(-y));
    return span(f, x, y) + remaining(at + 1, entry(share));
}
/* the words in order, then the phase that each word serves and the shares at the cuts */
static void print_words(FILE *f, const Node *node, int k)
{
    for (int x = k; node[x].parent >= 0; x = node[x].parent) {
        Word *w = &word[node[x].w]; fprintf(f, " (%d %d:", w->v, w->o);
        for (int e = 0; e < w->nl; e++)
            fprintf(f, " %d %d %d%s", w->l[e].s, w->l[e].c, w->l[e].a, e + 1 < w->nl ? "," : ")");
    }
    fprintf(f, " | phases ");
    for (int x = k; node[x].parent >= 0; x = node[x].parent) fprintf(f, "%d", node[node[x].parent].at);
    fprintf(f, " cuts");
    for (int x = k; node[x].parent >= 0; x = node[x].parent)
        if (node[x].at != node[node[x].parent].at) fprintf(f, " %.3f", node[x].cut);
    fprintf(f, "\n");
}

int main(int argc, char **argv)
{
    CHECK(argc == 10);
    FILE *fp = fopen(argv[1], "rb"); CHECK(fp && fread(T, 1, sizeof T, fp) == sizeof T && fread(face, 1, 48, fp) == 48);
    fclose(fp);
    int K = atoi(argv[2]), maxmoves = atoi(argv[3]); seed0 = mix(atoll(argv[4]) + 17); optmax = atoi(argv[5]);
    int keep = atoi(argv[6]), fused = atoi(argv[7]); const char *out = argv[8]; double t0 = omp_get_wtime(); init_letters();
    for (char *t = strtok(argv[9], ","); t; t = strtok(NULL, ",")) {
        char reg[32], mark[32]; double sp = 1, cut = 0.4;
        CHECK(sscanf(t, "%31[^:]:%31[^:]:%lf:%lf", reg, mark, &sp, &cut) >= 3 && nph < MAXPH);
        init_phase(&ph[nph], reg, mark, sp); ph[nph].mincut = cut;
        printf("phase %s %s: %d x %d states\n", reg, mark, ph[nph].NS[0], ph[nph].NS[1]); nph++;
    }
    make_words(keep, fused);
    enum { MAXNODES = 1 << 17, MAXDELTA = 11 };
    Node *node = calloc(MAXNODES, sizeof *node); CHECK(node); int nn = 1; node[0].parent = node[0].v = node[0].w = -1;
    node[0].s = goal_set(&ph[0], NULL, NULL); node[0].left = remaining(0, node[0].s->n);
    Cand **pool = calloc(maxmoves + 64, sizeof *pool);
    int *np = calloc(maxmoves + 64, sizeof(int)), *pc = calloc(maxmoves + 64, sizeof(int)); CHECK(pool && np && pc);
    Cand *all = malloc(nw * sizeof *all); CHECK(all); int found = 0;
    const int nearest = getenv("NEAR") ? atoi(getenv("NEAR")) : 400;
    for (int moves = 0; moves <= maxmoves && !found; moves++) {
        int lo = nn;
        if (!moves) lo = 0;
        else if (np[moves]) {
            Cand *pm = pool[moves]; int n = np[moves], nc = 0; qsort(pm, n, sizeof(Cand), by_x);
            Cand **b = malloc((2 * K + 1) * sizeof *b); States **st = calloc(2 * K + 1, sizeof *st); CHECK(b && st);
            for (int i = 0; i < n && nc < 2 * K; i++) {
                int dup = 0; for (int e = 0; e < nc && !dup; e++) dup = b[e]->parent == pm[i].parent && b[e]->w == pm[i].w;
                if (!dup) b[nc++] = &pm[i];
            }
            #pragma omp parallel for schedule(dynamic, 1)
            for (int k = 0; k < nc; k++) {
                const Node *p = &node[b[k]->parent]; View v = view(&ph[p->at], p->s, 0);
                st[k] = after(&v, &word[b[k]->w].op[p->at]); drop(&v);
            }
            /* where a handover ends, the exact set instead of the estimate: for the K best children, from the NEAR best
             * near states */
            for (int k = 0, tried = 0; k < nc; k++) {
                const Node *p = &node[b[k]->parent], *p1 = &node[p->parent]; if (p->s->nj != 2) continue;
                const States *z = p->s; const Word *w3[3] = {&word[b[k]->w], &word[p->w], &word[p1->w]};
                const Phase *f = &ph[p->at];
                release(st[k]); if (++tried > K) { st[k] = new_states(HEAD); st[k]->list = malloc(8); continue; }
                u64 *V = z->V->W;
                if (z->V->kind == TAIL) {
                    V = new_set(z->q); memset(V, 255, (size_t)z->q->NS[0] * z->q->NW[1] * 8);
                    for (int i = 0; i < z->V->len; i++) {
                        u64 a = z->V->list[i] / z->q->NS[1], c = z->V->list[i] % z->q->NS[1];
                        V[a * z->q->NW[1] + (c >> 6)] ^= 1ull << (c & 63);
                    }
                }
                if (!z->near) p->s->near = near_set(f, w3[1], w3[2], z->q, V, z->list, z->len < nearest ? z->len : nearest);
                st[k] = third_word(f, w3[0], z->q, z->near); if (V != z->V->W) free(V);
            }
            /* every child goes on with its phase or cuts it */
            Node *q = calloc(2 * nc + 1, sizeof *q); Rank *r = malloc((2 * nc + 1) * sizeof *r); CHECK(q && r); int nq = 0;
            for (int k = 0; k < nc; k++) for (int cut = 0; cut < 2; cut++) {
                const Node *p = &node[b[k]->parent]; const Word *w = &word[b[k]->w]; const Phase *f = &ph[p->at];
                const int last = p->at + 1 == nph;
                if (st[k]->n <= 0) continue;                            /* a handover with no way through */
                const double share = st[k]->n / f->N;
                if (cut ? share < 1 && (last || share < f->mincut || st[k]->V) : share >= 1) continue;
                Node z = {.at = p->at + cut, .moves = moves, .parent = b[k]->parent, .w = b[k]->w, .v = w->v, .o = w->o,
                    .cut = cut ? share : 0};
                if (z.at < nph) {
                    if (cut) z.s = goal_set(&ph[z.at], f, st[k]);
                    else { z.s = st[k]; z.s->ref++; }
                    z.left = remaining(z.at, z.s->n);
                }
                r[nq] = (Rank){-z.left, nq}; q[nq++] = z;
            }
            for (int k = 0; k < nc; k++) release(st[k]);
            qsort(r, nq, sizeof *r, by_rank);
            for (int e = 0; e < nq; e++) {
                Node *z = &q[r[e].w]; int dup = nn - lo >= K;
                for (int x = lo; x < nn && !dup; x++)
                    dup = node[x].v == z->v && node[x].o == z->o && node[x].at == z->at && (!z->s ||
                        (node[x].s->n == z->s->n && node[x].s->h == z->s->h));
                if (dup) { release(z->s); continue; }
                CHECK(nn < MAXNODES); node[nn++] = *z;
            }
            free(pm); pool[moves] = NULL; np[moves] = 0; free(b); free(st); free(q); free(r);
            if (nn > lo) {
                const Node *z = &node[lo]; printf("%3d moves: %d nodes, %.1f left;", moves, nn - lo, z->left);
                if (z->at >= nph) printf("  done");
                else {
                    const Phase *f = &ph[z->at];
                    printf("  %s %.4g (%.2g%%)%s", f->name, z->s->n, 100 * z->s->n / f->N, z->s->V ? "*" : "");
                    if (f->N - z->s->n < 0.05 * f->N) printf(" %.0f left", f->N - z->s->n);
                }
                printf("  (%.0f s)\n", omp_get_wtime() - t0); fflush(stdout);
                char name[512]; snprintf(name, sizeof name, "%s.txt", out); fp = fopen(name, moves < 8 ? "w" : "a");
                CHECK(fp); fprintf(fp, "%d moves:", moves); print_words(fp, node, lo); fclose(fp);
            }
            for (int k = lo; k < nn && !found; k++) if (node[k].at >= nph) {
                found = 1; printf("universal: %d moves; words in order (v o: s c a, ...):", moves + wrapped(node[k].o));
                print_words(stdout, node, k); fflush(stdout);
            }
        }
        for (int x = lo; x < nn; x++) {
            Node *p = &node[x]; if (p->at >= nph) continue;
            const int S1 = 128, S2 = 768, f = p->at; View v = view(&ph[f], p->s, S2); int m = menulen[f], *me = menu[f];
            CHECK(m);
            for (int pass = 0; pass < 2; pass++) {
                #pragma omp parallel for schedule(dynamic, 2)
                for (int i = 0; i < m; i++) {
                    int w = pass ? all[i].w : me[i];
                    all[i] = (Cand){x, w, moves + cost(&word[w]) + junction(word[w].v, word[w].o, p->v, p->o), remaining(f,
                        estimate(&v, &word[w].op[f], pass ? S2 : S1))};
                }
                qsort(all, m, sizeof *all, by_x); int used[40] = {0}, k = 0, lim = pass ? 6 : 24;
                for (int i = 0; i < m; i++) {
                    int c = all[i].moves - moves;
                    if (c < 40 && used[c] < lim) { used[c]++; all[k++] = all[i]; }
                }
                m = k;
            }
            drop(&v);
            for (int i = 0; i < m; i++) {
                int l = all[i].moves; if (l > maxmoves) continue;
                if (np[l] == pc[l]) {
                    pc[l] = pc[l] ? 2 * pc[l] : 256; pool[l] = realloc(pool[l], pc[l] * sizeof(Cand)); CHECK(pool[l]);
                }
                pool[l][np[l]++] = all[i];
            }
        }
        for (int k = 0; k < nn; k++) if (node[k].moves < moves + 1 - MAXDELTA) { release(node[k].s); node[k].s = NULL; }
    }
    if (!found) printf("no universal sequence within %d moves\n", maxmoves);
    return !found;
}
