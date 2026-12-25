/* Improves the row sequence, word by word. improve MODE LIB SEED SECONDS MOVES PLAN1 PLAN2 IN OUT
 * MODE: all   any word is changed; what the whole sequence leaves in the two jobs is estimated;
 *       near  only the words from the third on; the near states of the two handovers are counted;
 *       first only the first two words; the near states are all looked at once and kept in the folder near/.
 * LIB: the folder with the libraries lib13-R.bin and lib24-R.bin (library.c). PLAN1, PLAN2: what the words do in job 1
 * and in job 2, from the last one to the first (g: a word that enlarges a set; H, h: the two words of a handover; then
 * the phase). IN: a file with a sequence, or -LETTERS, from the last word to the first, to build one from the
 * libraries. */
#include "row.h"
int main(int argc, char **argv) {
    CHECK(argc == 10);
    const char *mode = *++argv;
    NEAR_ONLY = !strcmp(mode, "near");
    const int first = !strcmp(mode, "first");
    if (first) {
        EVERY = 3e6;
        PART = 1;
    }
    start(atoi(argv[2]));
    const double limit = atof(argv[3]);
    most_moves = atoi(argv[4]);
    t0 = omp_get_wtime();
    double heat = 0.05;
    K = read_plan(argv[5], act[0], phase[0]);
    CHECK(read_plan(argv[6], act[1], phase[1]) == K);
    Seq z = {.left = {1, 1}};
    for (int j = 0; j < 2; j++)
        for (int r = 2; r < 7; r++) {
            char p[512];
            snprintf(p, sizeof p, "%s/lib%s-%d.bin", argv[1], j ? "24" : "13", r);
            LB[j][r] = read_library(p, &LN[j][r]);
        }
    for (int j = 0; j < 2; j++) {
        seeds[j] = rnd();
        z.s[j][K] = goal_bset(&ph[phase[j][K - 1]]);
    }
    if (argv[7][0] == '-') {
        CHECK((int)strlen(argv[7]) == K + 1);
        Seq top = {.x = 1e18};
        for (int t = 0; t < 6; t++) {
            Seq y = {.left = {1, 1}};
            for (int j = 0; j < 2; j++) y.s[j][K] = hold(z.s[j][K]);
            from_library(&y, argv[7] + 1);
            judge(&y);
            if (y.x < top.x) {
                if (t) drop_seq(&top);
                top = y;
            } else drop_seq(&y);
            if (omp_get_wtime() - t0 > limit / 4) break;
        }
        drop_seq(&z);
        z = top;
    } else {
        CHECK(read_row(argv[7], z.w, 16) == K);
        better(&z, K - 1, 1e8);
        t0 = omp_get_wtime(); /* the time for the near states does not count */
    }
    report(&z, "start", argv[8]);
    enum { M = 480, FULL = 3 };
    static LWord c[M];
    static double L[M][2];
    double best = z.x;
    while (omp_get_wtime() - t0 < limit && (z.left[0] > 0 || z.left[1] > 0 || z.moves > most_moves)) {
        /* the first words more often: they are cheap to try */
        const int k = first ? rnd() % 2 : NEAR_ONLY ? 2 + rnd() % (K - 2) : rnd() % 3 ? rnd() % (K / 2 + 1) : rnd() % K;
        int n = 1;
        const LWord old = z.w[k];
        c[0] = old;
        for (long g = 0; g < 100000 && n < (k ? 96 : M); g++) {
            LWord w;
            if (g % 2) w = changed(&old);
            else {
                int r = old.nl + r_(3) - 1;
                if (r < 2) r = 2;
                if (r > 5) r = 5;
                w = library_word(k, r);
                if (rnd() & 1024) w = changed(&w);
            }
            z.w[k] = w;
            const int m = row_moves(z.w, K);
            if (m <= most_moves || m <= z.moves) c[n++] = w;
        }
        z.w[k] = old;
        if (!k)
            for (int j = 0; j < 2; j++)
                if (!z.s[j][1]) {
                    GOptions o = goptions(&z.w[1], &ph[phase[j][1]], MOSTG);
                    z.s[j][1] = next_set(phase[j][1], z.s[j][2], &o);
                    free_goptions(&o);
                }
        locals(&z, k, c, n, L);
        /* a random weighting of the jobs, towards the one that is behind */
        const double tilt = exp(((rnd() >> 11) * 0x1p-53 - 0.5) * 1.6 +
                                0.24 * fmax(-8, fmin(8, measure(z.left[1]) - measure(z.left[0]))));
        for (int t = 0; t < FULL; t++) { /* the best few in full */
            int b = 0;
            double bx = -1.5;
            for (int i = 1; i < n; i++) {
                z.w[k] = c[i];
                const double x = (L[i][0] - L[0][0]) * tilt + (L[i][1] - L[0][1]) / tilt +
                                 2.5 * fmax(0, z.moves - fmax(most_moves, row_moves(z.w, K)));
                if (x > bx) {
                    bx = x;
                    b = i;
                }
            }
            z.w[k] = old;
            if (!b) break;
            Seq y = copy(&z);
            y.w[k] = c[b];
            L[b][0] = L[b][1] = -1e9;
            const double worse = -heat * (1 - (omp_get_wtime() - t0) / limit) * log((rnd() >> 11) * 0x1p-53 + 1e-12);
            if (!better(&y, k, z.x + worse)) {
                drop_seq(&y);
                continue;
            }
            drop_seq(&z);
            z = y;
            if (z.x < best) {
                best = z.x;
                char what[32];
                snprintf(what, sizeof what, "word %d", k + 1);
                report(&z, what, argv[8]);
            }
            break;
        }
    }
    return 0;
}
