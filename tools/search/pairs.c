/* New first two words for a row sequence, on all its near states (kept in the folder near/): the second word at random,
 * so that all patterns of axes come up, and for each the best first word. pairs SEED SECONDS MOVES PLAN1 PLAN2 IN OUT
 */
#include "row.h"
int main(int argc, char **argv) {
    CHECK(argc == 8);
    start(atoi(argv[1]));
    const double limit = atof(argv[2]);
    most_moves = atoi(argv[3]);
    t0 = omp_get_wtime();
    PART = 1;
    EVERY = 3e6;
    K = read_plan(argv[4], act[0], phase[0]);
    CHECK(read_plan(argv[5], act[1], phase[1]) == K);
    Seq z = {.left = {1, 1}};
    for (int j = 0; j < 2; j++) {
        seeds[j] = rnd();
        z.s[j][K] = goal_bset(&ph[phase[j][K - 1]]);
    }
    CHECK(read_row(argv[6], z.w, 16) == K);
    for (int j = 0; j < 2; j++) evaluate(&z, j, K - 1);
    printf("start: %.3g %.3g\n", z.left[0], z.left[1]);
    fflush(stdout);
    FILE *out = fopen(argv[7], "a");
    CHECK(out);
    enum { M = 480 };
    static LWord c[M];
    static double L[M][2];
    const LWord w0 = z.w[0];
    t0 = omp_get_wtime(); /* the time for the near states does not count */
    while (omp_get_wtime() - t0 < limit) {
        LWord two;
        const int r2 = 2 + r_(4) / 3, ax = 1 + r_(2);
        for (int t = 0;; t++) {
            two = any_word(r2);
            z.w[0] = any_word(2);
            z.w[0].ax = ax;
            z.w[1] = two;
            if (row_moves(z.w, K) <= most_moves && cancels(&two)) break;
            if (t > 200000) break;
        }
        if (row_moves(z.w, K) > most_moves) continue;
        nhard[0] = nhard[1] = 0;
        double good[2];
        for (int j = 0; j < 2; j++) {
            GOptions o = goptions(&two, &ph[phase[j][1]], MOSTG);
            let_go(z.s[j][1]);
            z.s[j][1] = o.n ? next_set(phase[j][1], z.s[j][2], &o) : hold(z.s[j][2]);
            free_goptions(&o);
            good[j] = z.s[j][1]->n / ph[phase[j][1]].N;
        }
        if (good[0] < 0.1 || good[1] < 0.03) continue;
        double bx = 1e9, bl[2] = {1, 1};
        LWord bw = w0;
        for (int round = 0; round < 3; round++) {
            int n = 0;
            for (long g = 0; g < 200000 && n < M; g++) {
                LWord w = round && g % 2 ? bw : any_word(2 + r_(2));
                if (round && g % 2) change_word(&w);
                z.w[0] = w;
                if (row_moves(z.w, K) <= most_moves && cancels(&w)) c[n++] = w;
            }
            if (!n) break;
            locals(&z, 0, c, n, L);
            for (int t = 0; t < 4; t++) {
                int b = 0;
                double x = -1e18;
                for (int i = 0; i < n; i++) {
                    const double y = fmin(L[i][0], L[i][1]) + 0.2 * fmax(L[i][0], L[i][1]);
                    if (y > x) {
                        x = y;
                        b = i;
                    }
                }
                L[b][0] = L[b][1] = -1e9;
                double l[2];
                for (int j = 0; j < 2; j++) {
                    GOptions o = goptions(&c[b], &ph[phase[j][0]], MOSTG);
                    l[j] = left_out(j, z.s[j][1], NULL, &o);
                    free_goptions(&o);
                }
                const double y = fmax(l[0], l[1]) + 0.01 * (l[0] + l[1]);
                if (y < bx) {
                    bx = y;
                    bl[0] = l[0];
                    bl[1] = l[1];
                    bw = c[b];
                }
            }
        }
        z.w[0] = bw;
        fprintf(out, "%.3g %d a row; job 1 leaves %.3g, job 2 %.3g;", fmax(bl[0], bl[1]), row_moves(z.w, K), bl[0],
                bl[1]);
        for (int k = 0; k < K; k++) print_lword(out, &z.w[k]);
        fprintf(out, " good %.3f %.3f\n", good[0], good[1]);
        fflush(out);
    }
    return 0;
}
