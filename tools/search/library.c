/* A library of good long words for two phases: many short climbs, each towards its own mixture of four measures, in
 * bits: the states completed from the goal and the images of random states, in phase FA and in phase FB. Every climb
 * adds its best word. library FA FB R SECONDS SEED OUT (binary: Entry) */
#include "library.h"
int main(int argc, char **argv) {
    CHECK(argc == 7);
    const int F[2] = {atoi(argv[1]) - 1, atoi(argv[2]) - 1}, r = atoi(argv[3]);
    const double limit = atof(argv[4]);
    start(atoi(argv[5]));
    const double t0 = omp_get_wtime();
    long n = 0, evals = 0;
    Entry *all = malloc(2000000 * sizeof *all);
    CHECK(all);
#pragma omp parallel reduction(+ : evals)
    while (omp_get_wtime() - t0 < limit) {
        double wt[4], sum = 0;
        for (int k = 0; k < 4; k++) sum += wt[k] = -log((rnd() >> 11) * 0x1p-53 + 1e-9);
        for (int k = 0; k < 4; k++) wt[k] /= sum;
        Entry z = {{0}};
        double x = -1;
        int stale = 0;
        for (int t = 0; stale < 60 && omp_get_wtime() - t0 < limit; t++) {
            Entry y = z;
            if (t < 25) y.w = any_word(r);
            else {
                change_word(&y.w);
                if (r_(12) == 0) turn_axes(&y.w);
            }
            rate_word(&y, F);
            evals++;
            double s = 0;
            for (int k = 0; k < 4; k++) s += wt[k] * y.m[k];
            if (s > x + 1e-6) {
                x = s;
                z = y;
                stale = 0;
            } else if (t >= 25) stale++;
        }
#pragma omp critical
        if (n < 2000000) all[n++] = z;
    }
    /* different ones only, by their measures */
    long m = 0;
    for (long i = 0; i < n; i++) {
        int dup = 0;
        for (long k = 0; k < m && !dup; k++) dup = !memcmp(&all[k].w, &all[i].w, sizeof all[i].w);
        if (!dup) all[m++] = all[i];
    }
    FILE *f = fopen(argv[6], "wb");
    CHECK(f && fwrite(all, sizeof *all, m, f) == (size_t)m);
    fclose(f);
    double top[4] = {0};
    for (long i = 0; i < m; i++)
        for (int k = 0; k < 4; k++)
            if (all[i].m[k] > top[k]) top[k] = all[i].m[k];
    printf("%d letters, phases %d and %d: %ld words from %ld tried; best from the goal %.1f and %.1f bits, from random "
           "states %.1f and %.1f  (%.0f s)\n",
           r, F[0] + 1, F[1] + 1, m, evals, top[0], top[1], top[2], top[3], omp_get_wtime() - t0);
    return 0;
}
