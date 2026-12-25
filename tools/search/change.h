/* Changes of long words. */
#pragma once
#include "lw.h"
static int cancels(const LWord *w) {
    int s[MOSTL], c[MOSTL], a[MOSTL], n = 0;
    for (int e = 0; e < w->nl; e++) {
        const int C = w->l[e].c + 16 * w->l[e].cx;
        if (n && s[n - 1] == w->l[e].s && c[n - 1] == C) {
            a[n - 1] = add4(a[n - 1], w->l[e].a);
            if (!a[n - 1]) n--;
        } else {
            s[n] = w->l[e].s;
            c[n] = C;
            a[n++] = w->l[e].a;
        }
    }
    return !n;
}
static LWord random_nested(int r);
static void change_word(LWord *w) {
    const LWord old = *w;
    const int r = w->nl;
    do {
        *w = old;
        for (int t = 1 + r_(2); t; t--) switch (r_(11)) {
            case 0:
                w->o = r_(16);
                break;
            case 1:
                w->x = r_(3) ? 0 : r_(16);
                break;
            case 2:
                w->ax = (w->v + 1 + r_(2)) % 3;
                break;
            case 3:
            case 4:
            case 5: { /* the shared turn, or the axis, of a block */
                const int e = r_(r), what = r_(5), c = w->l[e].c, cx = w->l[e].cx, s = w->l[e].s, nc = r_(16),
                          nx = r_(2) ? 0 : r_(16);
                for (int k = 0; k < r; k++)
                    if (w->l[k].c == c && w->l[k].cx == cx && w->l[k].s == s) {
                        if (what < 3) w->l[k].c = nc;
                        else if (what == 3) w->l[k].cx = nx;
                        else w->l[k].s = 3 - w->v - s;
                    }
                break;
            }
            case 6:
            case 7:
            case 8: /* two amounts of a block */
                for (int k = 0; k < 50; k++) {
                    const int e = r_(r), g = r_(r);
                    if (e == g || w->l[e].c != w->l[g].c || w->l[e].cx != w->l[g].cx || w->l[e].s != w->l[g].s)
                        continue;
                    const int d = 1 + r_(15), a = add4(w->l[e].a, d), b = add4(w->l[g].a, neg4(d));
                    if (!a || !b) continue;
                    w->l[e].a = a;
                    w->l[g].a = b;
                    break;
                }
                break;
            case 9: {
                const int e = r_(r - 1);
                LWord y = *w;
                w->l[e] = y.l[e + 1];
                w->l[e + 1] = y.l[e];
                break;
            } /* two letters change places */
            case 10:
                if (r_(3) == 0 && !w->v) *w = r_(2) && r >= 4 ? random_nested(r) : random_lword(r, 1);
                break;
            }
    } while (!cancels(w));
}
/* blocks inside one another: a random bracket structure, every block of at least two letters */
static LWord random_nested(int r) {
    for (;;) {
        LWord w = {.v = 0, .ax = 1 + r_(2), .o = r_(16), .x = r_(3) ? 0 : r_(16), .nl = r};
        int id[MOSTL], stack[MOSTL], d = 0, nb = 0, size[MOSTL] = {0};
        for (int e = 0; e < r; e++) { /* a letter opens a block, goes on with the one on top, or closes it first */
            if (d && r_(3) == 0 && size[stack[d - 1]] >= 2) d--;
            if (!d || r_(3) == 0) {
                stack[d++] = nb;
                id[e] = nb++;
            } else id[e] = stack[d - 1];
            size[id[e]]++;
        }
        int ok = 1;
        for (int b = 0; b < nb; b++) ok &= size[b] >= 2;
        if (!ok) continue;
        for (int b = 0; b < nb; b++) {
            int at[MOSTL], n = 0;
            for (int e = 0; e < r; e++)
                if (id[e] == b) at[n++] = e;
            random_block(&w, at, n, 1);
        }
        if (cancels(&w)) return w;
    }
}
