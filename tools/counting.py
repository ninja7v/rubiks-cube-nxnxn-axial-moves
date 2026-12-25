"""Counting lower bounds on God's number of the n x n x n cube in four metrics (Table 3 of
paper/nnn_atm.tex). Usage: python3 counting.py LO HI   for the sizes LO..HI.

Positions up to rotation, same-coloured centres indistinguishable. A same-axis run is a vector of
layer turns in (Z4)^n modulo the all-ones vector (a whole-cube rotation); its price is its cost in
the metric. Sequences alternate axes: F(x) = 1 + 3 S(x) / (1 - 2 S(x)), S = sum over runs of x^price.
The bound is the least L with (number of sequences of cost <= L) >= positions; margin = that ratio."""
import sys, numpy as np
from math import factorial, comb
def positions(n):
    c = factorial(24) // factorial(4) ** 6
    if n % 2:
        k = (n - 3) // 2
        return factorial(8) * 3**7 * factorial(12) * 2**10 * factorial(24) ** k * c ** (k * (k + 1))
    k = (n - 2) // 2
    return factorial(7) * 3**6 * factorial(24) ** k * c ** (k * k)
def prices_obtm(n):          # number of changes along the axis
    return {k: comb(n - 1, k) * 3**k for k in range(1, n)}
def prices_sstm(n):          # n minus the largest multiplicity of a value
    def atmost(M):           # vectors in (Z4)^n with every value used at most M times
        tot = 0
        for a in range(min(M, n) + 1):
            for b in range(min(M, n - a) + 1):
                for c in range(min(M, n - a - b) + 1):
                    d = n - a - b - c
                    if d <= M: tot += factorial(n) // (factorial(a) * factorial(b) * factorial(c) * factorial(d))
        return tot
    out = {}
    for M in range(1, n + 1):
        cnt = (atmost(M) - atmost(M - 1)) // 4
        if n - M > 0 and cnt: out[n - M] = cnt
    return out
def prices_btm(n):           # BFS over (Z4)^(n-1): vectors normalised by subtracting the last entry
    size = 4 ** (n - 1)
    digits = (np.arange(size)[:, None] // 4 ** np.arange(n - 1)) % 4     # entries 0..n-2; entry n-1 is 0
    gens = []
    for i in range(n):
        for j in range(i + 1, n + 1):
            if (i, j) == (0, n): continue
            for p in (1, 2, 3):
                g = np.zeros(n, dtype=np.int64); g[i:j] = p; gens.append(g)
    dist = np.full(size, -1, dtype=np.int16); dist[0] = 0
    frontier = np.array([0]); d = 0; w = 4 ** np.arange(n - 1)
    while len(frontier):
        d += 1
        vec = np.concatenate([digits[frontier], np.zeros((len(frontier), 1), dtype=np.int64)], axis=1)
        new = []
        for g in gens:
            v = (vec + g) % 4
            v = (v - v[:, -1:]) % 4
            codes = v[:, :-1] @ w
            codes = codes[dist[codes] < 0]
            dist[codes] = d; new.append(codes)
        frontier = np.unique(np.concatenate(new)) if new else np.array([], dtype=np.int64)
    vals, counts = np.unique(dist[1:], return_counts=True)
    return {int(v): int(c) for v, c in zip(vals, counts)}
def prices_atm(n): return {1: 4 ** (n - 1) - 1}
def bound(n, s, maxlen=2000):
    g = [0] * (maxlen + 1)
    for L in range(1, maxlen + 1):
        tot = s.get(L, 0)
        for c, k in s.items():
            if c < L: tot += k * 2 * g[L - c]
        g[L] = tot
    N = positions(n); cum = 1
    for L in range(1, maxlen + 1):
        cum += 3 * g[L]
        if cum >= N: return L, cum / N
if __name__ == '__main__':
    for n in range(int(sys.argv[1]), int(sys.argv[2]) + 1):
        row = [f"n={n:2d}"]
        for name, f in (('OBTM', prices_obtm), ('SSTM', prices_sstm), ('BTM', prices_btm), ('ATM', prices_atm)):
            s = f(n); L, m = bound(n, s)
            row.append(f"{name} {L:4d} ({m:9.3f})")
        print("  ".join(row), flush=True)
