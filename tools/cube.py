"""Sticker model of the n x n x n cube, used by the scripts of paper/nnn_atm.tex.

A sticker is (cubie position, outward normal). Every layer turn is a permutation of the stickers:
perm[i] is where the sticker at position i goes. Products are applied left to right.

An axial move is (axis, ((layer, amount), ...)): every listed layer of the axis turned by its amount,
in quarter turns. merge() counts moves the way the paper does: neighbours about the same axis make
one move, and a move that turns nothing is dropped."""
import itertools
import numpy as np

FACE_LAYER = {'R': (0, 'hi'), 'L': (0, 'lo'), 'U': (1, 'hi'), 'D': (1, 'lo'), 'F': (2, 'hi'), 'B': (2, 'lo')}


def _rot(v, ax):
    """Rotate a centred integer vector by 90 degrees about axis ax."""
    x, y, z = v
    if ax == 0: return (x, -z, y)
    if ax == 1: return (z, y, -x)
    return (-y, x, z)


class Cube:
    def __init__(self, n):
        self.n = n
        S = []
        for p in itertools.product(range(n), repeat=3):
            for ax in range(3):
                for s in (0, n - 1):
                    if p[ax] == s:
                        nrm = [0, 0, 0]; nrm[ax] = -1 if s == 0 else 1
                        S.append((p, tuple(nrm)))
        self.S, self.N = S, len(S)
        index = {s: i for i, s in enumerate(S)}
        self.E = np.arange(self.N)
        self.T = {}
        for ax in range(3):
            for l in range(n):
                perm = np.arange(self.N)
                for i, (p, nrm) in enumerate(S):
                    if p[ax] != l: continue
                    c2 = _rot(tuple(2 * a - (n - 1) for a in p), ax)
                    perm[i] = index[(tuple((a + n - 1) // 2 for a in c2), _rot(nrm, ax))]
                self.T[(ax, l)] = perm
        # sticker orbits under all layer turns (union-find)
        par = list(range(self.N))
        def find(x):
            while par[x] != x: par[x] = par[par[x]]; x = par[x]
            return x
        for perm in self.T.values():
            for i, j in enumerate(perm): par[find(i)] = find(int(j))
        self.orb = np.array([find(i) for i in range(self.N)])
        self.rotx = self.mul(*[self.T[(0, l)] for l in range(n)])
        self.roty = self.mul(*[self.T[(1, l)] for l in range(n)])

    def mul(self, *ps):
        r = self.E
        for p in ps: r = p[r]
        return r

    def inv(self, p):
        r = np.empty_like(p); r[p] = self.E; return r

    def comm(self, a, b): return self.mul(a, b, self.inv(a), self.inv(b))

    def layer(self, ax, l, q=1):
        r = self.E
        for _ in range(q % 4): r = self.T[(ax, l)][r]
        return r

    def face(self, name, q=1):
        ax, side = FACE_LAYER[name]
        return self.layer(ax, self.n - 1 if side == 'hi' else 0, q)

    def sticker(self, facename, coords):
        ax, side = FACE_LAYER[facename]
        nrm = [0, 0, 0]; nrm[ax] = 1 if side == 'hi' else -1
        return self.S.index((tuple(coords), tuple(nrm)))

    def labels(self, base):
        """Canonical labels of the orbit of sticker base: the order in which a breadth-first search
        from base discovers its stickers under the rotations x, y and the outer turns U D F B L R."""
        gens = [self.rotx, self.roty] + [self.face(f) for f in 'UDFBLR']
        lab = {base: 0}; frontier = [base]
        while frontier:
            nxt = []
            for s in frontier:
                for g in gens:
                    t = int(g[s])
                    if t not in lab: lab[t] = len(lab); nxt.append(t)
            frontier = nxt
        return lab

    def centre_orbits(self, i, j):
        """Label dicts of the centre orbits moved by [x_i, y_j] (one or two orbits). The base sticker
        of an orbit is the smallest, in the order (normal, position), of its stickers that [x_i, y_j]
        moves, and the orbits come in the order of their base stickers."""
        mv = np.nonzero(self.comm(self.layer(0, i), self.layer(1, j)) != self.E)[0]
        key = lambda s: (self.S[s][1], self.S[s][0])
        bases = [min((s for s in mv if self.orb[s] == o), key=key) for o in set(self.orb[mv].tolist())]
        return [self.labels(b) for b in sorted(bases, key=key)]

    def wing_orbit(self, k):
        return self.labels(self.sticker('U', (k, self.n - 1, self.n - 1)))


def first_half(n):
    """Depths of the inner layers below the middle: 1, ..., floor(n/2) - 1."""
    return [i for i in range(1, n - 1) if i < n - 1 - i]


def merge(seq):
    """Merge neighbours about the same axis and drop identities, as often as possible."""
    out = []
    for m in seq:
        if not any(q % 4 for _, q in m[1]): continue
        if out and out[-1][0] == m[0]:
            d = {}
            for l, q in out.pop()[1] + m[1]: d[l] = (d.get(l, 0) + q) % 4
            if any(d.values()): out.append((m[0], tuple(sorted((l, q) for l, q in d.items() if q))))
        else:
            out.append(m)
    return out


class Moves:
    """The permutations of axial moves on a cube."""
    def __init__(self, C): self.C = C

    def perm(self, mv): return self.C.mul(*[self.C.layer(mv[0], l, q) for l, q in mv[1]])
