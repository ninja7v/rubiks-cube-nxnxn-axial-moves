"""Words of paper/nnn_atm.tex (Section 3): what they are, what they do to a type of pieces, and how they are
turned on a cube.

A word is a product of axial moves in which every type of piece chooses some amounts of its own. Kinds:

  row   oblique centres {i,j}, both orbits together, for one row i and every column j != i: X turns the row's
        layers i, n-1-i by amounts shared by all columns, P the column's layers j, n-1-j by amounts each column
        chooses.
  tee   t-centres {h,j} (odd n): X turns the middle layer h (shared), P the layers j, n-1-j (chosen by j).
  diag  x-centres {k,k}: X and P turn the layers k, n-1-k, both by amounts each depth k chooses.
  wing  wings of depth k: every move turns the outer layers by shared amounts and the layers k, n-1-k by
        amounts each depth chooses.

A centre word is (v, wrap, letters): v the axis of the P's, and letters (s, c, a), one for each X: their product
is that of the C P X P^-1 C^-1, with X about the axis s by the amounts a, C a shared turn about v by the amounts c,
and P chosen by the type. For x-centres a = None: the letters come in pairs X, X^-1 whose amounts the type chooses.
The wrap is None, or (axis, c, own): the letters stand between W and W^-1, where W makes the shared turn c about
another axis than v and, when own is 1, also turns the type's own layers by amounts the type chooses.
A wing word is a list of moves (axis, c), c the amounts of the outer layers; the inner amounts are chosen.

Amounts of a pair of layers (l, n-1-l) are one number 0..15: quarter turns of layer l = a % 4, of n-1-l = a // 4.
The amounts c of a shared turn are those of the outer layers plus 16 times those of the row's (or the middle) layers."""
import numpy as np
from cube import Cube

REF = {'row': (8, 1, 2), 'tee': (9, 4, 1), 'diag': (8, 1, 1), 'wing': (8, 1, 1)}     # cube, and depths i (of X) and j (of P)


def neg(a): return sum(-(a >> e) % 4 << e for e in (0, 2, 4, 6))
def add(a, b): return sum(((a >> e) + (b >> e)) % 4 << e for e in (0, 2, 4, 6))


def then(*ps):
    """The permutation 'first ps[0], then ps[1], ...'."""
    r = ps[0]
    for p in ps[1:]: r = p[r]
    return r


def products(steps):
    """Every product of one permutation of each step, in this order; the last step varies fastest."""
    r = steps[0]
    for m in steps[1:]: r = m[:, r].transpose(1, 0, 2).reshape(-1, r.shape[1])
    return r


def labels(C, kind, i, j):
    """{sticker: label} for the type (i, j) on the cube C, i the depth of X and j that of P: the label of the sticker
    of the reference type with the same place, its coordinates i, n-1-i, j, n-1-j replaced by the reference's."""
    n0, i0, j0 = REF[kind]; C0 = reference(n0); n = C.n
    if kind == 'wing': orbits = [C0.wing_orbit(i0)]
    else: orbits = C0.centre_orbits(i0, j0)
    to = {0: 0, n0 - 1: n - 1, i0: i, n0 - 1 - i0: n - 1 - i, j0: j, n0 - 1 - j0: n - 1 - j}
    index = {s: k for k, s in enumerate(C.S)}
    place = lambda s: index[(tuple(to[x] for x in C0.S[s][0]), C0.S[s][1])]
    return {place(s): 24 * k + l for k, lab in enumerate(orbits) for s, l in lab.items()}


_CUBES = {}
def reference(n):
    if n not in _CUBES: _CUBES[n] = Cube(n)
    return _CUBES[n]


class Ref:
    """The reference type of a kind and its moves on its labels 0-23 (and 24-47, the second orbit of a row's type);
    perms[x] = y means that the sticker at label x goes to label y."""
    def __init__(self, kind):
        self.kind = kind; n, i, j = REF[kind]; C = self.C = reference(n)
        self.labels = labels(C, kind, i, j); self.size = len(self.labels)
        self.idx = np.array(sorted(self.labels, key=self.labels.get))
        normals = sorted({nrm for _, nrm in C.S}); self.face = np.array([normals.index(C.S[s][1]) for s in self.idx])
        lay = lambda ax, l, q: self.restrict(C.layer(ax, l, q))
        pair = lambda ax, l, a: then(lay(ax, l, a % 4), lay(ax, n - 1 - l, a // 4))
        turns = lambda l: np.array([[pair(ax, l, a) for a in range(16)] for ax in range(3)], dtype=np.uint8)
        self.outer, self.shared, self.own = turns(0), turns(i), turns(j)              # [axis][amounts]

    def both(self, ax, c): return then(self.outer[ax][c % 16], self.shared[ax][c // 16])       # a shared turn

    def restrict(self, M): return np.array([self.labels[int(M[s])] for s in self.idx])

    def options(self, word):
        """What the word does to the labels under each of its options; choice() gives the amounts of an option."""
        outer, shared, own = self.outer, self.shared, self.own
        if self.kind == 'wing': return products([np.array([then(outer[ax][c], own[ax][p]) for p in range(16)]) for ax, c in word])
        v, wrap, letters = word
        def letter(s, c, a):
            return np.array([then(self.both(v, c), own[v][p], shared[s][a], own[v][neg(p)], self.both(v, neg(c))) for p in range(16)])
        if self.kind == 'diag':
            assert all(a is None and c < 16 for _, c, a in letters) and letters[::2] == letters[1::2]
            block = lambda s, c: np.concatenate([products([letter(s, c, a), letter(s, c, neg(a))]) for a in range(1, 16)])
            steps = [block(s, c) for s, c, _ in letters[::2]]
        else: steps = [letter(*l) for l in letters]
        perms = products(steps)
        if wrap is None: return perms
        ax, c, chosen = wrap; wraps = [then(self.both(ax, c), own[ax][q]) for q in range(16 if chosen else 1)]
        return np.concatenate([np.argsort(w).astype(np.uint8)[perms[:, w]] for w in wraps])


def choice(kind, word, k):
    """The amounts behind option k of a word: for a wing word its inner amounts; for a centre word the amounts of the
    wrap's own turn and, for every letter, those of X (None when they are shared) and of P."""
    if kind == 'wing': return [k // 16 ** e % 16 for e in range(len(word) - 1, -1, -1)]
    _, wrap, letters = word; out = []
    if kind == 'diag':
        for _ in letters[::2]: k, b = divmod(k, 3840); a, p = divmod(b, 256); out = [(a + 1, p // 16), (neg(a + 1), p % 16)] + out
    else:
        for _ in letters: k, p = divmod(k, 16); out = [(None, p)] + out
    return k, out


# ---------------------------------------------------------------- moves
def word_moves(kind, word):
    """The axial moves of a word as (axis, {layer class: amounts or None}); None marks amounts that a type
    chooses. Layer classes: 'outer' (0, n-1), 'shared' (the row's or the middle layer), 'own' (the type's)."""
    if kind == 'wing': return [(ax, {'outer': c, 'own': None}) for ax, c in word]
    v, wrap, letters = word; out = []; prev = 0; shared = lambda c: {'outer': c % 16, **({'shared': c // 16} if c // 16 else {})}
    for s, c, a in letters:
        out += [(v, {**shared(add(prev, c)), 'own': None}), (s, {'own': None} if a is None else {'shared': a})]; prev = neg(c)
    out.append((v, {**shared(prev), 'own': None}))
    if wrap is None: return out
    ax, c, own = wrap; free = {'own': None} if own else {}
    return [(ax, {**shared(c), **free})] + out + [(ax, {**shared(neg(c)), **free})]


def merged_length(seq):
    """Moves in a sequence of (axis, {class: amounts or None}) after merging neighbours about one axis: a move
    that some type may choose to be anything is never dropped, a fixed one is dropped when it turns nothing."""
    out = []
    for ax, d in seq:
        if out and out[-1][0] == ax:
            p = out.pop()[1]
            d = {k: None if None in (p.get(k, 0), d.get(k, 0)) else add(p.get(k, 0), d.get(k, 0)) for k in set(p) | set(d)}
        if any(x is None or x for x in d.values()): out.append((ax, d))
    return len(out)


def cube_moves(n, kind, word, choices, row=None):
    """The axial moves of a word on the n x n x n cube; choices = {key: choice(kind, word, option)} for the types that
    use it (key: the depth k of a wing or x-centre, the column j of a row or of the t-centres)."""
    pair = lambda l, a: ((l, a % 4), (n - 1 - l, a // 4)) if l != n - 1 - l else ((l, a % 4 + a // 4),)
    keys = sorted(choices); own = lambda amounts: tuple(x for k in keys for x in pair(k, amounts[k]))
    layer = (n - 1) // 2 if kind == 'tee' else row; both = lambda c: pair(0, c % 16) + (pair(layer, c // 16) if c // 16 else ())
    if kind == 'wing': return [(ax, pair(0, c) + own({k: choices[k][t] for k in keys})) for t, (ax, c) in enumerate(word)]
    v, wrap, letters = word; seq = []; prev, pc = {k: 0 for k in keys}, 0
    for t, (s, c, a) in enumerate(letters):
        P = {k: choices[k][1][t][1] for k in keys}
        seq.append((v, both(add(neg(pc), c)) + own({k: add(neg(prev[k]), P[k]) for k in keys})))
        if kind == 'diag': seq.append((s, own({k: choices[k][1][t][0] for k in keys})))
        else: seq.append((s, pair(layer, a)))
        prev, pc = P, c
    seq.append((v, both(neg(pc)) + own({k: neg(prev[k]) for k in keys})))
    if wrap is None: return seq
    ax, c, _ = wrap; Q = {k: choices[k][0] for k in keys}; back = {k: neg(Q[k]) for k in keys}
    return [(ax, both(c) + own(Q))] + seq + [(ax, both(neg(c)) + own(back))]


def turned(n, move):
    """The same move on a cube that was given a quarter turn about axis 0: axis 1 has become axis 2, and axis 2 has become
    axis 1 the other way round."""
    ax, layers = move
    return (ax, layers) if ax == 0 else (2, layers) if ax == 1 else (1, tuple((n - 1 - l, -q % 4) for l, q in layers))
