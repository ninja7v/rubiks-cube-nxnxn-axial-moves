"""The phases of the universal sequences and the exact sets of states they solve (used by check.py).

A phase of the centres is given by REGIONS and MARKS, one character for each face 0-5. A face is '-' (filled: it keeps
its colour) or a letter; faces with one letter form a region, and an option of a word is valid when it maps every
region, and every filled face, to itself. MARKS says which colours are marked: a state is the set of labels where the
marked colours are, and in the goal they are on their own faces. The states of a row's type form a table: rows for the
sets in the first orbit, columns for those in the second (one row for kinds with one orbit).

A phase may hand over to the phase Q after it when Q's words solve only a part V of Q's states: the last three words
of the phase then have to do two things at once (handover).

Phases of wings: six wings (labels PLACE) go to their places, the wings of earlier phases stay; the first phase also
brings the parity of the whole orbit to even, and the later ones keep it even."""
import ctypes, itertools, os
import numpy as np
from model import products, then

HERE = os.path.dirname(os.path.abspath(__file__))
KERNEL = ctypes.CDLL(os.path.join(HERE, 'kernel.so'))
TRIED = 1 << 20                             # different options of a word that are used at most (usable)
HANDING = 1 << 16, 1 << 18, 1 << 17         # the same for the last three words of a handover
MOST = 4096                                 # options of a word that are tried on every state, at random when it has more
WAYS, LISTED = 4096, 2500                  # ways of a near state that are looked at, and the most states it may miss
FEW, SAMPLE = 100000, 20000                 # states left after a round of a handover: few enough, or so many looked at


def call(f, *args):
    """Call a routine of the kernel. It reads arrays row by row, so they must be stored that way."""
    assert all(a.flags.c_contiguous for a in args if isinstance(a, np.ndarray))
    return f(*[ctypes.c_void_p(a.ctypes.data) if isinstance(a, np.ndarray) else ctypes.c_long(a) for a in args])


def usable(phase, perms, most):
    """The numbers of different valid options of a word for a phase: all, or `most` of them at random. The choice is always
    the same, and to leave options out can only make the solved sets smaller."""
    rng = np.random.default_rng(0); valid = phase.valid(perms)
    if len(valid) > 4 * most: valid = np.sort(rng.choice(valid, 4 * most, replace=False))
    _, first = np.unique(perms[valid], axis=0, return_index=True)
    if len(first) > most: first = rng.choice(first, most, replace=False)
    return valid[np.sort(first)]


def sets_after(perms, s):
    """The sets of labels to which the permutations take the set s."""
    out = np.zeros(len(perms), dtype=np.int64)
    for x in range(perms.shape[1]):
        if int(s) >> x & 1: out |= np.int64(1) << perms[:, x].astype(np.int64)
    return out


class CentrePhase:
    def __init__(self, ref, regions, marks):
        self.cls = np.array([f if regions[f] == '-' else 6 + ord(regions[f]) for f in ref.face])
        self.at = [None, 0] if ref.size == 24 else [0, 24]                # first label of the two parts of a state
        self.sets, self.number, self.goal = [], [], 0
        for first in self.at:
            if first is None:
                self.sets.append(np.zeros(1, dtype=np.int64)); self.number.append(np.zeros(1, dtype=np.int32)); continue
            face = ref.face[first:first + 24]; parts = []
            for ch in sorted(set(regions) - {'-'}):
                labels = [x for x in range(24) if regions[face[x]] == ch]; k = sum(marks[face[x]] == '1' for x in labels)
                parts.append([sum(1 << x for x in c) for c in itertools.combinations(labels, k)])
            sets = np.array([sum(p) for p in itertools.product(*parts)], dtype=np.int64)
            num = np.full(1 << 24, -1, dtype=np.int32); num[sets] = np.arange(len(sets))
            self.sets.append(sets); self.number.append(num)
            self.goal |= sum(1 << first + x for x in range(24) if marks[face[x]] == '1' and regions[face[x]] != '-')
        self.shape = (len(self.sets[0]), len(self.sets[1]))
        # marked[x][c]: a sticker of colour c at label x counts (its colour is marked, and x is in the region of c's face)
        counts = lambda f, c: marks[c] == '1' and regions[c] != '-' and regions[f] == regions[c]
        self.marked = np.array([[counts(f, c) for c in range(6)] for f in ref.face])

    def valid(self, perms):
        """The numbers of the options that keep every region and every filled face."""
        part = range(0, len(perms), 1 << 20); cls = self.cls.astype(np.uint8)
        return np.concatenate([x + np.flatnonzero((cls[perms[x:x + (1 << 20)]] == cls).all(axis=1)) for x in part])
    def count(self): return self.shape[0] * self.shape[1]
    def empty(self): return np.zeros(self.shape, dtype=np.uint8)
    def missing(self, W): return int(W.size - np.count_nonzero(W))
    def ignored(self): return None

    def cell(self, s):
        """The place in the table of the state with marked labels s (a number or an array)."""
        s = np.asarray(s, dtype=np.int64)
        if self.at[0] is None: return np.zeros_like(s), self.number[1][s]
        return self.number[0][s & 0xffffff], self.number[1][s >> 24]

    def start(self):
        W = self.empty(); W[self.cell(self.goal)] = 1; return W

    def images(self, part, perms, sets):
        """The numbers of the images of these sets, in the first or the second part of a state, under each permutation."""
        first, num = self.at[part], self.number[part]; t = np.zeros((len(perms), len(sets)), dtype=np.int32)
        if first is None: return t
        call(KERNEL.image_tables, np.ascontiguousarray(perms), len(perms), perms.shape[1], first, sets, len(sets), num, t)
        assert (t >= 0).all()
        return t

    def tables(self, perms):
        """The number of the image of every row and every column under each permutation."""
        return [self.images(part, perms, self.sets[part]) for part in (0, 1)]


class WingPhase:
    """States: positions of six wings, as two ordered triples (and the parity of the orbit in the first phase)."""
    def __init__(self, ref, order, k):
        self.place, self.done, self.first, self.last = order[6 * k:6 * k + 6], order[:6 * k], k == 0, k == 3
        self.trip = np.array(list(itertools.product(range(24), repeat=3)))
        self.num = lambda t: (t[..., 0].astype(np.int64) * 24 + t[..., 1]) * 24 + t[..., 2]
        self.shape = (13824 * (2 if self.first else 1), 13824)

    def valid(self, perms):
        ok = (perms[:, self.done] == self.done).all(axis=1) if len(self.done) else np.ones(len(perms), bool)
        return np.flatnonzero(ok if self.first else ok & (parity(perms) == 0))

    def tables(self, perms):
        tb = np.ascontiguousarray(self.num(perms[:, self.trip]), dtype=np.int32)       # options x triples
        if not self.first: return [tb, tb]
        q = parity(perms)[:, None].astype(np.int32)
        return [np.concatenate([q * 13824 + tb, (1 - q) * 13824 + tb], axis=1), tb]

    def start(self):
        W = np.zeros(self.shape, dtype=np.uint8); p = np.array(self.place)
        W[int(self.num(p[:3])), int(self.num(p[3:]))] = 1     # in the first phase: the row of even parity
        return W

    def states(self):
        """1 at the cells that are states the phase must solve: six different positions, free ones in the later phases, an
        even arrangement in the last (all other wings are at home). The same for the two parities of the first phase."""
        if not hasattr(self, 'cells'):
            t = self.trip; free = np.ones(24, dtype=bool); free[self.done] = False; home = np.argsort(np.array(self.place))
            ok3 = (t[:, 0] != t[:, 1]) & (t[:, 0] != t[:, 2]) & (t[:, 1] != t[:, 2]) & free[t].all(axis=1)
            at = (1 << t).sum(axis=1).astype(np.int32); self.cells = np.zeros((13824, 13824), dtype=bool)
            for u in np.flatnonzero(ok3):
                ok = self.cells[u]; ok[:] = ok3 & (at & at[u] == 0)
                if self.last: ok &= parity(np.concatenate([np.broadcast_to(t[u], (13824, 3)), t], axis=1)[:, home]) == 0
        return self.cells

    def ignored(self):
        """Cells that are not states of the phase (two wings in one place, a placed position, or an odd
        arrangement in the last phase). The options map these cells among themselves, so they never matter, and
        marking them solved from the start only saves work."""
        out = (~self.states()).astype(np.uint8); return np.concatenate([out, out]) if self.first else out

    def count(self): return int(np.count_nonzero(self.states())) * (2 if self.first else 1)

    def missing(self, W):
        return sum(int(np.count_nonzero(self.states() & (W[e:e + 13824] == 0))) for e in range(0, len(W), 13824))


def parity(perms):
    """0 for the even permutations, 1 for the odd ones."""
    n = perms.shape[1]; inv = np.zeros(len(perms), dtype=np.int64)
    for x in range(n):
        for y in range(x + 1, n): inv += perms[:, x] > perms[:, y]
    return inv & 1


def grow(phase, perms, W, everything):
    """The states that some option (perms) takes into W. From few states: the images of each under every inverse option.
    Otherwise every state left looks for an option that leads into W, among MOST at random when the word has more; among
    all when everything is to be solved."""
    idle = phase.ignored(); out = np.zeros_like(W) if idle is None else idle; u = perms[usable(phase, perms, TRIED)]
    step = max(16, min(1024, (1 << 28) // (4 * sum(phase.shape))))
    if idle is None:
        few = np.flatnonzero(W)
        if len(few) < W.size / 300:
            back = np.argsort(u, axis=1).astype(np.uint8); few = few.astype(np.uint32)
            for x in range(0, len(u), step):
                call(KERNEL.images, few, len(few), out, *phase.tables(back[x:x + step]), min(step, len(u) - x), *phase.shape)
            return out
    if len(u) > MOST: u = u[np.random.default_rng(0).permutation(len(u))]
    for x in range(0, len(u) if everything else min(len(u), MOST), step):
        call(KERNEL.preimages, W, out, *phase.tables(u[x:x + step]), min(step, len(u) - x), *phase.shape)
        if x >= 4 * step and out.all(): break
    return out


class Handover:
    """The last three words of phase P (last: their options) followed by the next phase Q: which states of P do they take
    to its goal together with EVERY state of Q into V? It is enough to look at some of the states before the last two
    words, the near states. Such a state is used when its ways, choices at these two words that lead to the goal, miss few
    states of Q. A state of P is good when, for every state of Q, one of the near states that the first word leads to does
    not miss it. To look at fewer near states can only make the set of good states smaller."""
    def __init__(self, P, last, Q, V):
        A, B, C = [p[usable(P, p, most)] for p, most in zip(last, HANDING)]; size = A.shape[1]
        of = lambda X: (X.sets[0], X.sets[1], *X.shape, 0 if X.at[0] is None else 24)
        self.P, self.A, self.of_P, self.of_Q = P, (A, len(A)), of(P), of(Q)
        self.V, self.size, self.table, self.listed = V, size, None, LISTED
        self.BC = B, len(B), C, len(C), size, P.goal, *self.of_P
        self.ways = np.zeros(P.count(), dtype=np.uint16); self.seen = np.zeros(P.count(), dtype=np.uint8)
        call(KERNEL.count_ways, *self.BC, self.ways)

    def __del__(self):
        if self.table: KERNEL.forget(ctypes.c_void_p(self.table))

    def look(self, states):
        """Look at these near states too: those that the last two words can take to the goal, each once."""
        states = np.unique(states); states = states[self.ways[states] > 0].astype(np.uint32); self.seen[states] = 1; KERNEL.look.restype = ctypes.c_void_p
        self.table = call(KERNEL.look, *self.BC, *self.of_Q, self.V, states, len(states), WAYS, self.listed, self.table or 0)

    def with_most_ways(self, near, pool):
        """`near` states at random among the pool * near ones with the most ways."""
        number = np.bincount(self.ways, minlength=1 << 16); number[0] = 0; above = np.cumsum(number[::-1])[::-1]
        least = max(1, int(np.argmax(above <= near * pool))); states = np.flatnonzero(self.ways >= least)
        return np.sort(np.random.default_rng(0).choice(states, near, replace=False)) if len(states) > near else states

    def with_word_before(self, one, near, say):
        """The good states, and the states that the word before the three (one) and these solve. While many are left, more
        near states are looked at, `near` in a round: those with the most ways that some of the states left can reach."""
        options = one[usable(self.P, one, TRIED)]
        while True:
            good, text = self.good(); say(text); W = grow(self.P, one, good, True); left = np.flatnonzero(W == 0)
            if len(left) <= FEW: break
            some = np.sort(np.random.default_rng(0).choice(left, SAMPLE, replace=False))
            new = self.in_reach(some, options, 4, near); say(f'{len(left)} states left')
            if not len(new): break
            self.look(new)
        W[:] = 1; W.reshape(-1)[self.finish(left, one, near, say)] = 0; return good, W

    def finish(self, left, one, near, say):
        """Which of the listed states do the word before the three (one) and these take to the goal together with every
        state of Q into V, when the choice at that word, too, may depend on the state of Q? Near states that the states
        left can reach are looked at, `near` in a round at most, until none is left or nothing helps. Returns those left."""
        one = one[usable(self.P, one, TRIED)]; most, before = 16, 0
        while len(left):
            solved = np.zeros(len(left), dtype=np.uint8)
            call(KERNEL.combine_two, left.astype(np.uint32), len(left), one, len(one), *self.A, self.size, *self.of_P, *self.of_Q,
                 self.table, self.listed, self.used(), solved)
            left = left[solved == 0]; say(f'{len(left)} states left after {np.count_nonzero(self.seen)} near states'); new = []
            if not len(left): break
            if len(left) != before: new = self.in_reach(left, one, most, near)
            while not len(new):                                  # no progress: use near states that miss more states of Q
                self.seen = self.used(); self.listed *= 10; most = 16
                if self.listed > 1000 * LISTED: return left
                new = self.in_reach(left, one, most, near)
            before = len(left); most *= 4; self.look(new)
        return left

    def in_reach(self, left, one, most, limit):
        """For every state in the list left, near states not seen yet that it can reach by an option of the word before
        the three (one): the `most` with the most ways. At most `limit` in all, and 8 GB of lists."""
        want = np.zeros_like(self.seen); limit = min(limit, 2 * 10 ** 9 // self.listed)
        call(KERNEL.reached, left.astype(np.uint32), len(left), one, len(one), *self.A, self.size, *self.of_P,
             self.ways, self.seen, most, want)
        new = np.flatnonzero(want)
        return new if len(new) <= limit else np.sort(np.random.default_rng(0).choice(new, limit, replace=False))

    def used(self):
        """1 for the near states that are used."""
        used = np.zeros(self.P.count(), dtype=np.uint8); call(KERNEL.in_table, self.table, used); return used

    def good(self):
        """The good states as a table, and a line about them."""
        good, info = self.P.empty(), np.zeros(4, dtype=np.int64)
        call(KERNEL.combine, *self.A, self.size, *self.of_P, *self.of_Q, self.table, self.listed, self.used(), good, info)
        n, clean, missed, reach = [int(x) for x in info]
        return good, (f'{n} of {np.count_nonzero(self.seen)} near states miss {missed / max(n, 1):.0f} states on average, '
                      f'{clean} none; {np.count_nonzero(good)} of {reach} states in reach are good')
