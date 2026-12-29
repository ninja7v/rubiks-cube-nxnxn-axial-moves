"""Checks of paper/nnn_atm.tex (Section 7). Run from this folder.

  python3 check.py types MAXN           no layer turn of any cube with 2 <= n <= MAXN changes the kind or the
                                        depths of a sticker (Section 2)
  python3 check.py sequences [FILE]     every sequence does its job from every state; the phases follow from one
                                        another; the shared parts cancel; the moves are recounted
  python3 check.py near [FILE]          writes near.npz, the near states of the rows, found from the sequences alone
  python3 check.py words SIZES TRIALS [FILE]   every word of the sequences, with random choices, turned on
                                        whole cubes: each type moves as its reference does and nothing else
                                        moves (wing words may move centres, x-centre words other centres)
  python3 check.py solve SIZES SEEDS [FILE]    random cubes with corners and midges solved are solved by the
                                        sequences, each type choosing its options; the whole list of moves is
                                        applied to the scrambled cube, and merged it is within the bound

A sequence (sequences.json) is a list of words and one or two jobs, a job a list of phases in order. A phase uses the
words FROM to TO, counted from 1; NEAR, when present, says that its last three words also bring the next phase into the
part V of its states that the words after them solve (phases.Handover; NEAR states before the last two words are looked
at first, at random among the POOL * NEAR ones with the most ways, then others that are of use to the states left).
near.npz keeps near states that are enough for the rows, so that they need not be searched for. Nothing is taken from
it on trust: the check computes what each of them does, and a wrong list could only leave states unsolved. A row's
sequence has two jobs: the first brings a type from any state to the start of the second, which the type does in its
other row, where its two depths, and so its two orbits, have changed roles; the faces solved are the same. Every other
row is done on the cube given a quarter turn about axis 0, so that its first move is about the axis of the last move of
the row before it."""
import itertools, json, os, random, sys, time
import numpy as np
import model, phases
from model import Ref, then
from cube import Cube, Moves, merge, first_half

HERE = os.path.dirname(os.path.abspath(__file__)); DATA, NEAR = [os.path.join(HERE, f) for f in ('sequences.json', 'near.npz')]


def load(path):
    """The sequences, with their words as in model.py."""
    seqs = json.load(open(path)); tuples = lambda moves: [tuple(m) for m in moves]
    for kind, q in seqs.items():
        if kind == 'wing': q['words'] = [tuples(w) for w in q['words']]
        else: q['words'] = [(v, None if wrap is None else tuple(wrap), tuples(letters)) for v, wrap, letters in q['words']]
    return seqs


def stored(path):
    """The near states kept for the handovers of the rows, {regions of the phase: numbers}; none for another file."""
    if path != DATA or not os.path.exists(NEAR): return {}
    with np.load(NEAR) as z: return {name: np.cumsum(z[name], dtype=np.int64) for name in z.files}


def write_near(path):
    """Find near states for the rows without the stored ones, and keep those that are used."""
    seq = load(path)['row']; jobs, left = solved_sets('row', seq, Ref('row'), keep=True, say=lambda text: print(text, flush=True))
    assert not left, f'{left} states left'; lists = {}
    for (P, ph, _, _, near), *_ in jobs: lists[ph['regions']] = np.flatnonzero(np.unpackbits(near)[:P.count()])
    np.savez_compressed(NEAR, **{name: np.diff(x, prepend=0).astype(np.uint32) for name, x in lists.items()})


def cancels(kind, words):
    """The shared part of these words (the outer layers, and the shared layers of rows and t-centres) is a product
    that reduces to nothing, by merging neighbours about one axis and dropping empty moves."""
    out = []
    for ax, d in [m for w in words for m in model.word_moves(kind, w)]:
        m = (ax, d.get('outer') or 0, d.get('shared') or 0)
        if out and out[-1][0] == ax: p = out.pop(); m = (ax, model.add(p[1], m[1]), model.add(p[2], m[2]))
        if m[1] or m[2]: out.append(m)
    return not out


def follows(phs):
    """The regions of every phase hold exactly their own colours, by what the earlier phases did; after the last
    phase every face is filled."""
    blocks = [frozenset(range(6))]                       # sets of faces whose colours lie on exactly these faces
    for ph in phs:
        reg, mk = ph['regions'], ph['marks']; new = []
        for r in ([f for f in range(6) if reg[f] == ch] for ch in sorted(set(reg) - {'-'})):
            assert frozenset().union(*[b for b in blocks if b <= set(r)]) == set(r), ph
            for b in blocks:
                if b <= set(r): new += [frozenset(f for f in b if mk[f] == m) for m in '01' if m in {mk[f] for f in b}]
        assert all(frozenset([f]) in blocks for f in range(6) if reg[f] == '-'), ph
        blocks = new + [b for b in blocks if len(b) == 1 and reg[min(b)] == '-']
    return all(len(b) == 1 for b in blocks)


def solved_sets(kind, seq, ref, keep=False, say=lambda *a: None, known={}, prove=True):
    """What the words of a sequence solve in every job, from its last phase back, and the number of states left. For a
    job, a list of its phases as (states object, its entry of the file, sets, shares, near): sets[t] is the table of
    states that the phase's words from number t on solve (packed, only when keep is set); shares[t] the share of its
    states solved from word t on, counted from 0 in the sequence. The last two words of a handover have none; near are
    the states before them that it uses (packed). known: near states to look at (stored). Without prove, a handover with
    known near states is not computed: its sets are None, and only near is given."""
    out, left_over, words = [], 0, seq['words']
    for job in reversed(seq['jobs']):
        phs, nxt = [], None
        for ph in reversed(job):
            t0 = time.time(); a, b = ph['words'][0] - 1, ph['words'][1]; last = ph is job[0]
            if kind == 'wing': P = phases.WingPhase(ref, seq['place'], ph['wings'])
            else: P = phases.CentrePhase(ref, ph['regions'], ph['marks'])
            name = f"{ph.get('regions', 'wings')} {ph.get('marks', '')}".strip()
            tell = lambda text: say(f'  {name}: {text}  ({time.time() - t0:.0f} s)')
            if ph.get('near') and not prove and ph['regions'] in known and last:
                near = np.zeros(P.count(), dtype=np.uint8); near[known[ph['regions']]] = 1
                phs.insert(0, (P, ph, None, {}, np.packbits(near))); left = 0; continue
            if ph.get('near'):
                own = b - 3; hand = phases.Handover(P, [ref.options(w) for w in words[own:b]], *nxt)
                if ph['regions'] in known: hand.listed = 100 * phases.LISTED; hand.look(known[ph['regions']])
                else: hand.look(hand.with_most_ways(ph['near'], ph.get('pool', 1)))
            else: assert nxt is None or not nxt[0].missing(nxt[1]), 'the next phase needs a handover'; own, hand = b, None
            W = P.start(); handed = lambda text: tell(f'words {b - 2}-{b} hand over; {text}' if 'good' in text else text); all_in = None
            if hand and last and a == own - 1: W, all_in = hand.with_word_before(ref.options(words[a]), ph['near'], handed)
            elif hand: W, text = hand.good(); handed(text)
            if P.ignored() is not None: W |= P.ignored()
            sets = [np.packbits(W)] if keep else []; shares = {own: 1 - P.missing(W) / P.count()} if hand else {}
            for t in range(own - 1, a - 1, -1):
                W = phases.grow(P, ref.options(words[t]), W, last and t == a) if all_in is None else all_in
                shares[t] = 1 - P.missing(W) / P.count()
                if keep: sets.insert(0, np.packbits(W))
            near = np.packbits(hand.used()) if hand and keep else None
            left = P.missing(W); part = 'all' if not left else f'{100 * (1 - left / P.count()):.2f} %'
            say(f'  {name}: words {a + 1}-{b} solve {part} of its {P.count()} states  ({time.time() - t0:.0f} s)')
            phs.insert(0, (P, ph, sets, shares, near)); nxt = (P, W)
        out.insert(0, phs); left_over += left
    return out, left_over


def check_sequences(path):
    for kind, seq in load(path).items():
        words = seq['words']; moves = [m for w in words for m in model.word_moves(kind, w)]
        assert cancels(kind, words), (kind, 'the shared part does not cancel')
        for job in seq['jobs']:                          # the phases of a job use all the words, one after the other
            ends = [ph['words'] for ph in job]; assert ends[0][0] == 1 and ends[-1][1] == len(words), ends
            assert all(x[1] + 1 == y[0] for x, y in zip(ends, ends[1:])), ends
        if kind == 'wing': assert [ph['wings'] for ph in seq['jobs'][0]] == [0, 1, 2, 3] and sorted(seq['place']) == list(range(24))
        else:
            assert all(cancels(kind, [w]) for w in words), 'the shared part of a word does not cancel'
            assert follows([ph for job in seq['jobs'] for ph in job]); check_free(words)
        if kind == 'row':
            assert {v for v, _, _ in words} == {0} and {moves[0][0], moves[-1][0]} == {1, 2}, \
                'every other row is turned about axis 0, so that it merges a move with the one before'
            assert all(ph['regions'][0] == ph['regions'][5] == '-' for ph in seq['jobs'][1]), \
                'the second job must not see the faces of axis 0'
        print(f'{kind}: {len(words)} words, {model.merged_length(moves)} moves; shared part cancels', flush=True)
        _, left = solved_sets(kind, seq, Ref(kind), say=lambda text: print(text, flush=True),
                              known=stored(path) if kind == 'row' else {})
        assert not left, f'{left} states left'
    print('every sequence does its job from every state', flush=True)


def check_free(words):
    """X and the wrap of a centre word are about other axes than its P's, as Definition 5 asks. By its form
    W (C P X P^-1 C^-1) ... W^-1, a word is then nothing without its X's, whatever the type chooses."""
    for v, wrap, letters in words: assert all(s != v for s, _, _ in letters) and (wrap is None or wrap[0] != v)


# ---------------------------------------------------------------- whole cubes
def units(C, kind, row=None):
    """The types of a kind on cube C, {key: {sticker: label}}: for a row, all the columns, on both sides of it."""
    n, fh = C.n, first_half(C.n)
    if kind == 'row': return {j: model.labels(C, kind, row, j) for j in fh if j != row}
    return {k: model.labels(C, kind, (n - 1) // 2 if kind == 'tee' else k, k) for k in fh}


def kinds_of(n):
    """The sequences used on the n x n x n cube, in order, as (kind, row)."""
    fh = first_half(n)
    return [('wing', None), ('diag', None)] + ([('tee', None)] if n % 2 else []) + ([('row', i) for i in fh] if len(fh) > 1 else [])


def sticker_kind(C, s):
    inner = sorted(min(x, C.n - 1 - x) for x in C.S[s][0] if x not in (0, C.n - 1))
    return 3 - len(inner), tuple(inner)


def check_types(maxn):
    for n in range(2, maxn + 1):
        C = Cube(n); kinds = [sticker_kind(C, s) for s in range(C.N)]
        assert all(kinds[int(t)] == kinds[s] for P in C.T.values() for s, t in enumerate(P)), n
    print(f'every layer turn of every cube with n <= {maxn} keeps the type of every sticker', flush=True)


def check_words(sizes, trials, path, seed=1):
    """Words with random options on whole cubes. A word whose shared part cancels is tested alone; the words of
    the wings, whose outer turns cancel only together, as one."""
    seqs = load(path); rnd = random.Random(seed); refs = {k: Ref(k) for k in seqs}; total = 0
    groups = {k: [q['words']] if k == 'wing' else [[w] for w in q['words']] for k, q in seqs.items()}
    options = {k: [[refs[k].options(w) for w in g] for g in gs] for k, gs in groups.items()}
    for n in sizes:
        C = Cube(n); M = Moves(C); count = 0
        for kind, row in kinds_of(n):
            if kind not in seqs: continue
            us = units(C, kind, row)
            for words, opts in zip(groups[kind], options[kind]):
                for _ in range(trials):
                    pick = {key: [rnd.randrange(len(p)) for p in opts] for key in us if rnd.random() < 0.8}; P = C.E
                    for t, w in enumerate(words):
                        chosen = {k: model.choice(kind, w, x[t]) for k, x in pick.items()}
                        P = C.mul(P, *[M.perm(mv) for mv in model.cube_moves(n, kind, w, chosen, row)])
                    moved = set(np.nonzero(P != C.E)[0].tolist())
                    for key, lab in us.items():
                        idx = np.array(sorted(lab, key=lab.get)); want = np.arange(len(idx))
                        got = np.array([lab[int(P[s])] for s in idx])
                        if key in pick: want = then(want, *[p[x] for p, x in zip(opts, pick[key])])
                        assert np.array_equal(got, want), (n, kind, row, key, words)
                        moved -= set(idx.tolist())
                    for s in moved:
                        k, d = sticker_kind(C, s)
                        if kind == 'wing': assert k == 1 or (k == 2 and d[0] in pick), (n, kind, s)
                        elif kind == 'diag': assert k == 1 and d[0] != d[1], (n, kind, s)
                        else: raise AssertionError((n, kind, row, C.S[s]))
                    count += 1
        total += count; print(f'n={n}: {count} words with random choices move the whole cube as the reference types say', flush=True)
    print(f'{total} words checked on whole cubes', flush=True)


# ---------------------------------------------------------------- solving
class Position:
    """A random position: corners, midges and fixed centres solved, wings and centres scrambled. cur[s] is
    the sticker at position s."""
    def __init__(self, n, seed):
        C = self.C = Cube(n); self.M = Moves(C); rnd = random.Random(seed); self.cur = C.E.copy()
        for k, lab in units(C, 'wing').items():
            idx = np.array(sorted(lab, key=lab.get))
            mate = {int(s): next(t for t in range(C.N) if C.S[t][0] == C.S[s][0] and t != s) for s in idx}
            sigma = list(range(24)); rnd.shuffle(sigma); new = self.cur.copy()
            for l in range(24):
                new[idx[sigma[l]]] = self.cur[idx[l]]; new[mate[int(idx[sigma[l]])]] = self.cur[mate[int(idx[l])]]
            self.cur = new
        for o in sorted(set(C.orb.tolist())):
            members = np.nonzero(C.orb == o)[0]
            if sticker_kind(C, members[0])[0] == 1 and len(members) == 24:
                self.cur[members] = self.cur[rnd.sample(list(members), 24)]
        self.normals = sorted({nrm for _, nrm in C.S})

    def turn(self, times):
        """Look at the cube after quarter turns of the whole of it about axis 0."""
        for _ in range(times): R = self.C.rotx; self.cur = self.C.inv(R)[self.cur[R]]

    def apply(self, seq):
        for mv in seq: P = self.M.perm(mv); new = np.empty_like(self.cur); new[P] = self.cur; self.cur = new

    def pieces(self, lab): return np.array([lab[int(self.cur[s])] for s in sorted(lab, key=lab.get)])     # home label at each label
    def colours(self, lab): return np.array([self.normals.index(self.C.S[int(self.cur[s])][1]) for s in sorted(lab, key=lab.get)])
    def solved(self): return all(self.C.S[int(self.cur[s])][1] == self.C.S[s][1] for s in range(self.C.N))


def cell_of(P, held):
    """The place in the table of a phase's state; held[x] is what is at label x: a home label for wings, a colour for
    centres."""
    if isinstance(P, phases.WingPhase):
        at = np.argsort(held)[np.array(P.place)]; odd = P.first and phases.parity(held[None])[0]
        return int(P.num(at[:3])) + (13824 if odd else 0), int(P.num(at[3:]))
    a, b = P.cell(sum(1 << x for x in range(len(held)) if P.marked[x][held[x]])); return int(a), int(b)


def bit(packed, shape, cell): f = cell[0] * shape[1] + cell[1]; return packed[f >> 3] >> (7 - (f & 7)) & 1


def moved(held, perm): out = np.empty_like(held); out[perm] = held; return out


class Choices:
    """The choices of the types at the words of a job (its phases: phs)."""
    def __init__(self, phs, options):
        self.phs, self.options, self.valid, self.last = phs, options, {}, {}
        for k, (P, ph, *_) in enumerate(phs):
            a, b = ph['words'][0] - 1, ph['words'][1]; own = b - 3 if ph.get('near') else b
            for t in range(a, own): self.valid[t] = phases.usable(P, options[t], phases.TRIED)
            if own == b: continue
            one, two, three = [phases.usable(P, options[t], most) for t, most in zip(range(own, b), phases.HANDING)]
            done = {}                                    # the options of the last word by the state they complete
            for z, s in zip(three, phases.sets_after(np.argsort(options[b - 1][three], axis=1), P.goal)): done.setdefault(int(s), []).append(z)
            self.last[k] = one, two, done

    def choose(self, held, rnd):
        """The options one type takes at the words of the job (their numbers); held: what its labels hold."""
        picks = {}
        for k, (P, ph, sets, _, _) in enumerate(self.phs):
            a, b = ph['words'][0] - 1, ph['words'][1]; own = b - 3 if k in self.last else b
            for t in range(a, own):                      # an option that leads into the next set
                valid = self.valid[t].copy(); np.random.default_rng(rnd.randrange(1 << 32)).shuffle(valid); after = lambda x: moved(held, self.options[t][x])
                x = sets and next((x for x in valid if bit(sets[t - a + 1], P.shape, cell_of(P, after(x)))), None)
                if x is None:                            # or, before a handover, one that it can go on from
                    assert t == own - 1; x = next(x for x in valid if self.through(k, after(x), rnd))
                picks[t] = x; held = after(x)
            if own < b: found, held = self.through(k, held, rnd); picks.update(zip(range(own, b), found))
        return [int(picks[t]) for t in sorted(picks)]

    def through(self, k, held, rnd):
        """Options of the last three words of phase k that take what a type's labels hold to its goal and into the set V of
        the next phase Q, by one of the near states of the handover, and what the labels hold then; None if there are none."""
        P, ph, _, _, near = self.phs[k]; Q, _, (V, *_), *_ = self.phs[k + 1]; one, two, done = self.last[k]
        last = self.options[ph['words'][1] - 3:ph['words'][1]]
        met = phases.sets_after(last[0][one], sum(1 << x for x in range(len(held)) if P.marked[x][held[x]]))
        for e in rnd.sample(hits := np.flatnonzero(bit(near, P.shape, P.cell(met))).tolist(), len(hits)):
            after = phases.sets_after(last[1][two], int(met[e])); first = moved(held, last[0][one[e]])
            ways = [y for y, s in zip(two, after.tolist()) if s in done]; rnd.shuffle(ways)
            for y in ways:
                second = moved(first, last[1][y]); s = sum(1 << x for x in range(len(held)) if P.marked[x][second[x]])
                for z in done[s]:
                    third = moved(second, last[2][z])
                    if bit(V, Q.shape, cell_of(Q, third)): return [one[e], y, z], third
        return None


def solve(sizes, seeds, path):
    """Random cubes, solved kind by kind; every type chooses its options from its own stickers alone."""
    seqs = load(path); positions = [(n, s, Position(n, s)) for n in sizes for s in range(seeds)]; parts = {}; rnd = random.Random(1)
    for kind in ('wing', 'diag', 'tee', 'row'):
        ref = Ref(kind); seq = seqs[kind]; words = seq['words']; options = [ref.options(w) for w in words]
        known = stored(path) if kind == 'row' else {}
        jobs, left = solved_sets(kind, seq, ref, keep=True, known=known, prove=False); assert not left
        choices = [Choices(phs, options) for phs in jobs]
        for n, s, pos in positions:
            for row in [row for kd, row in kinds_of(n) if kd == kind]:
                us = units(pos.C, kind, row); picks = {}; turn = kind == 'row' and row % 2 == 0
                if turn: pos.turn(1)                         # every other row is done on the turned cube
                holds = lambda lab: pos.pieces(lab) if kind == 'wing' else pos.colours(lab)
                for key, lab in us.items():
                    second = kind == 'row' and key < row             # its first job was done in row key
                    picks[key] = choices[second].choose(holds(lab), rnd)
                moves = []
                for t, w in enumerate(words):
                    chosen = {k: model.choice(kind, w, p[t]) for k, p in picks.items()}
                    moves += model.cube_moves(n, kind, w, chosen, row)
                pos.apply(moves); parts[n, s, kind, row] = [model.turned(n, m) for m in moves] if turn else moves
                for key, lab in us.items():              # on the cube: every type is solved, or after job 1 its first two faces are
                    home = np.arange(24) if kind == 'wing' else ref.face; right = holds(lab) == home
                    if kind == 'row' and key > row: right = right[np.isin(ref.face, (0, 5))]
                    assert right.all(), (n, s, kind, row, key)
                if turn: pos.turn(3)
        print(f'{kind}: done on {len(positions)} cubes', flush=True)
    for n, s, pos in positions:
        seq = [m for kd, row in kinds_of(n) for m in parts[n, s, kd, row]]; q = Position(n, s); q.apply(seq)
        used, bound = len(merge(seq)), sequence_bound(seqs, n); assert q.solved(), (n, s); assert used <= bound, (n, s, used, bound)
        print(f'n={n:2d} seed={s}: solved by {used} axial moves after the corners and midges; the sequences have {bound}', flush=True)


def lengths(seqs):
    """Merged moves of the sequence of every kind."""
    return {k: model.merged_length([m for w in q['words'] for m in model.word_moves(k, w)]) for k, q in seqs.items()}


def sequence_bound(seqs, n):
    """Moves of the sequences used on the n x n x n cube, each merged on its own, and every row with the row before it."""
    L = lengths(seqs); return sum(L[k] for k, _ in kinds_of(n)) - max(0, len(first_half(n)) - 1)


def upper_bound(L, n):
    """The bound that the proof of Theorem 1 gives: 20 moves (n odd) or 11 (n even) for the corners and midges, then
    every sequence of lengths L, whose first move merges with the last move before it (every other row is turned, so that
    this holds between rows too). For n = 4 and 5 there is no row."""
    return (20 if n % 2 else 11) + sum(L[k] - 1 for k, _ in kinds_of(n))


def theorem(L, n):
    """The bound as Theorem 1 states it, with floor(n/2) - 1 rows for every n >= 4."""
    return (20 if n % 2 else 11) + L['wing'] + L['diag'] - 2 + (L['tee'] - 1) * (n % 2) + (L['row'] - 1) * (n // 2 - 1)


if __name__ == '__main__':
    what = sys.argv[1]; path = lambda k: sys.argv[k] if len(sys.argv) > k else DATA
    if what == 'types': check_types(int(sys.argv[2]))
    elif what == 'sequences': check_sequences(path(2))
    elif what == 'near': write_near(path(2))
    elif what == 'words': check_words([int(x) for x in sys.argv[2].split(',')], int(sys.argv[3]), path(4))
    elif what == 'solve': solve([int(x) for x in sys.argv[2].split(',')], int(sys.argv[3]), path(4))
