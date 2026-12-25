"""Figures 3 and 4 of paper/nnn_atm.tex, cubes drawn with the macro \\cubefaces of its preamble. Usage:
  python3 cubefig.py wings   the wings of the 6x6x6 and the 7x7x7 cube, coloured by type
  python3 cubefig.py steps   the 7x7x7 cube after each step of the solution"""
import random, sys
import numpy as np
import check

UP, FRONT, RIGHT = (0, 1, 0), (0, 0, 1), (1, 0, 0)               # the visible faces
COLOUR = {UP: 'W', (0, -1, 0): 'Y', FRONT: 'G', (0, 0, -1): 'B', RIGHT: 'R', (-1, 0, 0): 'O'}


def cells(n):
    """The stickers of the three visible faces in the order of \\cubefaces: up, front, right, row by row."""
    top = n - 1; span = range(n)
    return [[((c, top, r), UP) for r in span for c in span], [((c, top - r, top), FRONT) for r in span for c in span],
            [((top, top - r, top - c), RIGHT) for r in span for c in span]]


def cube(n, colour, scale, extra=()):
    lists = ''.join('{' + ','.join(colour(s) for s in face) + '}' for face in cells(n))
    return '\n'.join([f'\\begin{{tikzpicture}}[isometric,scale={scale}]', f'\\cubefaces{{{n}}}{lists}', *extra, '\\end{tikzpicture}'])


def wings():
    def cube_of(n):
        def kind(s): return check.sticker_kind(check_cube, index[s])
        check_cube = check.Cube(n); index = {s: i for i, s in enumerate(check_cube.S)}; nodes = []
        def colour(s):
            faces, depths = kind(s)
            if faces == 1: return 'black!4'
            if faces == 3: return 'black!30'
            if 2 * depths[0] == n - 1: return 'black!15'                 # a midge
            at = [x + 0.5 for x in s[0]]; at = [n if v else x for x, v in zip(at, s[1])]
            nodes.append(f'\\node[font=\\scriptsize] at ({at[0]},{at[1]},{at[2]}) {{{depths[0]}}};')
            return ('RoyalBlue!35', 'BurntOrange!50')[depths[0] - 1]
        return colour, nodes
    out = []
    for n in (6, 7):
        colour, nodes = cube_of(n); body = cube(n, colour, 0.45).split('\n')
        out.append('\\labelled{' + '\n'.join(body[:-1] + nodes + body[-1:]) + f'}}{{${n}\\times{n}\\times{n}$}}')
    return '\\qquad\\qquad\n'.join(out)


def steps(n=7, seed=3):
    """The position after each step. Only the pieces that a step moves are placed anew, at random."""
    C = check.Cube(n); rnd = random.Random(seed); kind = [check.sticker_kind(C, s) for s in range(C.N)]; h = (n - 1) // 2
    centre = lambda test: {o for o in set(C.orb.tolist()) if kind[o][0] == 1 and kind[o][1] != (h, h) and test(*kind[o][1])}
    x, t, oblique = centre(lambda i, j: i == j), centre(lambda i, j: i != j == h), centre(lambda i, j: i != j and j != h)
    index = {s: i for i, s in enumerate(C.S)}

    def shuffled(cur, orbits, faces=6):
        """The stickers of these orbits placed at random; with faces=4 those of the faces L and R go home first."""
        cur = cur.copy()
        for o in sorted(orbits):
            at = [s for s in np.flatnonzero(C.orb == o) if faces == 6 or not C.S[s][1][0]]
            if faces == 4:
                side = [s for s in np.flatnonzero(C.orb == o) if C.S[s][1][0]]; cur[side] = side
            cur[at] = rnd.sample(at, len(at))
        return cur

    def solved(cur, orbits):
        cur = cur.copy()
        for o in orbits: cur[C.orb == o] = C.E[C.orb == o]
        return cur

    start = check.Position(n, seed); b = start.cur
    turns = [(rnd.randrange(3), ((0, rnd.randrange(4)), (n - 1, rnd.randrange(1, 4)))) for _ in range(20)]
    start.apply(turns); a = start.cur
    c = shuffled(np.where([k[0] > 1 for k in kind], C.E, b), x | t | oblique)
    d = shuffled(solved(c, x), oblique); e = solved(d, t); f = shuffled(e, oblique, 4); g = solved(f, oblique)
    assert (g == C.E).all()
    cubie = np.array([sorted({p for p, _ in C.S}).index(p) for p, _ in C.S])
    for cur in (a, b, c, d, e, f):                       # real positions: every sticker once and in its orbit, whole pieces
        assert sorted(cur) == list(C.E) and (C.orb[cur] == C.orb).all()
        assert all(len({cubie[cur[t]] for t in np.flatnonzero(cubie == cubie[s])}) == 1 for s in range(C.N) if kind[s][0] > 1)
    fixed = {s for s in range(C.N) if kind[s][0] == 1 and kind[s][1] == (h, h)}
    corners = fixed | {s for s in range(C.N) if kind[s][0] == 3 or kind[s] == (2, (h,))}
    edges = corners | {s for s in range(C.N) if kind[s][0] == 2}
    of = lambda orbits: {s for s in range(C.N) if C.orb[s] in orbits}
    sides = {s for s in of(oblique) if C.S[s][1][0]}
    done = [fixed, corners, edges, edges | of(x), edges | of(x | t), edges | of(x | t) | sides, set(range(C.N))]
    names = ['(a) any position', '(b) corners, midges', '(c) wings', '(d) x-centres', '(e) t-centres', '(f) row 1', '(g) row 2: solved']
    L = check.lengths(check.load(check.DATA)); moves = [20] + [L[k] - 1 for k, _ in check.kinds_of(n)]
    assert sum(moves) == check.upper_bound(L, n)
    out = ['\\begin{tabular}{@{}c@{}}']
    for i, (cur, ok, name) in enumerate(zip((a, b, c, d, e, f, g), done, names)):
        assert all(cur[s] == s or C.S[cur[s]][1] == C.S[s][1] for s in ok), name
        def colour(s): p = index[s]; letter = COLOUR[C.S[int(cur[p])][1]]; return letter if p in ok else letter.lower()
        out.append('\\labelled{' + cube(n, colour, 0.245) + f'}}{{{name}}}%')
        if i < 6: out.append(f'\\step{{{moves[i]}}}%' if i != 3 else f'\\step{{{moves[i]}}}\\\\[6pt]')
    return '\n'.join(out + ['\\end{tabular}'])


if __name__ == '__main__': print('% generated by tools/cubefig.py\n' + {'wings': wings, 'steps': steps}[sys.argv[1]]())
