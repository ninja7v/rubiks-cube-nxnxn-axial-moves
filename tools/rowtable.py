"""Table 2 of paper/nnn_atm.tex: the words of the row sequence, and what each job has solved from each word on. Prints
the rows of the table.
Usage: python3 rowtable.py LOG, with the output of check.py sequences: the good states of the two handovers are taken
from it (the last line about them), and the sets of the phases that end at the goal are computed again in a few seconds."""
import itertools, re, sys
import check, phases
from model import Ref

AXES = 'xyz'


def pair(a): return ','.join({0: '0', 1: '1', 2: '2', 3: '-1'}[x] for x in (a % 4, a // 4))
def turn(axis, *amounts): return f'${AXES[axis]}\\,' + '\\,'.join(f'({a})' for a in amounts) + '$'
def shared(axis, c): return turn(axis, pair(c % 16) + (';' + pair(c // 16) if c // 16 else ''))      # outer; the row's


def share(x):
    if x == 1: return '100'
    return '%.1f' % (100 * x) if x >= 0.01 else '%.2f' % (100 * x) if x >= 0.001 else '%.4f' % (100 * x)


def shares(ref, words, ph, log):
    """The share of the phase's states that is solved from each of its words on, {number of the word: share}."""
    P = phases.CentrePhase(ref, ph['regions'], ph['marks']); a, b = ph['words']
    name = re.escape(f"{ph['regions']} {ph['marks']}: words ")
    if 'near' in ph:                                     # the first word completes the phase, the last three hand over
        good = re.findall(rf"{name}{a + 1}-{b} hand over; .*; (\d+) of \d+ states in reach are good", log)[-1]
        assert b == a + 3 and re.search(rf"{name}{a}-{b} solve all of its {P.count()} states", log)
        return {a: 1, a + 1: int(good) / P.count()}
    W, out = P.start(), {}
    for t in range(b, a - 1, -1): W = phases.grow(P, ref.options(words[t - 1]), W, False); out[t] = 1 - P.missing(W) / P.count()
    return out


def rows(seq, log):
    ref = Ref('row'); jobs = [[(ph, shares(ref, seq['words'], ph, log)) for ph in job] for job in seq['jobs']]; out = []
    for t, (v, wrap, letters) in enumerate(seq['words'], 1):
        assert wrap[2]                                                                   # as the caption says
        blocks = [(shared(v, c), turn(s, *[pair(a) for _, _, a in ls])) for (s, c), ls in itertools.groupby(letters, lambda l: l[:2])]
        cells = [str(t), shared(wrap[0], wrap[1]), *blocks[0]]
        for job, first in zip(jobs, (1, 3)):
            for k, (ph, solved) in enumerate(job):
                if ph['words'][0] <= t <= ph['words'][1]: cells += [str(first + k), share(solved[t]) if t in solved else '--']
        out.append(' & '.join(cells) + ' \\\\')
        out += [f' & & {c} & {x} & & & & \\\\' for c, x in blocks[1:]]          # letters with another C or axis of X
    return '\n'.join(out)


if __name__ == '__main__': print(rows(check.load(check.DATA)['row'], open(sys.argv[1]).read()))
