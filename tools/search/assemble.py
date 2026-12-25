"""sequences.json from the results of the searches. Usage: python3 assemble.py OUT KIND=... ...
  diag=FILE:NEAR, tee=FILE:NEAR   the last line with " phases " of FILE, written by centres.c
  row=FILE:NEAR1:POOL1:NEAR3:POOL3   the first line of FILE, a row as improve.c writes it, with the plan below
  wing=ORDER,LOG,LOG,LOG,LOG      the order of placing and the outputs of wings.c, one for each phase
At every handover check.py first looks at the NEAR states with the most ways; for a row, at NEAR random ones of the
POOL * NEAR states with the most ways."""
import json, re, sys

# the phases of the x-centres and the t-centres; those of the two jobs of a row, with their first and last words
PHASES = [('aaaaaa', '100001'), ('abbbba', '110010'), ('-abba-', '011000')]
ROW = [[('aaaaaa', '100000', 1, 4), ('-aaaaa', '000001', 5, 6)], [('-aaaa-', '010010', 1, 4), ('-abba-', '011000', 5, 6)]]


def numbers(group): return [[int(x) for x in m.split()] for m in group.split(',')]


def centres(kind, path, near):
    line = [l for l in open(path) if ' phases ' in l][-1]; words = []
    for head, rest in re.findall(r'\((\d+ \d+): ([^()]*)\)', line):
        v, o = [int(x) for x in head.split()]; letters = numbers(rest)
        if kind == 'diag': letters = [[s, c, None] for s, c, _ in letters]              # the type chooses X
        words.append([v, [o >> 4 & 3, o & 15, o >> 6] if o & 15 or o >> 6 else None, letters])
    # the search counts the phases from the last one, and goes on counting before the first word
    at = [2 - min(int(d), 2) for d in re.search(r' phases (\d+)', line).group(1)]; job = []
    assert at == sorted(at) and set(at) == {0, 1, 2}
    for x, (regions, marks) in enumerate(PHASES):
        ph = {'regions': regions, 'marks': marks, 'words': [at.index(x) + 1, len(at) - at[::-1].index(x)]}
        if x < 2: ph['near'] = near
        job.append(ph)
    return {'words': words, 'jobs': [job]}


def row(path, near1, pool1, near3, pool3):
    words, jobs = [], []                                 # [v; axis:outer:row's of O; outer:row's of C:axis:amounts of X ...]
    for v, wrap, letters in re.findall(r'\[(\d); ([\d:]+); ([^\]]*)\]', open(path).readline()):
        ax, o, x = [int(y) for y in wrap.split(':')]; letters = [[int(y) for y in l.split(':')] for l in letters.split()]
        words.append([int(v), None if ax == int(v) else [ax, o + 16 * x, 1], [[s, c + 16 * cx, a] for c, cx, s, a in letters]])
    assert len(words) == ROW[0][-1][3]
    for job, near, pool in zip(ROW, (near1, near3), (pool1, pool3)):
        jobs.append([{'regions': r, 'marks': m, 'words': [a, b]} for r, m, a, b in job]); jobs[-1][0].update(near=near, pool=pool)
    return {'words': words, 'jobs': jobs}


def wings(order, *logs):
    words, job = [], []
    for k, log in enumerate(logs):
        line = [l for l in open(log) if l.startswith('universal')][-1]; new = [numbers(g) for g in re.findall(r'\(([\d ,]+)\)', line)]
        job.append({'wings': k, 'words': [len(words) + 1, len(words) + len(new)]}); words += new
    return {'place': [ord(c) - ord('a') for c in order], 'words': words, 'jobs': [job]}


def dump(seqs):
    """The file, one word or phase on a line."""
    one = lambda x: json.dumps(x, separators=(', ', ': ')); lines = lambda xs, pad: ',\n'.join(pad + one(x) for x in xs); out = []
    for kind, q in seqs.items():
        jobs = ',\n'.join('   [' + lines(job, '    ').lstrip() + ']' for job in q['jobs'])
        parts = [f'  "place": {one(q["place"])}'] if 'place' in q else []
        parts += ['  "words": [\n' + lines(q['words'], '   ') + ']', '  "jobs": [\n' + jobs + ']']
        out.append(f' "{kind}": {{\n' + ',\n'.join(parts) + '}')
    return '{\n' + ',\n'.join(out) + '}\n'


if __name__ == '__main__':
    seqs = {}
    for arg in sys.argv[2:]:
        kind, rest = arg.split('=')
        if kind == 'wing': seqs[kind] = wings(*rest.split(','))
        elif kind == 'row': path, *near = rest.split(':'); seqs[kind] = row(path, *map(int, near))
        else: path, near = rest.split(':'); seqs[kind] = centres(kind, path, int(near))
    open(sys.argv[1], 'w').write(dump(seqs))
    for kind, q in seqs.items(): print(kind, len(q['words']), 'words; phases:', [[ph['words'] for ph in job] for job in q['jobs']])
