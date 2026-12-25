"""Rounds of improve. python3 evolve.py MODE MOVES SECONDS ROUNDS N THREADS PLAN1 PLAN2 OUT START ...; a START is a file with
a sequence, or -LETTERS for a fresh one from the libraries, which are in this folder. Every round runs N improvers; the best
sequences go on, the best one twice. The best 12 are kept in OUT.pool."""
import math, os, re, subprocess, sys, time


def score(text, moves):
    m = re.match(r'(\d+) a row; job 1 leaves (\S+), job 2 (\S+);', text)
    a, b = [-math.log2(max(-math.log(min(float(x), 1) + 2e-8), 1e-5)) for x in m.group(2, 3)]
    return max(a, b) + 0.25 * min(a, b) + 3 * max(0, int(m.group(1)) - moves)


def main(mode, moves, seconds, rounds, many, threads, plan1, plan2, out, *starts):
    many, moves = int(many), int(moves); seed = 1000; pool = {}; starts = [starts[i % len(starts)] for i in range(many)]
    for r in range(int(rounds)):
        run = []
        for i, s in enumerate(starts):
            seed += 1; env = dict(os.environ, OMP_NUM_THREADS=threads)
            args = ['./improve', mode, '.', str(seed), seconds, str(moves), plan1, plan2, s, f'{out}.{i}.new']
            run.append(subprocess.Popen(args, stdout=open(f'{out}.{i}.log', 'w'), env=env))
        for p in run: p.wait()
        for i in range(many):
            t = open(f'{out}.{i}.new').read().strip(); pool[t] = score(t, moves)
        best = sorted(pool, key=pool.get)[:12]; pool = {t: pool[t] for t in best}
        open(out, 'w').write(best[0] + '\n'); open(out + '.pool', 'w').write('\n'.join(best) + '\n')
        print(time.strftime('%H:%M'), f'round {r + 1}:', ' '.join(f'{pool[t]:.2f}' for t in best[:8]), '|',
              best[0].split(' [')[0], flush=True)
        starts = []
        for i in range(many):
            k = [0, 0, 1, 2, 3, 4, 5, 6][i % 8]; k = min(k, len(best) - 1)
            open(f'{out}.{i}.in', 'w').write(best[k] + '\n'); starts.append(f'{out}.{i}.in')


if __name__ == '__main__': main(*sys.argv[1:])
