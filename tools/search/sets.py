"""For first.c: the states of phases 1 and 3 that the words of a row from the second on solve, by the checker's routines.
Usage: python3 sets.py SEQUENCES.json OUT, which writes OUT.1.raw and OUT.2.raw"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import check, phases
from model import Ref

seq = check.load(sys.argv[1])['row']; ref = Ref('row'); options = [ref.options(w) for w in seq['words']]
for j, (p, q) in enumerate(seq['jobs'], 1):
    P, Q = [phases.CentrePhase(ref, ph['regions'], ph['marks']) for ph in (p, q)]; V = Q.start(); a, b = q['words']
    for t in range(b - 1, a - 2, -1): V = phases.grow(Q, options[t], V, False)
    hand = phases.Handover(P, options[1:4], Q, V); hand.look(hand.with_most_ways(p['near'], p['pool']))
    W, text = hand.good(); print(f'job {j}: {text}', flush=True)
    with open(f'{sys.argv[2]}.{j}.raw', 'wb') as f:
        f.write(np.array(W.shape, dtype=np.int64).tobytes() + P.sets[0].tobytes() + P.sets[1].tobytes() + W.tobytes())
