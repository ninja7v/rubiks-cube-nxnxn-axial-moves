"""Turns of the layers on the reference types, for the search programs. Run from tools/search: python3 export.py

turns-diag.bin and turns-tee.bin, read by centres.c, and turns-row.bin, read by the programs for the rows: uint8 [3
axes][6 layers][4 amounts][48 labels], the layers 0, i, j, n-1-j, n-1-i, n-1 of the reference type, then the face of
every label. A row's type has two orbits, labels 0-23 and 24-47; the x-centres and the t-centres have one, labels 24-47,
and labels 0-23 are a dummy that nothing moves.
turns-wing.bin, read by wings.c: uint8 [3 axes][2][16 amounts][24 labels], the outer layers, then the layers k and
n-1-k of the wings, by the amounts (first layer, second layer) = (a % 4, a // 4)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from model import REF, Ref

for kind in ('row', 'diag', 'tee'):
    R = Ref(kind); n, i, j = REF[kind]
    turns = lambda ax, l: [R.restrict(R.C.layer(ax, l, q)) for q in range(4)]
    T = np.array([[turns(ax, l) for l in (0, i, j, n - 1 - j, n - 1 - i, n - 1)] for ax in range(3)]); face = R.face
    if R.size == 24:                                    # the dummy orbit first
        both = np.empty(T.shape[:3] + (48,), dtype=int); both[..., :24] = np.arange(24); both[..., 24:] = T + 24
        T, face = both, np.concatenate([face, face])
    assert T.shape == (3, 6, 4, 48) and (np.sort(T, axis=-1) == np.arange(48)).all()
    open(f'turns-{kind}.bin', 'wb').write(T.astype(np.uint8).tobytes() + face.astype(np.uint8).tobytes())
R = Ref('wing'); W = np.stack([R.outer, R.own], axis=1); assert W.shape == (3, 2, 16, 24)
open('turns-wing.bin', 'wb').write(W.tobytes())
