# Solving the n×n×n Rubik's cube in Θ(n) axial moves

A paper and the programs that build and check its proof. In the axial turn metric (ATM) a move turns any
layers of one axis, each by its own amount: on a 5×5×5 cube, turning the top layer a quarter turn
clockwise and the third layer a half turn in the same move is a single move.

## Main result

**For every n ≥ 2, the ATM God's number of the n×n×n cube is at most
55⌊n/2⌋ + 78 for even n and 55⌊n/2⌋ + 163 for odd n, so at most 27.5n + 135.5.** Counting move
sequences shows that it is at least 6.44n − O(1), so it grows linearly in n. The same
lower bound holds for the average number of moves that a random position needs. In the single slice,
outer block and block turn metrics God's number grows as n²/log n. The paper is
[`paper/nnn_atm.pdf`](paper/nnn_atm.pdf) (source: [`paper/nnn_atm.tex`](paper/nnn_atm.tex)).

The proof rests on a simple fact: the centre stickers of one type, fixed by two depths, are moved
only by the outer layers and by the layers of those two depths. So one fixed sequence of axial moves
can turn the layers of every type by amounts that the type chooses for itself, and what the sequence
can do to a type is the same for every n. One computation, done once, finds sequences that solve all
the pieces of one kind at the same time, on every cube size. A position is solved in these steps:

| Step | Moves |
| --- | --- |
| Corners, and for odd n the midges: a 2×2×2 or 3×3×3 position | 11 for even n, 20 for odd n |
| All the wings | 67 |
| All the x-centres (on the diagonals of each face) | 57 |
| All the t-centres (on the middle row and column, odd n only) | 77 |
| The other centres, called oblique, row by row: ⌊n/2⌋ − 1 rows | 56 per row |

Every type of oblique centres belongs to two rows, and each row solves half of it. That is why one short
sequence, six words long, does for all the rows. Moves about one axis that follow each other merge into
one, which saves one move at the start of every sequence; for the rows this works because every second
row is done with the whole cube given a quarter turn. For the 7×7×7 cube, for example, the bound is 20 +
66 + 56 + 76 + 2·55 = 328 moves. A program that follows the proof solves random cubes of sizes 4 to 13.

## Formal proof and better bounds

Jeremy Mrzyglocki, Tomas Rokicki, Maxine Perroni-Scharf and Erik Demaine have since formalized these bounds in Lean and
improved the upper one, in [edemaine/lean-rubik](https://github.com/edemaine/lean-rubik):

| Upper bound | Holds for | Proof |
| --- | --- | --- |
| 27.5n + 135.5 | every n ≥ 2 | this repository; also in Lean, by another construction |
| 20n + 189, and 20n + 128 for even n | every n ≥ 2 | Lean |
| 107 and 189 | n = 4 and n = 5 (here: 133 and 218) | Lean |
| 18.5n + 8653 | every n ≥ 2 | Lean |
| 15.44n + 2,700,000, from 15.42n + O(log² n) with explicit constants | every n ≥ 2 | Lean |
| sn + O(√n), with s = log₂(24!/(4!)⁶)/8 ≈ 6.4409853 | every n ≥ 2 | Lean |

The last one matches the lower bound, which Lean also proves, as sn − 6 for the average and so for the worst position:
the counting bound is asymptotically tight. The Lean proof does not need the sequences of this repository, and it does
not check them either: that the sequences work from every state rests on `tools/check.py`. Section 8 of the paper says
more.

## The sequences and their check

`tools/sequences.json` holds the sequences: their words and, for each phase, the faces it fills or the
wings it places. `tools/check.py` recomputes everything else from that file, and shares no code with the
search:

```
cd tools
gcc -O3 -march=native -fopenmp -shared -fPIC -o kernel.so kernel.c
python3 check.py types 13                              # every layer turn keeps the type of every sticker
python3 check.py sequences > check.log                 # every sequence, from every state (4 hours)
python3 check.py words 4,5,6,7,8,9,10,11,12,13 4       # every word on whole cubes, move by move
python3 check.py solve 4,5,6,7,8,9,10,11,12,13 2       # random cubes solved, move by move (25 minutes)
python3 boundsfig.py                                   # Figure 1
python3 typefig.py                                     # Figure 2
python3 cubefig.py wings                               # Figure 3
python3 cubefig.py steps                               # Figure 4
python3 rowtable.py check.log                          # Table 2, the row sequence
python3 counting.py 2 12                               # Table 3
```

The times are processor time, summed over all cores: on a PC with 24 threads the two long checks took 13 and 7 minutes.
Most of the first one goes into the handovers of the rows. `tools/near.npz` keeps the intermediate states (the "near states")
that they use, so that the check need not search for them. It is only a shortcut: the check computes what each of these
states does, and a wrong file could not make a false statement pass. `python3 check.py near` writes the file again from
the sequences alone (5 hours); `check.py solve` uses it to choose the options of the rows without repeating the proof.

The programs need Python 3 with NumPy 2 and a C compiler with OpenMP; the runs used
Python 3.14, NumPy 2.3 and GCC 15.2. Section 7 of the paper lists what each check covers.

## The search

The programs in `tools/search/` found the sequences; the check does not need them. They need a processor
with AVX-512 VBMI, and each says at its top what its arguments mean. `export.py` writes the turns of the
reference types, `wings.c` searches the sequences for the wings, one phase at a time, and `centres.c` those for the
x-centres and the t-centres. For example, for the x-centres:

```
cd tools/search
python3 export.py
gcc -O3 -march=native -fopenmp -o centres centres.c -lm
AMAX=0 ./centres turns-diag.bin 30 70 1 4096 400 0 diag \
  aaaaaa/-abba-:000000/011000:0.8,aaaaaa/abbbba:000000/110010:1,aaaaaa/aaaaaa:000000/100001:1.1
```

This took 80 minutes of processor time and found a sequence of 59 moves. The search is random and runs in
parallel, so every run finds other sequences, of about the same length: the one in `sequences.json` has 57.

The sequence for the rows starts from libraries of good words (`library.c`, for phases 1 and 3 and for phases 2 and 4,
words of 2 to 6 letters). The libraries that were used are in the repository (`lib13-*.bin`, `lib24-*.bin`), so the
loop over `./library` below, which takes 50 minutes on all cores, can be skipped. A plan says what each of the six
words does in the two halves of the work, from the last word to the first. `improve.c` replaces one word after another
by better ones, and `evolve.py` runs several at the same time and goes on from the best:

```
for p in library improve pairs first; do gcc -O3 -march=native -fopenmp -o $p $p.c -lm; done
for r in 2 3 4 5 6; do ./library 1 3 $r 300 1 lib13-$r.bin; ./library 2 4 $r 300 1 lib24-$r.bin; done
PLAN1='g2 g2 h1 H1 g1 g1'; PLAN2='g4 g4 h3 H3 g3 g3'; mkdir near
python3 evolve.py all 56 400 8 8 3 "$PLAN1" "$PLAN2" start.txt -453422     # a first sequence
python3 evolve.py near 56 420 8 8 3 "$PLAN1" "$PLAN2" row.txt start.txt    # words 3 to 6
./pairs 1 540 56 "$PLAN1" "$PLAN2" row.txt pairs.txt                       # words 1 and 2: new ones,
sort -g pairs.txt | head -1 > pair.txt                                     # and the best pair improved
./improve first . 1 540 56 "$PLAN1" "$PLAN2" pair.txt final.txt
```

`assemble.py` turns the results into `sequences.json`. If the check leaves a few states that nothing helps, `sets.py` writes
the exact sets before the first word, and `first.c` looks for another first word. The runs that found the sequences of that
file took about 300 hours of processor time, nearly all of them for the rows.

## Layout

| Path | Contents |
| --- | --- |
| `tools/sequences.json` | the sequences |
| `tools/near.npz` | near states that are enough for the handovers of the rows |
| `tools/model.py` | what the words do to a type of pieces, and their moves on a cube |
| `tools/phases.py`, `tools/kernel.c` | the sets of states that every phase solves, and the handovers between phases |
| `tools/check.py` | the checks of Section 7 |
| `tools/cube.py` | sticker model of the n×n×n cube |
| `tools/search/` | the programs that found the sequences, and the libraries of words they start from |
| `tools/boundsfig.py`, `tools/typefig.py`, `tools/cubefig.py` | Figures 1 to 4 |
| `tools/rowtable.py`, `tools/counting.py` | Tables 2 and 3 |
| `paper/` | the paper |

## Use of AI

The sequences, the programs and the text of the paper were developed with the assistance of the AI system Claude
(Anthropic). The author takes full responsibility for the content.

## Licence

MIT; see [`LICENSE`](LICENSE).
