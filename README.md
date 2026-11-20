# differentiable-alignment

Sequence alignment on the GPU with a gradient: batched Needleman-Wunsch (global) and Smith-Waterman (local) with linear
gaps, exact (temperature 0) or with the maximum smoothed by `temperature * logsumexp(./temperature)` (Mensch and Blondel
2018), so an alignment score can be a training error.

What is aligned is a matrix of match scores, not letters: residues with a substitution matrix, a predicted distribution
against the residues it must explain (log-probability as the score), or two sequences of learned codes.

```python
from differentiable_alignment import align, expected_alignment
score = align(scores, gap=1.0, lengths_a=la, lengths_b=lb, mode="global", temperature=0.2)   # (B,)
pairs = expected_alignment(scores, gap=1.0, temperature=0.2)   # (B, m, n) probability of each pair being matched
```

Checked against the textbook programme cell by cell, against parasail with BLOSUM62, and numerically for the
gradient (`tests/`).

## What it offers

- `align(scores, gap, ...)`: the score of each pair in a batch, in three modes. `"global"` matches every position or
  charges it a gap; `"local"` takes the best pair of segments; `"semiglobal"` consumes every position of the first
  sequence and enters and leaves the second anywhere for free, so a stretch of residues can use any run of a
  profile's columns. `gap_b` gives the positions of the second sequence their own gap cost.
- `expected_alignment(scores, gap, ...)`: the probability of each pair of positions being matched, as the gradient
  of the smoothed score.
- `align_reference(...)`: the textbook programme on plain lists, the oracle of the tests.
- Multi-hit local alignment of a sequence against a profile, with several hits per sequence for tandem repeats and
  several domains of one family: `triton_multihit.align_multihit` and `multihit_posteriors` on a card, and the
  reference programmes in `multihit.py`.
- Triton kernels for a card: `align` sends local alignments at temperature 1 in float32 on CUDA to
  `triton_local.align_local` (set `ALIGN_TRITON=0` to keep the PyTorch programme), and `triton_paths.viterbi` finds
  the best path of labels through per-residue gains.

## Install

From a clone, with PyTorch 2.4 or later; the Triton kernels also need a CUDA card and Triton.

```sh
pip install -e .
```

## Tests

```sh
pip install pytest parasail
pytest -q
```

The tests compare every mode with the textbook programme cell by cell, with parasail, and numerically for the
gradient. They run on CPU, and on a card too when CUDA is available. CI runs them on CPU.

## Benchmarks

`benchmarks/` holds the timing and equality comparisons made while the programme was optimised:
`benchmark.py` (forward and backward time at the sizes of a training step), `compare_speed.py` and `compare_versions.py` (the aligner before and after the
optimisation, in time and in values and gradients) and `compare_triton.py` (the Triton kernels against the PyTorch
programme on a card).

Origin: the thesis' U-shaped protein encoder (2026-11-09), where the reconstruction error should forgive shifts and
similar substitutions the way an alignment does.

References: Mensch and Blondel 2018 (differentiable dynamic programming), Cuturi and Blondel 2017 (soft-DTW), Petti and
others 2023 (SMURF, differentiable Smith-Waterman), Llinares-López and others 2023 (DEDAL), Ghazvininejad and others 2020
(aligned cross-entropy).

## License

Released into the public domain under the [Unlicense](LICENSE).
