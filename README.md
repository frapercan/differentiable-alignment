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

Origin: the thesis' U-shaped protein encoder (2026-11-09), where the reconstruction error should forgive shifts and
similar substitutions the way an alignment does.

References: Mensch and Blondel 2018 (differentiable dynamic programming), Cuturi and Blondel 2017 (soft-DTW), Petti and
others 2023 (SMURF, differentiable Smith-Waterman), Llinares-López and others 2023 (DEDAL), Ghazvininejad and others 2020
(aligned cross-entropy).
