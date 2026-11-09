"""Batched sequence alignment on the GPU, exact or with a gradient.

The classic dynamic programme of Needleman-Wunsch (global) and Smith-Waterman (local) with linear gaps, computed for
many pairs at once and one anti-diagonal at a time: every cell of an anti-diagonal depends only on the two previous
ones, so a whole anti-diagonal of every pair in the batch is one vectorised step.

With temperature 0 it is the exact algorithm. Above 0, the maximum over the three (or four) ways into a cell is replaced
by temperature * logsumexp(./temperature), a smoothed maximum (Mensch and Blondel 2018): the score becomes
differentiable everywhere, tends to the exact score as the temperature goes to 0, and its gradient with respect to the
match scores is the expected alignment, the probability of each pair of positions being matched.

What is aligned is given as a matrix of match scores, not as letters, so the same code aligns residues with a
substitution matrix, a predicted distribution with the residues it should explain (-log of the probability as a cost,
or log-probability as a score), or two sequences of learned codes with their dot products.
"""
from __future__ import annotations

import torch

NEG = -1.0e9          # an unreachable cell: finite, so no gradient becomes not-a-number


def _combine(options: list[torch.Tensor], temperature: float) -> torch.Tensor:
    if temperature == 0:
        out = options[0]
        for o in options[1:]:
            out = torch.maximum(out, o)
        return out
    return temperature * torch.logsumexp(torch.stack(options) / temperature, dim=0)


def align(scores: torch.Tensor, gap: float, lengths_a: torch.Tensor | None = None,
          lengths_b: torch.Tensor | None = None, mode: str = "global", temperature: float = 1.0,
          gap_b: float | None = None) -> torch.Tensor:
    """Alignment scores of a batch of pairs.

    scores: (B, m, n); scores[b, i, j] is the score of matching position i of the first sequence with position j of
        the second (higher is better).
    gap: the cost of each position left unmatched (linear gaps), a positive number (0 is allowed).
    gap_b: the cost of each position of the SECOND sequence left unmatched, when it differs from the first's (None:
        the same gap). Added 2026-11-09 for profiles: a residue left unmatched pays only its background (gap 0
        against a baseline that charges every residue its background) while a skipped profile column pays its own
        deletion cost.
    lengths_a, lengths_b: (B,) real lengths of each pair; positions beyond them are padding and are never read.
    mode: "global" (every position matched or paying a gap), "local" (the best pair of segments, at least 0) or
        "semiglobal" (added 2026-11-09 for profiles: every position of the FIRST sequence matched or paying its gap,
        the second entered and left at any position for free, so a stretch of residues can use any run of a profile's
        columns; each alignment is counted once, unlike "local", where free gaps at the ends would count it again).
    temperature: 0 for the exact maximum; above 0 for the smoothed one.
    Returns (B,) scores.
    """
    if mode not in ("global", "local", "semiglobal"):
        raise ValueError(f"mode must be 'global', 'local' or 'semiglobal', not {mode!r}")
    if temperature < 0:
        raise ValueError("temperature must be 0 or positive")
    B, m, n = scores.shape
    dev, dt = scores.device, scores.dtype
    la = torch.full((B,), m, device=dev, dtype=torch.long) if lengths_a is None else lengths_a.to(dev).long()
    lb = torch.full((B,), n, device=dev, dtype=torch.long) if lengths_b is None else lengths_b.to(dev).long()
    if bool((la < 0).any() | (la > m).any() | (lb < 0).any() | (lb > n).any()):
        raise ValueError("lengths must lie between 0 and the matrix sizes")
    local = mode == "local"
    semi = mode == "semiglobal"
    gb = gap if gap_b is None else gap_b
    i = torch.arange(m + 1, device=dev)                              # the row index of each slot of an anti-diagonal
    flat = scores.reshape(B, m * n)
    neg = torch.full((B, m + 1), NEG, device=dev, dtype=dt)

    def boundary(d: int) -> torch.Tensor:
        # cells of anti-diagonal d on the first row (i = 0, j = d: d positions of the second sequence unmatched) or
        # column (j = 0, i = d: d positions of the first)
        row = torch.full_like(neg, 0.0 if (local or semi) else -gb * d)
        col = torch.full_like(neg, 0.0 if local else -gap * d)
        out = torch.where((i == 0) & (d <= n), row, neg)
        return torch.where((i == d) & (d <= m) & (d > 0), col, out)

    diag = [torch.where(i == 0, torch.zeros_like(neg), neg)]       # anti-diagonal 0: the empty prefix pair
    for d in range(1, m + n + 1):
        prev = diag[-1]
        prev2 = diag[-2] if d >= 2 else neg
        j = d - i
        inside = (i >= 1) & (i <= m) & (j >= 1) & (j <= n)
        idx = ((i - 1).clamp(min=0) * n + (j - 1).clamp(min=0, max=n - 1)).clamp(max=m * n - 1)
        s = flat[:, idx]                                             # scores[b, i - 1, j - 1] where inside
        up_left = torch.cat([neg[:, :1], prev2[:, :-1]], dim=1)      # H[i - 1, j - 1]
        up = torch.cat([neg[:, :1], prev[:, :-1]], dim=1)            # H[i - 1, j]
        left = prev                                                  # H[i, j - 1]
        options = [up_left + s, up - gap, left - gb]
        if local:
            options.append(torch.zeros_like(prev))
        cell = _combine(options, temperature)
        diag.append(torch.where(inside, cell, boundary(d)))
    H = torch.stack(diag, dim=1)                                     # (B, m + n + 1, m + 1): H[b, d, i] = H[i, d - i]
    if semi:
        # the last row (i = la), every column j from 0 to lb: diagonal la + j, slot la
        jj = torch.arange(n + 1, device=dev)
        dd = (la[:, None] + jj[None]).clamp(max=m + n)
        last = H[torch.arange(B, device=dev)[:, None], dd, la[:, None].expand(-1, n + 1)]
        last = torch.where(jj[None] <= lb[:, None], last, torch.full_like(last, NEG))
        return last.max(dim=1).values if temperature == 0 else temperature * torch.logsumexp(last / temperature, dim=1)
    if not local:
        return H[torch.arange(B, device=dev), la + lb, la]
    d = torch.arange(m + n + 1, device=dev)[:, None]
    jj = d - i[None]
    valid = ((i[None, None] >= 1) & (i[None, None] <= la[:, None, None]) & (jj[None] >= 1)
             & (jj[None] <= lb[:, None, None]))
    cells = torch.where(valid, H, torch.full_like(H, NEG)).reshape(B, -1)
    cells = torch.cat([cells, torch.zeros(B, 1, device=dev, dtype=dt)], dim=1)   # the empty alignment scores 0
    if temperature == 0:
        return cells.max(dim=1).values
    return temperature * torch.logsumexp(cells / temperature, dim=1)


def expected_alignment(scores: torch.Tensor, gap: float, lengths_a: torch.Tensor | None = None,
                       lengths_b: torch.Tensor | None = None, mode: str = "global",
                       temperature: float = 1.0, gap_b: float | None = None) -> torch.Tensor:
    """(B, m, n) probability of each pair of positions being matched: the gradient of the smoothed score with respect
    to the match scores (with temperature 0, the optimal alignment as zeros and ones)."""
    s = scores.detach().requires_grad_(True)
    with torch.enable_grad():
        total = align(s, gap, lengths_a, lengths_b, mode, temperature, gap_b).sum()
        (grad,) = torch.autograd.grad(total, s)
    return grad
