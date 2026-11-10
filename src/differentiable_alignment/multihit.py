"""Multi-hit local alignment of a sequence against a profile (2026-11-10, branch rapido; for tandem repeats and
several domains of one family in a protein, after the second toy draw showed that one local alignment per protein
leaves 96 % of tandem copies unrecovered).

The model, in log-space weights relative to coding every residue by the background (so background costs 0):

    N   before any hit; each residue there costs 0
    J   between hits or after the last one; each residue there costs 0
    a HIT begins with a match at some column (entering is free from N, costs `restart` from J), goes on with
    matches (score S[i, j], diagonal), insertions (a residue at the same column, -gap) and deletions (a column without
    a residue, -gap_b), and ends after a match (leaving is free, to J)
    Z = log of the sum over every such path, the empty one (no hit) included

Row by row (residue i), with A the merged match / insertion / deletion value and Am the match-entered one:

    Bv[i]    = logaddexp(0, J[i] - restart)                  ready to begin a hit with residue i + 1
    Am[i, j] = S[i, j] + logaddexp(A[i-1, j-1], Bv[i-1])     a match at (i, j), continuing or beginning a hit
    A[i, j]  = logsumexp(Am[i, j], A[i-1, j] - gap, A[i, j-1] - gap_b)
    E[i]     = logsumexp_j Am[i, j]                          a hit ends with the match at residue i
    J[i]     = logaddexp(J[i-1], E[i])                       J[0] = -inf
    Z        = logaddexp(0, J[L])

With restart = +inf it is a single local hit that begins and ends with a match (no free leading or trailing gaps).
The probability of each match (the gradient of Z with respect to S) and of a hit beginning at each residue come from
the same programme run on the reversed problem (both sequences reversed), which describes the suffixes.

This file holds the reference programme in PyTorch (any precision, for tests) and an explicit hidden-Markov forward
over named states that checks it; the Triton kernels are in triton_multihit.py.
"""
from __future__ import annotations

import math

import torch

NEG = -1.0e30


def multihit_reference(S: torch.Tensor, gap: float, gap_b: float, restart: float,
                       la: torch.Tensor | None = None, lb: torch.Tensor | None = None,
                       entry: torch.Tensor | None = None, exit_: torch.Tensor | None = None):
    """Z (B,), Am (B, m+1, n+1) and Bv (B, m+1) of the multi-hit programme, row by row in plain PyTorch (any dtype;
    differentiable with autograd). Positions beyond la, lb are padding and never read. entry and exit_ (B, n),
    optional: the cost of beginning a hit at column j (added to Bv[i-1] where it enters Am[i, j]) and of ending one
    there (subtracted from Am[i, j] where it enters E[i]); 2026-11-10, for complete hits (glocal-like)."""
    B, m, n = S.shape
    dev, dt = S.device, S.dtype
    la = torch.full((B,), m, device=dev, dtype=torch.long) if la is None else la.to(dev).long()
    lb = torch.full((B,), n, device=dev, dtype=torch.long) if lb is None else lb.to(dev).long()
    neg = torch.full((B, n + 1), NEG, device=dev, dtype=dt)
    colok = torch.arange(n + 1, device=dev)[None] <= lb[:, None]                      # (B, n+1)
    colok = colok & (torch.arange(n + 1, device=dev)[None] >= 1)
    zc = torch.zeros(B, 1, device=dev, dtype=dt)
    ent = torch.cat([zc, entry.to(dt)], 1) if entry is not None else torch.zeros(B, n + 1, device=dev, dtype=dt)
    ext = torch.cat([zc, exit_.to(dt)], 1) if exit_ is not None else torch.zeros(B, n + 1, device=dev, dtype=dt)
    A_prev = neg.clone()
    J = torch.full((B,), NEG, device=dev, dtype=dt)
    Bv_prev = torch.zeros(B, device=dev, dtype=dt)                                       # Bv[0] = logaddexp(0, -inf)
    Am_rows = [neg.clone()]
    Bv_rows = [Bv_prev]
    for i in range(1, m + 1):
        live = (i <= la)                                                                  # (B,)
        s = torch.cat([torch.full((B, 1), NEG, device=dev, dtype=dt), S[:, i - 1]], 1)   # s[:, j] = S[i, j]
        diag = torch.cat([torch.full((B, 1), NEG, device=dev, dtype=dt), A_prev[:, :-1]], 1)
        am = s + torch.logaddexp(diag, Bv_prev[:, None] - ent)
        am = torch.where(colok, am, neg)
        up = A_prev - gap
        base = torch.logaddexp(am, up)
        base = torch.where(colok, base, neg)
        # the horizontal chain A[i, j] = logaddexp(base[j], A[i, j-1] - gap_b), column by column
        cols = [base[:, 0]]
        for j in range(1, n + 1):
            cols.append(torch.logaddexp(base[:, j], cols[-1] - gap_b))
        A = torch.stack(cols, 1)
        A = torch.where(colok, A, neg)
        E = torch.logsumexp(torch.where(colok, am - ext, neg), 1)
        J_new = torch.logaddexp(J, E)
        Bv = torch.logaddexp(torch.zeros_like(J_new), J_new - restart)
        # rows beyond la keep the state (they never read)
        A_prev = torch.where(live[:, None], A, A_prev)
        J = torch.where(live, J_new, J)
        Bv_prev = torch.where(live, Bv, Bv_prev)
        Am_rows.append(torch.where(live[:, None], am, neg))
        Bv_rows.append(Bv_prev)
    Z = torch.logaddexp(torch.zeros_like(J), J)
    return Z, torch.stack(Am_rows, 1), torch.stack(Bv_rows, 1)


def multihit_posteriors_reference(S, gap, gap_b, restart, la=None, lb=None, entry=None, exit_=None):
    """(Z, P_match (B, m, n), P_begin (B, m)) by automatic differentiation of the reference: the match probability is
    dZ/dS, the beginning probability of a hit at residue i is the derivative with respect to a bias on beginnings."""
    S = S.detach().clone().requires_grad_(True)
    B, m, n = S.shape
    bias = torch.zeros(B, m, device=S.device, dtype=S.dtype, requires_grad=True)

    def run(S_, bias_):
        # a bias on beginning a hit at residue i: add it to Bv[i-1] where it enters Am[i, .]
        Bsz = S_.shape[0]
        return _reference_with_begin_bias(S_, bias_, gap, gap_b, restart, la, lb, entry, exit_)
    with torch.enable_grad():
        Z = run(S, bias)
        gS, gb = torch.autograd.grad(Z.sum(), (S, bias))
    return Z.detach(), gS, gb


def _reference_with_begin_bias(S, bias, gap, gap_b, restart, la, lb, entry=None, exit_=None):
    B, m, n = S.shape
    dev, dt = S.device, S.dtype
    la = torch.full((B,), m, device=dev, dtype=torch.long) if la is None else la.to(dev).long()
    lb = torch.full((B,), n, device=dev, dtype=torch.long) if lb is None else lb.to(dev).long()
    neg = torch.full((B, n + 1), NEG, device=dev, dtype=dt)
    jj = torch.arange(n + 1, device=dev)[None]
    colok = (jj <= lb[:, None]) & (jj >= 1)
    zc = torch.zeros(B, 1, device=dev, dtype=dt)
    ent = torch.cat([zc, entry.to(dt)], 1) if entry is not None else torch.zeros(B, n + 1, device=dev, dtype=dt)
    ext = torch.cat([zc, exit_.to(dt)], 1) if exit_ is not None else torch.zeros(B, n + 1, device=dev, dtype=dt)
    A_prev = neg.clone()
    J = torch.full((B,), NEG, device=dev, dtype=dt)
    Bv_prev = torch.zeros(B, device=dev, dtype=dt)
    for i in range(1, m + 1):
        live = (i <= la)
        s = torch.cat([torch.full((B, 1), NEG, device=dev, dtype=dt), S[:, i - 1]], 1)
        diag = torch.cat([torch.full((B, 1), NEG, device=dev, dtype=dt), A_prev[:, :-1]], 1)
        am = s + torch.logaddexp(diag, (Bv_prev + bias[:, i - 1])[:, None] - ent)
        am = torch.where(colok, am, neg)
        base = torch.where(colok, torch.logaddexp(am, A_prev - gap), neg)
        cols = [base[:, 0]]
        for j in range(1, n + 1):
            cols.append(torch.logaddexp(base[:, j], cols[-1] - gap_b))
        A = torch.where(colok, torch.stack(cols, 1), neg)
        J_new = torch.logaddexp(J, torch.logsumexp(torch.where(colok, am - ext, neg), 1))
        Bv = torch.logaddexp(torch.zeros_like(J_new), J_new - restart)
        A_prev = torch.where(live[:, None], A, A_prev)
        J = torch.where(live, J_new, J)
        Bv_prev = torch.where(live, Bv, Bv_prev)
    return torch.logaddexp(torch.zeros_like(J), J)


def multihit_hmm_forward(S: torch.Tensor, gap: float, gap_b: float, restart: float, entry=None, exit_=None) -> float:
    """The same model as an explicit hidden-Markov forward over named states, for ONE pair (S: (m, n) float64):
    N and J emit background (0); M_j emits S[i, j]; X_j (an insertion at column j) emits -gap; D_j is silent (-gap_b on
    entering). Transitions: N -> M_j (0), J -> M_j (-restart); M_j, X_j, D_j -> M_{j+1} (0); M_j, X_j, D_j -> X_j
    (next residue); M_j, X_j, D_j -> D_{j+1} (same residue, -gap_b); M_j -> J (end, 0); N -> N, J -> J (0).
    Written independently of the row programme to check it."""
    m, n = S.shape
    lse = lambda xs: (max(xs) + math.log(sum(math.exp(x - max(xs)) for x in xs))) if xs and max(xs) > NEG / 2 else NEG
    # state values after consuming residue i: dicts
    Nv = 0.0                      # before any residue: in N
    Jv = NEG
    M = [NEG] * (n + 1)           # M[j], j = 1..n
    X = [NEG] * (n + 1)
    Dv = [NEG] * (n + 1)
    for i in range(1, m + 1):
        newM = [NEG] * (n + 1)
        newX = [NEG] * (n + 1)
        for j in range(1, n + 1):
            e_j = float(entry[j - 1]) if entry is not None else 0.0
            enter = [Nv - e_j, Jv - restart - e_j]                  # begin with residue i at column j
            prev = [M[j - 1], X[j - 1], Dv[j - 1]] if j >= 2 else []
            newM[j] = float(S[i - 1, j - 1]) + lse(enter + prev)
            newX[j] = -gap + lse([M[j], X[j], Dv[j]])
        # deletions within the row: D_j from M_{j-1}, X_{j-1}, D_{j-1} of THIS row
        newD = [NEG] * (n + 1)
        for j in range(2, n + 1):
            newD[j] = -gap_b + lse([newM[j - 1], newX[j - 1], newD[j - 1]])
        newJ = lse([Jv] + [newM[j] - (float(exit_[j - 1]) if exit_ is not None else 0.0) for j in range(1, n + 1)])
        Nv = Nv                                                    # N emits residue i with weight 0
        Jv, M, X, Dv = newJ, newM, newX, newD
    return lse([0.0, Jv])
