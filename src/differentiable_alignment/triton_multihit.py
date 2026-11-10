"""The multi-hit local alignment (multihit.py) as Triton kernels, with its gradient (2026-11-10, branch rapido).

One program per pair runs the rows of multihit.py's programme inside the card:

    Am[i, j] = S[i, j] + logaddexp(A[i-1, j-1], Bv[i-1])
    A[i, j]  = logaddexp(logaddexp(Am[i, j], A[i-1, j] - gap), A[i, j-1] - gap_b)     (the horizontal chain as a scan)
    J[i] = logaddexp(J[i-1], logsumexp_j Am[i, j]),  Bv[i] = logaddexp(0, J[i] - restart),  Z = logaddexp(0, J[L])

The model is symmetric under reversing both sequences (a hit begins and ends with a match), so the suffixes are the
same kernel on the mirrored scores: with i' = la + 1 - i and j' = lb + 1 - j,

    P_match(i, j) = exp(Am[i, j] + Am_rev[i', j'] - S[i, j] - Z)            (the gradient of Z with respect to S)
    P_begin(i)    = sum_j exp(Bv[i-1] + Am_rev[i', j'] - Z)                 (a hit begins with residue i)
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

NEG = -1.0e9
_NEG = tl.constexpr(-1.0e9)


@triton.jit
def _lae(a, b):
    m = tl.maximum(a, b)
    return m + tl.log(1.0 + tl.exp(-tl.abs(a - b)))


@triton.jit
def _compose(a1, c1, a2, c2):
    return _lae(a2, a1 + c2), c1 + c2


@triton.jit
def _mh_kernel(S, A, AM, BV, Z, LA, LB, ENT, EXT, m, n, gap, gap_b, restart,
               s_b, s_i, h_b, h_i, v_b, e_b, ROWS: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    la = tl.load(LA + b)
    lb = tl.load(LB + b)
    j = tl.arange(0, BLOCK)
    col = (j >= 1) & (j <= n)
    ok = col & (j <= lb)
    ent = tl.load(ENT + b * e_b + j - 1, mask=col, other=0.0)    # the cost of beginning a hit at column j
    ext = tl.load(EXT + b * e_b + j - 1, mask=col, other=0.0)    # and of ending one there
    ab = A + b * h_b
    amb = AM + b * h_b
    prev = tl.zeros([BLOCK], dtype=tl.float32) + _NEG                 # A[0, .]
    tl.store(ab + j, prev, mask=j <= n)
    tl.store(amb + j, prev, mask=j <= n)
    Jv = tl.full([], -1.0e9, tl.float32)
    Bv = tl.full([], 0.0, tl.float32)                                 # Bv[0] = logaddexp(0, -inf)
    tl.store(BV + b * v_b, Bv)
    for i in range(1, ROWS + 1):
        tl.debug_barrier()
        live = i <= la
        diag = tl.load(ab + (i - 1) * h_i + j - 1, mask=(j >= 1) & (j <= n) & live, other=_NEG)   # A[i-1, j-1]
        s = tl.load(S + b * s_b + (i - 1) * s_i + j - 1, mask=col & live, other=_NEG)
        am = s + _lae(diag, Bv - ent)
        am = tl.where(ok, am, _NEG)
        base = _lae(am, prev - gap)
        base = tl.where(ok, base, _NEG)
        c = tl.where(j == 0, 0.0, -gap_b) + tl.zeros([BLOCK], dtype=tl.float32)
        cur, _ = tl.associative_scan((base, c), 0, _compose)
        cur = tl.where(ok, cur, _NEG)
        ae = tl.where(ok, am - ext, _NEG)
        mx = tl.max(ae, 0)
        E = mx + tl.log(tl.sum(tl.exp(ae - mx), 0))
        Jn = _lae(Jv, E)
        Bn = _lae(0.0, Jn - restart)
        prev = tl.where(live, cur, prev)
        Jv = tl.where(live, Jn, Jv)
        Bv = tl.where(live, Bn, Bv)
        tl.store(ab + i * h_i + j, cur, mask=(j <= n) & live)
        tl.store(amb + i * h_i + j, am, mask=(j <= n) & live)
        tl.store(BV + b * v_b + i, Bv, mask=live)
    tl.store(Z + b, _lae(0.0, Jv))


def _rows(S: torch.Tensor, la: torch.Tensor, lb: torch.Tensor, gap: float, gap_b: float, restart: float,
          ent: torch.Tensor | None = None, ext: torch.Tensor | None = None):
    B, m, n = S.shape
    S = S.contiguous().float()
    ent = torch.zeros(B, n, device=S.device) if ent is None else ent.contiguous().float()
    ext = torch.zeros(B, n, device=S.device) if ext is None else ext.contiguous().float()
    A = torch.empty(B, m + 1, n + 1, device=S.device, dtype=torch.float32)
    Am = torch.empty(B, m + 1, n + 1, device=S.device, dtype=torch.float32)
    Bv = torch.empty(B, m + 1, device=S.device, dtype=torch.float32)
    Z = torch.empty(B, device=S.device, dtype=torch.float32)
    rows = int(la.max()) if B else 0
    ROWS = max(64, -(-rows // 64) * 64)
    BLOCK = max(16, triton.next_power_of_2(n + 1))
    _mh_kernel[(B,)](S, A, Am, Bv, Z, la.to(torch.int32).contiguous(), lb.to(torch.int32).contiguous(), ent, ext, m, n,
                     float(gap), float(gap_b), float(restart), S.stride(0), S.stride(1), A.stride(0), A.stride(1),
                     Bv.stride(0), ent.stride(0), ROWS=ROWS, BLOCK=BLOCK, num_warps=4 if BLOCK <= 256 else 8)
    return Am, Bv, Z


def _mirror(S: torch.Tensor, la: torch.Tensor, lb: torch.Tensor) -> torch.Tensor:
    """S with both sequences reversed within each pair's lengths: out[b, p, q] = S[b, la - 1 - p, lb - 1 - q]."""
    B, m, n = S.shape
    i = torch.arange(m, device=S.device)
    j = torch.arange(n, device=S.device)
    ri = (la[:, None] - 1 - i[None]).clamp(min=0, max=m - 1)
    rj = (lb[:, None] - 1 - j[None]).clamp(min=0, max=n - 1)
    return S.gather(1, ri[:, :, None].expand(B, m, n)).gather(2, rj[:, None, :].expand(B, m, n))


def _mirror_cols(v: torch.Tensor, lb: torch.Tensor) -> torch.Tensor:
    """(B, n) column costs reversed within each pair's lb: out[b, q] = v[b, lb - 1 - q]."""
    B, n = v.shape
    j = torch.arange(n, device=v.device)
    rj = (lb[:, None] - 1 - j[None]).clamp(min=0, max=n - 1)
    return v.gather(1, rj)


def _suffix_at_forward(Am_rev: torch.Tensor, la: torch.Tensor, lb: torch.Tensor, m: int, n: int) -> torch.Tensor:
    """(B, m, n): the reversed programme's Am at the mirror of each forward cell (i, j), 1-based i' = la + 1 - i."""
    B = Am_rev.shape[0]
    i = torch.arange(1, m + 1, device=Am_rev.device)
    j = torch.arange(1, n + 1, device=Am_rev.device)
    ri = (la[:, None] + 1 - i[None]).clamp(min=0, max=m)
    rj = (lb[:, None] + 1 - j[None]).clamp(min=0, max=n)
    return Am_rev.gather(1, ri[:, :, None].expand(B, m, n + 1)).gather(2, rj[:, None, :].expand(B, m, n))


def _posteriors(S, la, lb, gap, gap_b, restart, want_begin: bool, ent=None, ext=None):
    B, m, n = S.shape
    ent = torch.zeros(B, n, device=S.device) if ent is None else ent.float()
    ext = torch.zeros(B, n, device=S.device) if ext is None else ext.float()
    Am, Bv, Z = _rows(S, la, lb, gap, gap_b, restart, ent, ext)
    # reversed, a hit's end is its beginning: the entry costs of the mirror are the exit costs reversed, and back
    Am_r, _, _ = _rows(_mirror(S, la, lb), la, lb, gap, gap_b, restart, _mirror_cols(ext, lb), _mirror_cols(ent, lb))
    R = _suffix_at_forward(Am_r, la, lb, m, n)
    i = torch.arange(1, m + 1, device=S.device)
    j = torch.arange(1, n + 1, device=S.device)
    valid = (i[None, :, None] <= la[:, None, None]) & (j[None, None, :] <= lb[:, None, None])
    logp = Am[:, 1:, 1:] + R - S.float() - Z[:, None, None]
    P = torch.where(valid, torch.exp(logp.clamp(max=0.0)), torch.zeros_like(logp))
    Pb = None
    if want_begin:
        lb_ = Bv[:, :-1, None] - ent[:, None, :] + R - Z[:, None, None]  # Bv[i-1] - entry + suffix at (i, j)
        Pb = torch.where(valid, torch.exp(lb_.clamp(max=0.0)), torch.zeros_like(lb_)).sum(-1).clamp(max=1.0)
    return Z, P, Pb


class _MultihitAlign(torch.autograd.Function):
    @staticmethod
    def forward(ctx, S, la, lb, gap, gap_b, restart, ent, ext):
        _, _, Z = _rows(S, la, lb, gap, gap_b, restart, ent, ext)
        ctx.save_for_backward(S, la, lb, ent, ext)
        ctx.gaps = (gap, gap_b, restart)
        return Z.to(S.dtype)

    @staticmethod
    def backward(ctx, gZ):
        S, la, lb, ent, ext = ctx.saved_tensors
        gap, gap_b, restart = ctx.gaps
        _, P, _ = _posteriors(S, la, lb, gap, gap_b, restart, False, ent, ext)
        return (gZ[:, None, None] * P).to(S.dtype), None, None, None, None, None, None, None


def _lengths(S, la, lb):
    B, m, n = S.shape
    dev = S.device
    la = torch.full((B,), m, device=dev, dtype=torch.long) if la is None else la.to(dev).long()
    lb = torch.full((B,), n, device=dev, dtype=torch.long) if lb is None else lb.to(dev).long()
    return la, lb


def align_multihit(scores, gap, lengths_a=None, lengths_b=None, gap_b=None, restart=8.0, entry=None, exit_=None):
    """(B,) multi-hit scores Z, differentiable with respect to scores (the gradient is the match probability).
    entry, exit_ (B, n): optional costs of beginning and of ending a hit at each column (2026-11-10)."""
    la, lb = _lengths(scores, lengths_a, lengths_b)
    B, _, n = scores.shape
    ent = torch.zeros(B, n, device=scores.device) if entry is None else entry.float()
    ext = torch.zeros(B, n, device=scores.device) if exit_ is None else exit_.float()
    return _MultihitAlign.apply(scores, la, lb, float(gap), float(gap if gap_b is None else gap_b), float(restart), ent, ext)


def multihit_posteriors(scores, gap, lengths_a=None, lengths_b=None, gap_b=None, restart=8.0, entry=None, exit_=None):
    """(Z (B,), P_match (B, m, n), P_begin (B, m)): the probability of each match and of a hit beginning at each
    position of the first sequence, without automatic differentiation."""
    la, lb = _lengths(scores, lengths_a, lengths_b)
    with torch.no_grad():
        return _posteriors(scores, la, lb, float(gap), float(gap if gap_b is None else gap_b), float(restart), True,
                           entry, exit_)
