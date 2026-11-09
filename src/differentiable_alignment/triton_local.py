"""The smoothed local alignment (temperature 1) as one Triton kernel per pass, with its gradient (2026-11-09, branch
rapido; the author: "vale, continua optimizando... que beneficio podria traernos triton?").

The same programme as align(..., mode="local", temperature=1.0, gap_b=...) in dynamic.py, computed row by row inside
the card instead of one anti-diagonal per vectorised step sent from Python:

    H[i, j] = logaddexp(H[i-1, j-1] + S[i, j], H[i-1, j] - gap, H[i, j-1] - gap_b, 0),   H[0, .] = H[., 0] = 0
    Z = logsumexp(0, H[i, j] for 1 <= i <= la, 1 <= j <= lb)

A row needs the previous row (diagonal and vertical moves) and its own left neighbour (horizontal moves). The left
chain x_j = logaddexp(A_j, x_{j-1} - gap_b) is a scan of maps x -> logaddexp(a, x + c), composed as
(a2, c2) o (a1, c1) = (logaddexp(a2, a1 + c2), c1 + c2): no large numbers appear, so it keeps float32 precision.

The gradient (the probability of each residue being matched with each column) needs no automatic differentiation:
P[i, j] = exp(H[i-1, j-1] + S[i, j] + R[i, j] - Z), where R[i, j] gathers every way of going on from (i, j) to an end,
ending there included. R is the same row programme run on the scores reversed within each pair's lengths, with an
unreachable border instead of 0 (nothing lies beyond the ends).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

NEG = -1.0e9
_NEG = tl.constexpr(-1.0e9)                           # the same, readable inside kernels


@triton.jit
def _lae(a, b):
    m = tl.maximum(a, b)
    return m + tl.log(1.0 + tl.exp(-tl.abs(a - b)))


@triton.jit
def _compose(a1, c1, a2, c2):
    return _lae(a2, a1 + c2), c1 + c2


@triton.jit
def _rows_kernel(S, H, Z, LA, LB, m, n, gap, gap_b, border,
                 s_b, s_i, h_b, h_i, ROWS: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)                             # offsets pass 2**31 with big batches
    la = tl.load(LA + b)
    lb = tl.load(LB + b)
    j = tl.arange(0, BLOCK)                                      # column j of the table (0 .. n)
    col = j <= n
    hb = H + b * h_b
    prev = tl.where(col, border, _NEG)                            # row 0
    prev = tl.where(j == 0, border, prev)
    tl.store(hb + j, prev, mask=col)
    acc = 0.0                                                    # the empty alignment
    for i in range(1, ROWS + 1):                                 # ROWS: the batch's longest first sequence, rounded up
        tl.debug_barrier()
        live = i <= m
        diag = tl.load(hb + (i - 1) * h_i + j - 1, mask=(j >= 1) & col & live, other=_NEG)   # H[i-1, j-1]
        s = tl.load(S + b * s_b + (i - 1) * s_i + j - 1, mask=(j >= 1) & col & live, other=_NEG)
        a = _lae(_lae(diag + s, prev - gap), 0.0)
        a = tl.where(j == 0, border, a)                          # H[i, 0]
        a = tl.where(col, a, _NEG)
        c = tl.where(j == 0, 0.0, -gap_b) + tl.zeros([BLOCK], dtype=tl.float32)
        cur, _ = tl.associative_scan((a, c), 0, _compose)
        cur = tl.where(col, cur, _NEG)
        tl.store(hb + i * h_i + j, cur, mask=col & live)
        ok = (j >= 1) & (j <= lb) & (i <= la)
        v = tl.where(ok, cur, _NEG)
        mx = tl.maximum(tl.max(v, 0), acc)
        acc = mx + tl.log(tl.exp(acc - mx) + tl.sum(tl.exp(v - mx), 0))
        prev = cur
    tl.store(Z + b, acc)


def _rows(S: torch.Tensor, la: torch.Tensor, lb: torch.Tensor, gap: float, gap_b: float, border: float):
    B, m, n = S.shape
    S = S.contiguous().float()
    H = torch.empty(B, m + 1, n + 1, device=S.device, dtype=torch.float32)
    Z = torch.empty(B, device=S.device, dtype=torch.float32)
    BLOCK = max(16, triton.next_power_of_2(n + 1))
    rows = int(la.max()) if B else 0
    ROWS = max(64, -(-rows // 64) * 64)                          # a few compiled variants, not one per length
    _rows_kernel[(B,)](S, H, Z, la.to(torch.int32).contiguous(), lb.to(torch.int32).contiguous(), m, n,
                       float(gap), float(gap_b), float(border), S.stride(0), S.stride(1), H.stride(0), H.stride(1),
                       ROWS=ROWS, BLOCK=BLOCK, num_warps=4 if BLOCK <= 256 else 8)
    return H, Z


def _reverse(S: torch.Tensor, la: torch.Tensor, lb: torch.Tensor) -> torch.Tensor:
    """The scores of the reversed programme: the match INTO its cell (p + 1, q + 1) is the original move from
    (la - p, lb - q) to (la - p + 1, lb - q + 1), so out[b, p, q] = S[b, la - p, lb - q] (0-based) for 1 <= p < la,
    1 <= q < lb; row 0 and column 0 only ever follow the unreachable border, so their values do not matter."""
    B, m, n = S.shape
    i = torch.arange(m, device=S.device)
    j = torch.arange(n, device=S.device)
    ri = (la[:, None] - i[None]).clamp(min=0, max=m - 1)         # (B, m)
    rj = (lb[:, None] - j[None]).clamp(min=0, max=n - 1)         # (B, n)
    return S.gather(1, ri[:, :, None].expand(B, m, n)).gather(2, rj[:, None, :].expand(B, m, n))


class _LocalAlign(torch.autograd.Function):
    @staticmethod
    def forward(ctx, S, la, lb, gap, gap_b):
        H, Z = _rows(S, la, lb, gap, gap_b, 0.0)
        ctx.save_for_backward(S, la, lb, H, Z)
        ctx.gaps = (gap, gap_b)
        return Z.to(S.dtype)

    @staticmethod
    def backward(ctx, gZ):
        S, la, lb, H, Z = ctx.saved_tensors
        gap, gap_b = ctx.gaps
        B, m, n = S.shape
        Rr, _ = _rows(_reverse(S, la, lb), la, lb, gap, gap_b, NEG)
        # R[i, j] (1-based i <= la, j <= lb) = Rr[la - i + 1, lb - j + 1]
        i = torch.arange(1, m + 1, device=S.device)
        j = torch.arange(1, n + 1, device=S.device)
        ri = (la[:, None] - i[None] + 1).clamp(min=0, max=m)     # (B, m)
        rj = (lb[:, None] - j[None] + 1).clamp(min=0, max=n)     # (B, n)
        R = Rr.gather(1, ri[:, :, None].expand(B, m, n + 1)).gather(2, rj[:, None, :].expand(B, m, n))
        valid = (i[None, :, None] <= la[:, None, None]) & (j[None, None, :] <= lb[:, None, None])
        logp = H[:, :-1, :-1] + S.float() + R - Z[:, None, None]
        P = torch.where(valid, torch.exp(logp.clamp(max=0.0)), torch.zeros_like(logp))
        return (gZ[:, None, None] * P).to(S.dtype), None, None, None, None


def align_local(scores: torch.Tensor, gap: float, lengths_a: torch.Tensor | None = None,
                lengths_b: torch.Tensor | None = None, gap_b: float | None = None) -> torch.Tensor:
    """align(scores, gap, lengths_a, lengths_b, mode="local", temperature=1.0, gap_b=gap_b) with the Triton
    kernels: (B,) scores, differentiable with respect to scores."""
    B, m, n = scores.shape
    dev = scores.device
    la = torch.full((B,), m, device=dev, dtype=torch.long) if lengths_a is None else lengths_a.to(dev).long()
    lb = torch.full((B,), n, device=dev, dtype=torch.long) if lengths_b is None else lengths_b.to(dev).long()
    return _LocalAlign.apply(scores, la, lb, float(gap), float(gap if gap_b is None else gap_b))
