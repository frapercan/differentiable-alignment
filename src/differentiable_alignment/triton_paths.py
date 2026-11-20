"""The best path of labels through per-residue gains, as one Triton kernel (2026-11-09): the same
programme as the Viterbi pass of the laboratory's domain segmentation (step 54), whose loop over residues sends
about 13 small operations to the card per residue.

    V[0, s] = emit[0, s] - first[s]
    V[i, s] = max(V[i-1, s], max_t V[i-1, t] - enter[s]) + emit[i, s]      (switching only from the best label)
    padding (valid False) keeps V and points every label to itself

Ties: the best previous label is the first maximal one, and switching needs to be strictly better than staying, as in
the PyTorch programme. One program per protein; the labels are the lanes of a vector; the traceback runs in the same
program over the stored pointers.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

NEG = -1.0e30
_NEG = tl.constexpr(-1.0e30)                           # the same, readable inside kernels


@triton.jit
def _viterbi_kernel(E, VALID, ENTER, FIRST, BACK, PATH, L, S,
                    e_b, e_i, v_b, b_b, b_i, p_b, LMAX: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)                             # offsets pass 2**31 with big batches
    s = tl.arange(0, BLOCK)
    lane = s < S
    enter = tl.load(ENTER + b * S + s, mask=lane, other=0.0)
    first = tl.load(FIRST + b * S + s, mask=lane, other=0.0)
    V = tl.load(E + b * e_b + s, mask=lane, other=_NEG) - first
    V = tl.where(lane, V, _NEG)
    tl.store(BACK + b * b_b + s, s, mask=lane)
    for i in range(1, LMAX):
        live = i < L
        on = tl.load(VALID + b * v_b + i, mask=live, other=0) != 0
        bv = tl.max(V, 0)
        bi = tl.min(tl.where(V == bv, s, BLOCK), 0)               # the first maximal label
        sw = bv - enter
        take = sw > V
        prev = tl.where(take, bi, s)
        e = tl.load(E + b * e_b + i * e_i + s, mask=lane & live, other=0.0)
        Vn = tl.where(take, sw, V) + e
        keep = on & live
        V = tl.where(keep & lane, Vn, V)
        tl.store(BACK + b * b_b + i * b_i + s, tl.where(keep, prev, s), mask=lane & live)
    tl.debug_barrier()
    bv = tl.max(V, 0)
    cur = tl.min(tl.where(V == bv, s, BLOCK), 0)
    for k in range(0, LMAX):
        i = LMAX - 1 - k
        live = i < L
        tl.store(PATH + b * p_b + i, cur, mask=live)
        nxt = tl.load(BACK + b * b_b + i * b_i + cur, mask=live, other=0)
        cur = tl.where(live, nxt, cur)


def viterbi(emit: torch.Tensor, valid: torch.Tensor, enter: torch.Tensor, first: torch.Tensor) -> torch.Tensor:
    """(B, L) best label path; emit (B, L, S) gains in nats, valid (B, L), enter and first (B, S) costs."""
    B, L, S = emit.shape
    E = emit.contiguous().float()
    V = valid.to(torch.int8).contiguous()
    back = torch.empty(B, L, S, device=emit.device, dtype=torch.int32)
    path = torch.empty(B, L, device=emit.device, dtype=torch.int32)
    LMAX = max(64, -(-L // 64) * 64)
    BLOCK = max(16, triton.next_power_of_2(S))
    _viterbi_kernel[(B,)](E, V, enter.contiguous().float(), first.contiguous().float(), back, path, L, S,
                          E.stride(0), E.stride(1), V.stride(0), back.stride(0), back.stride(1), path.stride(0),
                          LMAX=LMAX, BLOCK=BLOCK, num_warps=1)
    return path.long()
