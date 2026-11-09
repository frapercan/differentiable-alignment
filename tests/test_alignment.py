"""Exhaustive checks of the batched aligner against the textbook programme and against parasail."""
from __future__ import annotations

import random

import pytest
import torch

from differentiable_alignment import align, align_reference, expected_alignment

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
AA = "ACDEFGHIKLMNPQRSTVWY"


def random_case(rng: random.Random, m: int, n: int) -> list[list[float]]:
    return [[rng.uniform(-3, 3) for _ in range(n)] for _ in range(m)]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["global", "local"])
@pytest.mark.parametrize("temperature", [0.0, 0.3, 1.0])
def test_matches_textbook_programme(device, mode, temperature):
    rng = random.Random(1)
    for _ in range(25):
        m, n = rng.randint(1, 9), rng.randint(1, 9)
        s = random_case(rng, m, n)
        gap = rng.uniform(0.1, 2.0)
        got = align(torch.tensor([s], dtype=torch.float64, device=device), gap, mode=mode, temperature=temperature)
        want = align_reference(s, gap, mode, temperature)
        assert float(got[0]) == pytest.approx(want, abs=1e-9), (m, n, gap)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["global", "local"])
def test_padding_and_batching(device, mode):
    """A padded batch gives each pair's own score; the padding values never matter."""
    rng = random.Random(2)
    pairs = [(rng.randint(1, 12), rng.randint(1, 12)) for _ in range(30)]
    M, N = max(p[0] for p in pairs), max(p[1] for p in pairs)
    batch = torch.full((len(pairs), M, N), 1.0e6, dtype=torch.float64)      # absurd padding on purpose
    want = []
    for b, (m, n) in enumerate(pairs):
        s = random_case(rng, m, n)
        batch[b, :m, :n] = torch.tensor(s, dtype=torch.float64)
        want.append(align_reference(s, 0.7, mode, 0.5))
    la = torch.tensor([p[0] for p in pairs])
    lb = torch.tensor([p[1] for p in pairs])
    got = align(batch.to(device), 0.7, la, lb, mode=mode, temperature=0.5)
    assert got.cpu().tolist() == pytest.approx(want, abs=1e-9)


def test_parasail_oracle():
    """Exact global and local scores equal parasail's with BLOSUM62 and a linear gap (open = extend)."""
    parasail = pytest.importorskip("parasail")
    rng = random.Random(3)
    blosum = {}
    for a in AA:
        for b in AA:
            r = parasail.nw_scan_16(a, b, 100, 100, parasail.blosum62)
            blosum[a, b] = r.score
    for _ in range(60):
        x = "".join(rng.choice(AA) for _ in range(rng.randint(1, 40)))
        y = "".join(rng.choice(AA) for _ in range(rng.randint(1, 40)))
        gap = rng.randint(1, 6)
        s = torch.tensor([[[blosum[a, b] for b in y] for a in x]], dtype=torch.float64)
        for mode, fn in (("global", parasail.nw_scan_16), ("local", parasail.sw_scan_16)):
            want = fn(x, y, gap, gap, parasail.blosum62).score
            got = align(s, float(gap), mode=mode, temperature=0.0)
            assert float(got[0]) == want, (mode, x, y, gap)


@pytest.mark.parametrize("mode", ["global", "local"])
def test_gradient_numerically(mode):
    torch.manual_seed(4)
    s = torch.randn(3, 5, 4, dtype=torch.float64, requires_grad=True)
    la, lb = torch.tensor([5, 3, 4]), torch.tensor([4, 4, 2])
    assert torch.autograd.gradcheck(lambda t: align(t, 0.8, la, lb, mode=mode, temperature=0.7), (s,))


def test_expected_alignment_is_a_matching():
    """Global, smoothed: each position is matched at most once in expectation, probabilities lie in [0, 1], nothing
    beyond the lengths; exact: the optimal path, zeros and ones."""
    torch.manual_seed(5)
    s = torch.randn(4, 7, 6, dtype=torch.float64)
    la, lb = torch.tensor([7, 5, 6, 3]), torch.tensor([6, 6, 2, 3])
    p = expected_alignment(s, 0.5, la, lb, temperature=0.5)
    assert float(p.min()) >= -1e-12 and float(p.max()) <= 1 + 1e-12
    assert float(p.sum(2).max()) <= 1 + 1e-9 and float(p.sum(1).max()) <= 1 + 1e-9
    for b in range(4):
        assert float(p[b, int(la[b]):].abs().sum()) == 0.0 and float(p[b, :, int(lb[b]):].abs().sum()) == 0.0
    hard = expected_alignment(s, 0.5, la, lb, temperature=0.0)
    assert set(hard.unique().tolist()) <= {0.0, 1.0}


def test_temperature_to_zero():
    torch.manual_seed(6)
    s = torch.randn(8, 10, 9, dtype=torch.float64)
    exact = align(s, 0.6, temperature=0.0)
    for t, tol in ((0.1, 6.0), (0.01, 0.6), (0.001, 0.06)):
        soft = align(s, 0.6, temperature=t)
        assert float((soft - exact).abs().max()) <= tol
        assert bool((soft >= exact - 1e-9).all())          # the smoothed maximum never falls below the maximum


def test_no_gaps_is_the_diagonal():
    """With equal lengths and a prohibitive gap, global alignment is the sum of the diagonal: the per-position error."""
    torch.manual_seed(7)
    s = torch.randn(5, 12, 12, dtype=torch.float64)
    got = align(s, 1.0e4, temperature=0.0)
    assert torch.allclose(got, torch.diagonal(s, dim1=1, dim2=2).sum(1))


def test_shift_is_cheap():
    """A copy shifted by one position: per position it is all mismatches, aligned it costs two gaps."""
    x = list(range(20))
    y = x[1:] + [99]
    s = torch.tensor([[[2.0 if a == b else -2.0 for b in y] for a in x]], dtype=torch.float64)
    diagonal = float(torch.diagonal(s[0]).sum())
    aligned = float(align(s, 1.0, temperature=0.0)[0])
    assert diagonal == -40.0 and aligned == 19 * 2.0 - 2 * 1.0


@pytest.mark.parametrize("mode", ["global", "local"])
@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_two_gap_costs_match_textbook_programme(mode, temperature):
    """2026-11-09: a different cost for positions of the second sequence left unmatched (profiles: residues free
    against their background, skipped columns at their deletion cost), against the textbook programme."""
    g = torch.Generator().manual_seed(7)
    for m, n in ((5, 9), (9, 5), (1, 4), (12, 12)):
        s = torch.randn(1, m, n, generator=g, dtype=torch.float64)
        for gap, gap_b in ((0.0, 2.0), (1.5, 0.3)):
            got = float(align(s, gap, mode=mode, temperature=temperature, gap_b=gap_b)[0])
            ref = align_reference(s[0].tolist(), gap, mode=mode, temperature=temperature, gap_b=gap_b)
            assert abs(got - ref) < 1e-9, (m, n, gap, gap_b, got, ref)


@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_semiglobal_matches_textbook_programme(temperature):
    """2026-11-09: every residue of the first sequence consumed, the second entered and left anywhere for free."""
    g = torch.Generator().manual_seed(11)
    for m, n in ((5, 9), (9, 5), (1, 4), (12, 12), (3, 1)):
        s = torch.randn(1, m, n, generator=g, dtype=torch.float64)
        for gap, gap_b in ((0.0, 2.0), (1.5, 0.3)):
            got = float(align(s, gap, mode="semiglobal", temperature=temperature, gap_b=gap_b)[0])
            ref = align_reference(s[0].tolist(), gap, mode="semiglobal", temperature=temperature, gap_b=gap_b)
            assert abs(got - ref) < 1e-9, (m, n, gap, gap_b, got, ref)


def test_semiglobal_padding_and_batching():
    g = torch.Generator().manual_seed(3)
    a = torch.randn(4, 7, 6, generator=g, dtype=torch.float64)
    la, lb = torch.tensor([7, 3, 5, 1]), torch.tensor([6, 6, 2, 4])
    got = align(a, 0.0, la, lb, mode="semiglobal", temperature=1.0, gap_b=1.0)
    for k in range(4):
        ref = align_reference(a[k, :la[k], :lb[k]].tolist(), 0.0, mode="semiglobal", temperature=1.0, gap_b=1.0)
        assert abs(float(got[k]) - ref) < 1e-9
