"""Sequence alignment on the GPU with a gradient: batched Needleman-Wunsch and Smith-Waterman, exact or smoothed."""
from differentiable_alignment.dynamic import align, expected_alignment
from differentiable_alignment.reference import align_reference

__all__ = ["align", "expected_alignment", "align_reference"]
