"""The textbook dynamic programme, one cell at a time in plain Python: the reference the batched version is checked
against (exact maximum or smoothed maximum, global or local, linear gaps)."""
from __future__ import annotations

import math


def _smax(values: list[float], temperature: float) -> float:
    if temperature == 0:
        return max(values)
    top = max(values)
    return top + temperature * math.log(sum(math.exp((v - top) / temperature) for v in values))


def align_reference(scores: list[list[float]], gap: float, mode: str = "global", temperature: float = 0.0,
                    gap_b: float | None = None) -> float:
    gb = gap if gap_b is None else gap_b
    m = len(scores)
    n = len(scores[0]) if m else 0
    local = mode == "local"
    semi = mode == "semiglobal"
    H = [[0.0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        H[i][0] = 0.0 if local else -gap * i
    for j in range(1, n + 1):
        H[0][j] = 0.0 if (local or semi) else -gb * j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            opts = [H[i - 1][j - 1] + scores[i - 1][j - 1], H[i - 1][j] - gap, H[i][j - 1] - gb]
            if local:
                opts.append(0.0)
            H[i][j] = _smax(opts, temperature)
    if semi:
        return _smax([H[m][j] for j in range(n + 1)], temperature)
    if not local:
        return H[m][n]
    cells = [H[i][j] for i in range(1, m + 1) for j in range(1, n + 1)] + [0.0]
    return _smax(cells, temperature)
