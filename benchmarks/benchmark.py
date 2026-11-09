"""Forward and backward time of the batched aligner at the sizes a training step uses."""
import time

import torch

from differentiable_alignment import align


def run(B, m, n, temperature=0.2, repeats=5):
    s = torch.randn(B, m, n, device="cuda", requires_grad=True)
    for _ in range(2):
        align(s, 1.0, temperature=temperature).sum().backward()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(repeats):
        align(s, 1.0, temperature=temperature).sum().backward()
    torch.cuda.synchronize()
    dt = (time.time() - t0) / repeats
    print(f"B={B} {m}x{n}: {dt * 1e3:.1f} ms forward and backward, {B * m * n / dt / 1e6:.0f} M cells/s, "
          f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)


if __name__ == "__main__":
    for B, m in ((1024, 32), (8192, 32), (16384, 32), (4096, 64), (8, 1024)):
        run(B, m, m)
