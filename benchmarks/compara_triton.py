"""The Triton local aligner (triton_local.align_local) against dynamic.align (local, temperature 1) on a card:
equality of values and gradients with random lengths, then forward-and-backward time and peak memory at the proposal
path's sizes (300 residues against 224 columns), and the forward alone (the screening)."""
import sys, time
import torch
sys.path.insert(0, sys.argv[1] + "/src")
from differentiable_alignment.dynamic import align
from differentiable_alignment.triton_local import align_local

dev = "cuda"
torch.manual_seed(0)
for B, m, n in ((64, 300, 224), (32, 900, 224), (16, 57, 31)):
    S = torch.randn(B, m, n, device=dev) * 2
    la = torch.randint(1, m + 1, (B,), device=dev); lb = torch.randint(1, n + 1, (B,), device=dev)
    la[0], lb[0] = m, n
    s1 = S.clone().requires_grad_(True); z1 = align(s1, 3.5, la, lb, mode="local", temperature=1.0, gap_b=3.5)
    (g1,) = torch.autograd.grad(z1.sum(), s1)
    s2 = S.clone().requires_grad_(True); z2 = align_local(s2, 3.5, la, lb, gap_b=3.5)
    (g2,) = torch.autograd.grad(z2.sum(), s2)
    print(f"equality B={B} {m}x{n}: value {float((z1 - z2).abs().max()):.2e} (relative "
          f"{float(((z1 - z2).abs() / z1.abs().clamp_min(1)).max()):.1e}), gradient {float((g1 - g2).abs().max()):.2e}", flush=True)

def timed(fn, reps=5):
    for _ in range(2):
        fn()
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps, torch.cuda.max_memory_allocated() / 1e9

for B, m, n in ((256, 300, 224), (1024, 300, 224), (4096, 300, 224), (256, 900, 224)):
    S = torch.randn(B, m, n, device=dev)
    def fb(f):
        def run():
            s = S.clone().requires_grad_(True)
            z = f(s)
            torch.autograd.grad(z.sum(), s)
        return run
    def fo(f):
        def run():
            with torch.no_grad():
                f(S)
        return run
    old = lambda s: align(s, 3.5, None, None, mode="local", temperature=1.0, gap_b=3.5)
    new = lambda s: align_local(s, 3.5, None, None, gap_b=3.5)
    for name, f in (("dynamic", old), ("triton", new)):
        t, mem = timed(fb(f))
        t2, _ = timed(fo(f))
        print(f"B={B} {m}x{n} {name}: forward+backward {t*1e3:.1f} ms ({B/t:.0f} alignments/s, peak {mem:.2f} GB); "
              f"forward alone {t2*1e3:.1f} ms", flush=True)
