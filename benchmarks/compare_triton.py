"""The Triton local aligner (triton_local.align_local) against dynamic.align (local, temperature 1) on a card:
equality of values and gradients with random lengths, then forward-and-backward time and peak memory at the proposal
path's sizes (300 residues against 224 columns), and the forward alone (the screening)."""
import os, sys, time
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
    os.environ["ALIGN_TRITON"] = "0"                             # the reference: the PyTorch programme
    s1 = S.clone().requires_grad_(True); z1 = align(s1, 3.5, la, lb, mode="local", temperature=1.0, gap_b=3.5)
    (g1,) = torch.autograd.grad(z1.sum(), s1)
    os.environ["ALIGN_TRITON"] = "1"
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
    def old(s):
        os.environ["ALIGN_TRITON"] = "0"
        try:
            return align(s, 3.5, None, None, mode="local", temperature=1.0, gap_b=3.5)
        finally:
            os.environ["ALIGN_TRITON"] = "1"
    new = lambda s: align_local(s, 3.5, None, None, gap_b=3.5)
    for name, f in (("dynamic", old), ("triton", new)):
        t, mem = timed(fb(f))
        t2, _ = timed(fo(f))
        print(f"B={B} {m}x{n} {name}: forward+backward {t*1e3:.1f} ms ({B/t:.0f} alignments/s, peak {mem:.2f} GB); "
              f"forward alone {t2*1e3:.1f} ms", flush=True)

# the label path (triton_paths.viterbi) against the laboratory's Viterbi pass of step 54, when the path of that
# script is given as the second argument
if len(sys.argv) > 2:
    import importlib.util
    from differentiable_alignment.triton_paths import viterbi as vt
    spec = importlib.util.spec_from_file_location("s54", sys.argv[2])
    s54 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s54)
    for B, L, S in ((16, 130, 9), (128, 600, 9), (128, 950, 9)):
        emit = torch.randn(B, L, S, device=dev) * 3
        lens = torch.randint(1, L + 1, (B,), device=dev); lens[0] = L
        valid = torch.arange(L, device=dev)[None] < lens[:, None]
        enter = torch.rand(B, S, device=dev) * 8
        first = torch.rand(B, S, device=dev) * 3
        p1 = s54.viterbi(emit, valid, enter, first)
        p2 = vt(emit, valid, enter, first)
        t1, _ = timed(lambda: s54.viterbi(emit, valid, enter, first))
        t2, _ = timed(lambda: vt(emit, valid, enter, first))
        print(f"label path B={B} L={L} S={S}: {int((p1 != p2).sum())} labels differ of {p1.numel()}; "
              f"PyTorch {t1*1e3:.1f} ms, Triton {t2*1e3:.2f} ms", flush=True)
