"""Forward and backward time, old aligner against new, at the proposal path's size (32 proteins x 8 themes,
300 residues against 224 columns, local, temperature 1), and peak memory on a card."""
import importlib.util, sys, time
import torch

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

root_old, root_new = sys.argv[1], sys.argv[2]
old = load(f"{root_old}/src/differentiable_alignment/dynamic.py", "old_dyn")
new = load(f"{root_new}/src/differentiable_alignment/dynamic.py", "new_dyn")
dev = "cuda" if torch.cuda.is_available() else "cpu"
sizes = [(256, 300, 224), (1024, 300, 224), (4096, 300, 224)] if dev == "cuda" else [(256, 300, 224)]
for B, m, n in sizes:
    S = torch.randn(B, m, n, device=dev)
    for name, mod in (("old", old), ("new", new)):
        reps = 3 if dev == "cuda" else 1
        for r in range(reps + 1):
            if r == 1:
                if dev == "cuda":
                    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
            s = S.clone().requires_grad_(True)
            z = mod.align(s, 3.5, None, None, mode="local", temperature=1.0, gap_b=3.5)
            (gr,) = torch.autograd.grad(z.sum(), s)
        if dev == "cuda":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / reps
        mem = torch.cuda.max_memory_allocated() / 1e9 if dev == "cuda" else float("nan")
        print(f"{dev} B={B} {m}x{n} {name}: {dt*1e3:.0f} ms forward+backward, {B/dt:.0f} alignments/s, peak {mem:.1f} GB", flush=True)
