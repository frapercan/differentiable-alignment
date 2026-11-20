"""The aligner as of 6751d6c against the faster programme that followed it (f4249ec onwards): values and gradients
on random inputs, every mode, temperatures 0, 1 and 0.5, equal and different gap costs, random lengths, float32 and
float64."""
import importlib.util, itertools, sys
import torch

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

old = load(sys.argv[1] + "/src/differentiable_alignment/dynamic.py", "old_dyn")
new = load(sys.argv[2] + "/src/differentiable_alignment/dynamic.py", "new_dyn")
torch.manual_seed(0)
worst_v = worst_g = 0.0
for dt, mode, t, (g, gb), (m, n) in itertools.product([torch.float32, torch.float64], ["global", "local", "semiglobal"],
                                                         [0.0, 1.0, 0.5], [(1.0, None), (3.5, 3.5), (0.0, 3.5), (2.0, 0.7)],
                                                         [(7, 5), (31, 24), (60, 90)]):
    B = 6
    S = (torch.randn(B, m, n, dtype=dt) * 2).requires_grad_(True)
    la = torch.randint(0, m + 1, (B,)); lb = torch.randint(0, n + 1, (B,))
    la[0], lb[0] = m, n
    out = []
    for mod in (old, new):
        s = S.detach().clone().requires_grad_(True)
        z = mod.align(s, g, la, lb, mode=mode, temperature=t, gap_b=gb)
        (gr,) = torch.autograd.grad(z.sum(), s)
        out.append((z.detach(), gr))
    dv = float((out[0][0] - out[1][0]).abs().max())
    dg = float((out[0][1] - out[1][1]).abs().max())
    tol_v = 1e-3 if dt == torch.float32 else 1e-9
    tol_g = 1e-4 if dt == torch.float32 else 1e-9
    if dv > tol_v or dg > tol_g:
        print("DIFF", dt, mode, t, g, gb, m, n, dv, dg)
    if dt == torch.float64:
        worst_v, worst_g = max(worst_v, dv), max(worst_g, dg)
print(f"float64 worst value difference {worst_v:.2e}, worst gradient difference {worst_g:.2e}")
