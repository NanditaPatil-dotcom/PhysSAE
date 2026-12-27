"""Stage 3: paper ablations (Tables 5 & 6), PINN seed 0, SAE seed 0."""
import time
import numpy as np, torch
from common import *
from stage2_sae import split_idx


def run(pde, D, lam):
    A = np.load(os.path.join(DIRS["acts"], f"{pde}_s0.npz"))
    H = A["h5"].astype(np.float64); sd = H.std(0) + 1e-6
    Ht = (H - H.mean(0)) / sd
    tr, ev = split_idx(H.shape[0], 0)
    Cd = concepts(pde); Cmat = np.stack(list(Cd.values()), 1)[ev]
    sae = train_sae(Ht[tr], seed=0, D=D, lam=lam)
    with torch.no_grad():
        xe = torch.as_tensor(Ht[ev], dtype=torch.float32, device=DEV)
        Z = sae.encode(xe); rec = sae.decode(Z)
        Z = Z.cpu().numpy().astype(np.float64); rec = rec.cpu().numpy()
    R = np.abs(corr_matrix(Z, Cmat))
    return dict(D=D, lam=lam, mean_top1=float(R.max(0).mean()), max_r=float(R.max()),
                mse=float(((Ht[ev] - rec) ** 2).mean()), L0=float((Z > 0).sum(1).mean()))


def main():
    path = os.path.join(DIRS["results"], "ablations.json")
    if os.path.exists(path):
        print("  [cached] ablations"); return
    t0 = time.time()
    over = [run(p, D, CFG["lam"]) for p in ["heat", "burgers", "schrodinger"] for D in [128, 256, 512]]
    for o, p in zip(over, [p for p in ["heat", "burgers", "schrodinger"] for _ in range(3)]):
        o["pde"] = p
    spars = [run("burgers", 512, lam) for lam in [1e-4, 1e-3, 1e-2, 2e-2, 1e-1, 3e-1]]
    jdump(dict(over=over, spars=spars), path)
    print(f"  ablations done ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    print("== stage 3: ablations ==")
    main()
