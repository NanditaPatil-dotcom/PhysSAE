"""Phase 3: close the open loopholes from Phase 2.
E5 Null DISTRIBUTIONS (20 null nets per PDE: 5 untrained inits + 5 other PDEs x 3 seeds) for
   (a) top-atom |r| (L1 SAE), (b) linear-probe R2 from the full hidden layer (no SAE),
   (c) bilateral held-out gain (opposite partner minus random partner).
   Trained values: 3 PINN seeds (probe) / 3x3 seeds (SAE). PASS = trained mean > null 95th percentile.
E6 Residual-damage test with controls matched on OUTPUT EFFECT SIZE (rms |du|), not activation stats.
   Layers 4,5; L1 and TopK-8 SAEs; top atom vs 10 effect-matched unaligned atoms."""
import time, warnings
import numpy as np, torch
from sklearn.linear_model import RidgeCV
from common import *
from stage2_sae import split_idx
import phase2 as P2

warnings.filterwarnings("ignore")
R3 = os.path.join(ROOT, "results3"); os.makedirs(R3, exist_ok=True)
N_UNTRAINED = 2 if QUICK else 5


def probe_r2(Hn, tr, ev, c):
    m = RidgeCV(alphas=np.logspace(-3, 3, 7)).fit(Hn[tr], c[tr])
    p = m.predict(Hn[ev])
    return float(1 - ((c[ev] - p) ** 2).sum() / ((c[ev] - c[ev].mean()) ** 2).sum())


def analyze_net(Hn, Pn, names, cnames, X, T, tr, ev, seed=0):
    sae = P2.train_variant(Hn[tr], seed, P2.VARIANTS["l1"])
    Zev, Ztr = P2.enc(sae, Hn[ev]), P2.enc(sae, Hn[tr])
    Pev = {n: Pn[n][ev] for n in names}; Ptr = {n: Pn[n][tr] for n in names}
    tp = P2.top_atoms(Zev, Pev, names, X[ev], T[ev])
    bil = P2.bilateral_cv(Ztr, Zev, Ptr, Pev, cnames, np.random.default_rng(seed))
    return dict(absr={n: tp[n]["absr"] for n in names},
                bil={n: b["opp"] - b["rand"] for n, b in bil.items()},
                probe={n: probe_r2(Hn, tr, ev, Pn[n]) for n in names})


def e5(pde):
    path = os.path.join(R3, f"e5_{pde}.json")
    if os.path.exists(path):
        print(f"  [cached] e5 {pde}"); return
    t0 = time.time()
    X, T = coords(pde); Pn = P2.panel(pde); names = list(Pn); cnames = [n for n in names if n not in P2.COORDS]
    x0, x1 = SPEC[pde]["x"]
    nulls = {}
    tr0, ev0 = split_idx(X.size, 0)
    for s in range(N_UNTRAINED):
        torch.manual_seed(5000 + s)
        net = MLP(SPEC[pde]["dout"], CFG["width"], CFG["layers"]).to(DEV).eval()
        Hn = P2.zscore(P2.hidden_on(net, X, T)[-1])[0]
        nulls[f"untrained{s}"] = analyze_net(Hn, Pn, names, cnames, X, T, tr0, ev0)
    for q in PDES:
        if q == pde:
            continue
        qa, qb = SPEC[q]["x"]; Xq = qa + (X - x0) / (x1 - x0) * (qb - qa)
        for s in PINN_SEEDS:
            Hn = P2.zscore(P2.hidden_on(P2.load_net(q, s), Xq, T)[-1])[0]
            nulls[f"{q}_s{s}"] = analyze_net(Hn, Pn, names, cnames, X, T, tr0, ev0)
    trained = {}
    for s in PINN_SEEDS:
        A = np.load(os.path.join(DIRS["acts"], f"{pde}_s{s}.npz"))
        tr, ev = split_idx(X.size, s)
        trained[f"s{s}"] = {f"probe_h{L}": {n: probe_r2(P2.zscore(A[f'h{L}'].astype(np.float64))[0], tr, ev, Pn[n])
                                            for n in names} for L in (3, 4, 5)}
    jdump(dict(pde=pde, nulls=nulls, trained=trained), path)
    print(f"  e5 {pde:12s} done ({time.time()-t0:.0f}s, {len(nulls)} null nets)", flush=True)


def e6(pde, ps):
    path = os.path.join(R3, f"e6_{pde}_s{ps}.json")
    if os.path.exists(path):
        print(f"  [cached] e6 {pde}_s{ps}"); return
    t0 = time.time()
    A = np.load(os.path.join(DIRS["acts"], f"{pde}_s{ps}.npz"))
    X, T = coords(pde); Pn = P2.panel(pde); cnames = [n for n in Pn if n not in P2.COORDS]
    tr, ev = split_idx(X.size, ps)
    net = P2.load_net(pde, ps)
    x = torch.tensor(X[ev][:, None], dtype=torch.float32, device=DEV)
    t = torch.tensor(T[ev][:, None], dtype=torch.float32, device=DEV)
    with torch.no_grad():
        y0 = net(x, t)
    R0 = residual(pde, net, x.clone(), t.clone()).detach()
    Cm = np.stack([Pn[n][ev] for n in cnames], 1)
    out = {}
    for vn in ["l1", "topk8"]:
        for L in (4, 5):
            Hn, mu, sd = P2.zscore(A[f"h{L}"].astype(np.float64))
            sae = P2.train_variant(Hn[tr], 0, P2.VARIANTS[vn]); sae.requires_grad_(False)
            Zev = P2.enc(sae, Hn[ev]); R = corr_matrix(Zev, Cm)
            mu_t = torch.tensor(mu, dtype=torch.float32, device=DEV); sd_t = torch.tensor(sd, dtype=torch.float32, device=DEV)
            Wd = sae.W_dec.detach()
            iv = lambda k, res: P2.run_iv(net, pde, x, t, L, mu_t, sd_t, (lambda hn, k=k: sae.encode(hn)[:, k]),
                                          sd_t * Wd[:, k], y0, R0, 1.0, res)
            alive = np.where(Zev.max(0) > 1e-6)[0]
            rms = np.full(Zev.shape[1], np.nan)
            for k in alive:
                rms[k] = np.sqrt((iv(int(k), False)[0] ** 2).mean())
            d = {}
            for j, n in enumerate(cnames):
                k = int(np.argmax(np.abs(R[:, j])))
                cand = np.array([i for i in alive if i != k and abs(R[i, j]) < 0.3 and rms[i] > 0])
                if len(cand) == 0 or not rms[k] > 0:
                    continue
                ctrl = cand[np.argsort(np.abs(np.log(rms[cand] / rms[k])))[:CFG["n_ctrl"]]]
                lr = lambda kk: np.log10(max(iv(int(kk), True)[2], 1e-12))
                top_lr = lr(k); c_lr = [lr(i) for i in ctrl]
                d[n] = dict(absr=float(abs(R[k, j])), rms_top=float(rms[k]), rms_ctrl=float(np.mean(rms[ctrl])),
                            lr_top=float(top_lr), lr_ctrl=float(np.mean(c_lr)),
                            frac_ctrl_below=float(np.mean(np.array(c_lr) < top_lr)))
            out[f"{vn}_L{L}"] = d
    jdump(dict(pde=pde, pinn_seed=ps, res=out), path)
    print(f"  e6 {pde}_s{ps:<3d} done ({time.time()-t0:.0f}s)", flush=True)


def main():
    print(f"== phase 3 on {DEV} ==")
    for p in PDES:
        e5(p)
    for p in PDES:
        for s in PINN_SEEDS:
            e6(p, s)


if __name__ == "__main__":
    main()
