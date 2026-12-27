"""Phase 4: PRE-REGISTERED confirmation on three PDEs never used in Phases 1-3.

New PDEs (3 PINN seeds each, same architecture/training as Phase 1):
  kdv            u_t + 6 u u_x + u_xxx = 0, x in [-5,5], soliton c=2 from x0=-1, exact Dirichlet BC
  fisher         u_t = 0.01 u_xx + 5 u(1-u), x in [-1,1], Ablowitz-Zeppetella travelling front, exact BC
  burgers_sharp  u_t + u u_x = (0.003/pi) u_xx, x in [-1,1], u0=-sin(pi x), u(+-1)=0 (3.3x sharper shock)
Nulls (fixed, 23 nets): 5 untrained inits + the 18 Phase-1 PINNs (6 old PDEs x 3 seeds), coords mapped.
GRAD concept = |u_x| ("gradient"; "norm_gradient" for burgers_sharp). CURV = |u_xx|.
Well-trained := mean rel. L2 over 3 seeds < 0.20.  Failed := > 0.50.  Between: no predictions.

PREDICTIONS (fixed before any Phase-4 training; evaluated automatically by report4.py):
 P1 Probe beyond null: for each well-trained new PDE, linear-probe R2 (layer 5, mean over 3 PINN seeds)
    for GRAD and for CURV both exceed the 95th percentile of the 23-net null.
 P2 Depth: for each well-trained new PDE, probe R2 for GRAD rises with depth: h3 < h4 < h5 (seed means).
 P3 Distributed: for each well-trained new PDE, probe R2(h5) - mean(best L1-atom r^2) >= 0.10 for GRAD.
 P4 Residual damage: for each well-trained new PDE, the mean over {GRAD, CURV} x {L1 SAE layer 4, layer 5}
    x 3 seeds of [log10 residual ratio(top atom) - log10 residual ratio(output-effect-matched controls)] > 0.
 P5 Two-atom gain is not learned for non-oscillatory signed fields: for well-trained burgers_sharp
    ("signed" u) and fisher ("signed" u-0.5), the held-out opposite-partner gain does NOT exceed null p95.
 P6 Failure diagnostic: any new PINN with mean L2 > 0.50 has probe R2(h5) for GRAD < 0.50.
Everything else in report4 is EXPLORATORY and not used to judge the predictions."""
import time, warnings
import numpy as np, torch
import common
from common import *
import stage1_pinn as S1
import phase2 as P2
import phase3 as P3
from stage2_sae import split_idx

warnings.filterwarnings("ignore")
R4 = os.path.join(ROOT, "results4"); os.makedirs(R4, exist_ok=True)
NEW = ["kdv", "fisher", "burgers_sharp"]
ORIG = list(common.PDES)
NU_S = 0.003 / math.pi
KDV_C, KDV_X0 = 2.0, -1.0
FK_D, FK_R, FK_X0 = 0.01, 5.0, -0.5
FK_K, FK_W = math.sqrt(FK_R / (6 * FK_D)), 5 * FK_R / 6
WELL, FAILED = 0.20, 0.50
GRAD = {"kdv": "gradient", "fisher": "gradient", "burgers_sharp": "norm_gradient"}
SIGNED = {"fisher": "signed", "burgers_sharp": "signed"}

SPEC.update(kdv=dict(x=(-5.0, 5.0), dout=1, bc="dirichlet"),
            fisher=dict(x=(-1.0, 1.0), dout=1, bc="dirichlet"),
            burgers_sharp=dict(x=(-1.0, 1.0), dout=1, bc="dirichlet"))


def kdv_exact(x, t, lib=np):
    return 0.5 * KDV_C / lib.cosh(0.5 * math.sqrt(KDV_C) * (x - KDV_C * t - KDV_X0)) ** 2


def fisher_exact(x, t, lib=np):
    return 1.0 / (1.0 + lib.exp(FK_K * (x - FK_X0) - FK_W * t)) ** 2


_old = dict(ic=common.ic, g=common.dirichlet_g, res=common.residual, ref=common.reference, conc=common.concepts)


def ic4(pde, x, lib=torch):
    if pde == "kdv":
        return kdv_exact(x, 0.0 * x, lib)
    if pde == "fisher":
        return fisher_exact(x, 0.0 * x, lib)
    if pde == "burgers_sharp":
        return -lib.sin(math.pi * x)
    return _old["ic"](pde, x, lib)


def g4(pde, x, t):
    if pde == "kdv":
        return kdv_exact(x, t, torch)
    if pde == "fisher":
        return fisher_exact(x, t, torch)
    if pde == "burgers_sharp":
        return torch.zeros_like(x)
    return _old["g"](pde, x, t)


def res4(pde, f, x, t):
    if pde not in NEW:
        return _old["res"](pde, f, x, t)
    x = x.requires_grad_(True); t = t.requires_grad_(True)
    u = f(x, t)
    ut, ux = common._g(u, t), common._g(u, x)
    uxx = common._g(ux, x)
    if pde == "kdv":
        return ut + 6.0 * u * ux + common._g(uxx, x)
    if pde == "fisher":
        return ut - FK_D * uxx - FK_R * u * (1.0 - u)
    return ut + u * ux - NU_S * uxx


def _burgers_spectral(nu, N, m_sub=100):
    xs = -1.0 + 2.0 * np.arange(N) / N
    k = np.pi * np.fft.rfftfreq(N, 1.0 / N)
    dealias = (k < (2.0 / 3.0) * k.max()).astype(float)
    L = -nu * k ** 2
    NL = lambda vh: -0.5j * k * np.fft.rfft(np.fft.irfft(vh, N) ** 2) * dealias
    xg, tg = grid("burgers_sharp")
    dt = (tg[1] - tg[0]) / m_sub
    E, E2 = np.exp(L * dt), np.exp(L * dt / 2)
    vh = np.fft.rfft(-np.sin(np.pi * xs)); snaps = [np.fft.irfft(vh, N)]
    for _ in range(len(tg) - 1):
        for _ in range(m_sub):
            k1 = NL(vh); k2 = NL(E2 * (vh + 0.5 * dt * k1)); k3 = NL(E2 * vh + 0.5 * dt * k2)
            k4 = NL(E * vh + dt * E2 * k3)
            vh = E * vh + dt / 6.0 * (E * k1 + 2.0 * E2 * (k2 + k3) + k4)
        snaps.append(np.fft.irfft(vh, N))
    S = np.stack(snaps, 1)
    xe = np.concatenate([xs, [1.0]]); Se = np.concatenate([S, S[:1]], 0)
    return np.stack([np.interp(xg, xe, Se[:, j]) for j in range(S.shape[1])], 1)


def ref4(pde, use_cache=True, N=None):
    if pde not in NEW:
        return _old["ref"](pde, use_cache, N)
    path = os.path.join(DIRS["refs"], f"{pde}.npy")
    if use_cache and N is None and os.path.exists(path):
        return np.load(path)
    xg, tg = grid(pde)
    X, T = np.meshgrid(xg, tg, indexing="ij")
    if pde == "kdv":
        U = kdv_exact(X, T)
    elif pde == "fisher":
        U = fisher_exact(X, T)
    else:
        U = _burgers_spectral(NU_S, N or (2048 if QUICK else 8192))
    if use_cache and N is None:
        np.save(path, U)
    return U


def conc4(pde):
    if pde not in NEW:
        return _old["conc"](pde)
    xg, tg = grid(pde)
    u = ref4(pde)
    dx = lambda F: np.gradient(F, xg, axis=0)
    dt = lambda F: np.gradient(F, tg, axis=1)
    ux = dx(u); uxx = dx(ux)
    if pde == "kdv":       # u_t = -c u_x for a soliton, so temporal is omitted (duplicate of gradient)
        C = dict(amplitude=u, gradient=np.abs(ux), curvature=np.abs(uxx), dispersion=np.abs(dx(uxx)))
    elif pde == "fisher":  # travelling front: temporal omitted for the same reason
        C = dict(amplitude=u, gradient=np.abs(ux), curvature=np.abs(uxx), reaction=u * (1 - u), signed=u - 0.5)
    else:
        C = dict(amplitude=np.abs(u), norm_gradient=np.abs(ux), curvature=np.abs(uxx), temporal=np.abs(dt(u)), signed=u)
    return {k: v.reshape(-1).astype(np.float64) for k, v in C.items()}


for _mod in (common, S1, P2, P3):
    for _n, _f in (("ic", ic4), ("dirichlet_g", g4), ("residual", res4), ("reference", ref4), ("concepts", conc4)):
        if hasattr(_mod, _n):
            setattr(_mod, _n, _f)
P2.PANEL.update(kdv=["amplitude", "gradient", "curvature", "dispersion"],
                fisher=["amplitude", "gradient", "curvature", "reaction", "signed"],
                burgers_sharp=["amplitude", "norm_gradient", "curvature", "temporal", "signed"])
P3.R3 = R4


def tests():
    print("== phase 4 tests ==")
    ok = True
    def chk(name, cond, info=""):
        nonlocal ok
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {info}"); ok &= bool(cond)
    for p, fn in (("kdv", kdv_exact), ("fisher", fisher_exact)):
        x0, x1 = SPEC[p]["x"]
        x = torch.rand(2000, 1, dtype=torch.float64) * (x1 - x0) + x0
        t = torch.rand(2000, 1, dtype=torch.float64)
        r = res4(p, lambda a, b: fn(a, b, torch), x, t).abs().max().item()
        chk(f"{p} exact solution solves residual", r < 1e-9, f"(max {r:.1e})")
    n1, n2 = (512, 1024) if QUICK else (4096, 8192)
    U1, U2 = ref4("burgers_sharp", False, n1), ref4("burgers_sharp", False, n2)
    rel = np.linalg.norm(U1 - U2) / np.linalg.norm(U2)
    chk(f"burgers_sharp reference self-convergence N={n1} vs {n2}", rel < (1.0 if QUICK else 2e-2), f"(rel L2 {rel:.2e})")
    for p in NEW:
        ref4(p)
    return ok


def train_new(pde, seed):
    tag = f"{pde}_s{seed}"
    res_path = os.path.join(R4, f"pinn_{tag}.json")
    if os.path.exists(res_path):
        r = jload(res_path); print(f"  [cached] {tag:18s} L2={r['l2']:.4f}"); return
    t0 = time.time()
    net, la, ll = S1.train(pde, seed)
    y, hs = S1.grid_eval(pde, net)
    U = ref4(pde).reshape(y.shape[0], -1)
    l2 = float(np.linalg.norm(y - U) / np.linalg.norm(U))
    g = torch.Generator().manual_seed(99)
    xs, ts = S1.sample(pde, 4000, g)
    res_loss = float((res4(pde, net, xs.clone(), ts.clone()) ** 2).sum(1).mean().item())
    torch.save(net.state_dict(), os.path.join(DIRS["pinns"], f"{tag}.pt"))
    np.savez(os.path.join(DIRS["acts"], f"{tag}.npz"), y=y.astype(np.float32),
             W_out=net.out.weight.detach().cpu().numpy(), b_out=net.out.bias.detach().cpu().numpy(),
             **{f"h{i+1}": h.astype(np.float32) for i, h in enumerate(hs)})
    jdump(dict(pde=pde, seed=seed, l2=l2, res_loss=res_loss, lbfgs_used=bool(np.isfinite(ll)), secs=time.time() - t0), res_path)
    print(f"  {tag:18s} L2={l2:.4f} res={res_loss:.2e} ({time.time()-t0:.0f}s)", flush=True)


def confirm(pde):
    path = os.path.join(R4, f"conf_{pde}.json")
    if os.path.exists(path):
        print(f"  [cached] confirm {pde}"); return
    t0 = time.time()
    X, T = coords(pde); Pn = P2.panel(pde); names = list(Pn); cnames = [n for n in names if n not in P2.COORDS]
    x0, x1 = SPEC[pde]["x"]
    tr0, ev0 = split_idx(X.size, 0)
    nulls = {}
    for s in range(P3.N_UNTRAINED):
        torch.manual_seed(5000 + s)
        net = MLP(1, CFG["width"], CFG["layers"]).to(DEV).eval()
        nulls[f"untrained{s}"] = P3.analyze_net(P2.zscore(P2.hidden_on(net, X, T)[-1])[0], Pn, names, cnames, X, T, tr0, ev0)
    for q in ORIG:
        qa, qb = SPEC[q]["x"]; Xq = qa + (X - x0) / (x1 - x0) * (qb - qa)
        for s in PINN_SEEDS:
            Hn = P2.zscore(P2.hidden_on(P2.load_net(q, s), Xq, T)[-1])[0]
            nulls[f"{q}_s{s}"] = P3.analyze_net(Hn, Pn, names, cnames, X, T, tr0, ev0)
    trained = {}
    for ps in PINN_SEEDS:
        A = np.load(os.path.join(DIRS["acts"], f"{pde}_s{ps}.npz"))
        tr, ev = split_idx(X.size, ps)
        Hs = {L: P2.zscore(A[f"h{L}"].astype(np.float64))[0] for L in (3, 4, 5)}
        d = {f"probe_h{L}": {n: P3.probe_r2(Hs[L], tr, ev, Pn[n]) for n in names} for L in (3, 4)}
        d["sae"] = [P3.analyze_net(Hs[5], Pn, names, cnames, X, T, tr, ev, seed=ss) for ss in SAE_SEEDS]
        d["probe_h5"] = d["sae"][0]["probe"]
        trained[f"s{ps}"] = d
    jdump(dict(pde=pde, nulls=nulls, trained=trained), path)
    print(f"  confirm {pde:14s} done ({time.time()-t0:.0f}s, {len(nulls)} null nets)", flush=True)


def main():
    print(f"== phase 4 on {DEV} ==")
    if not tests():
        print("PHASE 4 TESTS FAILED - stopping"); raise SystemExit(1)
    print("== phase 4: training new PINNs ==")
    for p in NEW:
        for s in PINN_SEEDS:
            train_new(p, s)
    print("== phase 4: null comparison + residual damage ==")
    for p in NEW:
        confirm(p)
        for s in PINN_SEEDS:
            P3.e6(p, s)


if __name__ == "__main__":
    main()
