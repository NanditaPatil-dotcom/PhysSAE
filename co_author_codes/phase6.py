"""Phase 6: PRE-REGISTERED confirmation of the operator-term claim, on three PDEs never used before.
Chosen so that sharp features FORM or SPREAD (not rigid travelling waves, where u_x is a function of u alone):
  burgers_gauss  u_t + u u_x = (0.01/pi) u_xx,  u0 = exp(-25 (x+0.4)^2), u(+-1)=0   (shock forms at t~0.23)
  mburgers       u_t + u^2 u_x = (0.02/pi) u_xx, same u0 and BC                     (cubic flux; new nonlinearity)
  advdiff        u_t + 0.5 u_x = 0.002 u_xx, u = erfc((x+0.5-0.5t)/sqrt(0.008(t+0.05)))/2, exact BC (spreading front)
Operator terms (signed, from the reference): burgers_gauss {advection u*u_x, diffusion nu*u_xx};
  mburgers {advection u^2*u_x, diffusion nu*u_xx}; advdiff {advection 0.5*u_x, diffusion 0.002*u_xx}.
Nulls (fixed, 23 nets): 5 untrained + the 18 Phase-1 PINNs. Same architecture/training/SAE (L1, D=512) as before.
Well-trained := mean rel. L2 over 3 seeds < 0.20 (predictions apply only to well-trained PDEs).
MARGIN = 0.05 on probe R2 (so ceiling ties cannot pass).

PREDICTIONS (fixed before any Phase-6 training; scored automatically by report6.py):
 Q1 Term decodability: for every (well-trained PDE, operator term), linear-probe R2 at h5 (mean of 3 seeds)
    >= null p95 + MARGIN.                                                 Claim holds if >= 2/3 of pairs pass.
 Q2 Depth build-up beyond null: for every (PDE, term), [R2(h5) - R2(h3)] >= p95 of the null gains + MARGIN.
                                                                           Claim holds if >= 2/3 of pairs pass.
 Q3 SAE-term alignment: for every (PDE, term), best L1-512 atom |r| with |term| (mean 3 PINN x 2 SAE seeds)
    > null p95 (same SAE on the 23 nulls).                                 Claim holds if >= 2/3 of pairs pass.
 Q4 Sharp derivatives: for every well-trained PDE, probe R2(h5) for |u_x| AND |u_xx| >= null p95 + MARGIN.
                                                                           Claim holds if >= 2/3 of PDEs pass.
 Q5 Negative control: for every well-trained PDE, probe R2(h5) for amplitude does NOT reach null p95 + MARGIN
    (smooth fields are decodable by any network).                         Claim holds if >= 2/3 of PDEs pass.
DISCLOSED OVERLAP: advdiff is linear, so its T_advection (0.5*u_x) is a scaled copy of the signed gradient, and
  with |.| (Q3) every 'diffusion' item equals the curvature concept up to scale. These items are therefore not
  independent of Q4; the paper will say so rather than count them as separate evidence.
EXPLORATORY (not scored): probe of each term from cubic polynomial features of (x, t, PINN output u);
  per-concept tables; SAE alignment of the standard concepts."""
import time, warnings
import numpy as np, torch
from scipy.special import erfc as np_erfc
from sklearn.preprocessing import PolynomialFeatures
import common
import phase5 as P5
from phase5 import *             # chains the phase-4 patches
import phase4 as P4
import phase3 as P3
import phase2 as P2
import stage1_pinn as S1
from stage2_sae import split_idx

warnings.filterwarnings("ignore")
R6 = os.path.join(ROOT, "results6"); os.makedirs(R6, exist_ok=True)
NEW6 = ["burgers_gauss", "mburgers", "advdiff"]
NU_G, NU_M = 0.01 / math.pi, 0.02 / math.pi
AD_A, AD_D, AD_X0, AD_T0 = 0.5, 0.002, -0.5, 0.05
MARGIN, WELL = 0.05, 0.20
TERMS6 = {p: ["T_advection", "T_diffusion"] for p in NEW6}
L1 = P5.VARS5["l1_512"]

for p in NEW6:
    SPEC[p] = dict(x=(-1.0, 1.0), dout=1, bc="dirichlet")


def gauss0(x, lib=np):
    return lib.exp(-25.0 * (x + 0.4) ** 2)


def advdiff_exact(x, t, lib=np):
    z = (x - AD_X0 - AD_A * t) / lib.sqrt(4 * AD_D * (t + AD_T0))
    return 0.5 * (torch.erfc(z) if lib is torch else np_erfc(z))


_o = dict(ic=common.ic, g=common.dirichlet_g, res=common.residual, ref=common.reference, conc=common.concepts)


def ic6(pde, x, lib=torch):
    if pde in ("burgers_gauss", "mburgers"):
        return gauss0(x, lib)
    if pde == "advdiff":
        return advdiff_exact(x, 0.0 * x, lib)
    return _o["ic"](pde, x, lib)


def g6(pde, x, t):
    if pde == "advdiff":
        return advdiff_exact(x, t, torch)
    if pde in ("burgers_gauss", "mburgers"):
        return torch.zeros_like(x)
    return _o["g"](pde, x, t)


def res6(pde, f, x, t):
    if pde not in NEW6:
        return _o["res"](pde, f, x, t)
    x = x.requires_grad_(True); t = t.requires_grad_(True)
    u = f(x, t); ut, ux = common._g(u, t), common._g(u, x); uxx = common._g(ux, x)
    if pde == "burgers_gauss":
        return ut + u * ux - NU_G * uxx
    if pde == "mburgers":
        return ut + u * u * ux - NU_M * uxx
    return ut + AD_A * ux - AD_D * uxx


def _spectral_flux(flux, nu, N, m_sub=100):
    xs = -1.0 + 2.0 * np.arange(N) / N
    k = np.pi * np.fft.rfftfreq(N, 1.0 / N); de = (k < (2.0 / 3.0) * k.max()).astype(float); L = -nu * k ** 2
    NL = lambda vh: -1j * k * np.fft.rfft(flux(np.fft.irfft(vh, N))) * de
    xg, tg = grid("burgers_gauss")
    dt = (tg[1] - tg[0]) / m_sub; E, E2 = np.exp(L * dt), np.exp(L * dt / 2)
    vh = np.fft.rfft(gauss0(xs)); S = [np.fft.irfft(vh, N)]
    for _ in range(len(tg) - 1):
        for _ in range(m_sub):
            k1 = NL(vh); k2 = NL(E2 * (vh + 0.5 * dt * k1)); k3 = NL(E2 * vh + 0.5 * dt * k2); k4 = NL(E * vh + dt * E2 * k3)
            vh = E * vh + dt / 6.0 * (E * k1 + 2.0 * E2 * (k2 + k3) + k4)
        S.append(np.fft.irfft(vh, N))
    S = np.stack(S, 1); xe = np.concatenate([xs, [1.0]]); Se = np.concatenate([S, S[:1]], 0)
    return np.stack([np.interp(xg, xe, Se[:, j]) for j in range(S.shape[1])], 1)


def ref6(pde, use_cache=True, N=None):
    if pde not in NEW6:
        return _o["ref"](pde, use_cache, N)
    path = os.path.join(DIRS["refs"], f"{pde}.npy")
    if use_cache and N is None and os.path.exists(path):
        return np.load(path)
    if pde == "advdiff":
        xg, tg = grid(pde); X, T = np.meshgrid(xg, tg, indexing="ij"); U = advdiff_exact(X, T)
    else:
        fl = (lambda u: 0.5 * u * u) if pde == "burgers_gauss" else (lambda u: u ** 3 / 3.0)
        U = _spectral_flux(fl, NU_G if pde == "burgers_gauss" else NU_M, N or (1024 if QUICK else 4096))
    if use_cache and N is None:
        np.save(path, U)
    return U


def conc6(pde):
    if pde not in NEW6:
        return _o["conc"](pde)
    xg, tg = grid(pde); u = ref6(pde)
    dx = lambda F: np.gradient(F, xg, axis=0); dt = lambda F: np.gradient(F, tg, axis=1)
    ux = dx(u)
    C = dict(amplitude=u, gradient=np.abs(ux), curvature=np.abs(dx(ux)), temporal=np.abs(dt(u)))
    return {k: v.reshape(-1).astype(np.float64) for k, v in C.items()}


def terms6(pde):
    xg, _ = grid(pde); u = ref6(pde)
    dx = lambda F: np.gradient(F, xg, axis=0); ux = dx(u); uxx = dx(ux)
    T = {"burgers_gauss": dict(advection=u * ux, diffusion=NU_G * uxx),
         "mburgers": dict(advection=u * u * ux, diffusion=NU_M * uxx),
         "advdiff": dict(advection=AD_A * ux, diffusion=AD_D * uxx)}[pde]
    return {f"T_{k}": v.reshape(-1).astype(np.float64) for k, v in T.items()}


for _mod in (common, S1, P2, P3, P4, P5):
    for _n, _f in (("ic", ic6), ("dirichlet_g", g6), ("residual", res6), ("reference", ref6), ("concepts", conc6)):
        if hasattr(_mod, _n):
            setattr(_mod, _n, _f)
P2.PANEL.update({p: ["amplitude", "gradient", "curvature", "temporal"] for p in NEW6})


def tests():
    print("== phase 6 tests ==")
    ok = True
    def chk(name, cond, info=""):
        nonlocal ok
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {info}"); ok &= bool(cond)
    x = torch.rand(2000, 1, dtype=torch.float64) * 2 - 1; t = torch.rand(2000, 1, dtype=torch.float64)
    r = res6("advdiff", lambda a, b: advdiff_exact(a, b, torch), x, t).abs().max().item()
    chk("advdiff exact solution solves residual", r < 1e-9, f"(max {r:.1e})")
    for p in ("burgers_gauss", "mburgers"):
        n1, n2 = (512, 1024) if QUICK else (2048, 4096)
        U1, U2 = ref6(p, False, n1), ref6(p, False, n2)
        rel = np.linalg.norm(U1 - U2) / np.linalg.norm(U2)
        chk(f"{p} reference self-convergence N={n1} vs {n2}", rel < (1.0 if QUICK else 1e-3), f"(rel L2 {rel:.1e})")
        U = ref6(p)
        b = max(np.abs(U[0]).max(), np.abs(U[-1]).max())
        chk(f"{p} reference ~0 at x=+-1 (Dirichlet 0 consistent)", b < 0.01, f"(max |u| at boundary {b:.1e})")
        ux = np.gradient(U, grid(p)[0], axis=0)
        chk(f"{p} a shock forms (max|u_x| grows >2x)", np.abs(ux).max() > 2 * np.abs(ux[:, 0]).max(),
            f"({np.abs(ux[:, 0]).max():.1f} -> {np.abs(ux).max():.1f})")
    ref6("advdiff")
    return ok


def train6(pde, seed):
    tag = f"{pde}_s{seed}"; path = os.path.join(R6, f"pinn_{tag}.json")
    if os.path.exists(path):
        print(f"  [cached] {tag:18s} L2={jload(path)['l2']:.4f}"); return
    t0 = time.time()
    net, la, ll = S1.train(pde, seed)
    y, hs = S1.grid_eval(pde, net)
    U = ref6(pde).reshape(y.shape[0], -1)
    l2 = float(np.linalg.norm(y - U) / np.linalg.norm(U))
    g = torch.Generator().manual_seed(99); xs, ts = S1.sample(pde, 4000, g)
    res_loss = float((res6(pde, net, xs.clone(), ts.clone()) ** 2).sum(1).mean().item())
    torch.save(net.state_dict(), os.path.join(DIRS["pinns"], f"{tag}.pt"))
    np.savez(os.path.join(DIRS["acts"], f"{tag}.npz"), y=y.astype(np.float32),
             W_out=net.out.weight.detach().cpu().numpy(), b_out=net.out.bias.detach().cpu().numpy(),
             **{f"h{i+1}": h.astype(np.float32) for i, h in enumerate(hs)})
    jdump(dict(pde=pde, seed=seed, l2=l2, res_loss=res_loss, secs=time.time() - t0), path)
    print(f"  {tag:18s} L2={l2:.4f} res={res_loss:.2e} ({time.time()-t0:.0f}s)", flush=True)


def poly_probe(X, T, U, tr, ev, c):
    F = PolynomialFeatures(3).fit_transform(np.stack([X, T, U], 1))
    F = (F - F[tr].mean(0)) / (F[tr].std(0) + 1e-9)
    return P3.probe_r2(F, tr, ev, c)


def confirm6(pde):
    path = os.path.join(R6, f"conf_{pde}.json")
    if os.path.exists(path):
        print(f"  [cached] confirm {pde}"); return
    t0 = time.time()
    X, T = coords(pde)
    Pn = {n: v for n, v in P2.panel(pde).items() if n not in P2.COORDS}
    Pn.update(terms6(pde))
    names = list(Pn)
    absC = np.stack([np.abs(Pn[n]) for n in names], 1)
    tr0, ev0 = split_idx(X.size, 0)
    nulls = {}
    for nm_, net, Xin in P5.null_nets(pde, PINN_SEEDS):
        hs = P2.hidden_on(net, Xin, T)
        H5 = P2.zscore(hs[4])[0]
        pr = {f"h{L}": {n: P3.probe_r2(P2.zscore(hs[L - 1])[0], tr0, ev0, Pn[n]) for n in names} for L in (3, 5)}
        Z = P2.enc(P2.train_variant(H5[tr0].astype(np.float32), 0, L1), H5[ev0])
        R = np.abs(corr_matrix(Z, absC[ev0]))
        nulls[nm_] = dict(probe=pr, sae={n: float(R[:, j].max()) for j, n in enumerate(names)})
    trained = {}
    for ps in PINN_SEEDS:
        A = np.load(os.path.join(DIRS["acts"], f"{pde}_s{ps}.npz"))
        tr, ev = split_idx(X.size, ps)
        Hs = {L: P2.zscore(A[f"h{L}"].astype(np.float64))[0] for L in (3, 4, 5)}
        pr = {f"h{L}": {n: P3.probe_r2(Hs[L], tr, ev, Pn[n]) for n in names} for L in (3, 4, 5)}
        sae = []
        for ss in P5.SAE_SEEDS_D:
            Z = P2.enc(P2.train_variant(Hs[5][tr].astype(np.float32), ss, L1), Hs[5][ev])
            R = np.abs(corr_matrix(Z, absC[ev]))
            sae.append({n: float(R[:, j].max()) for j, n in enumerate(names)})
        poly = {n: poly_probe(X, T, A["y"][:, 0].astype(np.float64), tr, ev, Pn[n]) for n in names}
        trained[f"s{ps}"] = dict(probe=pr, sae=sae, poly=poly)
    jdump(dict(pde=pde, concepts=names, nulls=nulls, trained=trained), path)
    print(f"  confirm {pde:14s} done ({time.time()-t0:.0f}s, {len(nulls)} nulls)", flush=True)


def main():
    print(f"== phase 6 on {DEV} ==")
    if not tests():
        print("PHASE 6 TESTS FAILED - stopping"); raise SystemExit(1)
    print("== phase 6: training new PINNs ==")
    for p in NEW6:
        for s in PINN_SEEDS:
            train6(p, s)
    print("== phase 6: null comparison ==")
    for p in NEW6:
        confirm6(p)


if __name__ == "__main__":
    main()
