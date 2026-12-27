"""Phase 5: DEVELOPMENT round (exploratory; selection happens here, confirmation is Phase 6 on fresh PDEs).
A Depth null: linear-probe R2 at h3/h4/h5 for trained PINNs vs null nets. Is depth build-up specific to training?
B Operator-term concepts: the PDE's own terms (e.g. u*u_x, nu*u_xx, u_xxx, |h|^2 h) computed from the reference.
C Term attribution: ablate the atom best aligned with |term_j|; does term j change more than the other terms,
  relative to output-effect-matched control atoms? (spec = log10(change_j / mean change of other terms))
D SAE variants, scored by a rule FIXED HERE before any Phase-5 result exists:
   eligible   : mean FVU (trained, eval split) <= 0.05
   score      : fraction of (dev PDE x non-coordinate concept) cases where the trained best-atom |r|
                (mean over 3 PINN seeds x 2 SAE seeds) exceeds the null p95 of the SAME variant
   tie-break  : within 0.02 of the best score -> higher cross-seed top-atom activation correlation
   C then runs on the baseline (l1_512) and on the best-scoring h-only variant other than the baseline
   (jet SAEs read derivatives of h, so their atoms cannot be ablated in h alone).
Dev PDEs for D: heat, burgers, conv_easy, schrodinger, kdv, fisher (all well-trained)."""
import time, warnings
import numpy as np, torch
from torch.func import jvp
import common
import phase4 as P4
from phase4 import *          # applies PDE patches (new PDEs, residuals, references)
import phase2 as P2
import phase3 as P3
from stage2_sae import split_idx

warnings.filterwarnings("ignore")
R5 = os.path.join(ROOT, "results5"); os.makedirs(R5, exist_ok=True)
ORIG6 = list(P4.ORIG)
ALL9 = ORIG6 + P4.NEW
DEVSET = ["heat", "burgers", "conv_easy", "schrodinger", "kdv", "fisher"]
TERMPDES = ["burgers", "allen_cahn", "schrodinger", "kdv", "fisher", "burgers_sharp"]
VARS5 = {
    "l1_512": dict(kind="l1", D=512, lam=0.02, jet=False),
    "l1_64": dict(kind="l1", D=64, lam=0.02, jet=False),
    "topk8_64": dict(kind="topk", D=64, k=8, jet=False),
    "jet_l1_512": dict(kind="l1", D=512, lam=0.02, jet=True),
    "jet_topk8_64": dict(kind="topk", D=64, k=8, jet=True),
}
NULL_SEEDS_D = (0,) if QUICK else (0, 1)
SAE_SEEDS_D = (0, 1)


# ------------------------------------------------------------------ operator terms
def ref_terms(pde):
    """signed PDE terms from the reference on the eval grid (Schrodinger: magnitudes of vector terms)."""
    xg, tg = grid(pde)
    U = P4.ref4(pde)
    dx = lambda F: np.gradient(F, xg, axis=0)
    if pde == "schrodinger":
        u, v = U[..., 0], U[..., 1]; m = u ** 2 + v ** 2
        T = dict(dispersion=0.5 * np.hypot(dx(dx(u)), dx(dx(v))), nonlinear=m * np.sqrt(m))
    else:
        u = U; ux = dx(u); uxx = dx(ux)
        T = {"heat": lambda: dict(diffusion=uxx),
             "burgers": lambda: dict(advection=u * ux, diffusion=NU_B * uxx),
             "burgers_sharp": lambda: dict(advection=u * ux, diffusion=P4.NU_S * uxx),
             "allen_cahn": lambda: dict(diffusion=1e-4 * uxx, reaction=5 * u - 5 * u ** 3),
             "conv_easy": lambda: dict(advection=SPEC["conv_easy"]["beta"] * ux),
             "conv_hard": lambda: dict(advection=SPEC["conv_hard"]["beta"] * ux),
             "kdv": lambda: dict(nonlinear=6 * u * ux, dispersion=dx(uxx)),
             "fisher": lambda: dict(diffusion=P4.FK_D * uxx, reaction=P4.FK_R * u * (1 - u))}[pde]()
    return {f"T_{k}": v.reshape(-1).astype(np.float64) for k, v in T.items()}


def net_terms(pde, f, x, t):
    """PDE terms evaluated on network f via autograd: dict name -> (N x k) tensor (includes 'time')."""
    g = common._g
    x = x.requires_grad_(True); t = t.requires_grad_(True)
    out = f(x, t)
    if pde == "schrodinger":
        u, v = out[:, :1], out[:, 1:2]; m = u ** 2 + v ** 2
        return dict(time=torch.cat([g(u, t), g(v, t)], 1),
                    dispersion=0.5 * torch.cat([g(g(u, x), x), g(g(v, x), x)], 1),
                    nonlinear=torch.cat([m * u, m * v], 1))
    u = out; ut = g(u, t); ux = g(u, x); uxx = g(ux, x)
    d = dict(time=ut)
    if pde in ("burgers", "burgers_sharp"):
        d.update(advection=u * ux, diffusion=(NU_B if pde == "burgers" else P4.NU_S) * uxx)
    elif pde == "allen_cahn":
        d.update(diffusion=1e-4 * uxx, reaction=5 * u - 5 * u ** 3)
    elif pde == "kdv":
        d.update(nonlinear=6 * u * ux, dispersion=g(uxx, x))
    elif pde == "fisher":
        d.update(diffusion=P4.FK_D * uxx, reaction=P4.FK_R * u * (1 - u))
    return d


# ------------------------------------------------------------------ features
def jet5(net, X, T):
    xt = torch.tensor(np.stack([X, T], 1), dtype=torch.float32, device=DEV)
    def h5(z):
        h = z
        for lin in net.hidden:
            h = torch.tanh(lin(h))
        return h
    ex = torch.zeros_like(xt); ex[:, 0] = 1
    et = torch.zeros_like(xt); et[:, 1] = 1
    with torch.no_grad():
        h, hx = jvp(h5, (xt,), (ex,))
        _, ht = jvp(h5, (xt,), (et,))
        hxx = jvp(lambda z: jvp(h5, (z,), (ex,))[1], (xt,), (ex,))[1]
    return [a.detach().cpu().numpy().astype(np.float64) for a in (h, hx, ht, hxx)]


def features(net, X, T, jet):
    blocks = jet5(net, X, T)
    if not jet:
        return P2.zscore(blocks[0])[0].astype(np.float32)
    return np.concatenate([P2.zscore(b)[0] for b in blocks], 1).astype(np.float32)


def null_nets(pde, seeds):
    """yields (name, net, X-coords to feed) for 5 untrained + other ORIGINAL PDE PINNs."""
    X, T = coords(pde); x0, x1 = SPEC[pde]["x"]
    dout = SPEC[pde]["dout"]
    for s in range(P3.N_UNTRAINED):
        torch.manual_seed(5000 + s)
        net = MLP(dout, CFG["width"], CFG["layers"]).to(DEV).eval(); net.requires_grad_(False)
        yield f"untrained{s}", net, X
    for q in ORIG6:
        if q == pde:
            continue
        qa, qb = SPEC[q]["x"]
        for s in seeds:
            yield f"{q}_s{s}", P2.load_net(q, s), qa + (X - x0) / (x1 - x0) * (qb - qa)


# ------------------------------------------------------------------ A + B: probes across depth
def part_ab(pde):
    path = os.path.join(R5, f"ab_{pde}.json")
    if os.path.exists(path):
        print(f"  [cached] A/B {pde}"); return
    t0 = time.time()
    X, T = coords(pde)
    Pn = {n: v for n, v in P2.panel(pde).items() if n not in P2.COORDS}
    Pn.update(ref_terms(pde))
    def probes(net, Xin, tr, ev):
        hs = P2.hidden_on(net, Xin, T)
        return {f"h{L}": {n: P3.probe_r2(P2.zscore(hs[L - 1])[0], tr, ev, c) for n, c in Pn.items()} for L in (3, 4, 5)}
    tr0, ev0 = split_idx(X.size, 0)
    nulls = {nm_: probes(net, Xin, tr0, ev0) for nm_, net, Xin in null_nets(pde, PINN_SEEDS)}
    trained = {}
    for ps in PINN_SEEDS:
        tr, ev = split_idx(X.size, ps)
        trained[f"s{ps}"] = probes(P2.load_net(pde, ps), X, tr, ev)
    jdump(dict(pde=pde, concepts=list(Pn), nulls=nulls, trained=trained), path)
    print(f"  A/B {pde:14s} done ({time.time()-t0:.0f}s, {len(nulls)} nulls)", flush=True)


# ------------------------------------------------------------------ D: SAE variants
def part_d(pde):
    path = os.path.join(R5, f"d_{pde}.json")
    if os.path.exists(path):
        print(f"  [cached] D {pde}"); return
    t0 = time.time()
    X, T = coords(pde)
    Pn = {n: v for n, v in P2.panel(pde).items() if n not in P2.COORDS}
    Pn.update({k: np.abs(v) for k, v in ref_terms(pde).items()})
    names = list(Pn); Cm = np.stack([Pn[n] for n in names], 1)
    out = {}
    feats_tr = {}
    for ps in PINN_SEEDS:
        net = P2.load_net(pde, ps)
        feats_tr[ps] = {j: features(net, X, T, j) for j in (False, True)}
    feats_null = {nm_: {j: features(net, Xin, T, j) for j in (False, True)} for nm_, net, Xin in null_nets(pde, NULL_SEEDS_D)}
    tr0, ev0 = split_idx(X.size, 0)
    for vn, var in VARS5.items():
        trained, fv, cons = [], [], []
        for ps in PINN_SEEDS:
            tr, ev = split_idx(X.size, ps)
            F = feats_tr[ps][var["jet"]]
            Zs = []
            for ss in SAE_SEEDS_D:
                sae = P2.train_variant(F[tr], ss, var)
                Z = P2.enc(sae, F[ev]); Zs.append(Z)
                R = np.abs(corr_matrix(Z, Cm[ev]))
                trained.append({n: float(R[:, j].max()) for j, n in enumerate(names)})
                fv.append(P2.fvu(sae, F[ev]))
                if ss == SAE_SEEDS_D[0]:
                    k0 = R.argmax(0)
            R1 = np.abs(corr_matrix(Zs[1], Cm[ev])); k1 = R1.argmax(0)
            cons.append(float(np.mean([abs(pearson(Zs[0][:, a], Zs[1][:, b])) for a, b in zip(k0, k1)])))
        nulls = {}
        for nm_, fd in feats_null.items():
            F = fd[var["jet"]]
            Z = P2.enc(P2.train_variant(F[tr0], 0, var), F[ev0])
            R = np.abs(corr_matrix(Z, Cm[ev0]))
            nulls[nm_] = {n: float(R[:, j].max()) for j, n in enumerate(names)}
        out[vn] = dict(trained=trained, nulls=nulls, fvu=fv, cons=cons)
    jdump(dict(pde=pde, concepts=names, variants=out), path)
    print(f"  D   {pde:14s} done ({time.time()-t0:.0f}s)", flush=True)


def d_scores():
    """apply the fixed rule. returns (table, winner, best_h_only_non_baseline)."""
    tab = {}
    for vn in VARS5:
        hits, tot, fvs, cons = 0, 0, [], []
        for p in DEVSET:
            pth = os.path.join(R5, f"d_{p}.json")
            if not os.path.exists(pth):
                continue
            V = jload(pth)["variants"][vn]
            for n in jload(pth)["concepts"]:
                tr = np.mean([r[n] for r in V["trained"]])
                p95 = np.percentile([v[n] for v in V["nulls"].values()], 95)
                hits += tr > p95; tot += 1
            fvs += V["fvu"]; cons += V["cons"]
        tab[vn] = dict(score=hits / max(tot, 1), hits=hits, tot=tot, fvu=float(np.mean(fvs)) if fvs else np.nan,
                       cons=float(np.mean(cons)) if cons else np.nan)
    elig = [v for v in VARS5 if tab[v]["fvu"] <= 0.05]
    if not elig:
        return tab, None, None
    best = max(tab[v]["score"] for v in elig)
    near = [v for v in elig if tab[v]["score"] >= best - 0.02]
    winner = max(near, key=lambda v: tab[v]["cons"])
    honly = [v for v in elig if not VARS5[v]["jet"] and v != "l1_512"]
    hbest = max(honly, key=lambda v: (tab[v]["score"], tab[v]["cons"])) if honly else None
    return tab, winner, hbest


# ------------------------------------------------------------------ C: term attribution
def part_c(pde, ps, hvariant):
    path = os.path.join(R5, f"c_{pde}_s{ps}.json")
    if os.path.exists(path):
        print(f"  [cached] C {pde}_s{ps}"); return
    t0 = time.time()
    X, T = coords(pde)
    tr, ev = split_idx(X.size, ps)
    A = np.load(os.path.join(DIRS["acts"], f"{pde}_s{ps}.npz"))
    net = P2.load_net(pde, ps)
    x = torch.tensor(X[ev][:, None], dtype=torch.float32, device=DEV)
    t = torch.tensor(T[ev][:, None], dtype=torch.float32, device=DEV)
    with torch.no_grad():
        y0 = net(x, t)
    T0 = {k: v.detach() for k, v in net_terms(pde, net, x.clone(), t.clone()).items()}
    rt = {k: np.abs(v)[ev] for k, v in ref_terms(pde).items()}
    tnames = list(rt); Cm = np.stack([rt[n] for n in tnames], 1)
    out = {}
    for vn in dict.fromkeys(["l1_512", hvariant or "l1_512"]):
        for L in (4, 5):
            Hn, mu, sd = P2.zscore(A[f"h{L}"].astype(np.float64))
            sae = P2.train_variant(Hn[tr], 0, VARS5[vn]); sae.requires_grad_(False)
            Z = P2.enc(sae, Hn[ev]); R = corr_matrix(Z, Cm)
            mu_t = torch.tensor(mu, dtype=torch.float32, device=DEV); sd_t = torch.tensor(sd, dtype=torch.float32, device=DEV)
            Wd = sae.W_dec.detach()
            mk = lambda k: (lambda xx, tt, k=k: P2.fwd(net, xx, tt, L, mu_t, sd_t,
                                                       (lambda hn: sae.encode(hn)[:, k]), sd_t * Wd[:, k], 1.0))
            alive = np.where(Z.max(0) > 1e-6)[0]
            rms = np.full(Z.shape[1], np.nan)
            with torch.no_grad():
                for k in alive:
                    rms[k] = float((y0 - mk(int(k))(x, t)).norm(dim=1).pow(2).mean().sqrt())
            def spec(k, j):
                Tc = net_terms(pde, mk(int(k)), x.clone(), t.clone())
                ch = {n: float((Tc[n].detach() - T0[n]).norm(dim=1).pow(2).mean().sqrt() /
                               (T0[n].norm(dim=1).pow(2).mean().sqrt() + 1e-12)) for n in T0}
                others = [ch[n] for n in ch if n not in ("time", j)]
                return float(np.log10((ch[j] + 1e-12) / (np.mean(others) + 1e-12))), ch
            d = {}
            for jj, n in enumerate(tnames):
                j = n[2:]
                if len([m for m in T0 if m not in ("time", j)]) == 0:
                    continue
                k = int(np.argmax(np.abs(R[:, jj])))
                cand = np.array([i for i in alive if i != k and abs(R[i, jj]) < 0.3 and rms[i] > 0])
                if len(cand) == 0 or not rms[k] > 0:
                    continue
                ctrl = cand[np.argsort(np.abs(np.log(rms[cand] / rms[k])))[:CFG["n_ctrl"]]]
                s_top, ch_top = spec(k, j)
                s_c = [spec(i, j)[0] for i in ctrl]
                d[n] = dict(absr=float(abs(R[k, jj])), spec_top=s_top, spec_ctrl=float(np.mean(s_c)),
                            frac_ctrl_below=float(np.mean(np.array(s_c) < s_top)), changes_top=ch_top,
                            rms_ratio=float(rms[k] / np.mean(rms[ctrl])))
            out[f"{vn}_L{L}"] = d
    jdump(dict(pde=pde, pinn_seed=ps, hvariant=hvariant, res=out), path)
    print(f"  C   {pde}_s{ps:<3d} done ({time.time()-t0:.0f}s)", flush=True)


def main():
    print(f"== phase 5 on {DEV} ==")
    print("-- A/B: probes across depth, trained vs nulls")
    for p in ALL9:
        part_ab(p)
    print("-- D: SAE variants (dev PDEs)")
    for p in DEVSET:
        part_d(p)
    tab, winner, hbest = d_scores()
    print(f"-- D rule -> winner: {winner} | best h-only non-baseline for C: {hbest}")
    print("-- C: term attribution")
    for p in TERMPDES:
        for s in PINN_SEEDS:
            part_c(p, s, hbest)


if __name__ == "__main__":
    main()
