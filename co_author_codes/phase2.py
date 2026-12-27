"""Phase 2: evaluations that can fail.
E1 SAE regime sweep (L1 paper SAE vs TopK k=8/16/32) at layer 5: health, alignment, partial r, consistency.
E2 Null baselines (PINN seed 0): SAEs on an UNTRAINED net and on PINNs trained for OTHER PDEs.
E3 Interventions at layers 3/4/5 propagated through the remaining nonlinear layers:
   |du| footprint, PDE-residual damage, support capture; top atom vs matched controls vs PCA.
E4 Bilateral pairs with selection on train split, R2 on eval split; partner = opposite / same-sign / random.
Concept panel is de-duplicated (Phase 1 showed identical pairs); x, t are kept only as coordinate controls."""
import time, warnings
import numpy as np, torch
from sklearn.decomposition import PCA
from common import *
from stage2_sae import split_idx, hungarian_cos

warnings.filterwarnings("ignore")
R2DIR = os.path.join(ROOT, "results2"); os.makedirs(R2DIR, exist_ok=True)
VARIANTS = {"l1": dict(kind="l1", D=512, lam=0.02), "topk8": dict(kind="topk", D=512, k=8),
            "topk16": dict(kind="topk", D=512, k=16), "topk32": dict(kind="topk", D=512, k=32)}
LAYERS = [3, 4, 5]
PANEL = {
    "heat": ["amplitude", "gradient", "curvature"],
    "burgers": ["amplitude", "norm_gradient", "curvature", "temporal", "signed"],
    "allen_cahn": ["amplitude", "interface_indicator", "interface_gradient", "reaction", "signed"],
    "conv_easy": ["amplitude", "gradient", "signed", "characteristic"],
    "conv_hard": ["amplitude", "gradient", "signed", "characteristic"],
    "schrodinger": ["amplitude", "real", "imag", "phase_gradient", "amp_gradient"],
}
COORDS = ["x", "t"]
N_CTRL = CFG["n_ctrl"]


def panel(pde):
    C = concepts(pde); X, T = coords(pde)
    out = {n: C[n] for n in PANEL[pde]}
    out["x"], out["t"] = X.astype(float), T.astype(float)
    return out


def is_signed(c):
    p = (c > 0).mean()
    return bool(0.1 < p < 0.9)


class TopKSAE(SAE):
    def __init__(self, d, D, k):
        super().__init__(d, D, relu=True); self.k = k

    def encode(self, h):
        pre = torch.relu(h @ self.W_enc.t() + self.b_enc)
        v, i = pre.topk(self.k, dim=-1)
        return torch.zeros_like(pre).scatter(-1, i, v)


def train_variant(Xtr, seed, var):
    if var["kind"] == "l1":
        return train_sae(Xtr, seed, D=var["D"], lam=var["lam"])
    torch.manual_seed(seed)
    sae = TopKSAE(Xtr.shape[1], var["D"], var["k"]).to(DEV)
    opt = torch.optim.Adam(sae.parameters(), lr=CFG["sae_lr"])
    X = torch.as_tensor(Xtr, dtype=torch.float32, device=DEV)
    g = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(CFG["sae_epochs"]):
        perm = torch.randperm(X.shape[0], generator=g).to(DEV)
        for i in range(0, X.shape[0], CFG["sae_batch"]):
            xb = X[perm[i:i + CFG["sae_batch"]]]
            loss = ((xb - sae.decode(sae.encode(xb))) ** 2).sum(1).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sae.project()
    return sae


@torch.no_grad()
def enc(sae, Xn):
    return sae.encode(torch.as_tensor(Xn, dtype=torch.float32, device=DEV)).cpu().numpy().astype(np.float64)


@torch.no_grad()
def fvu(sae, Xn):
    x = torch.as_tensor(Xn, dtype=torch.float32, device=DEV)
    e = ((x - sae.decode(sae.encode(x))) ** 2).sum().item()
    return e / float(((x - x.mean(0)) ** 2).sum().item())


def load_net(pde, seed):
    net = MLP(SPEC[pde]["dout"], CFG["width"], CFG["layers"]).to(DEV)
    net.load_state_dict(torch.load(os.path.join(DIRS["pinns"], f"{pde}_s{seed}.pt"), map_location=DEV))
    net.eval(); net.requires_grad_(False)
    return net


@torch.no_grad()
def hidden_on(net, X, T):
    x = torch.tensor(X[:, None], dtype=torch.float32, device=DEV)
    t = torch.tensor(T[:, None], dtype=torch.float32, device=DEV)
    _, hs = net(x, t, return_hidden=True)
    return [h.cpu().numpy().astype(np.float64) for h in hs]


def zscore(H):
    mu, sd = H.mean(0), H.std(0) + 1e-6
    return (H - mu) / sd, mu, sd


def top_atoms(Z, P, names, X, T):
    """top |r| atom per panel item + partial r (concepts: control x,t)."""
    Cm = np.stack([P[n] for n in names], 1)
    R = corr_matrix(Z, Cm)
    out = {}
    for j, n in enumerate(names):
        k = int(np.argmax(np.abs(R[:, j])))
        d = dict(k=k, r=float(R[k, j]), absr=float(abs(R[k, j])))
        if n not in COORDS:
            d["pr"] = partial_r(Z[:, k], P[n], [X, T])
        out[n] = d
    return out


def r2_cv(ytr, cols_tr, yev, cols_ev):
    A = np.column_stack([np.ones_like(ytr)] + cols_tr)
    beta = np.linalg.lstsq(A, ytr, rcond=None)[0]
    pred = np.column_stack([np.ones_like(yev)] + cols_ev) @ beta
    return float(1 - ((yev - pred) ** 2).sum() / ((yev - yev.mean()) ** 2).sum())


def bilateral_cv(Ztr, Zev, Ptr, Pev, names, rng):
    out = {}
    for n in names:
        if n in COORDS or not is_signed(Ptr[n]):
            continue
        ctr, cev = Ptr[n], Pev[n]
        R = corr_matrix(Ztr, ctr[:, None])[:, 0]
        order = np.argsort(-R); kp, k2, km = int(order[0]), int(order[1]), int(np.argmin(R))
        alive = np.where(Ztr.max(0) > 1e-6)[0]; alive = alive[alive != kp]
        rnd = rng.choice(alive, size=min(20, len(alive)), replace=False)
        s = r2_cv(ctr, [Ztr[:, kp]], cev, [Zev[:, kp]])
        out[n] = dict(single=s,
                      opp=r2_cv(ctr, [Ztr[:, kp], Ztr[:, km]], cev, [Zev[:, kp], Zev[:, km]]),
                      same=r2_cv(ctr, [Ztr[:, kp], Ztr[:, k2]], cev, [Zev[:, kp], Zev[:, k2]]),
                      rand=float(np.mean([r2_cv(ctr, [Ztr[:, kp], Ztr[:, b]], cev, [Zev[:, kp], Zev[:, b]]) for b in rnd])),
                      r_opp=float(R[km]))
    return out


def consistency(Zs, decs, tops):
    pairs = [(0, 1), (0, 2), (1, 2)]
    dec = float(np.mean([hungarian_cos(decs[a], decs[b]).mean() for a, b in pairs]))
    act = []
    for a, b in pairs:
        A = Zs[a][:, Zs[a].max(0) > 1e-6]; B = Zs[b][:, Zs[b].max(0) > 1e-6]
        act.append(np.abs(corr_matrix(A, B)).max(1).mean())
    topc = {}
    for n in tops[0]:
        topc[n] = float(np.mean([abs(pearson(Zs[a][:, tops[a][n]["k"]], Zs[b][:, tops[b][n]["k"]])) for a, b in pairs]))
    return dict(dec_cos=dec, act_match=float(np.mean(act)), top_atom_corr=topc)


# ------------------------------------------------------------------ E3 interventions
def fwd(net, x, t, layer, mu, sd, code_fn, dvec, alpha):
    h = torch.cat([x, t], 1)
    for i, lin in enumerate(net.hidden):
        h = torch.tanh(lin(h))
        if i + 1 == layer:
            c = code_fn((h - mu) / sd)
            h = h - alpha * c[:, None] * dvec[None, :]
    return net.out(h)


def run_iv(net, pde, x, t, layer, mu, sd, code_fn, dvec, y0, R0, alpha=1.0, with_res=True):
    f = lambda xx, tt: fwd(net, xx, tt, layer, mu, sd, code_fn, dvec, alpha)
    with torch.no_grad():
        du = (y0 - f(x, t)).norm(dim=1).cpu().numpy().astype(np.float64)
    if not with_res:
        return du, None, None
    Rcf = residual(pde, f, x.clone(), t.clone()).detach()
    dres = (Rcf - R0).norm(dim=1).cpu().numpy().astype(np.float64)
    ratio = float((Rcf ** 2).sum(1).mean() / (R0 ** 2).sum(1).mean())
    return du, dres, ratio


def match_controls(Z, k, rvec):
    freq = (Z > 0).mean(0); mag = Z.sum(0) / np.maximum((Z > 0).sum(0), 1)
    cand = np.where((freq > 0) & (np.abs(rvec) < 0.3))[0]; cand = cand[cand != k]
    if len(cand) == 0:
        return []
    dist = np.abs(np.log(freq[cand] / freq[k])) + np.abs(np.log(mag[cand] / mag[k]))
    return [int(c) for c in cand[np.argsort(dist)[:N_CTRL]]]


def interventions(net, pde, layer, sae, mu, sd, Hn_ev, pca, Pev, names, x, t, y0, R0):
    Zev = enc(sae, Hn_ev)
    Cm = np.stack([Pev[n] for n in names], 1)
    R = corr_matrix(Zev, Cm)
    PC = pca.transform(Hn_ev); Rp = corr_matrix(PC, Cm)
    sae.requires_grad_(False)
    mu_t = torch.tensor(mu, dtype=torch.float32, device=DEV); sd_t = torch.tensor(sd, dtype=torch.float32, device=DEV)
    Wd = sae.W_dec.detach()
    pm = torch.tensor(pca.mean_, dtype=torch.float32, device=DEV)
    out = {}
    for j, n in enumerate(names):
        c = Pev[n]
        k = int(np.argmax(np.abs(R[:, j])))
        atom = lambda kk: ((lambda hn, kk=kk: sae.encode(hn)[:, kk]), sd_t * Wd[:, kk])
        cf, dv = atom(k)
        du, dres, ratio = run_iv(net, pde, x, t, layer, mu_t, sd_t, cf, dv, y0, R0)
        esf_a = [esf(run_iv(net, pde, x, t, layer, mu_t, sd_t, cf, dv, y0, R0, a, False)[0]) for a in (0.5, 1.5)]
        d = dict(k=k, absr=float(abs(R[k, j])), esf_du=esf(du), esf_dres=esf(dres), du_rms=float(np.sqrt((du ** 2).mean())),
                 res_ratio=ratio, sc=support_capture(du, c), corr_du_z=pearson(du, Zev[:, k]),
                 esf_alpha_spread=float(max(esf_a + [esf(du)]) - min(esf_a + [esf(du)])))
        ctrl = match_controls(Zev, k, R[:, j]); cm = []
        for i in ctrl:
            cf_i, dv_i = atom(i)
            dui, dri, rai = run_iv(net, pde, x, t, layer, mu_t, sd_t, cf_i, dv_i, y0, R0)
            cm.append((esf(dui), esf(dri), float(np.sqrt((dui ** 2).mean())), rai, support_capture(dui, c)))
        if cm:
            cm = np.nanmean(np.array(cm, dtype=float), 0)
            d.update(c_esf_du=cm[0], c_esf_dres=cm[1], c_du_rms=cm[2], c_res_ratio=cm[3], c_sc=cm[4], n_ctrl=len(ctrl))
        kp = int(np.argmax(np.abs(Rp[:, j])))
        v = torch.tensor(pca.components_[kp], dtype=torch.float32, device=DEV)
        dup, _, rap = run_iv(net, pde, x, t, layer, mu_t, sd_t, (lambda hn, v=v: (hn - pm) @ v), sd_t * v, y0, R0, 1.0, True)[:3]
        d.update(p_esf_du=esf(dup), p_absr=float(abs(Rp[kp, j])), p_res_ratio=rap, p_sc=support_capture(dup, c))
        out[n] = d
    return out


# ------------------------------------------------------------------ main
def do_pinn(pde, ps):
    t0 = time.time()
    A = np.load(os.path.join(DIRS["acts"], f"{pde}_s{ps}.npz"))
    X, T = coords(pde); P = panel(pde); names = list(P.keys()); cnames = [n for n in names if n not in COORDS]
    tr, ev = split_idx(X.size, ps)
    Pev = {n: P[n][ev] for n in names}; Ptr = {n: P[n][tr] for n in names}
    net = load_net(pde, ps)
    x = torch.tensor(X[ev][:, None], dtype=torch.float32, device=DEV)
    t = torch.tensor(T[ev][:, None], dtype=torch.float32, device=DEV)
    with torch.no_grad():
        y0 = net(x, t)
    R0 = residual(pde, net, x.clone(), t.clone()).detach()
    res = dict(pde=pde, pinn_seed=ps, e1={}, e3={}, e4={})
    layer_cache = {}
    for L in LAYERS:
        Hn, mu, sd = zscore(A[f"h{L}"].astype(np.float64))
        layer_cache[L] = (Hn, mu, sd, PCA(n_components=min(128, Hn.shape[1]), random_state=0).fit(Hn[tr]))
    for vn, var in VARIANTS.items():
        Hn, mu, sd, pca = layer_cache[5]
        Zs, decs, tops, runs, bil = [], [], [], [], []
        sae0 = None
        for ss in SAE_SEEDS:
            sae = train_variant(Hn[tr], ss, var)
            Zev, Ztr = enc(sae, Hn[ev]), enc(sae, Hn[tr])
            tp = top_atoms(Zev, Pev, names, X[ev], T[ev])
            runs.append(dict(L0=float((Zev > 0).sum(1).mean()), fvu=fvu(sae, Hn[ev]),
                             dead=int((Zev.max(0) < 1e-6).sum()), top=tp))
            bil.append(bilateral_cv(Ztr, Zev, Ptr, Pev, cnames, np.random.default_rng(100 * ps + ss)))
            Zs.append(Zev); decs.append(sae.W_dec.detach().cpu().numpy().astype(np.float64)); tops.append(tp)
            if ss == 0:
                sae0 = sae
        res["e1"][vn] = dict(runs=runs, cons=consistency(Zs, decs, tops))
        res["e4"][vn] = bil
        res["e3"][vn] = {}
        for L in LAYERS:
            Hn_l, mu_l, sd_l, pca_l = layer_cache[L]
            sae_l = sae0 if L == 5 else train_variant(Hn_l[tr], 0, var)
            res["e3"][vn][str(L)] = interventions(net, pde, L, sae_l, mu_l, sd_l, Hn_l[ev], pca_l, Pev, cnames, x, t, y0, R0)
    if ps == 0:
        res["e2"] = nulls(pde, P, names, X, T, tr, ev)
    jdump(res, os.path.join(R2DIR, f"{pde}_s{ps}.json"))
    print(f"  {pde}_s{ps:<3d} done ({time.time()-t0:.0f}s)", flush=True)


def nulls(pde, P, names, X, T, tr, ev):
    nets = {"untrained": None}
    for q in PDES:
        if q != pde:
            nets[q] = q
    out = {}
    x0, x1 = SPEC[pde]["x"]
    Pev = {n: P[n][ev] for n in names}
    for nm_, q in nets.items():
        if q is None:
            torch.manual_seed(12345)
            net = MLP(SPEC[pde]["dout"], CFG["width"], CFG["layers"]).to(DEV); net.eval()
            Xq = X
        else:
            net = load_net(q, 0)
            qa, qb = SPEC[q]["x"]
            Xq = qa + (X - x0) / (x1 - x0) * (qb - qa)
        H5 = hidden_on(net, Xq, T)[-1]
        Hn, _, _ = zscore(H5)
        out[nm_] = {}
        for vn, var in VARIANTS.items():
            sae = train_variant(Hn[tr], 0, var)
            tp = top_atoms(enc(sae, Hn[ev]), Pev, names, X[ev], T[ev])
            out[nm_][vn] = {n: tp[n]["absr"] for n in names}
    return out


def main():
    print(f"== phase 2 on {DEV} ==")
    for pde in PDES:
        for ps in PINN_SEEDS:
            if os.path.exists(os.path.join(R2DIR, f"{pde}_s{ps}.json")):
                print(f"  [cached] {pde}_s{ps}"); continue
            do_pinn(pde, ps)


if __name__ == "__main__":
    main()
