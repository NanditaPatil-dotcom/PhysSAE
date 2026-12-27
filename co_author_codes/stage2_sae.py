"""Stage 2: per PINN -> z-score, 80/20 split, PCA/ICA once, then per SAE seed: SAE + SparseDict,
alignment, permutation null, intervention ESF, negative controls, support capture, bilateral R2.
Then cross-seed Hungarian consistency (+ random-dictionary null)."""
import time, warnings
import numpy as np, torch
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA, FastICA
from common import *

warnings.filterwarnings("ignore")


def split_idx(n, seed):
    rng = np.random.default_rng(1234 + seed)
    p = rng.permutation(n); ne = int(round(CFG["eval_frac"] * n))
    return np.sort(p[ne:]), np.sort(p[:ne])


def perm_null(Z, c, n_perm, rng):
    """max_k |r(z_k, permuted c)| over n_perm shuffles -> (mean, std)."""
    Zs = Z - Z.mean(0); zn = np.linalg.norm(Zs, axis=0); Zs = Zs / np.where(zn > 0, zn, 1.0)
    P = np.stack([rng.permutation(c) for _ in range(n_perm)], 1)
    P = P - P.mean(0); P = P / np.linalg.norm(P, axis=0)
    mx = np.abs(Zs.T @ P).max(0)
    return float(mx.mean()), float(mx.std())


def method_esf(codes, dirs_raw, W_out, Cmat, names):
    """For a decomposition with codes (n x K) and raw-space directions (d x K): pick top |r| component
    per concept, return per-concept dict(esf, r, k)."""
    R = corr_matrix(codes, Cmat)
    out = {}
    for j, nm in enumerate(names):
        k = int(np.argmax(np.abs(R[:, j])))
        mag = delta_u_mag(codes[:, k], dirs_raw[:, k], W_out)
        out[nm] = dict(esf=esf(mag), r=float(R[k, j]), k=k)
    return out


def evaluate_sae(sae, Htil_tr, Htil_ev, sd, W_out, Cmat, names, Xev, Tev, rng):
    with torch.no_grad():
        Zev = sae.encode(torch.as_tensor(Htil_ev, dtype=torch.float32, device=DEV)).cpu().numpy().astype(np.float64)
        rec = sae.decode(torch.as_tensor(Zev, dtype=torch.float32, device=DEV)).cpu().numpy()
    Wd = sae.W_dec.detach().cpu().numpy().astype(np.float64)
    dirs_raw = sd[:, None] * Wd                           # corrected: direction in raw hidden space
    err = Htil_ev - rec
    stats = dict(L0=float((Zev > 0).sum(1).mean()), mse_elem=float((err ** 2).mean()),
                 fvu=float((err ** 2).sum() / ((Htil_ev - Htil_ev.mean(0)) ** 2).sum()),
                 dead=int((Zev.max(0) < 1e-6).sum()))
    R = corr_matrix(Zev, Cmat)
    zbar = Zev.mean(0)
    per = {}
    for j, nm in enumerate(names):
        c = Cmat[:, j]
        k = int(np.argmax(np.abs(R[:, j])))
        mag = delta_u_mag(Zev[:, k], dirs_raw[:, k], W_out)
        # sanity: |du| vs z_k
        prop = pearson(mag, Zev[:, k]) if Zev[:, k].std() > 0 else float("nan")
        # dose response (shape alpha-invariant by construction)
        esf_alpha = [esf(delta_u_mag(Zev[:, k], dirs_raw[:, k], W_out, a)) for a in CFG["alphas"]]
        # paper negative controls: 10 nearest mean activation (decoder-norm term is identically 0)
        order = np.argsort(np.abs(zbar - zbar[k])); ctrl = [i for i in order if i != k][:CFG["n_ctrl"]]
        esf_c = [esf(delta_u_mag(Zev[:, i], dirs_raw[:, i], W_out)) for i in ctrl]
        esf_c = [e for e in esf_c if np.isfinite(e)]
        sc_top = support_capture(mag, c)
        sc_ctrl = float(np.mean([support_capture(delta_u_mag(Zev[:, i], dirs_raw[:, i], W_out), c) for i in ctrl]))
        mu0, sd0 = perm_null(Zev, c, CFG["n_perm"], rng)
        # bilateral
        kp, km = int(np.argmax(R[:, j])), int(np.argmin(R[:, j]))
        r2s = r2_ols(c, Zev[:, kp]); r2p = r2_ols(c, Zev[:, kp], Zev[:, km])
        rand = rng.choice(Zev.shape[1], size=(CFG["n_rand_pairs"], 2), replace=True)
        r2_top_rand = float(np.mean([r2_ols(c, Zev[:, kp], Zev[:, b]) for b in rand[:, 1]]))
        r2_rand_pair = float(np.mean([r2_ols(c, Zev[:, a], Zev[:, b]) for a, b in rand]))
        per[nm] = dict(
            k=k, r=float(R[k, j]), absr=float(abs(R[k, j])),
            # partial r after removing linear x,t (for coordinate concepts: remove the OTHER coord;
            # for characteristic x-bt: remove t, i.e. what is left once time is accounted for)
            partial_r_xt=partial_r(Zev[:, k], c, {"x": [Tev], "t": [Xev], "characteristic": [Tev]}.get(nm, [Xev, Tev])),
            r_with_t=pearson(Zev[:, k], Tev), r_with_x=pearson(Zev[:, k], Xev),
            perm_mu=mu0, perm_sd=sd0, perm_z=(abs(R[k, j]) - mu0) / (sd0 + 1e-12),
            esf_top=esf(mag), esf_ctrl=float(np.mean(esf_c)) if esf_c else float("nan"),
            adv=(float(np.mean(esf_c)) - esf(mag)) if esf_c else float("nan"),   # >0 : top MORE localised
            esf_alpha=esf_alpha, prop_corr=prop, ic_corr=pearson(mag, np.abs(c)),
            sc_top=sc_top, sc_ctrl=sc_ctrl, local=nm in LOCAL,
            r2_single=float(r2s), r2_pair=float(r2p), r2_top_rand=r2_top_rand, r2_rand_pair=r2_rand_pair,
            signed=bool(c.min() < 0 < c.max()),
        )
    return stats, per, Wd, Zev


def hungarian_cos(A, B):
    C = A.T @ B / np.outer(np.linalg.norm(A, axis=0), np.linalg.norm(B, axis=0))
    i, j = linear_sum_assignment(-C)
    return C[i, j]


def main():
    for pde in PDES:
        for ps in PINN_SEEDS:
            tag = f"{pde}_s{ps}"
            cons_path = os.path.join(DIRS["results"], f"cons_{tag}.json")
            if os.path.exists(cons_path):
                print(f"  [cached] {tag}"); continue
            t0 = time.time()
            A = np.load(os.path.join(DIRS["acts"], f"{tag}.npz"))
            H = A["h5"].astype(np.float64); W_out = A["W_out"].astype(np.float64)
            mu, sd = H.mean(0), H.std(0) + 1e-6
            Ht = (H - mu) / sd
            tr, ev = split_idx(H.shape[0], ps)
            Cd = concepts(pde); names = list(Cd.keys())
            Cmat = np.stack([Cd[n] for n in names], 1)[ev]
            X, T = coords(pde); Xev, Tev = X[ev], T[ev]
            # baselines fitted once per PINN on the train split
            pca = PCA(n_components=128, random_state=0).fit(Ht[tr])
            pc_codes = pca.transform(Ht[ev]); pc_dirs = sd[:, None] * pca.components_.T
            try:
                ica = FastICA(n_components=128, random_state=0, max_iter=400, tol=1e-3,
                              whiten="unit-variance").fit(Ht[tr])
                ic_codes = ica.transform(Ht[ev])
                M = ica.mixing_ / np.linalg.norm(ica.mixing_, axis=0)
                ic_dirs = sd[:, None] * M
                res_ica = method_esf(ic_codes, ic_dirs, W_out, Cmat, names)
            except Exception as e:
                res_ica = {n: dict(esf=float("nan"), r=float("nan"), k=-1) for n in names}
            res_pca = method_esf(pc_codes, pc_dirs, W_out, Cmat, names)
            dicts = []
            for ss in SAE_SEEDS:
                rng = np.random.default_rng(10 * ps + ss)
                sae = train_sae(Ht[tr], seed=ss)
                stats, per, Wd, _ = evaluate_sae(sae, Ht[tr], Ht[ev], sd, W_out, Cmat, names, Xev, Tev, rng)
                sdict = train_sae(Ht[tr], seed=ss, relu=False)
                with torch.no_grad():
                    Zsd = sdict.encode(torch.as_tensor(Ht[ev], dtype=torch.float32, device=DEV)).cpu().numpy().astype(np.float64)
                res_sd = method_esf(Zsd, sd[:, None] * sdict.W_dec.detach().cpu().numpy(), W_out, Cmat, names)
                dicts.append(Wd)
                jdump(dict(pde=pde, pinn_seed=ps, sae_seed=ss, stats=stats, per=per,
                           pca=res_pca, ica=res_ica, sd=res_sd), os.path.join(DIRS["results"], f"sae_{tag}_k{ss}.json"))
            cs = np.concatenate([hungarian_cos(dicts[a], dicts[b]) for a, b in [(0, 1), (0, 2), (1, 2)]])
            rng = np.random.default_rng(7)
            nulls = []
            for _ in range(3):
                Ra, Rb = rng.standard_normal(dicts[0].shape), rng.standard_normal(dicts[0].shape)
                nulls.append(hungarian_cos(Ra, Rb))
            nulls = np.concatenate(nulls)
            jdump(dict(mean=float(cs.mean()), median=float(np.median(cs)), f07=float((cs > 0.7).mean()),
                       f09=float((cs > 0.9).mean()), null_mean=float(nulls.mean()), null_f07=float((nulls > 0.7).mean())),
                  cons_path)
            print(f"  {tag:16s} done ({time.time()-t0:.0f}s)  L0={stats['L0']:.0f} FVU={stats['fvu']:.3f} cos={cs.mean():.3f}", flush=True)


if __name__ == "__main__":
    print(f"== stage 2: SAEs + evaluation on {DEV} ==")
    main()
