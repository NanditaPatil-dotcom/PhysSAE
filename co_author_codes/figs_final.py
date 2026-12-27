"""PhysSAE final figures and tables, regenerated from the stored result files (Phases 1-6) plus a small number of
SAE refits (layer 5, L1 SAE, 3 PINN seeds x SAE seed 0) for the gallery and atom-distinctness analysis.
Writes paper_figs_final/*.pdf and *.csv and prints every number the manuscript quotes."""
import os, glob, csv, traceback
import numpy as np, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.backends.backend_pdf import PdfPages
from scipy.optimize import linear_sum_assignment
import phase6 as P6
from phase6 import *
import phase5 as P5
import phase4 as P4
import common
import phase2 as P2
from stage2_sae import split_idx

OUT = os.path.join(ROOT, "paper_figs_final"); os.makedirs(OUT, exist_ok=True)
B, O, AQ, Y, G, T1, T2 = "#257de0", "#f47230", "#00b894", "#f2a600", "#8a8a8a", "#191919", "#666666"
CAT = [B, O, AQ, Y]
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": T2, "axes.labelcolor": T1,
                     "xtick.color": T2, "ytick.color": T2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "legend.frameon": False})
DEV6 = ["heat", "burgers", "allen_cahn", "conv_easy", "conv_hard", "schrodinger"]
# For a single NLS soliton the phase gradient equals the soliton speed everywhere, so it is not a spatial concept.
DROP = {"phase_gradient"}
TITLE = dict(heat="Heat", burgers="Burgers", allen_cahn="Allen-Cahn", conv_easy=r"Convection $\beta=1$",
             conv_hard=r"Convection $\beta=30$", schrodinger="Schrodinger", kdv="KdV", fisher="Fisher-KPP",
             burgers_sharp="Burgers (sharp)", burgers_gauss="Burgers (Gaussian start)", mburgers="Modified Burgers",
             advdiff="Advection-diffusion")
NICE = dict(amplitude="$|u|$", gradient="$|u_x|$", norm_gradient="$|u_x|$", curvature="$|u_{xx}|$",
            temporal="$|u_t|$", signed="$u$", characteristic=r"$x-\beta t$", interface_indicator="interface ind.",
            interface_gradient="interface grad.", reaction="$|u^3-u|$", real=r"Re $\psi$", imag=r"Im $\psi$",
            amp_gradient=r"$|\partial_x|\psi||$", dispersion="$|u_{xxx}|$",
            T_advection="advection term", T_diffusion="diffusion term", T_reaction="reaction term",
            T_nonlinear="nonlinear term", T_dispersion="dispersion term")
NICE_S = dict(NICE, amplitude=r"$|\psi|$")     # Schrodinger: amplitude of the complex field psi
SEL = dict(heat=["amplitude", "gradient", "curvature"],
           burgers=["signed", "amplitude", "temporal", "norm_gradient"],
           allen_cahn=["signed", "interface_indicator", "reaction", "interface_gradient"],
           conv_easy=["signed", "amplitude", "gradient", "characteristic"],
           conv_hard=["signed", "amplitude", "gradient", "characteristic"],
           schrodinger=["amplitude", "real", "imag", "amp_gradient"],
           burgers_gauss=["amplitude", "temporal", "gradient", "T_diffusion"])
pages = PdfPages(os.path.join(OUT, "all_figures.pdf"))
nm = lambda v: float(np.nanmean(v)) if len(v) else float("nan")
sdv = lambda v: float(np.nanstd(v)) if len(v) else float("nan")
nice = lambda pde, n: (NICE_S if pde == "schrodinger" else NICE).get(n, n)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    pages.savefig(fig, bbox_inches="tight"); plt.close(fig)
    print(f"  -> {name}.pdf")


def wcsv(name, header, rows):
    with open(os.path.join(OUT, name + ".csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(header)
        for r in rows:
            w.writerow([f"{v:.4f}" if isinstance(v, float) else v for v in r])
    print(f"  -> {name}.csv")


def terms(pde):
    return P6.terms6(pde) if pde in P6.NEW6 else P5.ref_terms(pde)


def fields(pde):
    Pn = {n: v for n, v in P2.panel(pde).items() if n not in P2.COORDS and n not in DROP}
    Pn.update(terms(pde))
    return Pn


def dev_panel(p):
    return [n for n in P2.PANEL[p] if n not in DROP]


def sae_on(pde, ps, layer, ss=0):
    A = np.load(os.path.join(DIRS["acts"], f"{pde}_s{ps}.npz"))
    Hn, mu, sd = P2.zscore(A[f"h{layer}"].astype(np.float64))
    tr, ev = split_idx(Hn.shape[0], ps)
    sae = P2.train_variant(Hn[tr].astype(np.float32), ss, P5.VARS5["l1_512"])
    return sae, Hn, mu, sd, tr, ev


def fmap(ax, F, pde, cmap, signed):
    nx, nt = CFG["nx"], CFG["nt"]; x0, x1 = SPEC[pde]["x"]
    F = F.reshape(nx, nt).T
    if signed:
        v = np.abs(F).max() + 1e-12; im = ax.imshow(F, origin="lower", extent=[x0, x1, 0, 1], aspect="auto", cmap=cmap, vmin=-v, vmax=v)
    else:
        im = ax.imshow(F, origin="lower", extent=[x0, x1, 0, 1], aspect="auto", cmap=cmap, vmin=0)
    ax.set_xticks([x0, x1]); ax.set_yticks([0, 1]); ax.tick_params(labelsize=6, length=2)
    return im


def concept_matrix(Pn, names):
    return np.stack([np.abs(Pn[n]) if n.startswith("T_") else Pn[n] for n in names], 1)


def assign(R):
    """one distinct atom per concept, maximising total |r| (Hungarian on the D x n alignment matrix)."""
    rows, cols = linear_sum_assignment(-np.abs(R))
    k = np.empty(R.shape[1], int); k[cols] = rows
    return k


# ------------------------------------------------------------------ tables from stored results
def tables():
    print("\n[T1] layer-5 footprints (Phase 1 files; mean over concepts of the de-duplicated panel; mean (sd) over 3 PINN"
          " seeds of the SAE-seed mean). adv = ESF(ctrl) - ESF(top): POSITIVE = top atom more localised")
    rows = []
    for p in DEV6:
        rs = [jload(f) for f in sorted(glob.glob(os.path.join(ROOT, "results", f"sae_{p}_s*_k*.json")))]
        names = [n for n in dev_panel(p) if n in rs[0]["per"]]
        loc = [n for n in names if rs[0]["per"][n]["local"]]
        def by(fn):
            return [nm([fn(r) for r in rs if r["pinn_seed"] == s]) for s in PINN_SEEDS]
        g = lambda key, nn=names: by(lambda r: nm([r["per"][n][key] for n in nn]))
        sae, adv, advl = g("esf_top"), g("adv"), g("adv", loc)
        sct, scc = g("sc_top", loc), g("sc_ctrl", loc)
        pca = by(lambda r: nm([r["pca"][n]["esf"] for n in names])); ica = by(lambda r: nm([r["ica"][n]["esf"] for n in names]))
        sdd = by(lambda r: nm([r["sd"][n]["esf"] for n in names])); mr = by(lambda r: max(r["per"][n]["absr"] for n in names))
        row = [p, nm(sae), sdv(sae), nm(pca), nm(ica), nm(sdd), nm(pca) / nm(sae), nm(mr), nm(adv), sdv(adv), nm(advl), nm(sct), nm(scc)]
        rows.append(row)
        print(f"  {p:12s} SAE {nm(sae):.3f}({sdv(sae):.3f}) PCA {nm(pca):.3f} ICA {nm(ica):.3f} SD {nm(sdd):.3f} PCA/SAE {nm(pca)/nm(sae):.1f}x"
              f" | max|r| {nm(mr):.3f} | adv all {nm(adv):+.3f}({sdv(adv):.3f}) local {nm(advl):+.3f} | SC local top {nm(sct):.3f} ctrl {nm(scc):.3f}")
    print(f"  SAE below SparseDict on {sum(r[1] < r[5] for r in rows)}/6; mean SAE {nm([r[1] for r in rows]):.3f} "
          f"PCA {nm([r[3] for r in rows]):.3f} ICA {nm([r[4] for r in rows]):.3f} SD {nm([r[5] for r in rows]):.3f}")
    wcsv("table_layer5_footprints", ["pde", "esf_sae", "esf_sae_sd", "esf_pca", "esf_ica", "esf_sparsedict", "pca_over_sae",
                                     "max_abs_r", "adv_ctrl_minus_top", "adv_sd", "adv_local", "sc_local_top", "sc_local_ctrl"], rows)

    print("\n[T2] propagated interventions (Phase 2, L1 SAE; mean over panel concepts and 3 PINN seeds)")
    rows = []
    for L in ("3", "4", "5"):
        for p in DEV6:
            Rs = [jload(f) for f in sorted(glob.glob(os.path.join(ROOT, "results2", f"{p}_s*.json")))]
            names = dev_panel(p)
            g = lambda key: nm([nm([R["e3"]["l1"][L][n].get(key, np.nan) for n in names]) for R in Rs])
            dres = nm([nm([np.log10(R["e3"]["l1"][L][n]["res_ratio"]) - np.log10(R["e3"]["l1"][L][n]["c_res_ratio"])
                           for n in names if "c_res_ratio" in R["e3"]["l1"][L][n]]) for R in Rs])
            row = [L, p, g("esf_du"), g("c_esf_du"), g("p_esf_du"), g("sc"), g("c_sc"), g("p_sc"), g("du_rms"), g("c_du_rms"), dres, g("corr_du_z")]
            rows.append(row)
            print(f"  L{L} {p:12s} ESF top {row[2]:.3f} ctrl {row[3]:.3f} PCA {row[4]:.3f} | SC top {row[5]:.3f} ctrl {row[6]:.3f} PCA {row[7]:.3f}"
                  f" | rms top {row[8]:.2e} ctrl {row[9]:.2e} | dlog10res top-ctrl {dres:+.3f} | corr(|du|,z) {row[11]:.3f}")
        sub = [r for r in rows if r[0] == L]
        print(f"  L{L} MEAN ESF top {nm([r[2] for r in sub]):.3f} ctrl {nm([r[3] for r in sub]):.3f} PCA {nm([r[4] for r in sub]):.3f}"
              f" | SC top {nm([r[5] for r in sub]):.3f} ctrl {nm([r[6] for r in sub]):.3f} PCA {nm([r[7] for r in sub]):.3f}")
    wcsv("table_interventions_by_layer", ["layer", "pde", "esf_top", "esf_ctrl", "esf_pca", "sc_top", "sc_ctrl", "sc_pca",
                                          "du_rms_top", "du_rms_ctrl", "dlog10res_top_minus_ctrl", "corr_du_z"], rows)

    print("\n[T3] ablations (results/ablations.json; PINN seed 0, SAE seed 0)")
    A = jload(os.path.join(ROOT, "results", "ablations.json"))
    for o in A["over"]:
        print(f"  over  {o['pde']:12s} D={o['D']:4d}  mean top1 |r| {o['mean_top1']:.3f}  max {o['max_r']:.3f}  MSE {o['mse']:.4f}  L0 {o['L0']:.1f}")
    for o in A["spars"]:
        print(f"  spars lam={o['lam']:<7g} L0 {o['L0']:6.1f}  MSE {o['mse']:.4f}  mean top1 |r| {o['mean_top1']:.3f}")
    wcsv("table_ablation_dictsize", ["pde", "D", "mean_top1", "max_r", "mse", "L0"], [[o["pde"], o["D"], o["mean_top1"], o["max_r"], o["mse"], o["L0"]] for o in A["over"]])
    wcsv("table_ablation_sparsity", ["lam", "L0", "mse", "mean_top1"], [[o["lam"], o["L0"], o["mse"], o["mean_top1"]] for o in A["spars"]])

    print("\n[T5] consistency (L1 SAE, layer 5): Hungarian decoder cosine (Phase 1 files) and activation-map agreement (Phase 2)")
    rows = []
    for p in DEV6:
        cs = [jload(f) for f in sorted(glob.glob(os.path.join(ROOT, "results", f"cons_{p}_s*.json")))]
        Rs = [jload(f) for f in sorted(glob.glob(os.path.join(ROOT, "results2", f"{p}_s*.json")))]
        am = nm([R["e1"]["l1"]["cons"]["act_match"] for R in Rs])
        tc = nm([nm([R["e1"]["l1"]["cons"]["top_atom_corr"][n] for n in dev_panel(p)]) for R in Rs])
        row = [p, nm([c["mean"] for c in cs]), nm([c["median"] for c in cs]), nm([c["f07"] for c in cs]), nm([c["f09"] for c in cs]),
               nm([c["null_mean"] for c in cs]), tc, am]
        rows.append(row)
        print(f"  {p:12s} cos mean {row[1]:.3f} median {row[2]:.3f} >0.7 {row[3]:.3f} >0.9 {row[4]:.3f} | random {row[5]:.3f}"
              f" | top-atom map corr {tc:.3f} | best-match map corr {am:.3f}")
    wcsv("table_consistency", ["pde", "cos_mean", "cos_median", "frac_gt_0.7", "frac_gt_0.9", "random_dict_cos", "top_atom_map_corr", "best_match_map_corr"], rows)

    print("\n[T4] PINN accuracy (relative L2, mean and sd over 3 seeds)")
    rows = []
    for rd, pdes in (("results", DEV6), ("results4", P4.NEW), ("results6", P6.NEW6)):
        for p in pdes:
            l2 = [jload(f)["l2"] for f in sorted(glob.glob(os.path.join(ROOT, rd, f"pinn_{p}_s*.json")))]
            rows.append([p, nm(l2), sdv(l2)]); print(f"  {p:14s} {nm(l2):.4f} +- {sdv(l2):.4f}")
    wcsv("table_pinn_accuracy", ["pde", "l2_mean", "l2_sd"], rows)


# ------------------------------------------------------------------ galleries (2x2) + distinctness + heatmaps
def gallery_fig(pde, Pn, Z, R, sel, ks, fname):
    n = len(sel); prow = int(np.ceil(n / 2))
    hr = []
    for i in range(prow):
        hr += [1, 1] + ([0.06] if i < prow - 1 else [])
    fig = plt.figure(figsize=(3.4, 1.0 * sum(hr) + 0.3))
    gs = GridSpec(len(hr), 2, figure=fig, height_ratios=hr, hspace=0.45, wspace=0.28)
    for j, (c, k) in enumerate(zip(sel, ks)):
        pr, pc = divmod(j, 2); r0 = 3 * pr
        a0, a1 = fig.add_subplot(gs[r0, pc]), fig.add_subplot(gs[r0 + 1, pc])
        f = Pn[c]; sg = bool(f.min() < 0 < f.max())
        fmap(a0, f, pde, "RdBu_r" if sg else "Blues", sg)
        fmap(a1, Z[:, k], pde, "Blues", False)
        a0.set_title(f"concept: {nice(pde, c)}", fontsize=7.5, color=T1, pad=3)
        a1.set_title(f"atom {k},  $r={R[k, j]:+.2f}$", fontsize=7.2, color=T1, pad=3)
        a0.set_xticklabels([]); a1.set_xlabel("$x$", fontsize=7, labelpad=-4)
        if pc == 0:
            a0.set_ylabel("$t$", fontsize=7, labelpad=-3); a1.set_ylabel("$t$", fontsize=7, labelpad=-3)
        else:
            a0.set_yticklabels([]); a1.set_yticklabels([])
    fig.suptitle(TITLE[pde], fontsize=9, x=0.02, ha="left", color=T1, y=0.995)
    save(fig, fname)


def galleries():
    print("\n[galleries] layer 5, PINN seed 0, SAE seed 0. Distinct atoms by Hungarian assignment on |r| (held-out points);"
          " 'free' = unconstrained best atom")
    heat, cache = {}, {}
    rows = []
    for pde in DEV6 + ["burgers_gauss"]:
        Pn = fields(pde)
        sae, Hn, *_, tr, ev = sae_on(pde, 0, 5)
        Z = P2.enc(sae, Hn)
        sel = [c for c in SEL[pde] if c in Pn]
        R = corr_matrix(Z[ev], concept_matrix(Pn, sel)[ev])
        ks = assign(R); free = np.abs(R).argmax(0)
        cache[pde] = (Pn, Z, R, sel, ks, ev)
        gallery_fig(pde, Pn, Z, R, sel, ks, f"fig_atoms_{pde}")
        for j, c in enumerate(sel):
            rows.append([pde, c, int(ks[j]), float(R[ks[j], j]), int(free[j]), float(R[free[j], j])])
        print(f"  {pde:14s} " + " | ".join(f"{c}: atom {ks[j]} r={R[ks[j], j]:+.3f} (free {free[j]} {R[free[j], j]:+.3f})" for j, c in enumerate(sel)))
        if pde in DEV6:
            names = list(Pn)
            Ra = corr_matrix(Z[ev], concept_matrix(Pn, names)[ev])
            uk = list(dict.fromkeys(int(i) for i in np.abs(Ra).argmax(0)))
            heat[pde] = (np.abs(Ra[uk]), uk, names)
    wcsv("table_gallery_atoms", ["pde", "concept", "assigned_atom", "r_assigned", "free_best_atom", "r_free"], rows)
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.6))
    for ax, pde in zip(axs.ravel(), DEV6):
        M, uk, names = heat[pde]
        ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=5.5, color="white" if M[i, j] > 0.6 else T1)
        ax.set_xticks(range(len(names))); ax.set_xticklabels([nice(pde, n) for n in names], rotation=45, ha="right", fontsize=6)
        ax.set_yticks(range(len(uk))); ax.set_yticklabels([f"atom {k}" for k in uk], fontsize=6)
        ax.set_title(TITLE[pde], fontsize=8, color=T1, loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout(); save(fig, "fig_alignment_heatmaps")
    return cache


def distinctness(cache):
    print("\n[distinctness] assigned atoms per PDE, layer 5, SAE seed 0, PINN seeds 0-2. sel = |r(own)| - max|r(other concept)|;"
          " partial = r(own) after regressing out the other selected concepts; atom-atom = mean |corr| between assigned atoms'"
          " activations; concept-concept = mean |corr| between the selected concepts")
    rows = []
    for pde in DEV6 + ["burgers_gauss"]:
        Pn = fields(pde); sel = [c for c in SEL[pde] if c in Pn]
        per = []
        for ps in PINN_SEEDS:
            if ps == 0:
                _, Z, R, _, ks, ev = cache[pde]
            else:
                sae, Hn, *_, tr, ev = sae_on(pde, ps, 5)
                Z = P2.enc(sae, Hn); R = corr_matrix(Z[ev], concept_matrix(Pn, sel)[ev]); ks = assign(R)
            C = concept_matrix(Pn, sel)[ev]; A = np.abs(R[ks])                      # n x n: atom i vs concept j
            n = len(sel); off = ~np.eye(n, dtype=bool)
            selv = [A[i, i] - A[i, off[i]].max() for i in range(n)]
            part = [abs(partial_r(Z[ev, ks[i]], C[:, i], [C[:, j] for j in range(n) if j != i])) for i in range(n)]
            aa = np.abs(np.corrcoef(Z[ev][:, ks].T))[off].mean(); cc = np.abs(np.corrcoef(C.T))[off].mean()
            diag_win = int(sum(A[i, i] >= A[i, off[i]].max() for i in range(n)))
            per.append((selv, part, aa, cc, diag_win, [A[i, i] for i in range(n)]))
            for i, c in enumerate(sel):
                rows.append([pde, ps, c, int(ks[i]), float(A[i, i]), float(selv[i]), float(part[i])])
        sv = np.array([p[0] for p in per]); pv = np.array([p[1] for p in per])
        print(f"  {pde:14s} " + " | ".join(f"{c}: |r| {np.mean([p[5][i] for p in per]):.2f} sel {sv[:, i].mean():+.2f} partial {pv[:, i].mean():.2f}"
                                          for i, c in enumerate(sel))
              + f" || atom-atom {nm([p[2] for p in per]):.2f} vs concept-concept {nm([p[3] for p in per]):.2f}"
              f" | own concept is best for its atom in {sum(p[4] for p in per)}/{len(sel) * len(per)}")
    wcsv("table_atom_distinctness", ["pde", "pinn_seed", "concept", "atom", "abs_r_own", "selectivity", "abs_partial_r"], rows)

    # figure: Burgers and Schrodinger, PINN seed 0
    fig, axs = plt.subplots(2, 4, figsize=(7.2, 4.6), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.5]))
    tsl = 0.5
    for row, pde in enumerate(["burgers", "schrodinger"]):
        Pn, Z, R, sel, ks, ev = cache[pde]
        C = concept_matrix(Pn, sel); n = len(sel); labs = [nice(pde, c) for c in sel]
        mats = [(np.abs(R[ks]), "atom $\\times$ concept $|r|$", [f"{k}" for k in ks], labs),
                (np.abs(np.corrcoef(C[ev].T)), "concept $\\times$ concept $|r|$", labs, labs),
                (np.abs(np.corrcoef(Z[ev][:, ks].T)), "atom $\\times$ atom $|r|$", [f"{k}" for k in ks], [f"{k}" for k in ks])]
        for col, (M, ti, yl, xl) in enumerate(mats):
            ax = axs[row, col]; ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
            for i in range(n):
                for j in range(n):
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=5.8, color="white" if M[i, j] > 0.6 else T1)
            ax.set_xticks(range(n)); ax.set_xticklabels(xl, rotation=40, ha="right", fontsize=6)
            ax.set_yticks(range(n)); ax.set_yticklabels(yl, fontsize=6)
            for s in ax.spines.values():
                s.set_visible(False)
            if row == 0:
                ax.set_title(ti, fontsize=7.5, color=T1)
        axs[row, 0].set_ylabel(f"{TITLE[pde]}\natom", fontsize=7.5)
        ax = axs[row, 3]
        nx, nt = CFG["nx"], CFG["nt"]; x0, x1 = SPEC[pde]["x"]; xs = np.linspace(x0, x1, nx); it = int(round(tsl * (nt - 1)))
        for i, (c, k) in enumerate(zip(sel, ks)):
            za = Z[:, k].reshape(nx, nt)[:, it]
            # a ReLU atom can follow only one sign of a signed field: compare with the part that has the sign of r
            ci = C[:, i]
            if ci.min() < 0 < ci.max():
                ca = np.clip(np.sign(R[k, i]) * ci, 0, None)
            else:                                   # unsigned concept: an anti-correlated atom follows its complement
                ca = ci - ci.min() if R[k, i] > 0 else ci.max() - ci
            ca = ca.reshape(nx, nt)[:, it]
            ax.plot(xs, za / (za.max() + 1e-12), color=CAT[i], lw=1.8, label=f"atom {k}: {labs[i]}")
            ax.plot(xs, ca / (ca.max() + 1e-12), color=CAT[i], lw=0.9, ls=(0, (2, 1.5)))
        c0 = np.abs(C[:, 0]).reshape(nx, nt)[:, it]; xc = float((xs * c0).sum() / (c0.sum() + 1e-12))
        lo, hi = (max(x0, xc - 3), min(x1, xc + 3)) if (x1 - x0) > 4 else (x0, x1)
        ax.set_ylim(-0.03, 1.08); ax.set_xlim(lo, hi); ax.set_yticks([0, 1]); ax.set_xlabel("$x$", fontsize=7, labelpad=0)
        ax.legend(fontsize=5.8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, handlelength=1.4, columnspacing=0.8)
        if row == 0:
            ax.set_title(f"profiles at $t={tsl}$\n(solid: atom; dashed: concept)", fontsize=7.5, color=T1)
    fig.tight_layout(); save(fig, "fig_atom_distinctness")


# ------------------------------------------------------------------ null calibration (25 concepts)
def null_calibration():
    print("\n[null calibration] development concepts (phase gradient dropped): SAE |r| and probe R2 vs null p95")
    rows = []
    for p in DEV6:
        E = jload(os.path.join(ROOT, "results3", f"e5_{p}.json"))
        R2 = [jload(f) for f in sorted(glob.glob(os.path.join(ROOT, "results2", f"{p}_s*.json")))]
        for n in dev_panel(p):
            st = nm([r["top"][n]["absr"] for R in R2 for r in R["e1"]["l1"]["runs"]])
            sn = float(np.percentile([v["absr"][n] for v in E["nulls"].values()], 95))
            pt = nm([E["trained"][s]["probe_h5"][n] for s in E["trained"]])
            pn = float(np.percentile([v["probe"][n] for v in E["nulls"].values()], 95))
            rows.append((p, n, st, sn, pt, pn))
    wcsv("table_null_calibration", ["pde", "concept", "sae_abs_r", "sae_null_p95", "probe_r2", "probe_null_p95"], rows)
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.0))
    for ax, (ti, a, b) in zip(axs, [(r"(a) Best SAE atom $|r|$", 2, 3), (r"(b) Linear probe $R^2$ (full layer)", 4, 5)]):
        tr = np.array([r[a] for r in rows]); nu = np.array([r[b] for r in rows]); ok = tr > nu
        ax.plot([0, 1.02], [0, 1.02], color=G, lw=0.9, ls="--", zorder=1)
        ax.scatter(nu[~ok], tr[~ok], s=26, facecolors="white", edgecolors=B, linewidths=1.2, zorder=3, label=f"below null p95 ({(~ok).sum()})")
        ax.scatter(nu[ok], tr[ok], s=26, color=B, edgecolors="white", linewidths=0.8, zorder=4, label=f"above null p95 ({ok.sum()})")
        ax.set_xlim(-0.02, 1.04); ax.set_ylim(-0.02, 1.04)
        ax.set_xlabel("null 95th percentile"); ax.set_ylabel("trained PINN (mean over seeds)")
        ax.set_title(ti, fontsize=9, color=T1, loc="left"); ax.legend(loc="lower right", fontsize=7.5)
        print(f"  {'SAE' if a == 2 else 'probe'}: {ok.sum()}/{len(ok)} above null p95")
    for r in rows:
        if (r[0], r[1]) in (("burgers", "norm_gradient"), ("burgers", "curvature")):
            axs[1].annotate("Burgers " + NICE[r[1]], (r[5], r[4]), xytext=(-30, 8) if r[1] == "norm_gradient" else (-20, -16),
                            textcoords="offset points", fontsize=7, color=T1)
    for r in rows:
        print(f"  {r[0]:12s} {r[1]:20s} SAE {r[2]:.3f} / {r[3]:.3f}   probe {r[4]:.3f} / {r[5]:.3f}")
    fig.tight_layout(); save(fig, "fig_null_calibration")


# ------------------------------------------------------------------ operator depth (Phase 6)
def operator_depth():
    print("\n[operator depth] Phase 6 probe R2 h3/h4/h5 (mean of 3 seeds) and null p95 at h5")
    fig, axs = plt.subplots(1, 3, figsize=(6.8, 2.5), sharey=True)
    rows = []
    for ax, p in zip(axs, P6.NEW6):
        E = jload(os.path.join(ROOT, "results6", f"conf_{p}.json"))
        for n, col, lab in (("T_advection", O, "advection term"), ("T_diffusion", B, "diffusion term")):
            ys = [nm([E["trained"][s]["probe"][f"h{L}"][n] for s in E["trained"]]) for L in (3, 4, 5)]
            nul = float(np.percentile([v["probe"]["h5"][n] for v in E["nulls"].values()], 95))
            ax.plot([3, 4, 5], ys, color=col, lw=2, marker="o", ms=5, mec="white", mew=1, label=f"{lab}, trained", zorder=3)
            ax.plot([4.6, 5.25], [nul, nul], color=col, lw=1.4, ls=(0, (2, 1.5)))
            ax.text(5.28, nul, "null p95", fontsize=6.5, color=T2, va="center")
            rows.append([p, n] + ys + [nul])
            print(f"  {p:14s} {n:12s} {ys[0]:.3f}/{ys[1]:.3f}/{ys[2]:.3f}  null p95 {nul:.3f}")
        ax.set_xticks([3, 4, 5]); ax.set_xticklabels(["layer 3", "layer 4", "layer 5"]); ax.set_xlim(2.8, 5.9); ax.set_ylim(0, 1.05)
        ax.set_title(TITLE[p], fontsize=8.5, color=T1, loc="left")
    axs[0].set_ylabel(r"linear-probe $R^2$ (held-out)")
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=2, fontsize=7.5, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.9)); save(fig, "fig_operator_depth")
    wcsv("table_operator_depth", ["pde", "term", "r2_h3", "r2_h4", "r2_h5", "null_p95_h5"], rows)


# ------------------------------------------------------------------ interventions (layer 4, propagated)
def interventions():
    print("\n[interventions] layer 4, L1 SAE, PINN seed 0: top atom vs nearest output-matched control (|r|<0.3)")
    cases = [("heat", "curvature"), ("burgers", "norm_gradient"), ("schrodinger", "amplitude")]
    fig, axs = plt.subplots(3, 4, figsize=(6.8, 4.6), squeeze=False)
    rows = []
    for row, (pde, cname) in enumerate(cases):
        Pn = fields(pde); c = Pn[cname]
        sae, Hn, mu, sd, tr, ev = sae_on(pde, 0, 4); sae.requires_grad_(False)
        Z = P2.enc(sae, Hn); R = corr_matrix(Z[ev], c[ev][:, None])[:, 0]
        k = int(np.argmax(np.abs(R)))
        net = P2.load_net(pde, 0); X, T = coords(pde)
        x = torch.tensor(X[:, None], dtype=torch.float32, device=DEV); t = torch.tensor(T[:, None], dtype=torch.float32, device=DEV)
        mu_t = torch.tensor(mu, dtype=torch.float32, device=DEV); sd_t = torch.tensor(sd, dtype=torch.float32, device=DEV)
        Wd = sae.W_dec.detach()
        f = lambda kk: (lambda xx, tt: P2.fwd(net, xx, tt, 4, mu_t, sd_t, (lambda hn: sae.encode(hn)[:, kk]), sd_t * Wd[:, kk], 1.0))
        with torch.no_grad():
            y0 = net(x, t)
            du = lambda kk: (y0 - f(kk)(x, t)).norm(dim=1).cpu().numpy().astype(np.float64)
            alive = np.where(Z.max(0) > 1e-6)[0]
            rms = {int(i): float(np.sqrt((du(int(i))[ev] ** 2).mean())) for i in alive}
        cand = [i for i in rms if i != k and abs(R[i]) < 0.3 and rms[i] > 0]
        kc = min(cand, key=lambda i: abs(np.log(rms[i] / rms[k])))
        dut, duc = du(k), du(kc)
        R0 = (common.residual(pde, net, x[ev].clone(), t[ev].clone()) ** 2).sum(1).mean().item()
        lr = lambda kk: np.log10((common.residual(pde, f(kk), x[ev].clone(), t[ev].clone()) ** 2).sum(1).mean().item() / R0)
        sg = bool(c.min() < 0 < c.max())
        fmap(axs[row, 0], c, pde, "RdBu_r" if sg else "Blues", sg)
        fmap(axs[row, 1], Z[:, k], pde, "Blues", False)
        vmax = max(dut.max(), duc.max())
        for col, d in ((2, dut), (3, duc)):
            im = fmap(axs[row, col], d, pde, "Oranges", False); im.set_clim(0, vmax)
        axs[row, 0].set_ylabel(f"{TITLE[pde]}\n$t$", fontsize=7)
        if row == 0:
            for col, ti in enumerate(["concept", "best atom (layer 4)", r"$|\Delta u|$, remove atom", r"$|\Delta u|$, matched control"]):
                axs[row, col].set_title(ti, fontsize=7.5, color=T1)
        axs[row, 0].text(0.02, 0.97, nice(pde, cname), transform=axs[row, 0].transAxes, fontsize=7, va="top", color=T1,
                         bbox=dict(facecolor="white", edgecolor="none", pad=1, alpha=0.8))
        sct, scc = support_capture(dut[ev], c[ev]), support_capture(duc[ev], c[ev])
        rows.append([pde, cname, k, float(R[k]), esf(dut[ev]), esf(duc[ev]), sct, scc, lr(k), lr(kc)])
        print(f"  {pde:12s} {cname:14s} atom {k} r={R[k]:+.3f} | ESF80 top {esf(dut[ev]):.3f} ctrl {esf(duc[ev]):.3f} | SC top {sct:.3f} ctrl {scc:.3f} | "
              f"rms|du| top {rms[k]:.2e} ctrl {rms[kc]:.2e} | log10 resid ratio top {lr(k):+.2f} ctrl {lr(kc):+.2f} | corr(|du|,z) {pearson(dut[ev], Z[ev, k]):.3f}")
    for ax in axs[-1]:
        ax.set_xlabel("$x$", fontsize=7, labelpad=0)
    fig.tight_layout(); save(fig, "fig_interventions")
    wcsv("table_intervention_examples", ["pde", "concept", "atom", "r", "esf_top", "esf_ctrl", "sc_top", "sc_ctrl", "log10res_top", "log10res_ctrl"], rows)


# ------------------------------------------------------------------ failed PINNs
GRADNAME = dict(heat="gradient", burgers="norm_gradient", allen_cahn="interface_gradient", conv_easy="gradient",
                conv_hard="gradient", schrodinger="amp_gradient", kdv="gradient", fisher="gradient",
                burgers_sharp="norm_gradient", burgers_gauss="gradient", mburgers="gradient", advdiff="gradient")


def failed():
    print("\n[failed PINNs] L2 | entropy effective rank of layer 5 | gradient-concept probe R2 minus null p95")
    groups = [(DEV6, "results", "development", B), (P4.NEW, "results4", "second set", O), (P6.NEW6, "results6", "third set", AQ)]
    rows = []
    for pdes, rd, gname, col in groups:
        for p in pdes:
            l2s = [jload(f)["l2"] for f in sorted(glob.glob(os.path.join(ROOT, rd, f"pinn_{p}_s*.json")))]
            prs = []
            for s in PINN_SEEDS:
                H = P2.zscore(np.load(os.path.join(DIRS["acts"], f"{p}_s{s}.npz"))["h5"].astype(np.float64))[0]
                ev_ = np.clip(np.linalg.eigvalsh(np.cov(H.T)), 0, None); pk = ev_ / ev_.sum(); pk = pk[pk > 0]
                prs.append(float(np.exp(-(pk * np.log(pk)).sum())))
            g = GRADNAME[p]
            if p in DEV6:
                E = jload(os.path.join(ROOT, "results3", f"e5_{p}.json"))
                tr = nm([E["trained"][s]["probe_h5"][g] for s in E["trained"]]); nl = [v["probe"][g] for v in E["nulls"].values()]
            elif p in P4.NEW:
                E = jload(os.path.join(ROOT, "results4", f"conf_{p}.json"))
                tr = nm([E["trained"][s]["probe_h5"][g] for s in E["trained"]]); nl = [v["probe"][g] for v in E["nulls"].values()]
            else:
                E = jload(os.path.join(ROOT, "results6", f"conf_{p}.json"))
                tr = nm([E["trained"][s]["probe"]["h5"][g] for s in E["trained"]]); nl = [v["probe"]["h5"][g] for v in E["nulls"].values()]
            rows.append((p, gname, col, nm(l2s), nm(prs), float(np.std(prs)), tr - np.percentile(nl, 95)))
            print(f"  {p:14s} {gname:12s} L2 {nm(l2s):.3f} | eff. rank {nm(prs):5.2f} +- {np.std(prs):.2f} | grad probe - null p95 {tr - np.percentile(nl, 95):+.3f}")
    wcsv("table_failed_pinns", ["pde", "set", "l2", "eff_rank", "eff_rank_sd", "grad_probe_minus_null"], [[r[0], r[1], r[3], r[4], r[5], r[6]] for r in rows])
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.7))
    for gname, col in (("development", B), ("second set", O), ("third set", AQ)):
        rr = [r for r in rows if r[1] == gname]
        axs[0].errorbar([r[3] for r in rr], [r[4] for r in rr], yerr=[r[5] for r in rr], fmt="o", ms=5, color=col, mec="white",
                        elinewidth=0.8, capsize=0, label=gname)
        axs[1].scatter([r[3] for r in rr], [r[6] for r in rr], s=28, color=col, edgecolors="white", label=gname, zorder=3)
    for r in rows:
        if r[3] > 0.2:
            axs[1].annotate(TITLE[r[0]], (r[3], r[6]), xytext=(-4, 6), textcoords="offset points", fontsize=6.5, color=T1, ha="right")
    axs[1].axhline(0, color=G, lw=0.9, ls="--")
    for ax in axs:
        ax.set_xscale("log"); ax.set_xlabel(r"relative $L^2$ error (mean of 3 seeds)")
    axs[0].set_ylabel("effective rank, layer 5"); axs[1].set_ylabel(r"$|u_x|$ probe $R^2$ $-$ null $p_{95}$")
    axs[0].set_title("(a) Dimensionality of the last hidden layer", fontsize=8.5, color=T1, loc="left")
    axs[1].set_title("(b) Gradient encoding beyond the null", fontsize=8.5, color=T1, loc="left")
    axs[0].legend(fontsize=7, loc="upper left")
    fig.tight_layout(); save(fig, "fig_failed_pinns")


if __name__ == "__main__":
    print(f"== PhysSAE final figures and tables -> {OUT} ==")
    cache = None
    for fn in (tables, null_calibration, operator_depth, "galleries", "distinctness", interventions, failed):
        try:
            if fn == "galleries":
                cache = galleries()
            elif fn == "distinctness":
                if cache is not None:
                    distinctness(cache)
            else:
                fn()
        except Exception:
            print(f"  !! {getattr(fn, '__name__', fn)} failed:"); traceback.print_exc()
    pages.close()
    print(f"== done: {OUT} ==")
