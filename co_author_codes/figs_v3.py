"""PhysSAE v3 figures, regenerated from the result files of Phases 1-6 (nothing typed by hand except the v2
values that Fig. pitfalls compares against). Writes paper_figs/*.pdf and paper_figs/all_figures.pdf and prints
every number a caption or the text may quote."""
import os, glob, traceback
import numpy as np, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import phase6 as P6
from phase6 import *
import phase5 as P5
import phase4 as P4
import common
import phase3 as P3
import phase2 as P2
from stage2_sae import split_idx

OUT = os.path.join(ROOT, "paper_figs"); os.makedirs(OUT, exist_ok=True)
B, O, AQ, G, T1, T2 = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#191919", "#666666"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": T2, "axes.labelcolor": T1,
                     "xtick.color": T2, "ytick.color": T2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "legend.frameon": False})
DEV6 = ["heat", "burgers", "allen_cahn", "conv_easy", "conv_hard", "schrodinger"]
TITLE = dict(heat="Heat", burgers="Burgers", allen_cahn="Allen-Cahn", conv_easy=r"Convection $\beta=1$",
             conv_hard=r"Convection $\beta=30$", schrodinger="Schrodinger", kdv="KdV", fisher="Fisher-KPP",
             burgers_sharp="Burgers (sharp)", burgers_gauss="Burgers (Gaussian start)", mburgers="Modified Burgers",
             advdiff="Advection-diffusion")
NICE = dict(amplitude="$|u|$", gradient="$|u_x|$", norm_gradient="$|u_x|$", curvature="$|u_{xx}|$",
            temporal="$|u_t|$", signed="$u$", characteristic=r"$x-\beta t$", interface_indicator="interface ind.",
            interface_gradient="interface grad.", reaction="reaction", real=r"Re $h$", imag=r"Im $h$",
            phase_gradient=r"$|\partial_x\phi|$", amp_gradient=r"$|\partial_x|h||$", dispersion="$|u_{xxx}|$",
            T_advection="advection term", T_diffusion="diffusion term", T_reaction="reaction term",
            T_nonlinear="nonlinear term", T_dispersion="dispersion term")
pages = PdfPages(os.path.join(OUT, "all_figures.pdf"))
nm = lambda v: float(np.nanmean(v)) if len(v) else float("nan")


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    pages.savefig(fig, bbox_inches="tight"); plt.close(fig)
    print(f"  -> {name}.pdf")


def terms(pde):
    return P6.terms6(pde) if pde in P6.NEW6 else P5.ref_terms(pde)


def fields(pde):
    Pn = {n: v for n, v in P2.panel(pde).items() if n not in P2.COORDS}
    Pn.update(terms(pde))
    return Pn


def sae_on(pde, ps, layer):
    A = np.load(os.path.join(DIRS["acts"], f"{pde}_s{ps}.npz"))
    Hn, mu, sd = P2.zscore(A[f"h{layer}"].astype(np.float64))
    tr, ev = split_idx(Hn.shape[0], ps)
    sae = P2.train_variant(Hn[tr].astype(np.float32), 0, P5.VARS5["l1_512"])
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


# ------------------------------------------------------------------ galleries + heatmaps
def galleries():
    print("\n[galleries] best L1-SAE atom per concept, layer 5, PINN seed 0, SAE seed 0 (r on held-out points)")
    heat = {}
    for pde in DEV6 + ["burgers_gauss"]:
        Pn = fields(pde); names = list(Pn)
        Cm = np.stack([np.abs(Pn[n]) if n.startswith("T_") else Pn[n] for n in names], 1)
        sae, Hn, *_ , tr, ev = sae_on(pde, 0, 5)
        Z = P2.enc(sae, Hn)
        R = corr_matrix(Z[ev], Cm[ev])
        ks = [int(np.argmax(np.abs(R[:, j]))) for j in range(len(names))]
        fig, axs = plt.subplots(2, len(names), figsize=(1.05 * len(names) + 0.4, 2.5), squeeze=False)
        line = []
        for j, (n, k) in enumerate(zip(names, ks)):
            c = Pn[n]; sg = bool(c.min() < 0 < c.max())
            fmap(axs[0, j], c, pde, "RdBu_r" if sg else "Blues", sg)
            fmap(axs[1, j], Z[:, k], pde, "Blues", False)
            axs[0, j].set_title(NICE.get(n, n), fontsize=7.5, color=T1)
            axs[1, j].set_title(f"atom {k}, $r$={R[k, j]:+.2f}", fontsize=6.8, color=T1)
            line.append(f"{n}: atom {k} r={R[k, j]:+.3f}")
        axs[0, 0].set_ylabel("reference\n$t$", fontsize=7); axs[1, 0].set_ylabel("best atom\n$t$", fontsize=7)
        for ax in axs[1]:
            ax.set_xlabel("$x$", fontsize=7, labelpad=0)
        fig.suptitle(TITLE[pde], fontsize=9, x=0.02, ha="left", color=T1)
        fig.tight_layout(); save(fig, f"fig_atoms_{pde}")
        print(f"  {pde:14s} " + " | ".join(line))
        if pde in DEV6:
            uk = list(dict.fromkeys(ks))
            heat[pde] = (np.abs(R[uk]), uk, names)
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.6))
    for ax, pde in zip(axs.ravel(), DEV6):
        M, uk, names = heat[pde]
        ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=5.5, color="white" if M[i, j] > 0.6 else T1)
        ax.set_xticks(range(len(names))); ax.set_xticklabels([NICE.get(n, n) for n in names], rotation=45, ha="right", fontsize=6)
        ax.set_yticks(range(len(uk))); ax.set_yticklabels([f"atom {k}" for k in uk], fontsize=6)
        ax.set_title(TITLE[pde], fontsize=8, color=T1, loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout(); save(fig, "fig_alignment_heatmaps")


# ------------------------------------------------------------------ interventions (layer 4, propagated)
def interventions():
    print("\n[interventions] layer 4, L1 SAE, PINN seed 0: top atom vs nearest output-matched control (|r|<0.3)")
    cases = [("heat", "curvature"), ("burgers", "norm_gradient"), ("schrodinger", "amplitude")]
    fig, axs = plt.subplots(3, 4, figsize=(6.8, 4.6), squeeze=False)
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
        axs[row, 0].text(0.02, 0.97, NICE[cname], transform=axs[row, 0].transAxes, fontsize=7, va="top", color=T1,
                         bbox=dict(facecolor="white", edgecolor="none", pad=1, alpha=0.8))
        print(f"  {pde:12s} {cname:14s} atom {k} r={R[k]:+.3f} | ESF80 top {esf(dut[ev]):.3f} ctrl {esf(duc[ev]):.3f} | "
              f"rms|du| top {rms[k]:.2e} ctrl {rms[kc]:.2e} | log10 resid ratio top {lr(k):+.2f} ctrl {lr(kc):+.2f} | "
              f"corr(|du|,z) {pearson(dut[ev], Z[ev, k]):.3f}")
    for ax in axs[-1]:
        ax.set_xlabel("$x$", fontsize=7, labelpad=0)
    fig.tight_layout(); save(fig, "fig_interventions")


# ------------------------------------------------------------------ failed PINNs
GRADNAME = dict(heat="gradient", burgers="norm_gradient", allen_cahn="interface_gradient", conv_easy="gradient",
                conv_hard="gradient", schrodinger="amp_gradient", kdv="gradient", fisher="gradient",
                burgers_sharp="norm_gradient", burgers_gauss="gradient", mburgers="gradient", advdiff="gradient")


def failed():
    print("\n[failed PINNs] per PDE: L2 (mean of 3 seeds) | effective rank of layer 5 (participation ratio) | "
          "gradient-concept probe R2 minus null p95")
    groups = [(DEV6, "results", "development", B), (P4.NEW, "results4", "Phase 4", O), (P6.NEW6, "results6", "Phase 6", AQ)]
    rows = []
    for pdes, rd, gname, col in groups:
        for p in pdes:
            l2s = [jload(f)["l2"] for f in sorted(glob.glob(os.path.join(ROOT, rd, f"pinn_{p}_s*.json")))]
            prs, pr_list = [], []
            for s in PINN_SEEDS:
                H = P2.zscore(np.load(os.path.join(DIRS["acts"], f"{p}_s{s}.npz"))["h5"].astype(np.float64))[0]
                ev_ = np.clip(np.linalg.eigvalsh(np.cov(H.T)), 0, None); pk = ev_ / ev_.sum(); pk = pk[pk > 0]
                prs.append(float(np.exp(-(pk * np.log(pk)).sum())))          # entropy effective rank (Roy & Vetterli)
                pr_list.append(ev_.sum() ** 2 / (ev_ ** 2).sum())             # participation ratio, printed only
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
            print(f"  {p:14s} {gname:12s} L2 {nm(l2s):.3f} | entropy eff. rank {nm(prs):5.1f} +- {np.std(prs):.1f} (particip. ratio {nm(pr_list):4.1f}) | grad probe - null p95 {tr - np.percentile(nl, 95):+.3f}")
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.7))
    for gname, col in (("development", B), ("Phase 4", O), ("Phase 6", AQ)):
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


# ------------------------------------------------------------------ pitfalls / null calibration / operator depth
V2_NEG = dict(heat=-0.025, burgers=0.005, allen_cahn=0.043, conv_easy=0.049, conv_hard=0.125, schrodinger=-0.013)
V2_COS = dict(heat=0.364, burgers=0.371, allen_cahn=0.364, conv_easy=0.353, conv_hard=0.331, schrodinger=0.336)
SHORT = dict(heat="heat", burgers="Burgers", allen_cahn="Allen-Cahn", conv_easy="conv. easy", conv_hard="conv. hard", schrodinger="Schrod.")


def pitfalls():
    print("\n[pitfalls] v2 neg.-control value vs re-run ESF(top)-ESF(ctrl) (Eq. 24) | decoder cosine re-run vs random")
    rep, cos, nul = {}, {}, {}
    for p in DEV6:
        rs = [jload(f) for f in sorted(glob.glob(os.path.join(ROOT, "results", f"sae_{p}_s*_k*.json")))]
        by = [nm([nm([-v["adv"] for v in r["per"].values()]) for r in rs if r["pinn_seed"] == s]) for s in PINN_SEEDS]
        rep[p] = nm(by)
        cs = [jload(f) for f in sorted(glob.glob(os.path.join(ROOT, "results", f"cons_{p}_s*.json")))]
        cos[p] = nm([c["mean"] for c in cs]); nul[p] = nm([c["null_mean"] for c in cs])
        print(f"  {p:12s} v2 {V2_NEG[p]:+.3f}  re-run {rep[p]:+.3f} | cos re-run {cos[p]:.3f} (v2 {V2_COS[p]:.3f}) random {nul[p]:.3f}")
    rr = np.corrcoef([V2_NEG[p] for p in DEV6], [rep[p] for p in DEV6])[0, 1]
    print(f"  correlation v2 vs re-run: {rr:.3f}")
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw=dict(width_ratios=[1, 1.25]))
    ax = axs[0]; ax.axhline(0, color=G, lw=0.6); ax.axvline(0, color=G, lw=0.6)
    lo, hi = min(min(V2_NEG.values()), min(rep.values())) - 0.02, max(max(V2_NEG.values()), max(rep.values())) + 0.02
    ax.plot([lo, hi], [lo, hi], color=G, ls="--", lw=0.9)
    off = {"heat": (-22, 5), "schrodinger": (5, -8), "burgers": (5, -8), "allen_cahn": (-48, 2), "conv_easy": (4, -9), "conv_hard": (-46, 2)}
    for p in DEV6:
        ax.scatter(V2_NEG[p], rep[p], s=28, color=B, edgecolors="white", zorder=3)
        ax.annotate(SHORT[p], (V2_NEG[p], rep[p]), xytext=off[p], textcoords="offset points", fontsize=6.8, color=T1)
    ax.set_xlabel("v2 Table 4 value"); ax.set_ylabel(r"re-run: ESF$_{80}$(top) $-$ ESF$_{80}$(ctrl)")
    ax.set_title(f"(a) Negative-control column, $r={rr:.2f}$", fontsize=9, color=T1, loc="left")
    ax.text(0.97, 0.04, "positive = controls\nmore localised", transform=ax.transAxes, ha="right", fontsize=6.8, color=T2)
    ax = axs[1]; x = np.arange(6)
    ax.axhline(nm(list(nul.values())), color=G, lw=1.2, ls=(0, (3, 2)))
    ax.text(5.45, nm(list(nul.values())), "random\ndictionaries", fontsize=6.5, color=T2, va="center")
    ax.scatter(x, [V2_COS[p] for p in DEV6], s=30, facecolors="white", edgecolors=O, linewidths=1.3, label="v2 reported", zorder=3)
    ax.scatter(x, [cos[p] for p in DEV6], s=30, color=B, edgecolors="white", label="re-run (3 PINN seeds)", zorder=3)
    ax.set_xticks(x); ax.set_xticklabels([SHORT[p] for p in DEV6], rotation=30, ha="right"); ax.set_xlim(-0.4, 6.4)
    ax.set_ylabel("matched decoder cosine"); ax.set_title("(b) Cross-seed consistency", fontsize=9, color=T1, loc="left")
    ax.legend(loc="upper right", fontsize=7, ncol=2)
    fig.tight_layout(); save(fig, "fig_pitfalls")


def null_calibration():
    print("\n[null calibration] 26 development concepts: SAE |r| and probe R2 vs null p95")
    rows = []
    for p in DEV6:
        E = jload(os.path.join(ROOT, "results3", f"e5_{p}.json"))
        R2 = [jload(f) for f in sorted(glob.glob(os.path.join(ROOT, "results2", f"{p}_s*.json")))]
        for n in P2.PANEL[p]:
            st = nm([r["top"][n]["absr"] for R in R2 for r in R["e1"]["l1"]["runs"]])
            sn = float(np.percentile([v["absr"][n] for v in E["nulls"].values()], 95))
            pt = nm([E["trained"][s]["probe_h5"][n] for s in E["trained"]])
            pn = float(np.percentile([v["probe"][n] for v in E["nulls"].values()], 95))
            rows.append((p, n, st, sn, pt, pn))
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
    fig.tight_layout(); save(fig, "fig_null_calibration")


def operator_depth():
    print("\n[operator depth] Phase 6 probe R2 h3/h4/h5 (mean of 3 seeds) and null p95 at h5")
    fig, axs = plt.subplots(1, 3, figsize=(6.8, 2.5), sharey=True)
    for ax, p in zip(axs, P6.NEW6):
        E = jload(os.path.join(ROOT, "results6", f"conf_{p}.json"))
        for n, col, lab in (("T_advection", O, "advection term"), ("T_diffusion", B, "diffusion term")):
            ys = [nm([E["trained"][s]["probe"][f"h{L}"][n] for s in E["trained"]]) for L in (3, 4, 5)]
            nul = float(np.percentile([v["probe"]["h5"][n] for v in E["nulls"].values()], 95))
            ax.plot([3, 4, 5], ys, color=col, lw=2, marker="o", ms=5, mec="white", mew=1, label=f"{lab}, trained", zorder=3)
            ax.plot([4.6, 5.25], [nul, nul], color=col, lw=1.4, ls=(0, (2, 1.5)))
            ax.text(5.28, nul, "null p95", fontsize=6.5, color=T2, va="center")
            print(f"  {p:14s} {n:12s} {ys[0]:.3f}/{ys[1]:.3f}/{ys[2]:.3f}  null p95 {nul:.3f}")
        ax.set_xticks([3, 4, 5]); ax.set_xticklabels(["layer 3", "layer 4", "layer 5"]); ax.set_xlim(2.8, 5.9); ax.set_ylim(0, 1.05)
        ax.set_title(TITLE[p], fontsize=8.5, color=T1, loc="left")
    axs[0].set_ylabel(r"linear-probe $R^2$ (held-out)")
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=2, fontsize=7.5, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.9)); save(fig, "fig_operator_depth")


if __name__ == "__main__":
    print(f"== PhysSAE v3 figures -> {OUT} ==")
    for fn in (pitfalls, null_calibration, operator_depth, galleries, interventions, failed):
        try:
            fn()
        except Exception:
            print(f"  !! {fn.__name__} failed:"); traceback.print_exc()
    pages.close()
    print(f"== done: {OUT}/all_figures.pdf ==")
