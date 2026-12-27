"""Print everything as compact text tables (paste-back friendly). Reads only results/*.json."""
import glob
import numpy as np
from common import *

R = DIRS["results"]
nm = lambda v: np.nanmean(v) if len(v) else float("nan")
sdv = lambda v: np.nanstd(v) if len(v) else float("nan")
SHORT = dict(heat="heat", burgers="burgers", allen_cahn="allen-cahn", conv_easy="conv-easy",
             conv_hard="conv-hard", schrodinger="schrod")


def f(v, d=3):
    return "  nan" if v is None or not np.isfinite(v) else f"{v:.{d}f}"


def runs(pde):
    return [jload(p) for p in sorted(glob.glob(os.path.join(R, f"sae_{pde}_s*_k*.json")))]


def by_pinn(rs, fn):
    """fn(run)->scalar; average over SAE seeds within PINN seed, return list over PINN seeds."""
    out = []
    for ps in PINN_SEEDS:
        v = [fn(r) for r in rs if r["pinn_seed"] == ps]
        if v:
            out.append(nm(v))
    return out


def main():
    print("\n" + "=" * 100)
    print(f"PHYSAE PHASE 1 REPORT   quick={QUICK}  device={DEV}"
          + (f" ({torch.cuda.get_device_name(0)})" if DEV.type == "cuda" else ""))
    print(f"cfg: adam={CFG['adam_iters']} lbfgs={CFG['lbfgs_iters']} D={CFG['D']} lam={CFG['lam']} "
          f"sae_epochs={CFG['sae_epochs']} perm={CFG['n_perm']}  soliton a={SOL_A} v={SOL_V}")
    print("=" * 100)

    print("\n[A] PINN quality (3 seeds)            paper | resid loss | L-BFGS kept | sec/PINN")
    for p in PDES:
        rs = [jload(x) for x in sorted(glob.glob(os.path.join(R, f"pinn_{p}_s*.json")))]
        if not rs:
            continue
        l2 = [r["l2"] for r in rs]
        print(f"  {SHORT[p]:11s} L2 {f(nm(l2))}+-{f(sdv(l2))} [{'/'.join(f(r['l2'],3) for r in rs)}]"
              f"  {f(PAPER['l2'][p])} | {nm([r['res_loss'] for r in rs]):.1e} | "
              f"{sum(r['lbfgs_used'] for r in rs)}/{len(rs)} | {nm([r['secs'] for r in rs]):.0f}")

    print("\n[B] Main table (mean over concepts; +-sd over PINN seeds; [paper])")
    print("  pde         SAE_ESF            PCA          ICA          SparseDict    PCA/SAE  max|r|         "
          "adv_all(ctrl-top)  adv_local  bilatDR2")
    agg = {}
    for p in PDES:
        rs = runs(p)
        if not rs:
            continue
        cm = lambda key: (lambda r: nm([v[key] for v in r["per"].values()]))
        sae = by_pinn(rs, cm("esf_top"))
        pca = by_pinn(rs, lambda r: nm([v["esf"] for v in r["pca"].values()]))
        ica = by_pinn(rs, lambda r: nm([v["esf"] for v in r["ica"].values()]))
        sdd = by_pinn(rs, lambda r: nm([v["esf"] for v in r["sd"].values()]))
        mr = by_pinn(rs, lambda r: max(v["absr"] for v in r["per"].values()))
        adv = by_pinn(rs, cm("adv"))
        advl = by_pinn(rs, lambda r: nm([v["adv"] for v in r["per"].values() if v["local"]]))
        bil = by_pinn(rs, lambda r: nm([v["r2_pair"] - v["r2_single"] for v in r["per"].values()]))
        agg[p] = dict(sae=nm(sae), pca=nm(pca), sd=nm(sdd))
        print(f"  {SHORT[p]:11s} {f(nm(sae))}+-{f(sdv(sae))}[{f(PAPER['sae'][p])}] "
              f"{f(nm(pca))}[{f(PAPER['pca'][p])}] {f(nm(ica))}[{f(PAPER['ica'][p])}] "
              f"{f(nm(sdd))}[{f(PAPER['sd'][p])}]  {nm(pca)/nm(sae):4.2f}x  "
              f"{f(nm(mr))}[{f(PAPER['maxr'][p])}]  {f(nm(adv)):>7s}+-{f(sdv(adv))}[{f(PAPER['negc'][p])}]"
              f"  {f(nm(advl)):>7s}  {f(nm(bil))}[{f(PAPER['bil'][p])}]")
    print("  note: adv = ESF(ctrl) - ESF(top); POSITIVE = top atom more localised. Paper column is its raw value"
          " (sign convention unknown).")

    print("\n[C] SAE health + consistency (mean over all runs)")
    print("  pde          L0     FVU    MSE/elem  dead | Hung.cos [paper]  median  f>0.7  f>0.9 | null cos  null f>0.7")
    for p in PDES:
        rs = runs(p)
        cs = [jload(x) for x in sorted(glob.glob(os.path.join(R, f"cons_{p}_s*.json")))]
        if not rs:
            continue
        st = lambda k: nm([r["stats"][k] for r in rs])
        print(f"  {SHORT[p]:11s} {st('L0'):5.0f}  {f(st('fvu'))}  {f(st('mse_elem'))}   {st('dead'):4.1f} | "
              f"{f(nm([c['mean'] for c in cs]))} [{f(PAPER['cos'][p])}]   {f(nm([c['median'] for c in cs]))}  "
              f"{f(nm([c['f07'] for c in cs]))}  {f(nm([c['f09'] for c in cs]))} | {f(nm([c['null_mean'] for c in cs]))}"
              f"     {f(nm([c['null_f07'] for c in cs]))}")

    print("\n[D] Per concept (mean over 3 PINN x 3 SAE seeds). L=local concept.")
    print("  pde        concept              L  |r|   pr|xt  r(z,t) permZ | ESFtop ESFctl  adv  | SCtop SCctl |"
          " pca_ESF | DR2pair DR2top+rnd DR2rndpair  sgn")
    for p in PDES:
        rs = runs(p)
        if not rs:
            continue
        for c in rs[0]["per"]:
            g = lambda k: nm([r["per"][c][k] for r in rs])
            loc = rs[0]["per"][c]["local"]
            print(f"  {SHORT[p]:10s} {c:20s} {'L' if loc else ' '} {f(g('absr'),2)} {f(g('partial_r_xt'),2):>6s} "
                  f"{f(g('r_with_t'),2):>6s} {g('perm_z'):5.0f} | {f(g('esf_top'))}  {f(g('esf_ctrl'))} {f(g('adv')):>6s} | "
                  f"{f(g('sc_top'),2)}  {f(g('sc_ctrl'),2)} | {f(nm([r['pca'][c]['esf'] for r in rs]))}   | "
                  f"{f(nm([r['per'][c]['r2_pair']-r['per'][c]['r2_single'] for r in rs])):>6s}  "
                  f"{f(nm([r['per'][c]['r2_top_rand']-r['per'][c]['r2_single'] for r in rs])):>6s}     "
                  f"{f(nm([r['per'][c]['r2_rand_pair']-r['per'][c]['r2_single'] for r in rs])):>6s}   "
                  f"{'Y' if rs[0]['per'][c]['signed'] else 'n'}")

    allp = [v for p in PDES for r in runs(p) for v in r["per"].values()]
    if allp:
        print("\n[E] Sanity checks")
        pc = [v["prop_corr"] for v in allp if np.isfinite(v["prop_corr"])]
        spread = [max(v["esf_alpha"]) - min(v["esf_alpha"]) for v in allp if all(np.isfinite(v["esf_alpha"]))]
        print(f"  corr(|du|, z_k) over all top atoms: min {min(pc):.6f}  (1.0 => ESF of intervention == ESF of activation)")
        print(f"  ESF spread across alpha {CFG['alphas']}: max {max(spread):.2e}  (0 => dose-response is an identity)")
        print(f"  frac top atoms with |r|>0.5: {np.mean([v['absr']>0.5 for v in allp]):.2f}   "
              f"min perm Z: {min(v['perm_z'] for v in allp):.1f}")

    ab = os.path.join(R, "ablations.json")
    if os.path.exists(ab):
        A = jload(ab)
        print("\n[F1] Overcompleteness (seed 0): mean top-1 |r| / MSE per elem / L0")
        for o in A["over"]:
            print(f"  {SHORT[o['pde']]:10s} D={o['D']:3d}  top1={f(o['mean_top1'])}  max={f(o['max_r'])}  "
                  f"mse={f(o['mse'])}  L0={o['L0']:.0f}")
        print("  paper: heat .815/.831/.836 mse .128/.075/.042 | burgers .855/.928/.964 mse .192/.106/.060 | "
              "schrod .817/.836/.869 mse .240/.129/.068")
        print("[F2] Sparsity sweep, burgers seed 0, D=512")
        for o in A["spars"]:
            print(f"  lam={o['lam']:<7g} L0={o['L0']:6.1f}  mse={f(o['mse'])}  top1={f(o['mean_top1'])}")
        print("  paper L0: 259.7 254.8 207.6 149.1 75.4 35.0 | mse .041 .040 .049 .070 .120 .234 | "
              "top1 .916 .918 .941 .964 .935 .916")
    print("=" * 100)


if __name__ == "__main__":
    import torch
    main()
