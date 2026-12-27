"""Phase 2 report: compact text tables."""
import glob
import numpy as np
from common import *
from phase2 import R2DIR, VARIANTS, LAYERS, PANEL, COORDS

nm = lambda v: float(np.nanmean(v)) if len(v) else float("nan")
sdv = lambda v: float(np.nanstd(v)) if len(v) else float("nan")
S = dict(heat="heat", burgers="burgers", allen_cahn="allen-cahn", conv_easy="conv-easy", conv_hard="conv-hard",
         schrodinger="schrod")


def f(v, d=3):
    return "  nan" if v is None or not np.isfinite(v) else f"{v:.{d}f}"


def load(pde):
    return [jload(p) for p in sorted(glob.glob(os.path.join(R2DIR, f"{pde}_s*.json")))]


def main():
    allr = {p: load(p) for p in PDES}
    print("\n" + "=" * 100)
    print(f"PHYSAE PHASE 2 REPORT  quick={QUICK} device={DEV}  sae_epochs={CFG['sae_epochs']}")
    print("=" * 100)

    # ---------------- primary variant rule (declared before results): smallest TopK k with mean FVU <= 0.02
    fv = {vn: nm([r["fvu"] for p in PDES for R in allr[p] for r in R["e1"][vn]["runs"]]) for vn in VARIANTS}
    prim = next((vn for vn in ["topk8", "topk16", "topk32"] if fv[vn] <= 0.02), "topk32")
    print(f"\n[P] Primary-variant rule: smallest TopK k with mean FVU <= 0.02  ->  {prim}   "
          f"(FVU: " + ", ".join(f"{k}={f(v,4)}" for k, v in fv.items()) + ")")

    print("\n[1] SAE regime at layer 5 (mean over PDEs x 3 PINN x 3 SAE seeds)")
    print("  variant   L0     FVU    dead | top1|r| conc  partial_r | coord|r| x / t | dec_cos(null.255) act_match top_atom_corr")
    for vn in VARIANTS:
        rr = [r for p in PDES for R in allr[p] for r in R["e1"][vn]["runs"]]
        cons = [R["e1"][vn]["cons"] for p in PDES for R in allr[p]]
        cr = [v["absr"] for r in rr for n, v in r["top"].items() if n not in COORDS]
        pr = [abs(v["pr"]) for r in rr for n, v in r["top"].items() if n not in COORDS]
        print(f"  {vn:8s} {nm([r['L0'] for r in rr]):5.1f}  {f(nm([r['fvu'] for r in rr]),4)}  {nm([r['dead'] for r in rr]):5.1f} | "
              f"{f(nm(cr))}        {f(nm(pr))}  | {f(nm([r['top']['x']['absr'] for r in rr]))} / {f(nm([r['top']['t']['absr'] for r in rr]))} | "
              f"{f(nm([c['dec_cos'] for c in cons]))}            {f(nm([c['act_match'] for c in cons]))}     "
              f"{f(nm([np.mean(list(c['top_atom_corr'].values())) for c in cons]))}")

    for vn in dict.fromkeys(["l1", prim]):
        print(f"\n[2] Alignment vs NULLS ({vn}, layer 5). trained = mean over 3x3 seeds; nulls = PINN seed 0 SAE seed 0")
        print("  pde        concept              trained |r| (sd)  partial_r | untrained  cross-PDE max (which)  | margin vs best null")
        for p in PDES:
            if not allr[p] or "e2" not in next((R for R in allr[p] if R["pinn_seed"] == 0), {}):
                continue
            e2 = next(R for R in allr[p] if R["pinn_seed"] == 0)["e2"]
            for n in PANEL[p] + COORDS:
                tr = [r["top"][n]["absr"] for R in allr[p] for r in R["e1"][vn]["runs"]]
                prr = [r["top"][n].get("pr", np.nan) for R in allr[p] for r in R["e1"][vn]["runs"]]
                un = e2["untrained"][vn][n]
                cross = {q: e2[q][vn][n] for q in e2 if q != "untrained"}
                qb = max(cross, key=cross.get)
                best = max(un, cross[qb])
                print(f"  {S[p]:10s} {n:20s} {f(nm(tr))} ({f(sdv(tr),2)})   {f(nm(prr),2):>6s}  | {f(un)}      "
                      f"{f(cross[qb])} ({S[qb]:9s})   | {nm(tr) - best:+.3f}")

    print("\n[3] Interventions propagated through remaining layers (SAE seed 0; mean over PDEs, concepts, 3 PINN seeds)")
    print("  variant L | corr(|du|,z) | ESF_du top/ctrl/PCA      | adv=ctrl-top | log10 resid ratio top/ctrl/PCA | SC top/ctrl | ESF alpha-spread")
    for vn in dict.fromkeys(["l1", prim]):
        for L in LAYERS:
            d = [v for p in PDES for R in allr[p] for v in R["e3"][vn][str(L)].values()]
            g = lambda k: (nm([np.log10(max(v.get(k, np.nan), 1e-12)) for v in d]) if "ratio" in k
                           else nm([v.get(k, np.nan) for v in d]))
            print(f"  {vn:7s} {L} |   {f(g('corr_du_z'))}     | {f(g('esf_du'))} / {f(g('c_esf_du'))} / {f(g('p_esf_du'))}  | "
                  f"{g('c_esf_du') - g('esf_du'):+.3f}       | {g('res_ratio'):+7.2f} / {g('c_res_ratio'):+7.2f} / {g('p_res_ratio'):+7.2f} | "
                  f"{f(g('sc'),2)} / {f(g('c_sc'),2)}  | {f(g('esf_alpha_spread'))}")

    for L in ["4", "5"]:
        print(f"\n[3b] Per PDE, {prim}, layer {L}: mean over concepts; +-sd over PINN seeds")
        print("  pde        ESF top   ESF ctrl  ESF PCA | adv(ctrl-top)    | log10 resid top/ctrl | SC top / ctrl | n concepts adv>0")
        for p in PDES:
            if not allr[p]:
                continue
            per_seed = lambda k: [nm([(np.log10(max(v.get(k, np.nan), 1e-12)) if "ratio" in k else v.get(k, np.nan))
                                      for v in R["e3"][prim][L].values()]) for R in allr[p]]
            adv = [c - t for c, t in zip(per_seed("c_esf_du"), per_seed("esf_du"))]
            npos = sum(nm([R["e3"][prim][L][n].get("c_esf_du", np.nan) - R["e3"][prim][L][n]["esf_du"] for R in allr[p]]) > 0
                       for n in PANEL[p])
            print(f"  {S[p]:10s} {f(nm(per_seed('esf_du')))}     {f(nm(per_seed('c_esf_du')))}     {f(nm(per_seed('p_esf_du')))} | "
                  f"{nm(adv):+.3f} +- {f(sdv(adv))} | {nm(per_seed('res_ratio')):+8.2f} / {nm(per_seed('c_res_ratio')):+8.2f}  | "
                  f"{f(nm(per_seed('sc')),2)} / {f(nm(per_seed('c_sc')),2)}   | {npos}/{len(PANEL[p])}")

    print(f"\n[3c] Per concept, {prim}, layer 4 (mean over 3 PINN seeds)")
    print("  pde        concept              |r|  | ESF top ctrl  | log10res top ctrl | SC top ctrl | corr(du,z)")
    for p in PDES:
        for n in PANEL[p]:
            d = [R["e3"][prim]["4"][n] for R in allr[p]]
            if not d:
                continue
            g = lambda k: (nm([np.log10(max(v.get(k, np.nan), 1e-12)) for v in d]) if "ratio" in k
                           else nm([v.get(k, np.nan) for v in d]))
            print(f"  {S[p]:10s} {n:20s} {f(g('absr'),2)} | {f(g('esf_du'))} {f(g('c_esf_du'))} | {g('res_ratio'):+6.2f} {g('c_res_ratio'):+6.2f} | "
                  f"{f(g('sc'),2)} {f(g('c_sc'),2)}   | {f(g('corr_du_z'),2)}")

    for vn in dict.fromkeys(["l1", prim]):
        print(f"\n[4] Bilateral, held-out R2 (partners chosen on train split), {vn}, mean over 3x3 seeds")
        print("  pde        concept          single | +opposite  +same-sign  +random | gain opp-rand  r(opp)")
        for p in PDES:
            for n in PANEL[p]:
                b = [B[n] for R in allr[p] for B in R["e4"][vn] if n in B]
                if not b:
                    continue
                g = lambda k: nm([x[k] for x in b])
                print(f"  {S[p]:10s} {n:16s} {f(g('single'))} |  {f(g('opp'))}     {f(g('same'))}     {f(g('rand'))} | "
                      f"{g('opp') - g('rand'):+.3f}       {f(g('r_opp'),2)}")
    print("=" * 100)


if __name__ == "__main__":
    main()
