"""Phase 3 report."""
import glob
import numpy as np
from common import *
import phase2 as P2
from phase3 import R3

nm = lambda v: float(np.nanmean(v)) if len(v) else float("nan")
S = dict(heat="heat", burgers="burgers", allen_cahn="allen-cahn", conv_easy="conv-easy", conv_hard="conv-hard",
         schrodinger="schrod")


def f(v, d=3):
    return "  nan" if v is None or not np.isfinite(v) else f"{v:.{d}f}"


def verdict(tr, nulls):
    if not np.isfinite(tr) or not nulls:
        return "  -  "
    p95 = np.percentile(nulls, 95)
    return "PASS " if tr > p95 else "fail "


def main():
    print("\n" + "=" * 100)
    print(f"PHYSAE PHASE 3 REPORT  quick={QUICK} device={DEV}")
    print("=" * 100)
    tally = {"sae": [0, 0], "probe": [0, 0], "bil": [0, 0]}
    print("\n[5] Trained PINN vs NULL DISTRIBUTION (20 nets: 5 untrained + 15 other-PDE PINNs). PASS = trained > null p95")
    print("  pde        concept              | SAE top|r|: trained  null mean/p95  verdict | probe R2 h5: trained  null mean/p95  verdict"
          " | probe R2 h3/h4")
    for p in PDES:
        pth = os.path.join(R3, f"e5_{p}.json")
        if not os.path.exists(pth):
            continue
        E = jload(pth)
        R2 = [jload(x) for x in sorted(glob.glob(os.path.join(P2.R2DIR, f"{p}_s*.json")))]
        for n in P2.PANEL[p] + P2.COORDS:
            tr_r = nm([r["top"][n]["absr"] for R in R2 for r in R["e1"]["l1"]["runs"]])
            nl_r = [v["absr"][n] for v in E["nulls"].values()]
            tr_p = nm([E["trained"][s]["probe_h5"][n] for s in E["trained"]])
            nl_p = [v["probe"][n] for v in E["nulls"].values()]
            v1, v2 = verdict(tr_r, nl_r), verdict(tr_p, nl_p)
            if n not in P2.COORDS:
                tally["sae"][0] += v1.startswith("PASS"); tally["sae"][1] += 1
                tally["probe"][0] += v2.startswith("PASS"); tally["probe"][1] += 1
            print(f"  {S[p]:10s} {n:20s} | {f(tr_r)}  {f(nm(nl_r))}/{f(np.percentile(nl_r, 95))}  {v1} | "
                  f"{f(tr_p)}  {f(nm(nl_p))}/{f(np.percentile(nl_p, 95))}  {v2} | "
                  f"{f(nm([E['trained'][s]['probe_h3'][n] for s in E['trained']]))}/{f(nm([E['trained'][s]['probe_h4'][n] for s in E['trained']]))}")
    print(f"  TALLY (non-coordinate concepts): SAE alignment PASS {tally['sae'][0]}/{tally['sae'][1]} | "
          f"probe PASS {tally['probe'][0]}/{tally['probe'][1]}")

    print("\n[5c] Bilateral held-out gain (opposite partner - random partner), L1 SAE: trained vs null")
    print("  pde        concept          trained gain | null mean / p95 | verdict")
    for p in PDES:
        pth = os.path.join(R3, f"e5_{p}.json")
        if not os.path.exists(pth):
            continue
        E = jload(pth)
        R2 = [jload(x) for x in sorted(glob.glob(os.path.join(P2.R2DIR, f"{p}_s*.json")))]
        for n in P2.PANEL[p]:
            tg = [B[n]["opp"] - B[n]["rand"] for R in R2 for B in R["e4"]["l1"] if n in B]
            ng = [v["bil"][n] for v in E["nulls"].values() if n in v["bil"]]
            if not tg:
                continue
            v = verdict(nm(tg), ng)
            tally["bil"][0] += v.startswith("PASS"); tally["bil"][1] += 1
            print(f"  {S[p]:10s} {n:16s}   {nm(tg):+.3f}     | {nm(ng):+.3f} / {np.percentile(ng, 95):+.3f} | {v}")
    print(f"  TALLY: bilateral PASS {tally['bil'][0]}/{tally['bil'][1]}")

    print("\n[6] Residual damage, controls matched on OUTPUT effect size (log10 resid ratio; 3 PINN seeds)")
    print("  pde        setting   | rms|du| top/ctrl | log10res top  ctrl  diff (+-sd seeds) | concepts top>ctrl | mean frac ctrl below top")
    for p in PDES:
        runs = [jload(x) for x in sorted(glob.glob(os.path.join(R3, f"e6_{p}_s*.json")))]
        if not runs:
            continue
        for st in ["l1_L4", "l1_L5", "topk8_L4", "topk8_L5"]:
            g = lambda k: [nm([v[k] for v in R["res"][st].values()]) for R in runs]
            diff = [a - b for a, b in zip(g("lr_top"), g("lr_ctrl"))]
            conc = [n for n in P2.PANEL[p] if all(n in R["res"][st] for R in runs)]
            npos = sum(nm([R["res"][st][n]["lr_top"] - R["res"][st][n]["lr_ctrl"] for R in runs]) > 0 for n in conc)
            print(f"  {S[p]:10s} {st:9s} | {nm(g('rms_top')):.2e}/{nm(g('rms_ctrl')):.2e} | {nm(g('lr_top')):+6.2f} "
                  f"{nm(g('lr_ctrl')):+6.2f}  {nm(diff):+.2f} (+-{np.nanstd(diff):.2f}) | {npos}/{len(conc)}"
                  f"               | {f(nm(g('frac_ctrl_below')),2)}")

    print("\n[6b] Per concept, l1 layer 4 (3 PINN seeds): diff = log10res(top) - log10res(effect-matched ctrl)")
    for p in PDES:
        runs = [jload(x) for x in sorted(glob.glob(os.path.join(R3, f"e6_{p}_s*.json")))]
        for n in P2.PANEL[p]:
            v = [R["res"]["l1_L4"][n] for R in runs if n in R["res"]["l1_L4"]]
            if v:
                ps_ = ", ".join("%+.2f" % (x["lr_top"] - x["lr_ctrl"]) for x in v)
                print(f"  {S[p]:10s} {n:20s} |r|={f(nm([x['absr'] for x in v]),2)}  diff={nm([x['lr_top']-x['lr_ctrl'] for x in v]):+.2f}"
                      f"  per-seed [{ps_}]  frac ctrl below={f(nm([x['frac_ctrl_below'] for x in v]),2)}")
    print("=" * 100)


if __name__ == "__main__":
    main()
