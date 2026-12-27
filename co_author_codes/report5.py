"""Phase 5 report (development round; exploratory)."""
import glob
import numpy as np
from phase5 import *

nm = lambda v: float(np.nanmean(v)) if len(v) else float("nan")
SH = dict(heat="heat", burgers="burgers", allen_cahn="allen-cahn", conv_easy="conv-easy", conv_hard="conv-hard",
          schrodinger="schrod", kdv="kdv", fisher="fisher", burgers_sharp="burg-sharp")


def f(v, d=3):
    return "  nan" if v is None or not np.isfinite(v) else f"{v:.{d}f}"


def main():
    print("\n" + "=" * 100)
    print(f"PHYSAE PHASE 5 REPORT (DEVELOPMENT ROUND, EXPLORATORY)  quick={QUICK} device={DEV}")
    print("=" * 100)

    print("\n[A+B] Linear probes across depth. depth gain = R2(h5)-R2(h3). '>' = trained beats null p95.")
    print("  pde        concept              | trained h3   h5  | gain trained  null p95  | h5 trained null p95 | SAE l1_512 |r| tr/p95")
    dgain = {"pass": 0, "tot": 0}; h5p = {"pass": 0, "tot": 0}; tp = {"pass": 0, "tot": 0}
    for p in ALL9:
        pth = os.path.join(R5, f"ab_{p}.json")
        if not os.path.exists(pth):
            continue
        E = jload(pth)
        D = jload(os.path.join(R5, f"d_{p}.json")) if os.path.exists(os.path.join(R5, f"d_{p}.json")) else None
        for n in E["concepts"]:
            tr3 = nm([E["trained"][s]["h3"][n] for s in E["trained"]]); tr5 = nm([E["trained"][s]["h5"][n] for s in E["trained"]])
            ng = [v["h5"][n] - v["h3"][n] for v in E["nulls"].values()]
            n5 = [v["h5"][n] for v in E["nulls"].values()]
            g95, h95 = np.percentile(ng, 95), np.percentile(n5, 95)
            okg, ok5 = (tr5 - tr3) > g95, tr5 > h95
            dgain["pass"] += okg; dgain["tot"] += 1; h5p["pass"] += ok5; h5p["tot"] += 1
            if n.startswith("T_"):
                tp["pass"] += ok5; tp["tot"] += 1
            sae = "      -"
            if D:
                V = D["variants"]["l1_512"]
                key = n if n in D["concepts"] else None
                if key:
                    a = nm([r[key] for r in V["trained"]]); b = np.percentile([v[key] for v in V["nulls"].values()], 95)
                    sae = f"{f(a)}/{f(b)}{'>' if a > b else ' '}"
            print(f"  {SH[p]:10s} {n:20s} | {f(tr3)} {f(tr5)} | {tr5 - tr3:+.3f}{'>' if okg else ' '}     {g95:+.3f}  | "
                  f"{f(tr5)} {f(h95)}{'>' if ok5 else ' '}    | {sae}")
    print(f"  TALLY: depth gain beats null {dgain['pass']}/{dgain['tot']} | h5 probe beats null {h5p['pass']}/{h5p['tot']}"
          f" | operator-term concepts beat null {tp['pass']}/{tp['tot']}")

    tab, winner, hbest = d_scores()
    print("\n[D] SAE variants on dev PDEs (rule fixed in phase5.py header)")
    print("  variant        FVU     score (concepts beating own null)   cross-seed top-atom corr  eligible")
    for vn, r in tab.items():
        print(f"  {vn:13s} {f(r['fvu'],4)}   {f(r['score'])} ({r['hits']}/{r['tot']})                     {f(r['cons'])}"
              f"                  {'yes' if r['fvu'] <= 0.05 else 'NO'}")
    print(f"  WINNER by rule: {winner}   | h-only variant used in C: {hbest}")
    print("  per dev PDE (concepts beating own null):")
    for p in DEVSET:
        pth = os.path.join(R5, f"d_{p}.json")
        if not os.path.exists(pth):
            continue
        Dp = jload(pth); cells = []
        for vn in VARS5:
            V = Dp["variants"][vn]
            h = sum(np.mean([r[n] for r in V["trained"]]) > np.percentile([v[n] for v in V["nulls"].values()], 95)
                    for n in Dp["concepts"])
            cells.append(f"{vn}={h}/{len(Dp['concepts'])}")
        print(f"    {SH[p]:10s} " + "  ".join(cells))

    print("\n[C] Term attribution: spec = log10(change in aligned term / mean change in other terms); top vs effect-matched ctrl")
    print("  pde        setting          | spec top  ctrl   diff (+-sd seeds) | terms top>ctrl | rms top/ctrl")
    for p in TERMPDES:
        runs = [jload(x) for x in sorted(glob.glob(os.path.join(R5, f"c_{p}_s*.json")))]
        if not runs:
            continue
        for st in runs[0]["res"]:
            g = lambda k: [nm([v[k] for v in R["res"][st].values()]) for R in runs]
            diff = [a - b for a, b in zip(g("spec_top"), g("spec_ctrl"))]
            terms = list(runs[0]["res"][st])
            npos = sum(nm([R["res"][st][n]["spec_top"] - R["res"][st][n]["spec_ctrl"] for R in runs if n in R["res"][st]]) > 0
                       for n in terms)
            print(f"  {SH[p]:10s} {st:16s} | {nm(g('spec_top')):+.2f}  {nm(g('spec_ctrl')):+.2f}  {nm(diff):+.2f} (+-{np.nanstd(diff):.2f}) |"
                  f" {npos}/{len(terms)}            | {nm(g('rms_ratio')):.2f}")
    print("\n[C2] per term, l1_512 layer 5 (mean over seeds): which term changes when the aligned atom is removed")
    for p in TERMPDES:
        runs = [jload(x) for x in sorted(glob.glob(os.path.join(R5, f"c_{p}_s*.json")))]
        for n in (runs[0]["res"].get("l1_512_L5", {}) if runs else {}):
            v = [R["res"]["l1_512_L5"][n] for R in runs if n in R["res"]["l1_512_L5"]]
            ch = {k: nm([x["changes_top"][k] for x in v]) for k in v[0]["changes_top"]}
            chs = "  ".join(f"{k}={c:.2e}" for k, c in ch.items())
            print(f"  {SH[p]:10s} {n:14s} |r|={f(nm([x['absr'] for x in v]),2)} diff={nm([x['spec_top']-x['spec_ctrl'] for x in v]):+.2f}"
                  f" frac ctrl below={f(nm([x['frac_ctrl_below'] for x in v]),2)} | rel. change: {chs}")
    print("=" * 100)


if __name__ == "__main__":
    main()
