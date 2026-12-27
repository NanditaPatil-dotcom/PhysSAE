"""Phase 6 report: pre-registered predictions Q1-Q5 scored automatically, then exploratory tables."""
import glob
import numpy as np
from phase6 import *

nm = lambda v: float(np.nanmean(v)) if len(v) else float("nan")


def f(v, d=3):
    return "  nan" if v is None or not np.isfinite(v) else f"{v:.{d}f}"


def main():
    print("\n" + "=" * 100)
    print(f"PHYSAE PHASE 6 REPORT (PRE-REGISTERED CONFIRMATION OF OPERATOR-TERM CLAIM)  quick={QUICK} device={DEV}")
    print(f"MARGIN={MARGIN} on probe R2; well-trained threshold L2<{WELL}")
    print("=" * 100)
    status = {}
    print("\n[A] New PINNs (3 seeds)")
    for p in NEW6:
        rs = [jload(x) for x in sorted(glob.glob(os.path.join(R6, f"pinn_{p}_s*.json")))]
        if rs:
            l2 = nm([r["l2"] for r in rs])
            status[p] = "well-trained" if l2 < WELL else "not well-trained"
            print(f"  {p:14s} L2 {f(l2)} [{'/'.join(f(r['l2']) for r in rs)}]  resid {nm([r['res_loss'] for r in rs]):.1e} -> {status[p]}")
    C = {p: jload(os.path.join(R6, f"conf_{p}.json")) for p in NEW6 if os.path.exists(os.path.join(R6, f"conf_{p}.json"))}
    good = [p for p in NEW6 if status.get(p) == "well-trained" and p in C]

    def tr_probe(p, n, L):
        return nm([C[p]["trained"][s]["probe"][f"h{L}"][n] for s in C[p]["trained"]])

    def null_p95(p, fn):
        return float(np.percentile([fn(v) for v in C[p]["nulls"].values()], 95))

    rows = {q: [] for q in ("Q1", "Q2", "Q3", "Q4", "Q5")}
    for p in good:
        for n in TERMS6[p]:
            a, b = tr_probe(p, n, 5), null_p95(p, lambda v: v["probe"]["h5"][n])
            rows["Q1"].append((p, n, a >= b + MARGIN, f"probe h5 {f(a)} vs null p95 {f(b)} (+{MARGIN} needed)"))
            g, gb = tr_probe(p, n, 5) - tr_probe(p, n, 3), null_p95(p, lambda v: v["probe"]["h5"][n] - v["probe"]["h3"][n])
            rows["Q2"].append((p, n, g >= gb + MARGIN, f"gain h3->h5 {g:+.3f} vs null p95 {gb:+.3f} (+{MARGIN} needed)"))
            s = nm([r[n] for st in C[p]["trained"].values() for r in st["sae"]]); sb = null_p95(p, lambda v: v["sae"][n])
            rows["Q3"].append((p, n, s > sb, f"SAE |r| {f(s)} vs null p95 {f(sb)}"))
        a1, b1 = tr_probe(p, "gradient", 5), null_p95(p, lambda v: v["probe"]["h5"]["gradient"])
        a2, b2 = tr_probe(p, "curvature", 5), null_p95(p, lambda v: v["probe"]["h5"]["curvature"])
        rows["Q4"].append((p, "|u_x|,|u_xx|", a1 >= b1 + MARGIN and a2 >= b2 + MARGIN,
                           f"grad {f(a1)} vs {f(b1)}; curv {f(a2)} vs {f(b2)} (+{MARGIN} needed)"))
        a3, b3 = tr_probe(p, "amplitude", 5), null_p95(p, lambda v: v["probe"]["h5"]["amplitude"])
        rows["Q5"].append((p, "amplitude", not (a3 >= b3 + MARGIN), f"amp {f(a3)} vs null p95 {f(b3)} (predicted: NOT >= +{MARGIN})"))

    print("\n[B] PRE-REGISTERED PREDICTIONS (each claim holds if >= 2/3 of its items pass)")
    verdicts = []
    for q, items in rows.items():
        for p, n, ok, d in items:
            print(f"  {q} {p:14s} {n:13s} {'PASS' if ok else 'FAIL'} | {d}")
        if items:
            k = sum(i[2] for i in items); holds = k >= (2 / 3) * len(items)
            verdicts.append((q, holds))
            print(f"  {q} => {k}/{len(items)} items pass -> claim {'HOLDS' if holds else 'DOES NOT HOLD'}\n")
    if not good:
        print("  no well-trained PDEs: no predictions apply")
    print(f"  SUMMARY: {sum(v for _, v in verdicts)}/{len(verdicts)} pre-registered claims hold")

    print("\n[C] EXPLORATORY: per concept (probe R2 h3/h4/h5 trained | null p95 at h5 | cubic poly(x,t,u_hat) probe | SAE |r| trained/null p95)")
    for p in NEW6:
        if p not in C:
            continue
        for n in C[p]["concepts"]:
            poly = nm([C[p]["trained"][s]["poly"][n] for s in C[p]["trained"]])
            s = nm([r[n] for st in C[p]["trained"].values() for r in st["sae"]])
            print(f"  {p:14s} {n:12s} | {f(tr_probe(p, n, 3))}/{f(tr_probe(p, n, 4))}/{f(tr_probe(p, n, 5))} | "
                  f"{f(null_p95(p, lambda v: v['probe']['h5'][n]))} | poly {f(poly)} | SAE {f(s)}/{f(null_p95(p, lambda v: v['sae'][n]))}")
    print("=" * 100)


if __name__ == "__main__":
    main()
