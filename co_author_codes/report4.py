"""Phase 4 report: pre-registered predictions scored automatically, then exploratory tables."""
import glob
import numpy as np
from phase4 import *   # also applies the PDE patches

nm = lambda v: float(np.nanmean(v)) if len(v) else float("nan")


def f(v, d=3):
    return "  nan" if v is None or not np.isfinite(v) else f"{v:.{d}f}"


def main():
    print("\n" + "=" * 100)
    print(f"PHYSAE PHASE 4 REPORT (PRE-REGISTERED CONFIRMATION)  quick={QUICK} device={DEV}")
    print("=" * 100)
    status, L2 = {}, {}
    print("\n[A] New PINNs (3 seeds)")
    for p in NEW:
        rs = [jload(x) for x in sorted(glob.glob(os.path.join(R4, f"pinn_{p}_s*.json")))]
        if not rs:
            continue
        L2[p] = nm([r["l2"] for r in rs])
        status[p] = "well-trained" if L2[p] < WELL else ("failed" if L2[p] > FAILED else "intermediate")
        print(f"  {p:14s} L2 {f(L2[p])} [{'/'.join(f(r['l2']) for r in rs)}]  resid {nm([r['res_loss'] for r in rs]):.1e}  -> {status[p]}")

    C, E6 = {}, {}
    for p in NEW:
        pth = os.path.join(R4, f"conf_{p}.json")
        if os.path.exists(pth):
            C[p] = jload(pth)
        E6[p] = [jload(x) for x in sorted(glob.glob(os.path.join(R4, f"e6_{p}_s*.json")))]

    def probe(p, n, L):
        return nm([C[p]["trained"][s][f"probe_h{L}"][n] for s in C[p]["trained"]])

    def nullp95(p, n, key="probe"):
        v = [x[key][n] for x in C[p]["nulls"].values() if n in x[key]]
        return float(np.percentile(v, 95)) if v else float("nan")

    rows = []
    def add(pid, p, verdict, detail):
        rows.append((pid, p, verdict, detail))

    for p in NEW:
        if p not in C:
            continue
        g = GRAD[p]; st = status.get(p)
        if st == "well-trained":
            a, b = probe(p, g, 5), probe(p, "curvature", 5)
            na, nb = nullp95(p, g), nullp95(p, "curvature")
            add("P1", p, "PASS" if (a > na and b > nb) else "FAIL", f"GRAD {f(a)} vs p95 {f(na)}; CURV {f(b)} vs p95 {f(nb)}")
            h3, h4, h5 = probe(p, g, 3), probe(p, g, 4), probe(p, g, 5)
            add("P2", p, "PASS" if h3 < h4 < h5 else "FAIL", f"GRAD probe h3/h4/h5 = {f(h3)}/{f(h4)}/{f(h5)}")
            r2a = nm([run["absr"][g] ** 2 for s in C[p]["trained"] for run in C[p]["trained"][s]["sae"]])
            add("P3", p, "PASS" if h5 - r2a >= 0.10 else "FAIL", f"probe {f(h5)} - atom r^2 {f(r2a)} = {h5 - r2a:+.3f} (need >= 0.10)")
            diffs = [R["res"][st_][n]["lr_top"] - R["res"][st_][n]["lr_ctrl"]
                     for R in E6[p] for st_ in ("l1_L4", "l1_L5") for n in (g, "curvature") if n in R["res"][st_]]
            add("P4", p, "PASS" if diffs and nm(diffs) > 0 else "FAIL",
                f"mean log10 diff {nm(diffs):+.3f} (= {10 ** nm(diffs):.2f}x) over {len(diffs)} cases; "
                f"{sum(d > 0 for d in diffs)}/{len(diffs)} positive")
            if p in SIGNED:
                n = SIGNED[p]
                tg = nm([run["bil"][n] for s in C[p]["trained"] for run in C[p]["trained"][s]["sae"] if n in run["bil"]])
                nb_ = nullp95(p, n, "bil")
                add("P5", p, "PASS" if tg <= nb_ else "FAIL", f"two-atom gain {tg:+.3f} vs null p95 {nb_:+.3f} (predicted: not above)")
        elif st == "failed":
            a = probe(p, g, 5)
            add("P6", p, "PASS" if a < 0.5 else "FAIL", f"failed PINN GRAD probe {f(a)} (predicted < 0.50)")
        else:
            add("--", p, "N/A ", f"status {st}: no predictions apply")

    print("\n[B] PRE-REGISTERED PREDICTIONS")
    for pid, p, v, d in rows:
        print(f"  {pid} {p:14s} {v:5s} | {d}")
    tot = [r for r in rows if r[2] in ("PASS", "FAIL")]
    print(f"  SCORE: {sum(r[2] == 'PASS' for r in tot)}/{len(tot)} predictions confirmed")

    print("\n[C] EXPLORATORY: per concept, trained vs 23-net null (SAE: mean over 3x3 seeds; probe: 3 seeds)")
    print("  pde            concept        | SAE |r| trained null p95 | probe h5 trained null p95 | probe h3/h4 | 2-atom gain trained/null p95")
    for p in NEW:
        if p not in C:
            continue
        for n in P2.PANEL[p] + P2.COORDS:
            sr = nm([run["absr"][n] for s in C[p]["trained"] for run in C[p]["trained"][s]["sae"]])
            bg = [run["bil"][n] for s in C[p]["trained"] for run in C[p]["trained"][s]["sae"] if n in run["bil"]]
            bil = f"{nm(bg):+.3f}/{nullp95(p, n, 'bil'):+.3f}" if bg else "   -"
            print(f"  {p:14s} {n:14s} | {f(sr)}  {f(nullp95(p, n, 'absr'))}  {'>' if sr > nullp95(p, n, 'absr') else ' '}      | "
                  f"{f(probe(p, n, 5))}  {f(nullp95(p, n))}  {'>' if probe(p, n, 5) > nullp95(p, n) else ' '}       | "
                  f"{f(probe(p, n, 3))}/{f(probe(p, n, 4))} | {bil}")

    print("\n[D] EXPLORATORY: residual damage vs output-effect-matched controls (log10 diff, mean over seeds)")
    for p in NEW:
        if not E6.get(p):
            continue
        for st_ in ("l1_L4", "l1_L5", "topk8_L4", "topk8_L5"):
            cells = []
            for n in P2.PANEL[p]:
                v = [R["res"][st_][n]["lr_top"] - R["res"][st_][n]["lr_ctrl"] for R in E6[p] if n in R["res"][st_]]
                cells.append(f"{n[:10]}={nm(v):+.2f}")
            rr = nm([nm([v["rms_top"] for v in R["res"][st_].values()]) / nm([v["rms_ctrl"] for v in R["res"][st_].values()]) for R in E6[p]])
            print(f"  {p:14s} {st_:9s} rms top/ctrl={rr:4.2f} | " + "  ".join(cells))
    print("=" * 100)


if __name__ == "__main__":
    main()
