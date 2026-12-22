"""Run the analysis. Writes results/results.csv, results/balance.csv, results/run.log.

    python estimate.py

Needs the MyGoodness export in data/ (see README). Takes about two minutes on
2.5M decisions. If you only want the figures, skip this -- the outputs are
committed and figures.py reads them directly.
"""
from __future__ import annotations

import pathlib
import time

import numpy as np
import pandas as pd

import frame
from estimands import (loyalty_block, location_sensitivity,
                       stakes_block, swap_block)

OUT = pathlib.Path(__file__).parent / "results"


def main():
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    lines = []

    def log(msg=""):
        print(msg, flush=True)
        lines.append(str(msg))

    log(f"MyGoodness level-swap analysis  {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"pandas {pd.__version__}  numpy {np.__version__}")
    log("--- frame ---")
    w = frame.build(log=log)

    rows, bals = [], []
    for dim in frame.DIMS:
        log(f"--- {dim}: balance check, then the sum-to-zero swap ---")
        r, b = swap_block(w, dim, log=log)
        rows += r
        bals += b

    log("--- loyalty: which target, worse option held at 1 life ---")
    rows += loyalty_block(w, log=log)

    log("--- the lives numbers themselves ---")
    rows += stakes_block(w, log=log)

    log("--- location sensitivity (diagnostic, not for the figure) ---")
    rows += location_sensitivity(w, log=log)

    res = pd.DataFrame(rows)
    res["time_ns"] = (res.time_lo <= 0) & (0 <= res.time_hi)
    res["eff_ns"] = (res.eff_lo <= 0) & (0 <= res.eff_hi)
    res["base_rate"] = float(w.y_efficient.mean())
    res["median_rt_s"] = float(w.decision_latency_s.median())
    res["n_trials_frame"] = len(w)
    res["n_visitors_frame"] = int(w.visitorId.nunique())

    res.to_csv(OUT / "results.csv", index=False)
    pd.DataFrame(bals).to_csv(OUT / "balance.csv", index=False)
    log(f"wrote results.csv ({len(res)} rows), balance.csv ({len(bals)} rows)")

    # ---- does hesitation track error? -------------------------------------
    head = res[res.block.isin(["swap", "loyalty", "stakes"])]
    log("")
    log("time vs efficiency, per attribute. Levels within an attribute are centred")
    log("to sum to zero, so they are NOT independent -- in a two-level attribute each")
    log("is the other's mirror. A pooled correlation over all levels would be inflated")
    log("by that mirroring, so the per-attribute statement is the reportable one:")
    for dim, g in head.groupby("dim"):
        if len(g) < 2:
            continue
        r = np.corrcoef(g.time_pct, g.eff_pp)[0, 1]
        same = int((np.sign(g.time_pct) == -np.sign(g.eff_pp)).sum())
        log(f"    {dim:9s} {len(g)} levels, r = {r:+.3f}; "
            f"{same}/{len(g)} slower AND less efficient (or faster and more)")
    log(f"(pooled over all {len(head)}, inflated, do not report: "
        f"r = {np.corrcoef(head.time_pct, head.eff_pp)[0, 1]:+.3f})")

    log(f"{int((~head.time_ns & ~head.eff_ns).sum())} of {len(head)} estimates "
        "move both outcomes detectably")
    bad = [b for b in bals if b["flag"]]
    log(f"{len(bad)} of {len(bals)} level pairs fail the balance check"
        + (": " + ", ".join(f"{b['dim']} {b['pair']}" for b in bad) if bad else ""))
    log(f"wall time {time.time() - t0:.1f}s")

    (OUT / "run.log").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
