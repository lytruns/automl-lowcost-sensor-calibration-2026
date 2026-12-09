# -*- coding: utf-8 -*-
"""Complementary analysis: gradient boosting replayed on the board.

Summary of size, time and error, and paired tests against the quadratic model,
the forest of 20 trees and the forest of 300 trees (same procedures as
stats_models.py). Output: results_gb/gb_summary.csv, gb_tests.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

import stats_models as S

HERE = Path(__file__).resolve().parent
GB = HERE / "results_gb"


def main():
    rng = np.random.default_rng(42)
    g = pd.read_csv(GB / "models_predictions.csv")
    base = pd.read_csv(HERE / "results_models" / "models_predictions.csv")
    s = pd.read_csv(GB / "models_summary.csv")
    s["target"] = np.where(s.sensor.str.endswith("_T"), "temp", "umid")
    foot = s.groupby("model", sort=False).agg(bytes=("blob_bytes", "mean"), nodes=("n_parameters", "mean"),
                                              us240=("us_per_inference", "mean"), us80=("us_per_inference_80mhz", "mean"),
                                              maxdiff=("max_abs_diff", "max"))
    mae = s.groupby(["model", "target"], sort=False).MAE_esp32.mean().unstack()
    out = foot.join(mae)
    out.to_csv(GB / "gb_summary.csv", float_format="%.5g")
    pd.set_option("display.width", 220)
    print(out.round(4).to_string())
    print("max |MAE board - MAE sklearn|:", (s.MAE_esp32 - s.MAE_sklearn).abs().max())

    target = dict(S.C.PAIRS)
    rows = []
    for m in dict.fromkeys(g.model):
        for other in ("quadratic", "RF-20-d6", "RF-300"):
            for sensor, _ in S.C.PAIRS:
                a = base[(base.model == other) & (base.sensor == sensor)].sort_values("timestamp")
                b = g[(g.model == m) & (g.sensor == sensor)].sort_values("timestamp")
                assert (a.timestamp.to_numpy() == b.timestamp.to_numpy()).all()
                d = (a.esp32 - a.reference).abs().to_numpy() - (b.esp32 - b.reference).abs().to_numpy()
                stat, pv = S.diebold_mariano(d)
                lo, hi = S.mbb_ci(d, rng)
                row = {"model_a": other, "model_b": m, "sensor": sensor, "dMAE_a_minus_b": d.mean(),
                       "DM_p": pv, "ci90_lo": lo, "ci90_hi": hi}
                for k in S.MARGINS[target[sensor]]:
                    row[f"equiv_within_{k}"] = bool(lo > -k and hi < k)
                rows.append(row)
    t = pd.DataFrame(rows)
    t["DM_p_holm"] = t.groupby(["model_a", "model_b"]).DM_p.transform(lambda q: S.holm(q.to_numpy()))
    t.to_csv(GB / "gb_tests.csv", index=False, float_format="%.4f")
    t["a_better"] = (t.DM_p_holm < 0.05) & (t.dMAE_a_minus_b < 0)
    t["b_better"] = (t.DM_p_holm < 0.05) & (t.dMAE_a_minus_b > 0)
    eq = [c for c in t.columns if c.startswith("equiv_")]
    print(t.groupby(["model_a", "model_b"], sort=False).agg(
        dmin=("dMAE_a_minus_b", "min"), dmax=("dMAE_a_minus_b", "max"), a_better=("a_better", "sum"),
        b_better=("b_better", "sum"), **{c: (c, "sum") for c in eq}).round(3).to_string())
    print(t[(t.DM_p_holm < 0.05)][["model_a", "model_b", "sensor", "dMAE_a_minus_b", "DM_p_holm"]].to_string(index=False))


if __name__ == "__main__":
    main()
