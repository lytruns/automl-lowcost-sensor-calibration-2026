# -*- coding: utf-8 -*-
"""Complementary analyses computed from the measurements already made.

(1) Tail of the error: share of the out-of-fold predictions returned by the
    board whose absolute error exceeds the practical-relevance margin
    (0.5 degC; 2 % RH), and 95th percentile of the absolute error.
(2) Energy per inference, estimated as the inference time measured on our
    board at 240 MHz multiplied by the power of an ESP32 measured by
    Fanariotis et al. (2023, Sensors 23, 1595) at 240 MHz with the radios off:
    about 192 mW during inference (193.8 and 190.3 mW in their two models),
    of which 124 mW is the idle consumption. The share of the energy budget of
    the node (Supplementary Section S9, 47.53 J per 5-min batch) is given for
    eight channels evaluated on every reading (one reading every 3.6 s).
    These are estimates: no current was measured in this study.
(3) Memory and flash-versus-RAM timing from results_extra (host_extra.py).

Output: results_extra/extra_summary.csv
"""
import numpy as np
import pandas as pd

import host_models as H

HERE = H.HERE
OUT = HERE / "results_extra"
MARGIN = {"temp": 0.5, "umid": 2.0}
P_ACTIVE_W, P_IDLE_W = 0.192, 0.124
BATCH_J, EVALS_PER_BATCH = 47.53, 8 * 300 / 3.6
STACK_BYTES = 64                 # dispatcher (32) + prediction routine (32), from -fstack-usage
STATIC_BYTES = {"MLP": 256}      # two buffers of 32 single-precision values


def main():
    p = pd.concat([pd.read_csv(HERE / "results_models" / "models_predictions.csv"),
                   pd.read_csv(HERE / "results_gb" / "models_predictions.csv")])
    p["ae"] = (p.esp32 - p.reference).abs()
    p["out"] = p.ae > p.target.map(MARGIN)
    order = list(dict.fromkeys(p.model))
    tail = p.groupby(["model", "target"]).agg(out=("out", "mean"), p95=("ae", lambda a: np.percentile(a, 95)),
                                              mae=("ae", "mean")).unstack()
    tail.columns = [f"{a}_{b}" for a, b in tail.columns]

    f = pd.concat([pd.read_csv(HERE / "results_models" / "models_footprint.csv"),
                   pd.read_csv(HERE / "results_gb" / "models_footprint.csv")])
    t = f.groupby("model").agg(us240=("us_per_inference", "mean"), family=("family", "first"))
    t["uJ_gross"] = t.us240 * P_ACTIVE_W
    t["uJ_above_idle"] = t.us240 * (P_ACTIVE_W - P_IDLE_W)
    t["ppm_of_node_budget"] = t.uJ_gross * 1e-6 * EVALS_PER_BATCH / BATCH_J * 1e6
    t["ms_per_reading_8ch"] = t.us240 * 8 / 1000

    e = pd.read_csv(OUT / "extra_measurements.csv")
    m = e.groupby("model").agg(bytes=("blob_bytes", "mean"), copied=("copied_to_ram", "mean"),
                               us_flash=("us_flash", "mean"), us_ram=("us_ram", "mean"),
                               us_flash_again=("us_flash_again", "mean"), visited=("visited_nodes", "mean"),
                               macs=("macs", "mean"), maxdiff=("max_abs_diff", "max"))
    m["heap_change"] = (e.heap_before - e.heap_after).abs().groupby(e.model).max()
    both = e[e.copied_to_ram == 1]
    m["ram_over_flash"] = (both.us_ram / both[["us_flash", "us_flash_again"]].mean(axis=1)).groupby(both.model).mean()
    m["ns_per_node"] = 1000 * m.us_flash / m.visited.where(m.visited > 0)

    s = t.join(tail).join(m).reindex(order)
    s["ram_bytes"] = STACK_BYTES + s.family.map(STATIC_BYTES).fillna(0)
    s.to_csv(OUT / "extra_summary.csv", float_format="%.5g")
    pd.set_option("display.width", 250)
    print(s[["us240", "uJ_gross", "uJ_above_idle", "ppm_of_node_budget", "ms_per_reading_8ch"]].round(4).to_string())
    print(s[["out_temp", "out_umid", "p95_temp", "p95_umid"]].round(3).to_string())
    print(s[["bytes", "ram_bytes", "heap_change", "copied", "us_flash", "us_ram", "us_flash_again", "ram_over_flash",
             "visited", "ns_per_node", "macs"]].round(3).to_string())
    print("largest free block (bytes):", e.largest_block.min(), "-", e.largest_block.max())


if __name__ == "__main__":
    main()
