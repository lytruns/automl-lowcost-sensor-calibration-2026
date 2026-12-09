# -*- coding: utf-8 -*-
"""Complementary measurements on the board, added after the main replay.

For every model, sensor-variable pair and block of the blocked cross-validation
the model is fitted, stored in the flash memory of the board and the last 256
records of the test block are sent. The board then reports the free heap before
and after inference and the inference time with the model read from flash, from
a copy in RAM (when the copy fits in the heap) and from flash again.

On the computer, the number of tree nodes visited per inference (tree
ensembles) and the number of multiply-accumulate operations (other models) are
computed on the complete test block as a hardware-independent measure of cost.

Usage: python host_extra.py COM3
Output: results_extra/extra_measurements.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import host_models as H

C = H.C
OUT = H.HERE / "results_extra"
TIMING_MS = 200


def cost(family, pipe, Xte):
    """(visited nodes per inference, multiply-accumulate operations per inference)."""
    if family in ("RF", "GB"):
        model = pipe[-1]
        ests = [e[0] for e in model.estimators_] if family == "GB" else model.estimators_
        Xs = pipe[0].transform(Xte)
        visited = sum(e.decision_path(Xs).sum(axis=1).A1 for e in ests)   # nodes on the path, leaf included
        return float(visited.mean()), 0
    if family == "linear":
        return 0.0, 3 + 3                      # scaling + three products
    if family == "quadratic":
        return 0.0, 3 + 9 + 6                  # scaling, nine coefficients, six second-order products
    net = pipe[-1].regressor_
    return 0.0, 3 + int(sum(w.size for w in net.coefs_))


def main(port):
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv(C.DATA_CORRECTED, index_col=0, parse_dates=True)
    n = len(df)
    board = H.Board(port)
    print(board.cmd("I"), flush=True)
    models = dict(H.MODELS)
    models.update(H.EXTRA)
    rows = []
    for name, (family, make) in models.items():
        for sensor, target in C.PAIRS:
            X = df[C.feature_cols(sensor)].to_numpy(float)
            y = df[target].to_numpy(float)
            assert board.cmd(f"N {sensor} {name}") == "OK"
            for k, (tr, te) in enumerate(C.blocked_folds(n)):
                pipe = make().fit(X[tr], y[tr])
                blob, _ = H.make_blob(family, pipe)
                board.upload(blob)
                py = pipe.predict(X[te[-256:]])
                worst = 0.0
                for j, i in enumerate(te[-256:]):
                    r = board.cmd("P " + " ".join(H.f2h(v) for v in X[i]))
                    assert r.startswith("R "), r
                    worst = max(worst, abs(H.h2f(r[2:]) - py[j]))
                m = board.cmd(f"M {TIMING_MS}").split()
                assert m[0] == "M", m
                v = [int(t) for t in m[1:]]
                visited, macs = cost(family, pipe, X[te])
                rows.append(dict(model=name, family=family, sensor=sensor, block=k, blob_bytes=len(blob),
                                 heap_before=v[0], heap_after=v[1], largest_block=v[2], copied_to_ram=v[3],
                                 us_flash=v[5] / v[4], us_ram=(v[7] / v[6]) if v[3] else np.nan,
                                 us_flash_again=v[9] / v[8], visited_nodes=visited, macs=macs,
                                 max_abs_diff=worst))
            print(name, sensor, "done", flush=True)
        pd.DataFrame(rows).to_csv(OUT / "extra_measurements.csv", index=False, float_format="%.6g")
    r = pd.DataFrame(rows)
    order = list(models)
    g = r.groupby("model").agg(bytes=("blob_bytes", "mean"), heap_change=("heap_after", "max"),
                               copied=("copied_to_ram", "mean"), us_flash=("us_flash", "mean"),
                               us_ram=("us_ram", "mean"), us_flash_again=("us_flash_again", "mean"),
                               visited=("visited_nodes", "mean"), macs=("macs", "mean")).reindex(order)
    g["heap_change"] = (r.heap_before - r.heap_after).abs().groupby(r.model).max().reindex(order)
    pd.set_option("display.width", 220)
    print(g.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "COM3")
