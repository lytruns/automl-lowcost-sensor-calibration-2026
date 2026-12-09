# -*- coding: utf-8 -*-
"""Replay of the recorded readings on the ESP32 board for models of increasing size.

For every sensor-variable pair and every block of the blocked cross-validation,
each model is fitted on the computer, converted to a compact binary blob,
stored in the flash memory of the board and evaluated there on every record of
the test block. Board output, memory use and inference time are recorded and
compared with scikit-learn.

Usage: python host_models.py COM3 [output_folder] [only=<name>,<name>]
"""
import struct
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import serial
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures, StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import config as C  # noqa: E402

MAGIC = 0x424C4143  # 'CALB'
TIMING_MS = 300


def rf(n, depth):
    return lambda: make_pipeline(MinMaxScaler(), RandomForestRegressor(
        n, max_depth=depth, min_samples_leaf=5, random_state=C.SEED, n_jobs=4))


def gb(n, depth):
    # scikit-learn defaults otherwise (learning rate 0.1, squared error, no subsampling)
    return lambda: make_pipeline(MinMaxScaler(), GradientBoostingRegressor(
        n_estimators=n, max_depth=depth, random_state=C.SEED))


def mlp(hidden):
    return lambda: make_pipeline(MinMaxScaler(), TransformedTargetRegressor(
        regressor=MLPRegressor(hidden_layer_sizes=hidden, activation="relu", solver="lbfgs", alpha=1e-3,
                               max_iter=5000, random_state=C.SEED),
        transformer=StandardScaler()))


# name -> (family, constructor). RF-300 is the random forest of the article.
MODELS = {
    "linear": ("linear", lambda: make_pipeline(MinMaxScaler(), LinearRegression())),
    "quadratic": ("quadratic", lambda: make_pipeline(MinMaxScaler(), PolynomialFeatures(2, include_bias=False),
                                                     LinearRegression())),
    "MLP-8": ("MLP", mlp((8,))),
    "MLP-16-16": ("MLP", mlp((16, 16))),
    "RF-5-d3": ("RF", rf(5, 3)),
    "RF-10-d4": ("RF", rf(10, 4)),
    "RF-20-d6": ("RF", rf(20, 6)),
    "RF-50-d8": ("RF", rf(50, 8)),
    "RF-100": ("RF", rf(100, None)),
    "RF-300": ("RF", rf(300, None)),
}
# Complementary analysis, added after the ten models above had been evaluated:
# gradient boosting with the scikit-learn defaults (100 trees of depth 3) and a
# smaller configuration, both fixed before being run.
EXTRA = {
    "GB-50-d2": ("GB", gb(50, 2)),
    "GB-100-d3": ("GB", gb(100, 3)),
}


def blob_poly(pipe, kind):
    sc, lr = pipe[0], pipe[-1]
    p = list(sc.scale_) + list(sc.min_) + [lr.intercept_] + list(lr.coef_)
    return struct.pack("<4I", MAGIC, kind, 0, 0) + np.asarray(p, "<f4").tobytes(), len(p)


def blob_trees(pipe):
    """Thresholds are moved back to the raw input scale, so the board compares raw readings."""
    sc, forest = pipe[0], pipe[-1]
    roots, nodes, total = [], [], 0
    if isinstance(forest, GradientBoostingRegressor):
        # The board averages the trees. With leaf' = init + n * rate * leaf, the
        # average equals init + rate * sum(leaf), the boosted prediction.
        ests = [e[0] for e in forest.estimators_]
        gain, bias = len(ests) * forest.learning_rate, float(forest.init_.constant_.ravel()[0])
    else:
        ests, gain, bias = forest.estimators_, 1.0, 0.0
    for est in ests:
        t = est.tree_
        roots.append(total)
        for i in range(t.node_count):
            if t.children_left[i] == -1:
                nodes.append(struct.pack("<fHBB", bias + gain * t.value[i, 0, 0], 0, 255, 0))
            else:
                assert t.children_left[i] == i + 1 and t.children_right[i] < 65536
                f = int(t.feature[i])
                thr = (t.threshold[i] - sc.min_[f]) / sc.scale_[f]
                nodes.append(struct.pack("<fHBB", thr, int(t.children_right[i]), f, 0))
        total += t.node_count
    head = struct.pack("<4I", MAGIC, 2, len(roots), total)
    return head + np.asarray(roots, "<u4").tobytes() + b"".join(nodes), total


def blob_mlp(pipe):
    sc, ttr = pipe[0], pipe[-1]
    net, ys = ttr.regressor_, ttr.transformer_
    W = [w.T.copy() for w in net.coefs_]          # outputs x inputs
    B = [b.copy() for b in net.intercepts_]
    W[-1] = W[-1] * ys.scale_[0]                  # fold the target scaling into the last layer
    B[-1] = B[-1] * ys.scale_[0] + ys.mean_[0]
    sizes = [W[0].shape[1]] + [w.shape[0] for w in W]
    body = np.asarray(list(sc.scale_) + list(sc.min_), "<f4").tobytes() + np.asarray(sizes, "<u4").tobytes()
    for w, b in zip(W, B):
        body += np.asarray(w, "<f4").tobytes() + np.asarray(b, "<f4").tobytes()
    n_par = sum(w.size + b.size for w, b in zip(W, B))
    return struct.pack("<4I", MAGIC, 3, len(W), 0) + body, n_par


def make_blob(family, pipe):
    if family == "linear":
        return blob_poly(pipe, 0)
    if family == "quadratic":
        return blob_poly(pipe, 1)
    if family in ("RF", "GB"):
        return blob_trees(pipe)
    return blob_mlp(pipe)


def f2h(v):
    return struct.pack(">f", np.float32(v)).hex()


def h2f(h):
    return struct.unpack(">f", bytes.fromhex(h))[0]


class Board:
    def __init__(self, port):
        self.s = serial.Serial(port, 460800, timeout=2)
        self.s.dtr = False          # pulse the reset line of the board
        self.s.rts = True
        time.sleep(0.2)
        self.s.rts = False
        t0, ready = time.time(), False
        while time.time() - t0 < 12 and not ready:
            ready = self.s.readline().decode("ascii", "ignore").strip().endswith("READY")
        if not ready:
            self.s.reset_input_buffer()
            ready = self.cmd("I").startswith("I ")
        if not ready:
            raise RuntimeError("board did not answer")
        self.s.timeout = 20

    def cmd(self, text):
        self.s.write((text + "\n").encode("ascii"))
        return self.s.readline().decode("ascii", "ignore").strip()

    def upload(self, blob):
        crc = zlib.crc32(blob) & 0xFFFFFFFF
        r = self.cmd(f"U {len(blob)} {crc:08x}")
        assert r == "GO", r
        for i in range(0, len(blob), 1024):
            # chunks follow the 4096-byte pages of the board: 1024 always divides the page
            self.s.write(blob[i:i + 1024])
            assert self.s.read(1) == b"k", "no acknowledgement"
        r = self.s.readline().decode("ascii", "ignore").strip()
        assert r == f"OK {crc:08x}", r


def main(port, out, only):
    out.mkdir(exist_ok=True)
    df = pd.read_csv(C.DATA_CORRECTED, index_col=0, parse_dates=True)
    n = len(df)
    board = Board(port)
    info = board.cmd("I")
    (out / "board_info.txt").write_text(info + "\n", encoding="utf-8")
    print(info, flush=True)

    rows, meta = [], []
    parts = out / "parts"
    parts.mkdir(exist_ok=True)
    for name, (family, make) in MODELS.items():
        if only and name not in only:
            continue
        done = parts / f"{name}.pkl"
        if done.exists():          # model already replayed in an earlier, interrupted run
            r0, m0 = pd.read_pickle(done)
            rows += r0
            meta += m0
            print(name, "loaded from", done.name, flush=True)
            continue
        i_rows, i_meta = len(rows), len(meta)
        for sensor, target in C.PAIRS:
            X = df[C.feature_cols(sensor)].to_numpy(float)
            y = df[target].to_numpy(float)
            assert board.cmd(f"N {sensor} {name}") == "OK"
            for k, (tr, te) in enumerate(C.blocked_folds(n)):
                pipe = make().fit(X[tr], y[tr])
                blob, n_par = make_blob(family, pipe)
                board.upload(blob)
                py = pipe.predict(X[te])
                for j, i in enumerate(te):
                    r = board.cmd("P " + " ".join(f2h(v) for v in X[i]))
                    assert r.startswith("R "), r
                    rows.append((df.index[i], name, family, sensor, target, k, y[i], py[j], h2f(r[2:])))
                t = board.cmd(f"T {TIMING_MS}").split()
                assert t[0] == "T", t
                meta.append((name, family, sensor, k, len(blob), n_par) + tuple(int(v) for v in t[1:7]))
            print(name, sensor, "done", flush=True)
        pd.to_pickle((rows[i_rows:], meta[i_meta:]), done)

    pred = pd.DataFrame(rows, columns=["timestamp", "model", "family", "sensor", "target", "block",
                                       "reference", "sklearn", "esp32"])
    pred.to_csv(out / "models_predictions.csv", index=False, float_format="%.6f")
    m = pd.DataFrame(meta, columns=["model", "family", "sensor", "block", "blob_bytes", "n_parameters",
                                    "reps", "us_model", "us_empty", "reps_80", "us_model_80", "us_empty_80"])
    m["us_per_inference"] = m.us_model / m.reps
    m["us_per_inference_net"] = (m.us_model - m.us_empty) / m.reps
    m["us_per_inference_80mhz"] = m.us_model_80 / m.reps_80
    m.to_csv(out / "models_footprint.csv", index=False, float_format="%.4f")

    pred["ae_py"] = (pred.sklearn - pred.reference).abs()
    pred["ae_dev"] = (pred.esp32 - pred.reference).abs()
    pred["diff"] = (pred.esp32 - pred.sklearn).abs()
    s = pred.groupby(["model", "sensor"], sort=False).agg(
        MAE_sklearn=("ae_py", "mean"), MAE_esp32=("ae_dev", "mean"),
        max_abs_diff=("diff", "max"), n_diff_gt_0p01=("diff", lambda d: int((d > 0.01).sum()))).reset_index()
    f = m.groupby(["model", "sensor"], sort=False).agg(
        blob_bytes=("blob_bytes", "mean"), n_parameters=("n_parameters", "mean"),
        us_per_inference=("us_per_inference", "mean"),
        us_per_inference_net=("us_per_inference_net", "mean"),
        us_per_inference_80mhz=("us_per_inference_80mhz", "mean"),
        us_min=("us_per_inference", "min"), us_max=("us_per_inference", "max")).reset_index()
    s = s.merge(f, on=["model", "sensor"])
    s.to_csv(out / "models_summary.csv", index=False, float_format="%.6g")
    pd.set_option("display.width", 220)
    print(s.to_string(index=False))


if __name__ == "__main__":
    port = sys.argv[1] if len(sys.argv) > 1 else "COM3"
    out = HERE / (sys.argv[2] if len(sys.argv) > 2 else "results_models")
    only = set(sys.argv[3].split("=", 1)[1].split(",")) if len(sys.argv) > 3 else None
    if only and only <= set(EXTRA):
        MODELS = EXTRA
    main(port, out, only)
