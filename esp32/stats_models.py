# -*- coding: utf-8 -*-
"""Statistical assessment of the models replayed on the board (computer only).

(1) Seed sensitivity: every stochastic model (random forests and perceptrons) is
    refitted with ten random seeds under the same blocked cross-validation
    (four contiguous blocks, 1-h embargo, scaler refitted on each training set).
(2) Paired tests on the out-of-fold absolute errors of the seed-42 models, the
    ones replayed on the board, with the procedures of the article
    (scripts/09_robustez_testes.py and scripts/10_equivalencia.py):
    Diebold-Mariano test with Newey-West variance (2-h lag) and Holm correction,
    and 90 % moving-block bootstrap interval of the MAE difference compared with
    the margins fixed a priori (0.2 and 0.5 degC; 2 % RH).
    Comparisons: each model against the quadratic model, and each reduced
    random forest and perceptron against the full random forest (RF-300).

The grid of models was fixed before any of them was evaluated; no model or
hyperparameter is selected on the test blocks.

Output: results_models/stats_seeds.csv, stats_tests.csv
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import host_models as H  # noqa: E402

C = H.C
OUT = HERE / "results_models"
SEEDS = [42, 7, 123, 1, 2, 3, 4, 5, 6, 8]
MARGINS = {"temp": (0.2, 0.5), "umid": (2.0,)}
warnings.filterwarnings("ignore")


def mbb_ci(d, rng, block=48, n_boot=5000, level=90):
    n = len(d)
    nb = int(np.ceil(n / block))
    st = rng.integers(0, n - block + 1, size=(n_boot, nb))
    idx = (st[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    a = (100 - level) / 2
    return np.percentile(d[idx].mean(axis=1), [a, 100 - a])


def diebold_mariano(d, lag=24):
    n = len(d)
    dm = d - d.mean()
    var = dm @ dm / n
    for k in range(1, lag + 1):
        var += 2 * (1 - k / (lag + 1)) * (dm[k:] @ dm[:-k]) / n
    stat = d.mean() / np.sqrt(var / n)
    return stat, 2 * (1 - stats.norm.cdf(abs(stat)))


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def seeds():
    df = pd.read_csv(C.DATA_CORRECTED, index_col=0, parse_dates=True)
    n = len(df)
    rows = []
    for name, (family, _) in H.MODELS.items():
        if family not in ("RF", "MLP"):
            continue
        for seed in SEEDS:
            C.SEED = seed                      # the constructors read the seed from the configuration
            make = H.MODELS[name][1]
            for sensor, target in C.PAIRS:
                X = df[C.feature_cols(sensor)].to_numpy(float)
                y = df[target].to_numpy(float)
                oof = np.empty(n)
                for tr, te in C.blocked_folds(n):
                    oof[te] = make().fit(X[tr], y[tr]).predict(X[te])
                rows.append((name, seed, sensor, target, np.abs(oof - y).mean()))
        print(name, "seeds done", flush=True)
    C.SEED = 42
    s = pd.DataFrame(rows, columns=["model", "seed", "sensor", "target", "MAE"])
    s.to_csv(OUT / "stats_seeds.csv", index=False, float_format="%.5f")
    g = s.groupby(["model", "target", "seed"]).MAE.mean().groupby(["model", "target"]).agg(["mean", "min", "max"])
    print(g.round(3).to_string())


def tests():
    rng = np.random.default_rng(42)
    p = pd.read_csv(OUT / "models_predictions.csv")
    p["ae"] = (p.esp32 - p.reference).abs()          # predictions returned by the board
    ae = p.pivot_table(index=["sensor", "timestamp"], columns="model", values="ae")
    target = dict(C.PAIRS)
    models = list(H.MODELS)
    comps = [("quadratic", m) for m in models if m != "quadratic"]
    comps += [(m, "RF-300") for m in models if m not in ("RF-300", "linear", "quadratic")]
    rows = []
    for a, b in comps:
        for sensor, _ in C.PAIRS:
            d = (ae.loc[sensor, a] - ae.loc[sensor, b]).to_numpy()   # positive: b is better
            stat, pv = diebold_mariano(d)
            lo, hi = mbb_ci(d, rng)
            row = {"model_a": a, "model_b": b, "sensor": sensor, "dMAE_a_minus_b": d.mean(),
                   "DM_stat": stat, "DM_p": pv, "ci90_lo": lo, "ci90_hi": hi}
            for m in MARGINS[target[sensor]]:
                row[f"equiv_within_{m}"] = bool(lo > -m and hi < m)
            rows.append(row)
    out = pd.DataFrame(rows)
    out["DM_p_holm"] = out.groupby(["model_a", "model_b"]).DM_p.transform(lambda q: holm(q.to_numpy()))
    out["DM_p_holm_all"] = holm(out.DM_p.to_numpy())     # conservative: all comparisons together
    out.to_csv(OUT / "stats_tests.csv", index=False, float_format="%.4f")
    out["sig"] = out.DM_p_holm < 0.05
    out["sig_all"] = out.DM_p_holm_all < 0.05
    out["a_better"] = out.sig & (out.dMAE_a_minus_b < 0)
    out["b_better"] = out.sig & (out.dMAE_a_minus_b > 0)
    eq = [c for c in out.columns if c.startswith("equiv_")]
    g = out.groupby(["model_a", "model_b"], sort=False).agg(
        dMAE_min=("dMAE_a_minus_b", "min"), dMAE_max=("dMAE_a_minus_b", "max"),
        a_better=("a_better", "sum"), b_better=("b_better", "sum"), sig_all=("sig_all", "sum"),
        **{c: (c, "sum") for c in eq})
    pd.set_option("display.width", 220)
    print(g.round(3).to_string())


def mlp_seed_tests():
    """Diebold-Mariano tests of each perceptron against the quadratic model and
    the full random forest, repeated for every seed (Holm across the 8 channels)."""
    df = pd.read_csv(C.DATA_CORRECTED, index_col=0, parse_dates=True)
    n = len(df)
    p = pd.read_csv(OUT / "models_predictions.csv")
    rows = []
    for name in ("MLP-8", "MLP-16-16"):
        for seed in SEEDS:
            C.SEED = seed
            make = H.MODELS[name][1]
            for sensor, target in C.PAIRS:
                X = df[C.feature_cols(sensor)].to_numpy(float)
                y = df[target].to_numpy(float)
                oof = np.empty(n)
                for tr, te in C.blocked_folds(n):
                    oof[te] = make().fit(X[tr], y[tr]).predict(X[te])
                for other in ("quadratic", "RF-300"):
                    q = p[(p.model == other) & (p.sensor == sensor)].sort_values("timestamp")
                    assert len(q) == n and np.allclose(q.reference.to_numpy(), y, atol=1e-5)
                    d = np.abs(q.esp32.to_numpy() - y) - np.abs(oof - y)      # positive: perceptron better
                    stat, pv = diebold_mariano(d)
                    rows.append((name, seed, sensor, target, other, d.mean(), stat, pv))
        print(name, "done", flush=True)
    C.SEED = 42
    r = pd.DataFrame(rows, columns=["model", "seed", "sensor", "target", "other", "dMAE_other_minus_mlp", "DM_stat", "DM_p"])
    r["DM_p_holm"] = r.groupby(["model", "seed", "other"]).DM_p.transform(lambda q: holm(q.to_numpy()))
    r.to_csv(OUT / "stats_mlp_seeds_tests.csv", index=False, float_format="%.4f")
    r["mlp_better"] = (r.DM_p_holm < 0.05) & (r.dMAE_other_minus_mlp > 0)
    r["mlp_worse"] = (r.DM_p_holm < 0.05) & (r.dMAE_other_minus_mlp < 0)
    g = r.groupby(["model", "other", "seed"])[["mlp_better", "mlp_worse"]].sum()
    print(g.unstack("seed").to_string())
    print(r.groupby(["model", "other", "sensor"])[["mlp_better", "mlp_worse"]].sum().to_string())


if __name__ == "__main__":
    if "mlpseeds" in sys.argv:
        mlp_seed_tests()
        sys.exit()
    if "tests" in sys.argv or len(sys.argv) == 1:
        tests()
    if "seeds" in sys.argv or len(sys.argv) == 1:
        seeds()
