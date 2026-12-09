# -*- coding: utf-8 -*-
"""Figure and table of the on-board replay for the manuscript.

Reads results_models/models_summary.csv (board), stats_seeds.csv (ten seeds) and
writes fig_esp32.pdf/.png and tab_esp32.tex to the folder given as argument.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE / "results_models"
DEST = Path(sys.argv[1])

INK, MUTED, GRID = "#0b0b0b", "#898781", "#e6e5e1"
COL = {"linear": "#2a78d6", "quadratic": "#eb6834", "RF": "#1baf7a", "MLP": "#8f5fd6"}
MARK = {"linear": "s", "quadratic": "D", "RF": "o", "MLP": "^"}
FAM = {"linear": "Linear", "quadratic": "Quadratic", "RF": "Random forest", "MLP": "Multilayer perceptron"}
NAME = {"linear": "Linear", "quadratic": "Quadratic", "MLP-8": "MLP 8", "MLP-16-16": "MLP 16-16",
        "RF-5-d3": "RF 5 trees, depth 3", "RF-10-d4": "RF 10 trees, depth 4", "RF-20-d6": "RF 20 trees, depth 6",
        "RF-50-d8": "RF 50 trees, depth 8", "RF-100": "RF 100 trees", "RF-300": "RF 300 trees"}
SHORT = {"linear": "Linear", "quadratic": "Quadratic", "MLP-8": "MLP 8", "MLP-16-16": "MLP 16-16", "RF-5-d3": "5",
         "RF-10-d4": "10", "RF-20-d6": "20", "RF-50-d8": "50", "RF-100": "100", "RF-300": "300"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "savefig.bbox": "tight"})


def load():
    s = pd.read_csv(RES / "models_summary.csv")
    s["target"] = s.sensor.str.endswith("_T").map({True: "temp", False: "umid"})
    order = list(dict.fromkeys(s.model))
    board = s.groupby(["model", "target"]).MAE_esp32.mean().unstack()
    foot = s.groupby("model").agg(bytes=("blob_bytes", "mean"), n_par=("n_parameters", "mean"),
                                  us240=("us_per_inference", "mean"), us80=("us_per_inference_80mhz", "mean"),
                                  maxdiff=("max_abs_diff", "max"))
    sd = pd.read_csv(RES / "stats_seeds.csv")
    per_seed = sd.groupby(["model", "target", "seed"]).MAE.mean()
    seeds = per_seed.groupby(["model", "target"]).agg(["mean", "min", "max"]).unstack()
    t = foot.join(board.add_prefix("board_")).reindex(order)
    for tg in ("temp", "umid"):
        for st in ("mean", "min", "max"):
            t[f"{tg}_{st}"] = seeds[(st, tg)].reindex(order)
        t[f"{tg}_mean"] = t[f"{tg}_mean"].fillna(t[f"board_{tg}"])     # deterministic models
    t["family"] = [m.split("-")[0] if m.startswith(("RF", "MLP")) else m for m in t.index]
    return t


def figure(t):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharex=True)
    for ax, (tg, unit, title) in zip(axes, [("temp", "°C", "Air temperature"), ("umid", "% RH", "Relative humidity")]):
        rf = t[t.family == "RF"]
        ax.plot(rf.bytes, rf[f"{tg}_mean"], color=COL["RF"], lw=1.2, alpha=0.6, zorder=1)
        for m, r in t.iterrows():
            y = r[f"{tg}_mean"]
            if pd.notna(r[f"{tg}_min"]):
                ax.plot([r.bytes] * 2, [r[f"{tg}_min"], r[f"{tg}_max"]], color=COL[r.family], lw=1.4, zorder=2)
            ax.plot(r.bytes, y, MARK[r.family], color=COL[r.family], ms=6.5, mec="white", mew=1.1, zorder=3)
            if m == "MLP-8":                 # label above the top of the seed range
                xy, off = (r.bytes, r[f"{tg}_max"]), (0, 8)
            elif m == "MLP-16-16":           # label below the bottom of the seed range
                xy, off = (r.bytes, r[f"{tg}_min"]), (0, -9)
            elif m == "RF-5-d3":
                xy, off = (r.bytes, r[f"{tg}_max"]), (0, 8)
            elif m == "RF-100":
                xy, off = (r.bytes, y), (0, 10)
            elif m == "quadratic" and tg == "temp":
                xy, off = (r.bytes, y), (0, -12)
            elif r.family == "RF":
                xy, off = (r.bytes, y), (0, -12)
            else:
                xy, off = (r.bytes, y), (0, 10)
            ax.annotate(SHORT[m], xy, xytext=off, textcoords="offset points", ha="center", va="center",
                        fontsize=7.2, color=INK,
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85), zorder=4)
        ax.set_xscale("log")
        ax.set_xlim(25, 1.6e6)
        ax.set_xlabel("Model size in flash (bytes)")
        ax.set_ylabel(f"Blocked-CV MAE ({unit})")
        ax.set_title(title, loc="left", fontsize=9)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - 0.06 * (hi - lo), hi + 0.06 * (hi - lo))
    handles = [plt.Line2D([], [], marker=MARK[k], color=COL[k], ls="", ms=6.5, mec="white", mew=1.1, label=FAM[k])
               for k in ("linear", "quadratic", "MLP", "RF")]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.06), fontsize=8.5)
    fig.tight_layout()
    fig.savefig(DEST / "figures" / "fig_esp32.pdf")
    fig.savefig(DEST / "figures" / "fig_esp32.png", dpi=300)
    plt.close(fig)


def num(v):
    if v >= 1000:
        return f"{v:,.0f}".replace(",", "{,}")
    return f"{v:.0f}" if v >= 100 else (f"{v:.1f}" if v >= 10 else f"{v:.2f}")


def table(t):
    lines = [r"\begin{tabular}{@{}l r r r r c c@{}}", r"\toprule",
             r" & & Size in flash & \multicolumn{2}{c}{Time per inference ($\mu$s)} & \multicolumn{2}{c}{Blocked-CV MAE} \\",
             r"\cmidrule(lr){4-5}\cmidrule(l){6-7}",
             r"Model & Parameters & (bytes) & 240~MHz & 80~MHz & Temperature ($^\circ$C) & Humidity (\% RH) \\", r"\midrule"]
    for m, r in t.iterrows():
        cells = []
        for tg in ("temp", "umid"):
            if pd.notna(r[f"{tg}_min"]):
                cells.append(f"{r[f'{tg}_mean']:.2f} ({r[f'{tg}_min']:.2f}--{r[f'{tg}_max']:.2f})")
            else:
                cells.append(f"{r[f'{tg}_mean']:.2f}")
        par = f"{r.n_par:,.0f}".replace(",", "{,}") + (" nodes" if r.family == "RF" else "")
        size = f"{r.bytes:,.0f}".replace(",", "{,}")
        lines.append(f"{NAME[m]} & {par} & {size} & {num(r.us240)} & {num(r.us80)} & {cells[0]} & {cells[1]} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (DEST / "tables" / "tab_esp32.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    t = load()
    pd.set_option("display.width", 220)
    print(t.round(3).to_string())
    figure(t)
    table(t)


def supplementary(dest):
    """Tables of the paired tests (seed 42, board predictions) and of the per-seed tests of the perceptrons."""
    bs = chr(92)
    t = pd.read_csv(RES / "stats_tests.csv")
    t["sig"] = t.DM_p_holm < 0.05
    t["a_b"] = t.sig & (t.dMAE_a_minus_b < 0)
    t["b_b"] = t.sig & (t.dMAE_a_minus_b > 0)
    t["all"] = t.DM_p_holm_all < 0.05
    t["temp"] = t.sensor.str.endswith("_T")
    lines = [bs + "begin{tabular}{@{}l l r r c c c c c@{}}", bs + "toprule",
             "Model A & Model B & " + bs + "multicolumn{2}{c}{MAE(A) $-$ MAE(B)} & A better & B better & All & "
             + bs + "multicolumn{2}{c}{Equivalent} " + bs * 2,
             " & & $^" + bs + "circ$C & " + bs + "% RH & & & & $" + bs + "pm$0.2~$^" + bs + "circ$C & $" + bs + "pm$2"
             + bs + "% RH " + bs * 2, bs + "midrule"]
    for (a, b), g in t.groupby(["model_a", "model_b"], sort=False):
        gt, gh = g[g.temp], g[~g.temp]
        sgn = lambda v: "0.00" if abs(v) < 0.005 else ("$-$" if v < 0 else "+") + f"{abs(v):.2f}"
        rng = lambda x: f"{sgn(x.dMAE_a_minus_b.min())} to {sgn(x.dMAE_a_minus_b.max())}"
        lines.append(f"{NAME[a]} & {NAME[b]} & {rng(gt)} & {rng(gh)} & {g.a_b.sum()} & {g.b_b.sum()} & {g['all'].sum()} & "
                     f"{int(gt['equiv_within_0.2'].sum())}/5 & {int(gh['equiv_within_2.0'].sum())}/3 " + bs * 2)
    lines += [bs + "bottomrule", bs + "end{tabular}"]
    (dest / "tab_esp32_tests.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    r = pd.read_csv(RES / "stats_mlp_seeds_tests.csv")
    r["better"] = (r.DM_p_holm < 0.05) & (r.dMAE_other_minus_mlp > 0)
    r["worse"] = (r.DM_p_holm < 0.05) & (r.dMAE_other_minus_mlp < 0)
    seeds = list(dict.fromkeys(r.seed))
    lines = [bs + "begin{tabular}{@{}l l l " + "c" * len(seeds) + "@{}}", bs + "toprule",
             "Model & Compared with & Outcome & " + " & ".join(str(s) for s in seeds) + " " + bs * 2, bs + "midrule"]
    for (m, o), g in r.groupby(["model", "other"], sort=False):
        for col, lab in (("better", "MLP better"), ("worse", "MLP worse")):
            c = g.groupby("seed")[col].sum().reindex(seeds)
            lines.append(f"{NAME[m]} & {NAME[o]} & {lab} & " + " & ".join(str(int(v)) for v in c) + " " + bs * 2)
    lines += [bs + "bottomrule", bs + "end{tabular}"]
    (dest / "tab_esp32_mlp_seeds.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


if len(sys.argv) > 2:
    supplementary(Path(sys.argv[2]))
