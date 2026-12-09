# -*- coding: utf-8 -*-
"""LaTeX tables of the complementary measurements (Supplementary Material).

Reads results_extra/extra_summary.csv (stats_extra.py) and results_emlearn/*.csv
(host_emlearn.py) and writes tab_esp32_cost.tex, tab_esp32_tail.tex and
tab_esp32_emlearn.tex to the folder given as argument.
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DEST = Path(sys.argv[1])
NAME = {"linear": "Linear", "quadratic": "Quadratic", "MLP-8": "MLP 8", "MLP-16-16": "MLP 16-16",
        "RF-5-d3": "RF 5 trees, depth 3", "RF-10-d4": "RF 10 trees, depth 4", "RF-20-d6": "RF 20 trees, depth 6",
        "RF-50-d8": "RF 50 trees, depth 8", "RF-100": "RF 100 trees", "RF-300": "RF 300 trees",
        "GB-50-d2": "GB 50 trees, depth 2", "GB-100-d3": "GB 100 trees, depth 3"}
# flash of the firmware without models, from the build of the int16 variant (sketch minus model data)
EML_INLINE_SKETCH, EML_INT16_SKETCH, EML_INT16_DATA, N_EML = 1182581, 661805, 369864, 32


def num(v, d=2):
    if pd.isna(v):
        return "--"
    if v >= 1000:
        return f"{v:,.0f}".replace(",", "{,}")
    return f"{v:.0f}" if v >= 100 else (f"{v:.1f}" if v >= 10 else f"{v:.{d}f}")


def cost(s):
    lines = [r"\begin{tabular}{@{}l r r r r r r r r@{}}", r"\toprule",
             r" & RAM & Operations & \multicolumn{3}{c}{Time per inference ($\mu$s)} & \multicolumn{2}{c}{Energy ($\mu$J)} & Share of node \\",
             r"\cmidrule(lr){4-6}\cmidrule(lr){7-8}",
             r"Model & (bytes) & per inference & flash & RAM copy & ratio & total & above idle & budget (ppm) \\", r"\midrule"]
    for m, r in s.iterrows():
        ops = (f"{r.visited:,.0f} nodes".replace(",", "{,}")) if r.visited > 0 else f"{r.macs:.0f} MAC"
        ratio = "--" if pd.isna(r.ram_over_flash) else f"{r.ram_over_flash:.2f}"
        lines.append(f"{NAME[m]} & {r.ram_bytes:.0f} & {ops} & {num(r.us_flash)} & {num(r.us_ram)} & {ratio} & "
                     f"{num(r.uJ_gross)} & {num(r.uJ_above_idle)} & {num(r.ppm_of_node_budget, 1)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (DEST / "tab_esp32_cost.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def tail(s):
    lines = [r"\begin{tabular}{@{}l c c c c@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{Share of records with $|$error$|$ above} & \multicolumn{2}{c}{95th percentile of $|$error$|$} \\",
             r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
             r"Model & 0.5~$^\circ$C (\%) & 2\% RH (\%) & Temperature ($^\circ$C) & Humidity (\% RH) \\", r"\midrule"]
    for m, r in s.iterrows():
        lines.append(f"{NAME[m]} & {100 * r.out_temp:.0f} & {100 * r.out_umid:.0f} & {r.p95_temp:.2f} & {r.p95_umid:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (DEST / "tab_esp32_tail.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def emlearn_table(s):
    base = EML_INT16_SKETCH - EML_INT16_DATA
    rows = [("Node array of this study, 32-bit floating point", s.loc["RF-20-d6", "bytes"], 64,
             pd.read_csv(HERE / "results_models" / "models_footprint.csv").query("model == 'RF-20-d6'"), None)]
    our = pd.read_csv(HERE / "results_models" / "models_predictions.csv").query("model == 'RF-20-d6'")
    preds = {"ours": our}
    for variant, label, flash, stack in (
            ("inline", "emlearn, generated if-else code, 32-bit floating point", (EML_INLINE_SKETCH - base) / N_EML, 32),
            ("int16", "emlearn, node array, 16-bit integers", EML_INT16_DATA / N_EML, 160)):
        rows.append((label, flash, stack, pd.read_csv(HERE / "results_emlearn" / f"emlearn_{variant}.csv"), variant))
        preds[variant] = pd.read_csv(HERE / "results_emlearn" / f"emlearn_{variant}_predictions.csv")
    lines = [r"\begin{tabular}{@{}l r r r r c c r@{}}", r"\toprule",
             r" & Flash & Stack & \multicolumn{2}{c}{Time ($\mu$s)} & \multicolumn{2}{c}{Blocked-CV MAE} & Records differing \\",
             r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
             r"Format & (bytes) & (bytes) & 240~MHz & 80~MHz & $^\circ$C & \% RH & from scikit-learn \\", r"\midrule"]
    for label, flash, stack, t, variant in rows:
        p = preds[variant or "ours"]
        if variant:
            t240, t80 = t.us240.mean(), t.us80.mean()
        else:
            t240, t80 = t.us_per_inference.mean(), t.us_per_inference_80mhz.mean()
        ae = (p.esp32 - p.reference).abs()
        mae = ae.groupby(p.sensor).mean()
        temp = mae[mae.index.str.endswith("_T")].mean()
        umid = mae[~mae.index.str.endswith("_T")].mean()
        ndiff = int(((p.esp32 - p.sklearn).abs() > 0.001).sum())
        count = f"{ndiff:,} of {len(p):,}".replace(",", "{,}")
        lines.append(f"{label} & {num(flash)} & {stack} & {num(t240)} & {num(t80)} & {temp:.2f} & {umid:.2f} & {count}" + r" \\")
        print(label, round(flash), stack, round(t240, 2), round(t80, 2), round(temp, 4), round(umid, 4), ndiff, len(p))
    lines += [r"\bottomrule", r"\end{tabular}"]
    (DEST / "tab_esp32_emlearn.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    s = pd.read_csv(HERE / "results_extra" / "extra_summary.csv", index_col=0)
    cost(s)
    tail(s)
    emlearn_table(s)
