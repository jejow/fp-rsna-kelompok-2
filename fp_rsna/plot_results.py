import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd


PROJECT = Path(__file__).resolve().parent
RESULTS = PROJECT / "hasil"
COLORS = {"image_only": "#2465a6", "image_and_sex": "#147d62"}
LABELS = {"image_only": "Citra", "image_and_sex": "Citra + jenis kelamin"}


def display_number(value, places=2):
    return f"{value:.{places}f}".replace(".", ",")


def main():
    report = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))
    history = pd.read_csv(RESULTS / "training_history.csv")
    predictions = pd.read_csv(RESULTS / "holdout_predictions.csv")
    bands = pd.read_csv(RESULTS / "holdout_subgroups.csv")
    bands = bands[bands["category"] == "usia"].reset_index(drop=True)
    result = report["rsna_holdout"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "text.color": "#182735", "axes.labelcolor": "#314457",
        "axes.titlecolor": "#182735", "axes.edgecolor": "#c7d3dd",
        "xtick.color": "#314457", "ytick.color": "#314457",
    })
    fig = plt.figure(figsize=(13.2, 7.5), facecolor="white", layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(1.0, 1.2))
    curve = fig.add_subplot(grid[0, 0])
    by_age = fig.add_subplot(grid[1, 0])
    scatter = fig.add_subplot(grid[:, 1])

    for variant, rows in history.groupby("variant", sort=False):
        marker = "o" if variant == "image_only" else "s"
        curve.plot(rows["epoch"], rows["validation_mae_months"],
                   color=COLORS[variant], marker=marker, markersize=3.5, label=LABELS[variant])
        best = rows.loc[rows["validation_mae_months"].idxmin()]
        curve.scatter(best["epoch"], best["validation_mae_months"], color=COLORS[variant],
                      marker=marker, s=65, edgecolors="white", linewidths=1.1, zorder=3)
    previous = PROJECT.parent / "hasil_kaggle_epoch1" / "metrics.json"
    if previous.is_file():
        baseline = json.loads(previous.read_text(encoding="utf-8"))["epochs"][0]["validation_mae_months"]
        curve.axhline(baseline, color="#64748b", linestyle="--", linewidth=1.1, label="CNN awal, 1 epoch")
    curve.set(title="MAE validasi internal", xlabel="Epoch", ylabel="MAE (bulan)")
    curve.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=9))
    curve.grid(axis="y", color="#dce5eb", alpha=0.8)
    curve.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.89), fontsize=8.5)

    ticks = [f"{row.group}  (n={row.n})" for row in bands.itertuples()]
    bars = by_age.barh(ticks, bands["mae_months"], color="#147d62", height=0.55)
    by_age.bar_label(bars, labels=[display_number(x, 1) for x in bands["mae_months"]], padding=4)
    by_age.set_xlim(0, max(1.22 * bands["mae_months"].max(), 1))
    by_age.invert_yaxis()
    by_age.set(title="MAE menurut usia tulang referensi", xlabel="MAE pada set evaluasi RSNA (bulan)")
    by_age.grid(axis="x", color="#dce5eb", alpha=0.8)
    by_age.set_axisbelow(True)

    max_display = max(240, float(predictions[["reference_months", "prediction_months"]].max().max()) + 4)
    scatter.plot([0, max_display], [0, max_display], linestyle="--", linewidth=1.2,
                 color="#64748b", label="Prediksi sama dengan referensi")
    scatter.scatter(predictions["reference_months"], predictions["prediction_months"],
                    color="#147d62", edgecolors="none", s=13, alpha=0.32)
    scatter.set(title="Prediksi pada set evaluasi RSNA",
                xlabel="Usia tulang referensi (bulan)", ylabel="Prediksi model (bulan)",
                xlim=(0, max_display), ylim=(0, max_display), aspect="equal")
    scatter.grid(color="#dce5eb", alpha=0.6)
    scatter.set_axisbelow(True)
    interval = "–".join(display_number(x) for x in result["mae_ci95_months"])
    scatter.text(
        0.04, 0.94, f"MAE {display_number(result['mae_months'])} bulan\n"
        f"IK 95% {interval} bulan · n={result['n']}",
        transform=scatter.transAxes, va="top",
        bbox={"facecolor": "white", "edgecolor": "#c7d3dd", "boxstyle": "round,pad=0.4"},
    )
    scatter.legend(frameon=False, loc="lower right", fontsize=8.5)

    for axis in (curve, by_age, scatter):
        axis.spines[["top", "right"]].set_visible(False)
        axis.title.set_fontweight("semibold")
        axis.title.set_position((0.0, 1.0))
        axis.title.set_horizontalalignment("left")
    fig.suptitle("Evaluasi estimasi usia tulang anak", fontsize=19, fontweight="bold")
    fig.savefig(RESULTS / "evaluasi_rsna.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
