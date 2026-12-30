from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.aaai_figure_style import apply_aaai_style  # noqa: E402

CSV = ROOT / "results_aaai/data/all_models_five_experiments_spacing_estimators.csv"
RHO_CSV = ROOT / "results_aaai/data/all_models_five_experiments.csv"
OUT = ROOT / "results_aaai/figures"
EXPERIMENTS = (
    ("Numerals, independent contexts", "Num.\nind."),
    ("Numerals, paired contexts", "Num.\npaired"),
    ("Random letters, independent contexts", "Letters\nind."),
    ("Random letters, paired contexts", "Letters\npaired"),
    ("Related words", "Related\nwords"),
)
CORPORA = (
    ("Falcon RefinedWeb", "RefinedWeb"),
    ("RedPajama-Data-1T", "RedPajama-1T"),
    ("Dolma v1.5 (OLMo-7B)", "Dolma v1.5"),
    ("Stack v1.2", "Stack v1.2"),
    ("AmberDatasets", "Amber"),
    ("CrystalCoderDatasets", "Crystal"),
    ("K2Datasets", "K2"),
    ("OLMo-3 complete training mixture", "OLMo-3"),
    ("SlimPajama-627B", "SlimPajama"),
    ("LLM-JP Corpus v3", "LLM-JP v3"),
)


def plot_beta() -> None:
    rows = list(csv.DictReader(CSV.open()))
    models = list(dict.fromkeys(row["model"] for row in rows))
    lookup = {(row["model"], row["experiment"]): row for row in rows}
    assert len(models) == 22 and len(rows) == len(models) * len(EXPERIMENTS)

    matrices = [
        np.array(
            [
                [float(lookup[model, experiment][key]) for experiment, _ in EXPERIMENTS]
                for model in models
            ]
        )
        for key in ("beta_expo_mean", "beta_log_mean")
    ]
    assert all(np.all(np.isfinite(matrix) & (matrix > 0)) for matrix in matrices)

    log_matrices = [np.log10(matrix) for matrix in matrices]
    bound = max(abs(matrix).max() for matrix in log_matrices)
    norm = TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound)

    apply_aaai_style()
    fig = plt.figure(figsize=(6.75, 7.35))
    grid = fig.add_gridspec(1, 3, width_ratios=(1, 1, 0.045), wspace=0.08)
    axes = (
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[0, 1], sharey=fig.axes[0]),
    )
    colorbar_axis = fig.add_subplot(grid[0, 2])
    titles = (
        r"(a) Direct nonlinear fit, $\beta_{\mathrm{direct}}$",
        r"(b) Log-OLS fit, $\beta_{\log}$",
    )

    for panel, (ax, matrix, log_matrix, title) in enumerate(
        zip(axes, matrices, log_matrices, titles)
    ):
        image = ax.imshow(log_matrix, cmap="RdBu_r", norm=norm, aspect="auto")
        ax.set_title(title, pad=7)
        ax.set_xticks(range(len(EXPERIMENTS)), [label for _, label in EXPERIMENTS])
        ax.set_yticks(range(len(models)), models)
        ax.set_xlabel("Probe dataset")
        ax.tick_params(axis="both", length=0)
        ax.tick_params(axis="y", labelleft=panel == 0)
        if panel == 0:
            ax.set_ylabel("Language model")
        for row in range(len(models)):
            for column in range(len(EXPERIMENTS)):
                rgba = image.cmap(image.norm(log_matrix[row, column]))
                luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                ax.text(
                    column,
                    row,
                    f"{matrix[row, column]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="black" if luminance > 0.58 else "white",
                )
        ax.set_xticks(np.arange(-0.5, len(EXPERIMENTS), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(models), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.55)
        ax.tick_params(which="minor", bottom=False, left=False)
        for boundary in (1, 3, 5, 9, 12, 15, 16, 17):
            ax.axhline(boundary + 0.5, color="0.35", linewidth=0.65)
        for spine in ax.spines.values():
            spine.set_visible(False)

    colorbar = fig.colorbar(image, cax=colorbar_axis)
    beta_ticks = np.array([0.1, 0.25, 0.5, 1, 2, 4, 8])
    beta_ticks = beta_ticks[
        (np.log10(beta_ticks) >= -bound) & (np.log10(beta_ticks) <= bound)
    ]
    colorbar.set_ticks(
        np.log10(beta_ticks), labels=[f"{value:g}" for value in beta_ticks]
    )
    colorbar.set_label(r"Scaling factor $\beta$" + "\n(log color scale)")
    colorbar.outline.set_linewidth(0.5)

    fig.subplots_adjust(left=0.22, right=0.96, bottom=0.075, top=0.955)
    for extension in ("pdf", "png"):
        for directory in (
            OUT / extension / "estimator_comparison",
            OUT / extension / "all",
        ):
            directory.mkdir(parents=True, exist_ok=True)
            fig.savefig(
                directory / f"beta_estimator_heatmaps.{extension}",
                dpi=600,
                bbox_inches="tight",
                pad_inches=0.02,
            )
    plt.close(fig)


def plot_rho_ev() -> None:
    rows = list(csv.DictReader(RHO_CSV.open()))
    model_corpus = {row["model"]: row["dataset"] for row in rows}
    corpus_rank = {corpus: index for index, (corpus, _) in enumerate(CORPORA)}
    original_order = {model: index for index, model in enumerate(model_corpus)}
    models = sorted(
        model_corpus,
        key=lambda model: (corpus_rank[model_corpus[model]], original_order[model]),
    )
    lookup = {(row["model"], row["experiment"]): row for row in rows}
    matrices = [
        np.array(
            [
                [float(lookup[model, experiment][key]) for experiment, _ in EXPERIMENTS]
                for model in models
            ]
        )
        for key in ("pca_rho_mean", "pca_ev_mean")
    ]
    assert all(
        matrix.shape == (22, 5) and np.all(np.isfinite(matrix))
        for matrix in matrices
    )

    cmap = LinearSegmentedColormap.from_list(
        "RdBu_r_truncated", plt.colormaps["RdBu_r"](np.linspace(0, 0.88, 256))
    )
    apply_aaai_style()
    fig = plt.figure(figsize=(6.3, 7.35))
    grid = fig.add_gridspec(
        1, 4, width_ratios=(1, 1, 0.20, 0.035), wspace=0.06
    )
    axes = (
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[0, 1], sharey=fig.axes[0]),
    )
    colorbar_axis = fig.add_subplot(grid[0, 3])
    corpus_labels = dict(CORPORA)
    groups = []
    start = 0
    while start < len(models):
        corpus = model_corpus[models[start]]
        end = start
        while end + 1 < len(models) and model_corpus[models[end + 1]] == corpus:
            end += 1
        groups.append((start, end, corpus))
        start = end + 1

    titles = (
        r"(a) Monotonicity $|\rho_s|$",
        r"(b) Explained variance $\sigma^2$",
    )
    for panel, (ax, matrix, title) in enumerate(zip(axes, matrices, titles)):
        image = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        ax.set_title(title, pad=7)
        ax.set_xticks(range(len(EXPERIMENTS)), [label for _, label in EXPERIMENTS])
        ax.set_yticks(range(len(models)), models)
        ax.set_ylabel("Language model" if panel == 0 else "")
        ax.tick_params(axis="both", length=0)
        ax.tick_params(axis="y", labelleft=panel == 0)
        ax.set_xticks(np.arange(-0.5, len(EXPERIMENTS), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(models), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.55)
        ax.tick_params(which="minor", bottom=False, left=False)
        for row in range(len(models)):
            for column in range(len(EXPERIMENTS)):
                value = matrix[row, column]
                rgba = image.cmap(image.norm(value))
                luminance = (
                    0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                )
                ax.text(
                    column,
                    row,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="black" if luminance > 0.58 else "white",
                )
        for _, end, _ in groups[:-1]:
            ax.hlines(
                end + 0.5,
                -0.5,
                len(EXPERIMENTS) - 0.5,
                color="black",
                linewidth=0.6,
                clip_on=True,
            )
        for spine in ax.spines.values():
            spine.set_visible(False)

    for start, end, corpus in groups:
        y0, y1 = start - 0.28, end + 0.28
        axes[1].plot(
            [4.56, 4.66, 4.66, 4.56],
            [y0, y0, y1, y1],
            color="black",
            linewidth=0.65,
            clip_on=False,
        )
        axes[1].text(
            4.72,
            (y0 + y1) / 2,
            corpus_labels[corpus],
            ha="left",
            va="center",
            fontsize=9,
            clip_on=False,
        )

    colorbar = fig.colorbar(image, cax=colorbar_axis)
    colorbar.set_label("Metric value")
    colorbar.set_ticks(np.linspace(0, 1, 6))
    colorbar.outline.set_linewidth(0.5)
    fig.subplots_adjust(left=0.15, right=0.97, bottom=0.075, top=0.955)
    for extension in ("pdf", "png"):
        for directory in (
            OUT / extension / "control_heatmaps",
            OUT / extension / "all",
        ):
            directory.mkdir(parents=True, exist_ok=True)
            fig.savefig(
                directory / f"rho_ev_probe_heatmaps_by_corpus.{extension}",
                dpi=600,
                bbox_inches="tight",
                pad_inches=0.02,
            )
    plt.close(fig)


def main() -> None:
    plot_beta()
    plot_rho_ev()


if __name__ == "__main__":
    main()
