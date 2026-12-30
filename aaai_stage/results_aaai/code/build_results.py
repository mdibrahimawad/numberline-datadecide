from __future__ import annotations

import csv
import json
import math
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.stats import linregress, spearmanr


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.all_models_layer_ci_figures import T95_DF2  # noqa: E402
from src.aaai_figure_style import apply_aaai_style  # noqa: E402
from src.manifold_geometry import _write_manifold_visualizations  # noqa: E402
from src.paper_figures import _read_counts, _zipf_null  # noqa: E402
from src.spacing_fit import fit_spacing_direct, fit_spacing_log  # noqa: E402


OUT = ROOT / "results_aaai"
FIGURES = OUT / "figures"
DATA = OUT / "data"
TABLES = OUT / "tables"

EXPERIMENTS = {
    "numeric_independent": "Numerals, independent contexts",
    "numeric_paired": "Numerals, paired contexts",
    "letters_random_independent": "Random letters, independent contexts",
    "letters_random_paired": "Random letters, paired contexts",
    "letters_related": "Related words",
}
PAYLOAD_ROOTS = (
    ROOT / "results/manifold_geometry/all23_controls_half1",
    ROOT / "results/manifold_geometry/all23_controls_half2",
    ROOT / "results/manifold_geometry/remaining_controls/openllama_13b",
    ROOT / "results/manifold_geometry/remaining_controls/olmo_3_32b",
    ROOT / "results/manifold_geometry/remaining_controls/btlm_3b",
    ROOT / "results/manifold_geometry/remaining_controls/k2",
)
LOG_SPACING_ROOT = ROOT / "results/geometry/frozen_five_log"

MODEL_META = {
    "tiiuae/falcon-rw-1b": ("Falcon-RW-1B", "Falcon RefinedWeb"),
    "tiiuae/falcon-rw-7b": ("Falcon-RW-7B", "Falcon RefinedWeb"),
    "togethercomputer/RedPajama-INCITE-Base-3B-v1": ("INCITE-3B", "RedPajama-Data-1T"),
    "togethercomputer/RedPajama-INCITE-7B-Base": ("INCITE-7B", "RedPajama-Data-1T"),
    "allenai/OLMo-7B": ("OLMo-7B-2T", "Dolma v1.5 (OLMo-7B)"),
    "allenai/OLMo-7B-Twin-2T": ("OLMo-7B-Twin-2T", "Dolma v1.5 (OLMo-7B)"),
    "bigcode/starcoderbase-1b": ("StarCoderBase-1B", "Stack v1.2"),
    "bigcode/starcoderbase-3b": ("StarCoderBase-3B", "Stack v1.2"),
    "bigcode/starcoderbase-7b": ("StarCoderBase-7B", "Stack v1.2"),
    "bigcode/starcoderbase": ("StarCoderBase-15.5B", "Stack v1.2"),
    "openlm-research/open_llama_3b": ("OpenLLaMA-3B", "RedPajama-Data-1T"),
    "openlm-research/open_llama_7b": ("OpenLLaMA-7B", "RedPajama-Data-1T"),
    "openlm-research/open_llama_13b": ("OpenLLaMA-13B", "RedPajama-Data-1T"),
    "LLM360/Amber": ("LLM360/Amber", "AmberDatasets"),
    "LLM360/Crystal": ("LLM360/Crystal", "CrystalCoderDatasets"),
    "LLM360/K2": ("LLM360/K2", "K2Datasets"),
    "allenai/Olmo-3-1125-32B": ("OLMo-3-32B", "OLMo-3 complete training mixture"),
    "KnutJaegersberg/btlm-3b-8k-base": ("BTLM-3B-8K", "SlimPajama-627B"),
    "llm-jp/llm-jp-3-1.8b": ("LLM-JP-3-1.8B", "LLM-JP Corpus v3"),
    "llm-jp/llm-jp-3-3.7b": ("LLM-JP-3-3.7B", "LLM-JP Corpus v3"),
    "llm-jp/llm-jp-3-7.2b": ("LLM-JP-3-7.2B", "LLM-JP Corpus v3"),
    "llm-jp/llm-jp-3-13b": ("LLM-JP-3-13B", "LLM-JP Corpus v3"),
}
MODEL_ORDER = tuple(MODEL_META)

GROUP_COLORS = ("#482475", "#2A788E", "#22A884", "#F6C431")
TOKEN_COLORS = ("#2A9DCC", "#E3A51A", "#31A878", "#7353A6")
CORPUS_COLORS = {
    "LLM-JP Corpus v3": "#6B4C9A",
    "K2Datasets": "#E69F00",
    "CrystalCoderDatasets": "#2A9DCC",
    "Falcon RefinedWeb": "#D55E00",
    "RedPajama-Data-1T": "#2E8B57",
    "AmberDatasets": "#C44E52",
    "Dolma v1.5 (OLMo-7B)": "#8C7A1C",
    "OLMo-3 complete training mixture": "#4C78A8",
    "Stack v1.2": "#7A5195",
    "SlimPajama-627B": "#009E73",
}
CORPUS_SHORT = {
    "Falcon RefinedWeb": "RefinedWeb",
    "RedPajama-Data-1T": "RedPajama",
    "Dolma v1.5 (OLMo-7B)": "Dolma",
    "LLM-JP Corpus v3": "LLM-JP",
    "CrystalCoderDatasets": "Crystal",
    "AmberDatasets": "Amber",
    "K2Datasets": "K2",
    "SlimPajama-627B": "SlimPajama",
    "OLMo-3 complete training mixture": "OLMo-3",
    "Stack v1.2": "Stack",
}
MIN_NUMERIC_RHO = 0.85
MIN_NUMERIC_EV = 0.30
MIN_RHO_SEPARATION = 0.10
MIN_BETA_R2 = 0.20
STAGED_TRAINING_EXCLUSIONS = {
    "allenai/Olmo-3-1125-32B",
    "KnutJaegersberg/btlm-3b-8k-base",
}


def short_model_label(label: str) -> str:
    return (
        label.replace("StarCoderBase", "SCB")
        .replace("Falcon-RW", "Falcon")
        .replace("LLM360/", "")
        .replace("LLM-JP-3-", "JP-")
        .replace("OLMo-7B-Twin-2T", "OLMo-Twin")
        .replace("OLMo-7B-2T", "OLMo-7B")
        .replace("OpenLLaMA", "OLLaMA")
        .replace("OLMo-3-32B", "OLMo3-32B")
        .replace("BTLM-3B-8K", "BTLM-3B")
    )


def load_payloads() -> dict[str, dict[str, dict]]:
    all_experiments = {}
    for experiment in EXPERIMENTS:
        models = {}
        for root in PAYLOAD_ROOTS:
            path = root / experiment / "manifold_geometry_payloads.json"
            if not path.exists():
                continue
            payload = json.loads(path.read_text())
            for item in payload if isinstance(payload, list) else [payload]:
                assert item["config"]["spacing_fit"] == "direct"
                models[item["config"]["model_name"]] = item
        all_experiments[experiment] = models
    common = set.intersection(*(set(models) for models in all_experiments.values()))
    assert common == set(MODEL_ORDER), (sorted(common), sorted(set(MODEL_ORDER) - common))
    return all_experiments


def load_log_spacing_payloads(experiment: str) -> dict[str, dict]:
    payloads = {}
    for path in (LOG_SPACING_ROOT / experiment).glob("*.json"):
        payload = json.loads(path.read_text())
        payloads[payload["config"]["model_name"]] = payload
    assert set(payloads) == set(MODEL_ORDER)
    return payloads


def frozen_beta_values(payload: dict) -> tuple[np.ndarray, np.ndarray]:
    nonlinear, log_linear = [], []
    for run in sorted(payload["runs"], key=lambda item: item["seed"]):
        gaps = np.asarray(run["group_gaps_pc1"], dtype=float)
        positions = np.asarray(run["spacing_positions"], dtype=float)
        nonlinear.append(fit_spacing_direct(gaps, positions=positions)[0])
        log_linear.append(fit_spacing_log(gaps, positions=positions)[0])
    return np.asarray(nonlinear), np.asarray(log_linear)


def load_corpora() -> dict[str, dict]:
    with (
        ROOT
        / "results/dataset_frequency_0_to_10000/all_with_redpajama/frequency_summary_0_to_10000.csv"
    ).open() as handle:
        base = {row["dataset"]: row for row in csv.DictReader(handle)}

    corpora = {
        "Stack v1.2": {
            "counts": ROOT / "results/stack_v1_2/0_to_10000/counts_0_to_10000.csv",
            "alpha": -float(base["Stack v1.2"]["value_power_alpha"]),
            "alpha_r2": float(base["Stack v1.2"]["value_power_r2"]),
            "method": "full pass",
        },
        "Dolma v1.5 (OLMo-7B)": {
            "counts": ROOT / "results/dolma_v1_5_sample/0_to_10000/counts_0_to_10000.csv",
            "alpha": -float(base["Dolma v1.5 sample"]["value_power_alpha"]),
            "alpha_r2": float(base["Dolma v1.5 sample"]["value_power_r2"]),
            "method": "full pass of released OLMo-7B training corpus",
        },
        "Falcon RefinedWeb": {
            "counts": ROOT / "results/refinedweb_full_modal/0_to_10000/counts_0_to_10000.csv",
            "alpha": -float(base["Falcon RefinedWeb"]["value_power_alpha"]),
            "alpha_r2": float(base["Falcon RefinedWeb"]["value_power_r2"]),
            "method": "full pass",
        },
        "RedPajama-Data-1T": {
            "counts": ROOT / "results/redpajama_full_modal/0_to_10000/counts_0_to_10000.csv",
            "alpha": -float(base["RedPajama-Data-1T"]["value_power_alpha"]),
            "alpha_r2": float(base["RedPajama-Data-1T"]["value_power_r2"]),
            "method": "full pass",
        },
    }
    summaries = {
        "AmberDatasets": ROOT / "results/corpus_alpha_full/amberdatasets/summary.json",
        "CrystalCoderDatasets": ROOT / "results/corpus_alpha_full/crystalcoderdatasets/summary.json",
        "OLMo-3 complete training mixture": ROOT
        / "results/corpus_alpha_full/olmo-3_complete_training_mixture/summary.json",
        "LLM-JP Corpus v3": ROOT / "results/corpus_alpha_extended/llm-jp_corpus_v3/summary.json",
        "SlimPajama-627B": DATA / "corpora/slimpajama-627b_full/summary.json",
        "K2Datasets": ROOT / "results/corpus_alpha_full/k2datasets/summary.json",
    }
    for label, path in summaries.items():
        summary = json.loads(path.read_text())
        counts_dir = path.parent
        corpora[label] = {
            "counts": counts_dir / "counts_0_to_10000.csv",
            "alpha": float(summary["alpha"]),
            "alpha_r2": float(summary["r2"]),
            "method": "full pass" if summary["method"] == "full_pass" else "sample estimate",
        }
    assert all(item["counts"].exists() for item in corpora.values())
    return corpora


def finite(value) -> float:
    return float(value) if value is not None else float("nan")


def layer_series(payload: dict, metric: str):
    layers, means, lows, highs = [], [], [], []
    for layer_s in sorted(payload["layers"], key=int):
        layer = int(layer_s)
        if layer == 0:
            continue
        item = payload["layers"][layer_s].get(metric, {})
        mean, std = finite(item.get("mean")), finite(item.get("std"))
        if not np.isfinite(mean) or not np.isfinite(std):
            continue
        half = T95_DF2 * std / math.sqrt(3)
        low, high = mean - half, mean + half
        if metric in {"pca_ev", "pca_rho"}:
            low, high = max(0, low), min(1, high)
        elif metric == "pca_beta":
            low = max(1e-3, low)
        layers.append(layer)
        means.append(mean)
        lows.append(low)
        highs.append(high)
    return tuple(np.asarray(values, dtype=float) for values in (layers, means, lows, highs))


def best_stats(payload: dict, metric: str):
    values = np.asarray(
        [finite(run["metrics"].get(metric)) for run in payload["evaluation_runs"]],
        dtype=float,
    )
    values = values[np.isfinite(values)]
    assert len(values) == 3
    mean = float(values.mean())
    half = float(T95_DF2 * values.std(ddof=1) / math.sqrt(3))
    low, high = mean - half, mean + half
    if metric in {"pca_ev", "pca_rho"}:
        low, high = max(0, low), min(1, high)
    elif metric == "pca_beta":
        low = max(0, low)
    return mean, low, high


def save(fig, category: str, name: str, *, dpi: int = 300) -> None:
    for extension in ("pdf", "png"):
        for directory in (
            FIGURES / extension / category,
            FIGURES / extension / "all",
        ):
            directory.mkdir(parents=True, exist_ok=True)
            fig.savefig(directory / f"{name}.{extension}", dpi=dpi)
    plt.close(fig)


def plot_layer_profiles(payloads: dict[str, dict]) -> None:
    log_payloads = load_log_spacing_payloads("numeric_independent")
    def draw_grid(model_names, columns, figsize, name):
        rows = math.ceil(len(model_names) / columns)
        fig, axes = plt.subplots(rows, columns, figsize=figsize, squeeze=False)
        for ax, model_name in zip(axes.flat, model_names):
            payload = payloads[model_name]
            log_payload = log_payloads[model_name]
            assert log_payload["target_layer"] == payload["best_layer"]
            beta_nonlinear, beta_log_linear = frozen_beta_values(log_payload)
            for metric, color in (
                ("pca_ev", "#0072B2"),
                ("pca_rho", "#D55E00"),
            ):
                layers, mean, low, high = layer_series(payload, metric)
                ax.plot(layers, mean, color=color, lw=1.0)
                ax.fill_between(
                    layers,
                    low,
                    high,
                    color=color,
                    alpha=0.16,
                    linewidth=0,
                )
            beta_ax = ax.twinx()
            layers, mean, low, high = layer_series(payload, "pca_beta")
            beta_ax.plot(layers, mean, color="#009E73", lw=1.0)
            beta_ax.fill_between(
                layers,
                low,
                high,
                color="#009E73",
                alpha=0.12,
                linewidth=0,
            )
            beta_ax.set_yscale("log")
            beta_ax.set_ylim(0.4, 10.5)
            beta_ax.axhline(1, color="#009E73", ls=":", lw=0.6, alpha=0.75)
            beta_ax.tick_params(
                axis="y",
                colors="#007A55",
                labelsize=9,
                pad=1,
                right=True,
                labelright=True,
            )
            beta_ax.spines["right"].set_visible(True)
            beta_ax.set_ylabel(r"$\beta_{\mathrm{nonlinear}}$", color="#007A55")
            ax.tick_params(axis="y", labelleft=True)
            ax.set_xlabel(r"Layer $\ell$")
            ax.set_ylabel(r"$\sigma^2,\ |\rho_s|$")
            ax.set_title(
                short_model_label(MODEL_META[model_name][0])
                + "\n"
                + rf"$\beta_{{\mathrm{{NL}}}}/\beta_{{\log}}"
                + rf"={beta_nonlinear.mean():.2f}/{beta_log_linear.mean():.2f}$",
                pad=3,
                fontsize=9,
            )
            ax.set_ylim(0, 1.02)
            ax.grid(True, color="#D9D9D9", lw=0.5, alpha=0.7)
        for ax in axes.flat[len(model_names):]:
            ax.axis("off")
        fig.legend(
            handles=[
                Line2D([], [], color="#0072B2", lw=1.2, label=r"$\sigma^2$"),
                Line2D([], [], color="#D55E00", lw=1.2, label=r"$|\rho_s|$"),
                Line2D(
                    [],
                    [],
                    color="#009E73",
                    lw=1.2,
                    label=r"$\beta_{\mathrm{nonlinear}}$",
                ),
            ],
            loc="lower center",
            bbox_to_anchor=(0.5, 0.008),
            ncol=3,
            frameon=False,
        )
        fig.subplots_adjust(
            left=0.055,
            right=0.965,
            top=0.985,
            bottom=0.10,
            hspace=1.20,
            wspace=0.72,
        )
        save(fig, "layer_profiles", name)

    draw_grid(MODEL_ORDER, 4, (7.0, 8.2), "layer_profiles_pca_joint")


def plot_normalized_depth(payloads: dict[str, dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.4), sharex=True)
    colors = mpl.colormaps["turbo"](np.linspace(0.03, 0.97, len(MODEL_ORDER)))
    styles = ("-", "--", "-.", ":")
    for index, model_name in enumerate(MODEL_ORDER):
        payload = payloads[model_name]
        max_layer = max(int(layer) for layer in payload["layers"])
        for ax, metric in zip(axes, ("pca_rho", "pca_ev")):
            layers, mean, low, high = layer_series(payload, metric)
            depth = layers / max_layer
            ax.plot(
                depth,
                mean,
                color=colors[index],
                ls=styles[index % len(styles)],
                lw=1.05,
                label=MODEL_META[model_name][0],
            )
            ax.fill_between(depth, low, high, color=colors[index], alpha=0.045, linewidth=0)
    for ax, title, ylabel in zip(
        axes,
        (r"(a) Monotonicity", r"(b) Explained variance"),
        (r"$|\rho_s|$", r"$\sigma^2$"),
    ):
        ax.set_title(title)
        ax.set_xlabel(r"Normalized transformer depth $\ell/L$")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.grid(True, color="#D9D9D9", lw=0.45, alpha=0.75)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=6,
        frameon=False,
        fontsize=9,
        columnspacing=1.05,
        handlelength=2.0,
    )
    fig.subplots_adjust(left=0.055, right=0.995, top=0.94, bottom=0.24, wspace=0.14)
    save(fig, "normalized_depth", "normalized_depth")


def write_depth_rank_tables(payloads: dict[str, dict]) -> None:
    labels = {
        "joint_q": r"Joint $Q=\sqrt{\sigma^2|\rho_s|}$",
        "pca_ev": r"Explained variance $\sigma^2$",
        "pca_rho": r"Monotonicity $|\rho_s|$",
    }
    rows = []
    for model_name in MODEL_ORDER:
        payload = payloads[model_name]
        max_layer = max(int(layer) for layer in payload["layers"])
        ranked = {
            "joint_q": sorted(
                (
                    (float(item["Q_median"]), int(layer))
                    for layer, item in payload["selection_layer_scores"].items()
                    if int(layer) > 0
                ),
                key=lambda item: (-item[0], item[1]),
            ),
        }
        for metric in ("pca_ev", "pca_rho"):
            ranked[metric] = sorted(
                (
                    (
                        abs(finite(item[metric]["mean"]))
                        if metric == "pca_rho"
                        else finite(item[metric]["mean"]),
                        int(layer),
                    )
                    for layer, item in payload["layers"].items()
                    if int(layer) > 0 and metric in item
                ),
                key=lambda item: (-item[0], item[1]),
            )
        for metric, values in ranked.items():
            for rank, (value, layer) in enumerate(values[:3], start=1):
                depth = layer / max_layer
                region = "Early" if depth <= 1 / 3 else "Middle" if depth <= 2 / 3 else "Late"
                rows.append(
                    {
                        "model": MODEL_META[model_name][0],
                        "metric": metric,
                        "rank": rank,
                        "layer": layer,
                        "max_layer": max_layer,
                        "normalized_depth": depth,
                        "region": region,
                        "value": value,
                    }
                )

    with (DATA / "normalized_depth_ranked_layers.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

    tex = TABLES / "normalized_depth_rank_tables.tex"
    with tex.open("w") as handle:
        for rank, ordinal in ((1, "Highest"), (2, "Second-highest"), (3, "Third-highest")):
            handle.write(r"\begin{table}[h!]" + "\n")
            handle.write(r"\centering" + "\n")
            handle.write(r"\begin{tabular}{@{}lrrrr@{}}" + "\n")
            handle.write(r"\toprule" + "\n")
            handle.write(
                r"Layer criterion & Early & Middle & Late & Total \\"
                + "\n"
            )
            handle.write(r"\midrule" + "\n")
            for metric in labels:
                counts = {
                    region: sum(
                        row["rank"] == rank
                        and row["metric"] == metric
                        and row["region"] == region
                        for row in rows
                    )
                    for region in ("Early", "Middle", "Late")
                }
                handle.write(
                    f"{labels[metric]} & {counts['Early']} & {counts['Middle']} & "
                    f"{counts['Late']} & {sum(counts.values())} "
                    + r"\\"
                    + "\n"
                )
            handle.write(r"\bottomrule" + "\n")
            handle.write(r"\end{tabular}" + "\n")
            handle.write(
                rf"\caption{{{ordinal}-ranked layer locations across the "
                rf"{len(MODEL_ORDER)} models.}}"
                + "\n"
            )
            handle.write(rf"\label{{tab:normalized-depth-rank-{rank}}}" + "\n")
            handle.write(r"\end{table}" + "\n\n")

    (TABLES / "normalized_depth_rank_tables_document.tex").write_text(
        r"""\documentclass[10pt]{article}
\usepackage[T1]{fontenc}
\usepackage[letterpaper,margin=0.8in]{geometry}
\usepackage{booktabs}
\begin{document}
\noindent Early: $0<\ell/L\leq1/3$; middle:
$1/3<\ell/L\leq2/3$; late: $2/3<\ell/L\leq1$. Layer 0 is excluded.
Metrics are computed over selection seeds 42--44. Ties are ordered by the
lower layer index.
\input{normalized_depth_rank_tables.tex}
\end{document}
"""
    )


def write_manifold_figure(payloads: dict[str, dict]) -> None:
    def write(model_names, name, *, max_cols=4, figure_width=7.0):
        prepared = []
        for model_name in model_names:
            payload = payloads[model_name]
            prepared.append(
                {
                    **payload,
                    "config": {
                        **payload["config"],
                        "model_name": short_model_label(MODEL_META[model_name][0]),
                    },
                }
            )
        with tempfile.TemporaryDirectory() as tmp:
            paths = _write_manifold_visualizations(
                prepared,
                Path(tmp),
                max_cols=max_cols,
                figure_width=figure_width,
            )
            for extension in ("pdf", "png"):
                source = Path(paths[f"manifold_3d_clean_{extension}"])
                for directory in (
                    FIGURES / extension / "manifold_3d",
                    FIGURES / extension / "all",
                ):
                    directory.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, directory / f"{name}.{extension}")

    write(MODEL_ORDER, "manifold_3d", max_cols=5, figure_width=7.0)


def write_pca_variance_table(payloads: dict[str, dict]) -> None:
    rows = []
    for model_name in MODEL_ORDER:
        payload = payloads[model_name]
        row = {
            "model": MODEL_META[model_name][0],
            "layer": int(payload["best_layer"]),
        }
        for metric, prefix in (
            ("pca_var_1", "pc1"),
            ("pca_var_first3", "pc1_3"),
        ):
            values = np.asarray(
                [finite(run["metrics"][metric]) for run in payload["evaluation_runs"]],
                dtype=float,
            )
            mean = float(values.mean())
            std = float(values.std(ddof=1))
            half = float(T95_DF2 * std / math.sqrt(len(values)))
            row.update(
                {
                    f"{prefix}_mean": mean,
                    f"{prefix}_std": std,
                    f"{prefix}_ci95_low": max(0.0, mean - half),
                    f"{prefix}_ci95_high": min(1.0, mean + half),
                }
            )
        rows.append(row)

    with (DATA / "pca_explained_variance_pc1_pc1_3.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

    def cell(row, prefix):
        return (
            rf"${row[f'{prefix}_mean']:.2f}\pm{row[f'{prefix}_std']:.2f}$ "
            rf"$[{row[f'{prefix}_ci95_low']:.2f},{row[f'{prefix}_ci95_high']:.2f}]$"
        )

    table = TABLES / "pca_explained_variance_pc1_pc1_3.tex"
    with table.open("w") as handle:
        handle.write(r"\begin{longtable}{@{}lccc@{}}" + "\n")
        handle.write(
            r"\caption{Explained variance at the frozen joint-selected layer. "
            r"Values are mean $\pm$ standard deviation with 95\% $t$ confidence "
            r"intervals over evaluation seeds 45--47.}"
            r"\label{tab:pca-variance-pc1-pc1-3}\\"
            + "\n"
        )
        handle.write(r"\toprule" + "\n")
        handle.write(
            r"Model & $L^*$ & PC1 & cumulative PC1--PC3 \\" + "\n"
        )
        handle.write(r"\midrule" + "\n")
        handle.write(r"\endfirsthead" + "\n")
        handle.write(r"\toprule" + "\n")
        handle.write(
            r"Model & $L^*$ & PC1 & cumulative PC1--PC3 \\" + "\n"
        )
        handle.write(r"\midrule" + "\n")
        handle.write(r"\endhead" + "\n")
        for index, row in enumerate(rows):
            handle.write(
                f"{row['model']} & {row['layer']} & {cell(row, 'pc1')} & "
                f"{cell(row, 'pc1_3')} "
                + r"\\"
                + "\n"
            )
            if (
                index < len(rows) - 1
                and MODEL_META[MODEL_ORDER[index]][1]
                != MODEL_META[MODEL_ORDER[index + 1]][1]
            ):
                handle.write(r"\midrule" + "\n")
        handle.write(r"\bottomrule" + "\n")
        handle.write(r"\end{longtable}" + "\n")

    (TABLES / "pca_explained_variance_pc1_pc1_3_document.tex").write_text(
        r"""\documentclass[10pt]{article}
\usepackage[T1]{fontenc}
\usepackage[letterpaper,margin=0.7in]{geometry}
\usepackage{booktabs,longtable}
\begin{document}
\small
\input{pca_explained_variance_pc1_pc1_3.tex}
\end{document}
"""
    )


def plot_spacing_estimator_comparison(
    payloads: dict[str, dict], corpora: dict[str, dict]
) -> None:
    log_payloads = load_log_spacing_payloads("numeric_independent")

    rows = []
    fits_by_model = {}
    for model_name in MODEL_ORDER:
        payload = log_payloads[model_name]
        assert payload["target_layer"] == payloads[model_name]["best_layer"]
        seed_fits = []
        for run in sorted(payload["runs"], key=lambda item: item["seed"]):
            gaps = np.asarray(run["group_gaps_pc1"], dtype=float)
            positions = np.asarray(run["spacing_positions"], dtype=float)
            beta_expo, scale_expo, r2_expo = fit_spacing_direct(
                gaps, positions=positions
            )
            beta_log, scale_log, r2_log_raw = fit_spacing_log(
                gaps, positions=positions
            )
            seed_fits.append(
                {
                    "seed": run["seed"],
                    "gaps": gaps,
                    "positions": positions,
                    "beta_expo": beta_expo,
                    "scale_expo": scale_expo,
                    "r2_expo": r2_expo,
                    "beta_log": beta_log,
                    "scale_log": scale_log,
                    "r2_log_raw": r2_log_raw,
                    "r2_log": run["r2_beta_log"],
                }
            )
        fits_by_model[model_name] = seed_fits
        rows.append(
            {
                "model": MODEL_META[model_name][0],
                "corpus": MODEL_META[model_name][1],
                "layer": payload["target_layer"],
                "alpha": corpora[MODEL_META[model_name][1]]["alpha"],
                "rho": np.asarray([abs(run["rho"]) for run in payload["runs"]]),
                "ev": np.asarray(
                    [run["explained_variance"] for run in payload["runs"]]
                ),
                "beta_expo": np.asarray(
                    [item["beta_expo"] for item in seed_fits]
                ),
                "beta_log": np.asarray([item["beta_log"] for item in seed_fits]),
                "r2_expo": np.asarray([item["r2_expo"] for item in seed_fits]),
                "r2_log": np.asarray([item["r2_log"] for item in seed_fits]),
            }
        )

    with (DATA / "all_models_spacing_estimators.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "model",
                "corpus",
                "frozen_layer",
                "alpha",
                "rho_mean",
                "rho_std",
                "ev_mean",
                "ev_std",
                "beta_expo_mean",
                "beta_expo_std",
                "r2_expo_mean",
                "r2_expo_std",
                "beta_log_mean",
                "beta_log_std",
                "r2_log_mean",
                "r2_log_std",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row["model"],
                    row["corpus"],
                    row["layer"],
                    row["alpha"],
                    row["rho"].mean(),
                    row["rho"].std(ddof=1),
                    row["ev"].mean(),
                    row["ev"].std(ddof=1),
                    row["beta_expo"].mean(),
                    row["beta_expo"].std(ddof=1),
                    row["r2_expo"].mean(),
                    row["r2_expo"].std(ddof=1),
                    row["beta_log"].mean(),
                    row["beta_log"].std(ddof=1),
                    row["r2_log"].mean(),
                    row["r2_log"].std(ddof=1),
                ]
            )

    table = TABLES / "all_models_spacing_estimators.tex"
    with table.open("w") as handle:
        handle.write(
            r"""\begin{table*}[t]
\caption{Number-line geometry at the frozen joint-selected layer $L^*$. Cells report mean $\pm$ standard deviation and 95\% $t$ confidence interval (second line) over evaluation seeds 45--47. The two goodness-of-fit values are evaluated in their estimators' native raw-gap and log-gap spaces; corpus headers give $\alpha$ from $\mathrm{count}(N)\propto N^\alpha$.}
\label{tab:all-models-spacing-estimators}
\centering
\setlength{\tabcolsep}{4.5pt}
\setlength{\aboverulesep}{1pt}
\setlength{\belowrulesep}{1pt}
\renewcommand{\arraystretch}{0.95}
\begin{tabular}{@{}lccccccc@{}}
\toprule
Model & $L^*$ & $|\rho_s|$ & $\sigma^2$
& \multicolumn{2}{c}{Nonlinear fit}
& \multicolumn{2}{c}{Log-linear fit} \\
\cmidrule(lr){5-6}\cmidrule(l){7-8}
& & & & $\beta$ (nonlinear) & $R^2$ (raw)
& $\beta$ (log-linear) & $R^2$ (log) \\
\midrule
"""
        )
        corpus_order = tuple(dict.fromkeys(row["corpus"] for row in rows))
        for corpus_index, corpus in enumerate(corpus_order):
            if corpus_index:
                handle.write(r"\midrule" + "\n")
            corpus_rows = [row for row in rows if row["corpus"] == corpus]
            handle.write(
                rf"\multicolumn{{8}}{{@{{}}l}}{{\textbf{{{latex_escape(corpus)}}}"
                rf"\quad ($\alpha={corpus_rows[0]['alpha']:.2f}$)}} \\"
                + "\n"
            )
            for row in corpus_rows:
                handle.write(
                    f"{latex_escape(row['model'])} & {row['layer']} & "
                    f"{format_stats(row['rho'], 'pca_rho')} & "
                    f"{format_stats(row['ev'], 'pca_ev')} & "
                    f"{format_stats(row['beta_expo'], 'pca_beta')} & "
                    f"{format_stats(row['r2_expo'], 'r2_expo')} & "
                    f"{format_stats(row['beta_log'], 'pca_beta')} & "
                    f"{format_stats(row['r2_log'], 'r2_log')} "
                    + r"\\"
                    + "\n"
                )
        handle.write(
            r"\bottomrule" + "\n" + r"\end{tabular}" + "\n" + r"\end{table*}" + "\n"
        )
    (TABLES / "all_models_spacing_estimators_document.tex").write_text(
        r"""\documentclass[10pt,twocolumn]{article}
\usepackage[T1]{fontenc}
\usepackage[letterpaper,margin=0.7in]{geometry}
\usepackage{booktabs}
\begin{document}
\small
\input{all_models_spacing_estimators.tex}
\clearpage
\end{document}
"""
    )

    gap_labels = (r"$G_1\!\to\!G_2$", r"$G_2\!\to\!G_3$", r"$G_3\!\to\!G_4$")

    def draw_panel(ax, model_name, compact=False):
        scale = 2.2 if compact else 1.0
        seed_fits = fits_by_model[model_name]
        positions = seed_fits[0]["positions"]
        x_curve = np.linspace(positions[0], positions[-1], 200)
        observed = np.vstack([item["gaps"] for item in seed_fits])
        expo_curves = np.vstack(
            [
                item["scale_expo"] * item["beta_expo"] ** x_curve
                for item in seed_fits
            ]
        )
        log_curves = np.vstack(
            [
                item["scale_log"] * item["beta_log"] ** x_curve
                for item in seed_fits
            ]
        )
        for curves, color, line_style in (
            (expo_curves, "#0072B2", "-"),
            (log_curves, "#D55E00", "--"),
        ):
            mean = curves.mean(axis=0)
            half = T95_DF2 * curves.std(axis=0, ddof=1) / math.sqrt(3)
            ax.fill_between(
                x_curve,
                np.maximum(0, mean - half),
                mean + half,
                color=color,
                alpha=0.16,
                linewidth=0,
            )
            ax.plot(x_curve, mean, color=color, ls=line_style, lw=1.35 * scale)

        observed_mean = observed.mean(axis=0)
        observed_half = T95_DF2 * observed.std(axis=0, ddof=1) / math.sqrt(3)
        ax.errorbar(
            positions,
            observed_mean,
            yerr=observed_half,
            fmt="o",
            color="black",
            markerfacecolor="white",
            markeredgewidth=0.9 * scale,
            markersize=3.8 * scale,
            elinewidth=0.8 * scale,
            capsize=2.0 * scale,
            zorder=3,
        )

        beta_expo = np.asarray([item["beta_expo"] for item in seed_fits])
        beta_log = np.asarray([item["beta_log"] for item in seed_fits])
        if compact:
            def compact_stat(values):
                mean = values.mean()
                std = values.std(ddof=1)
                precision = 1 if max(abs(mean), abs(std)) >= 2 else 2
                mean_text = f"{mean:.{precision}f}".lstrip("0")
                std_text = f"{std:.{precision}f}".lstrip("0")
                return rf"${mean_text}\!\pm\!{std_text}$"

            compact_labels = {
                "tiiuae/falcon-rw-1b": "Fal1",
                "tiiuae/falcon-rw-7b": "Fal7",
                "togethercomputer/RedPajama-INCITE-Base-3B-v1": "INC3",
                "togethercomputer/RedPajama-INCITE-7B-Base": "INC7",
                "allenai/OLMo-7B": "OM7",
                "allenai/OLMo-7B-Twin-2T": "OMT",
                "bigcode/starcoderbase-1b": "SC1",
                "bigcode/starcoderbase-3b": "SC3",
                "bigcode/starcoderbase-7b": "SC7",
                "bigcode/starcoderbase": "SC15",
                "openlm-research/open_llama_3b": "OL3",
                "openlm-research/open_llama_7b": "OL7",
                "openlm-research/open_llama_13b": "OL13",
                "LLM360/Amber": "Amber",
                "LLM360/Crystal": "Crystal",
                "LLM360/K2": "K2",
                "allenai/Olmo-3-1125-32B": "OM3",
                "KnutJaegersberg/btlm-3b-8k-base": "BTLM",
                "llm-jp/llm-jp-3-1.8b": "JP1.8",
                "llm-jp/llm-jp-3-3.7b": "JP3.7",
                "llm-jp/llm-jp-3-7.2b": "JP7.2",
                "llm-jp/llm-jp-3-13b": "JP13",
            }
            ax.set_title(
                compact_labels[model_name],
                pad=22 * scale,
                fontsize=20,
            )
            ax.text(
                0.5,
                1.25,
                compact_stat(beta_expo),
                color="#0072B2",
                transform=ax.transAxes,
                ha="center",
                va="bottom",
                fontsize=20,
                clip_on=False,
            )
            ax.text(
                0.5,
                1.08,
                compact_stat(beta_log),
                color="#D55E00",
                transform=ax.transAxes,
                ha="center",
                va="bottom",
                fontsize=20,
                clip_on=False,
            )
        else:
            ax.text(
                0.02,
                0.96,
                rf"$\beta_{{\mathrm{{NL}}}}"
                rf"={beta_expo.mean():.2f}\pm{beta_expo.std(ddof=1):.2f}$",
                color="#0072B2",
                transform=ax.transAxes,
                va="top",
                fontsize=9,
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.78,
                    "pad": 0.4,
                },
            )
            ax.text(
                0.02,
                0.70,
                rf"$\beta_{{\log}}"
                rf"={beta_log.mean():.2f}\pm{beta_log.std(ddof=1):.2f}$",
                color="#D55E00",
                transform=ax.transAxes,
                va="top",
                fontsize=9,
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.78,
                    "pad": 0.4,
                },
            )
            ax.set_title(
                short_model_label(MODEL_META[model_name][0])
                + rf"  $(L^*={payloads[model_name]['best_layer']})$",
                pad=3,
                fontsize=9,
            )
        ax.set_xticks(positions, ("1", "2", "3") if compact else gap_labels)
        if not compact:
            ax.set_xlabel(r"Transition $i$", fontsize=9, labelpad=1)
            ax.set_ylabel(r"Gap $d_i$", fontsize=9, labelpad=1)
        ax.tick_params(axis="both", labelsize=20 if compact else 9)
        ax.grid(True, color="#D9D9D9", lw=0.5 * scale, alpha=0.75)

    handles = (
        Line2D(
            [], [], color="black", marker="o", markerfacecolor="white", lw=0,
            label="observed mean $\\pm$ 95% CI",
        ),
        Line2D(
            [],
            [],
            color="#0072B2",
            lw=1.5,
            label=r"$\beta_{\mathrm{nonlinear}}$ fit $\pm$ 95% CI",
        ),
        Line2D(
            [],
            [],
            color="#D55E00",
            ls="--",
            lw=1.5,
            label=r"$\beta_{\mathrm{log\!-\!linear}}$ fit $\pm$ 95% CI",
        ),
    )

    def draw_grid(model_names, columns, figsize, name, compact=False):
        grid_rows = math.ceil(len(model_names) / columns)
        fig, axes = plt.subplots(grid_rows, columns, figsize=figsize, squeeze=False)
        for index, (ax, model_name) in enumerate(zip(axes.flat, model_names)):
            draw_panel(ax, model_name, compact=compact)
            if compact:
                ax.tick_params(labelleft=index % columns == 0)
        unused = list(axes.flat[len(model_names):])
        for ax in unused:
            ax.axis("off")
        if compact:
            fig.legend(
                handles=handles,
                loc="lower center",
                bbox_to_anchor=(0.5, 0.01),
                ncol=3,
                frameon=False,
                fontsize=20,
            )
            fig.supxlabel(r"Adjacent transition $i$", fontsize=20, y=0.15)
            fig.supylabel(r"Group-mean distance $d_i$", fontsize=20, x=0.008)
        else:
            unused[0].legend(
                handles=handles, loc="center", ncol=1, frameon=False, fontsize=9
            )
        fig.subplots_adjust(
            left=0.055 if compact else 0.085,
            right=0.995,
            bottom=0.22 if compact else 0.075,
            top=0.86 if compact else 0.985,
            hspace=1.35 if compact else 0.76,
            wspace=0.34 if compact else 0.38,
        )
        save(fig, "estimator_comparison", name, dpi=600)

    draw_grid(
        MODEL_ORDER,
        11,
        (15.5, 7.8),
        "all_models_spacing_estimators",
        compact=True,
    )

    with (DATA / "alpha_beta_all_models_estimators.csv").open(
        "w", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "model",
                "corpus",
                "alpha",
                "beta_expo_mean",
                "beta_expo_std",
                "beta_log_mean",
                "beta_log_std",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row["model"],
                    row["corpus"],
                    corpora[row["corpus"]]["alpha"],
                    row["beta_expo"].mean(),
                    row["beta_expo"].std(ddof=1),
                    row["beta_log"].mean(),
                    row["beta_log"].std(ddof=1),
                ]
            )

    fig, axes = plt.subplots(2, 1, figsize=(6.9, 7.4), sharex=True)
    marker_cycle = ("o", "s", "^", "D", "P", "X", "v", "*", "h", ">")
    corpus_names = sorted(
        {row["corpus"] for row in rows},
        key=lambda name: corpora[name]["alpha"],
    )
    for ax, key, title, ylabel in (
        (
            axes[0],
            "beta_expo",
            "(a) Direct nonlinear fit",
            r"scaling factor $\beta_{\mathrm{expo}}$",
        ),
        (
            axes[1],
            "beta_log",
            "(b) Log-OLS fit",
            r"scaling factor $\beta_{\log}$",
        ),
    ):
        model_x, model_y = [], []
        for corpus in corpus_names:
            corpus_rows = sorted(
                (row for row in rows if row["corpus"] == corpus),
                key=lambda row: row[key].mean(),
            )
            offsets = (
                np.linspace(-0.003, 0.003, len(corpus_rows))
                if len(corpus_rows) > 1
                else [0]
            )
            for index, (row, offset) in enumerate(zip(corpus_rows, offsets)):
                values = row[key]
                x = corpora[corpus]["alpha"] + offset
                mean = float(values.mean())
                std = float(values.std(ddof=1))
                marker = marker_cycle[index % len(marker_cycle)]
                ax.errorbar(
                    x,
                    mean,
                    yerr=([min(std, mean * 0.95)], [std]),
                    fmt=marker,
                    color=CORPUS_COLORS[corpus],
                    markeredgecolor="white",
                    markeredgewidth=0.55,
                    markersize=6,
                    elinewidth=0.8,
                    capsize=2,
                    zorder=3,
                )
                label = (
                    row["model"]
                    .replace("StarCoderBase", "SCB")
                    .replace("Falcon-RW", "Falcon")
                    .replace("LLM360/", "")
                    .replace("LLM-JP-3-", "JP-")
                    .replace("OLMo-7B-Twin-2T", "OLMo-Twin")
                    .replace("OLMo-7B-2T", "OLMo-7B")
                    .replace("BTLM-3B-8K", "BTLM-3B")
                )
                ax.annotate(
                    label,
                    (x, mean),
                    xytext=(4, 11 * (index - (len(corpus_rows) - 1) / 2)),
                    textcoords="offset points",
                    fontsize=9,
                )
                model_x.append(corpora[corpus]["alpha"])
                model_y.append(mean)

        model_x = np.asarray(model_x)
        model_y = np.asarray(model_y)
        fit = linregress(model_x, model_y)
        ax.text(
            0.02,
            0.97,
            rf"model means: $r={fit.rvalue:.2f}$, "
            rf"$\rho_s={spearmanr(model_x, model_y).statistic:.2f}$",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9,
        )
        ax.text(
            0.98,
            0.97,
            r"error bars: $\pm1$ SD",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
        )
        ax.axhline(1, color="0.50", ls=":", lw=0.8)
        ax.set_title(title, pad=5)
        ax.set_xlabel(r"signed corpus exponent $\alpha$")
        ax.set_ylabel(ylabel)
        ax.grid(True, color="#D9D9D9", lw=0.45, alpha=0.75)
    axes[0].set_ylim(bottom=0)
    axes[1].set_yscale("log")

    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                ls="none",
                color=CORPUS_COLORS[name],
                label=CORPUS_SHORT[name],
                markersize=5,
            )
            for name in corpus_names
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=5,
        frameon=False,
        fontsize=9,
    )
    fig.subplots_adjust(left=0.10, right=0.995, bottom=0.08, top=0.84, hspace=0.30)
    save(
        fig,
        "alpha_beta",
        "alpha_beta_all_22_models_estimators",
        dpi=600,
    )

    corpus_rows = []
    for corpus in corpus_names:
        corpus_models = [
            row
            for row in rows
            if row["corpus"] == corpus and row["model"] != "OLMo-3-32B"
        ]
        if not corpus_models:
            continue
        corpus_rows.append(
            {
                "corpus": corpus,
                "alpha": corpora[corpus]["alpha"],
                "models": len(corpus_models),
                "beta_expo": np.vstack(
                    [row["beta_expo"] for row in corpus_models]
                ).mean(axis=0),
                "beta_log": np.vstack(
                    [row["beta_log"] for row in corpus_models]
                ).mean(axis=0),
            }
        )

    with (DATA / "alpha_beta_corpus_means_estimators.csv").open(
        "w", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "corpus",
                "models",
                "alpha",
                "beta_expo_mean",
                "beta_expo_std",
                "beta_log_mean",
                "beta_log_std",
            ]
        )
        for row in corpus_rows:
            writer.writerow(
                [
                    row["corpus"],
                    row["models"],
                    row["alpha"],
                    row["beta_expo"].mean(),
                    row["beta_expo"].std(ddof=1),
                    row["beta_log"].mean(),
                    row["beta_log"].std(ddof=1),
                ]
            )

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 4.4), sharex=True)
    for ax, key, title, ylabel in (
        (
            axes[0],
            "beta_expo",
            "(a) Direct nonlinear fit",
            r"corpus-mean scaling factor $\beta_{\mathrm{NL}}$",
        ),
        (
            axes[1],
            "beta_log",
            "(b) Log-OLS fit",
            r"corpus-mean scaling factor $\beta_{\log}$",
        ),
    ):
        x = np.asarray([row["alpha"] for row in corpus_rows])
        y = np.asarray([row[key].mean() for row in corpus_rows])
        for index, row in enumerate(corpus_rows):
            values = row[key]
            ax.errorbar(
                row["alpha"],
                values.mean(),
                yerr=values.std(ddof=1),
                fmt=marker_cycle[index % len(marker_cycle)],
                color=CORPUS_COLORS[row["corpus"]],
                markeredgecolor="white",
                markeredgewidth=0.6,
                markersize=6.5,
                elinewidth=0.9,
                capsize=2.2,
                zorder=3,
            )

        fit = linregress(x, y)
        xline = np.linspace(x.min(), x.max(), 100)
        ax.plot(xline, fit.intercept + fit.slope * xline, "k--", lw=0.9)
        ax.text(
            0.02,
            0.97,
            rf"$r={fit.rvalue:.2f}$, "
            rf"$\rho_s={spearmanr(x, y).statistic:.2f}$",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9,
        )
        ax.text(
            0.98,
            0.97,
            r"error bars: $\pm1$ SD",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
        )
        ax.axhline(1, color="0.50", ls=":", lw=0.8)
        ax.set_title(title, pad=5)
        ax.set_xlabel(r"signed corpus exponent $\alpha$")
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
        ax.grid(True, color="#D9D9D9", lw=0.45, alpha=0.75)

    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                marker=marker_cycle[index % len(marker_cycle)],
                ls="none",
                color=CORPUS_COLORS[row["corpus"]],
                label=CORPUS_SHORT[row["corpus"]],
                markersize=5,
            )
            for index, row in enumerate(corpus_rows)
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=5,
        frameon=False,
        fontsize=9,
    )
    fig.subplots_adjust(left=0.08, right=0.995, bottom=0.14, top=0.82, wspace=0.23)
    save(
        fig,
        "alpha_beta",
        "alpha_beta_corpus_means_estimators",
        dpi=600,
    )


def write_five_experiment_estimator_table(
    experiments: dict[str, dict[str, dict]],
) -> None:
    rows = []
    log_experiments = {
        experiment: load_log_spacing_payloads(experiment)
        for experiment in EXPERIMENTS
    }
    for model_name in MODEL_ORDER:
        for experiment, experiment_label in EXPERIMENTS.items():
            direct_payload = experiments[experiment][model_name]
            log_payload = log_experiments[experiment][model_name]
            assert log_payload["target_layer"] == direct_payload["best_layer"]
            beta_expo, beta_log = [], []
            for run in sorted(log_payload["runs"], key=lambda item: item["seed"]):
                gaps = np.asarray(run["group_gaps_pc1"], dtype=float)
                positions = np.asarray(run["spacing_positions"], dtype=float)
                beta_expo.append(
                    fit_spacing_direct(gaps, positions=positions)[0]
                )
                beta_log.append(fit_spacing_log(gaps, positions=positions)[0])
            rows.append(
                {
                    "model": MODEL_META[model_name][0],
                    "experiment": experiment_label,
                    "layer": direct_payload["best_layer"],
                    "beta_expo": np.asarray(beta_expo),
                    "beta_log": np.asarray(beta_log),
                }
            )

    with (DATA / "all_models_five_experiments_spacing_estimators.csv").open(
        "w", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "model",
                "experiment",
                "frozen_layer",
                "beta_expo_mean",
                "beta_expo_std",
                "beta_log_mean",
                "beta_log_std",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row["model"],
                    row["experiment"],
                    row["layer"],
                    row["beta_expo"].mean(),
                    row["beta_expo"].std(ddof=1),
                    row["beta_log"].mean(),
                    row["beta_log"].std(ddof=1),
                ]
            )

    table = TABLES / "all_models_five_experiments_spacing_estimators.tex"
    with table.open("w") as handle:
        handle.write(
            r"""\begin{longtable}{@{}llcrr@{}}
\caption{Scaling factors for all model and control-experiment combinations at their frozen joint-selected layers. $\beta_{\mathrm{expo}}$ is obtained by direct nonlinear least squares in raw gap space, whereas $\beta_{\log}$ is obtained by OLS in log-gap space. Values are mean $\pm$ standard deviation over evaluation seeds 45--47.}
\label{tab:all-models-five-experiments-spacing-estimators}\\
\toprule
Model & Experiment & $L^*$ & $\beta_{\mathrm{expo}}$ & $\beta_{\log}$ \\
\midrule
\endfirsthead
\toprule
Model & Experiment & $L^*$ & $\beta_{\mathrm{expo}}$ & $\beta_{\log}$ \\
\midrule
\endhead
"""
        )
        for index, row in enumerate(rows):
            first_experiment = index % len(EXPERIMENTS) == 0
            last_experiment = (index + 1) % len(EXPERIMENTS) == 0
            model = latex_escape(row["model"]) if first_experiment else ""
            row_end = r"\\" if last_experiment else r"\\*"
            handle.write(
                f"{model} & {latex_escape(row['experiment'])} & {row['layer']} & "
                rf"${row['beta_expo'].mean():.2f}\pm{row['beta_expo'].std(ddof=1):.2f}$ & "
                rf"${row['beta_log'].mean():.2f}\pm{row['beta_log'].std(ddof=1):.2f}$ {row_end}"
                + "\n"
            )
            if index < len(rows) - 1:
                if last_experiment:
                    handle.write(r"\midrule" + "\n")
                else:
                    handle.write(r"\cmidrule(lr){2-5}" + "\n")
        handle.write(r"\bottomrule" + "\n" + r"\end{longtable}" + "\n")

    (
        TABLES / "all_models_five_experiments_spacing_estimators_document.tex"
    ).write_text(
        r"""\documentclass[9pt]{article}
\usepackage[T1]{fontenc}
\usepackage[letterpaper,margin=0.55in]{geometry}
\usepackage{booktabs,longtable}
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.04}
\begin{document}
\footnotesize
\input{all_models_five_experiments_spacing_estimators.tex}
\end{document}
"""
    )


def plot_pca_scatter(payloads: dict[str, dict]) -> None:
    log_payloads = load_log_spacing_payloads("numeric_independent")
    def draw_grid(model_names, name, columns=3, figsize=None):
        rows = math.ceil(len(model_names) / columns)
        fig, axes = plt.subplots(
            rows,
            columns,
            figsize=figsize or (7.0, 1.8 * rows),
            squeeze=False,
        )
        for ax, model_name in zip(axes.flat, model_names):
            payload = payloads[model_name]
            log_payload = log_payloads[model_name]
            assert log_payload["target_layer"] == payload["best_layer"]
            beta_nonlinear, beta_log_linear = frozen_beta_values(log_payload)
            viz = payload["visualization"]
            answers = np.asarray(viz["answers"], dtype=float)
            coords = np.asarray(viz["coords"], dtype=float)
            groups = np.asarray(viz["groups"], dtype=int)
            for group, color in zip(range(1, 5), GROUP_COLORS):
                mask = groups == group
                ax.scatter(
                    np.log10(np.maximum(1, answers[mask])),
                    coords[mask, 0],
                    s=6,
                    color=color,
                    alpha=0.62,
                    linewidths=0,
                    rasterized=True,
                )
            rho = best_stats(payload, "pca_rho")[0]
            ev = best_stats(payload, "pca_ev")[0]
            ax.set_title(
                short_model_label(MODEL_META[model_name][0])
                + rf"  $(L^*={payload['best_layer']})$"
                + "\n"
                + rf"$|\rho_s|={rho:.2f},\ \sigma^2={ev:.2f}$"
                + "\n"
                + rf"$\beta_{{\mathrm{{NL}}}}/\beta_{{\log}}"
                + rf"={beta_nonlinear.mean():.2f}/{beta_log_linear.mean():.2f}$",
                fontsize=9,
                pad=2,
            )
            ax.set_xlabel(r"$\log_{10}(N)$")
            ax.set_ylabel(r"$\mathrm{PC1}(h_{L^*})$")
            ax.grid(True, color="#D9D9D9", lw=0.5, alpha=0.65)
        for ax in axes.flat[len(model_names):]:
            ax.axis("off")
        fig.legend(
            handles=[
                Line2D([], [], marker="o", ls="none", color=color, label=rf"$G_{group}$")
                for group, color in zip(range(1, 5), GROUP_COLORS)
            ],
            loc="lower center",
            bbox_to_anchor=(0.5, 0.002),
            ncol=4,
            frameon=False,
        )
        fig.subplots_adjust(
            left=0.09,
            right=0.995,
            top=0.985,
            bottom=0.07,
            hspace=1.55,
            wspace=0.42,
        )
        save(fig, "pca_scatter", name)

    draw_grid(MODEL_ORDER, "pca_scatter", columns=4, figsize=(7.0, 8.0))


def plot_tokenization() -> None:
    source = ROOT / "results/geometry/tokenization_controls/all_23_models/target_token_counts.csv"
    with source.open() as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if row["model"] in {v[0] for v in MODEL_META.values()}
            and not (int(row["group"]) == 1 and int(row["number"]) == 40)
        ]
    labels = [MODEL_META[model][0] for model in MODEL_ORDER]
    by_model = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_model[row["model"]][int(row["group"])].append(int(row["tokens"]))
    assert set(by_model) == set(labels)

    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA / f"target_token_counts_{len(MODEL_ORDER)}_models.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    for label in labels:
        for group in range(1, 5):
            values = np.asarray(by_model[label][group], dtype=float)
            mean, sd = float(values.mean()), float(values.std())
            summary.append(
                {
                    "model": label,
                    "group": group,
                    "mean": mean,
                    "sd": sd,
                    "min": values.min(),
                    "max": values.max(),
                }
            )

    y_max = max(int(row["tokens"]) for row in rows) + 1
    def draw_grid(plot_labels, name, columns=4, figsize=None):
        plot_rows = math.ceil(len(plot_labels) / columns)
        fig, axes = plt.subplots(
            plot_rows,
            columns,
            figsize=figsize or (7.0, 2.15 * plot_rows),
            sharex=True,
            sharey=True,
            squeeze=False,
        )
        rng = np.random.default_rng(42)
        for ax, label in zip(axes.flat, plot_labels):
            for group, color in zip(range(1, 5), TOKEN_COLORS):
                values = np.asarray(by_model[label][group], dtype=float)
                mean, sd = float(values.mean()), float(values.std())
                ax.scatter(
                    group + rng.uniform(-0.10, 0.10, len(values)),
                    values,
                    s=12,
                    color=color,
                    alpha=0.48,
                    linewidths=0,
                )
                ax.errorbar(
                    group,
                    mean,
                    yerr=sd,
                    fmt="D",
                    ms=4.5,
                    mfc="white",
                    mec="black",
                    color="black",
                    capsize=3,
                    lw=0.9,
                    zorder=5,
                )
                ax.text(
                    group,
                    min(mean + sd + 0.12 + 0.28 * (group % 2), y_max - 0.2),
                    rf"${mean:.2f}$",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )
            ax.set_title(short_model_label(label), fontsize=9, pad=3)
            ax.set_xlim(0.35, 4.65)
            ax.set_ylim(0.65, y_max)
            ax.grid(axis="y", color="#D9D9D9", lw=0.5)
            ax.set_xticks(
                range(1, 5),
                [rf"$G_{group}$" for group in range(1, 5)],
            )
            ax.set_xlabel(r"Group $G_i$", fontsize=9, labelpad=1)
            ax.set_ylabel("Tokens", fontsize=9, labelpad=1)
            ax.tick_params(labelbottom=True)
        for ax in axes.flat[len(plot_labels):]:
            ax.axis("off")
        fig.supxlabel(
            r"$G_1$: $[1:39]$; $G_2$: $[80:119]$; "
            r"$G_3$: $[980:1019]$; $G_4$: $[9980:10019]$",
            y=0.006,
        )
        fig.subplots_adjust(
            left=0.07,
            right=0.995,
            top=0.985,
            bottom=0.09,
            hspace=1.05,
            wspace=0.28,
        )
        save(fig, "tokenization", name)

    draw_grid(labels, "tokenization", columns=4, figsize=(7.0, 8.0))

    with (DATA / f"target_token_summary_{len(MODEL_ORDER)}_models.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)


def plot_datasets(corpora: dict[str, dict]) -> None:
    labels = list(corpora)
    counts = {label: _read_counts(corpora[label]["counts"], 0, 10000) for label in labels}
    rows = math.ceil(len(labels) / 2)

    fig, axes = plt.subplots(rows, 2, figsize=(6.9, 1.7 * rows + 0.55), squeeze=False)
    for ax, label in zip(axes.flat, labels):
        xs, ys, zipf, kl = _zipf_null(counts[label])
        ax.semilogy(xs, ys, color="black", lw=0.55, label="empirical")
        ax.semilogy(xs, zipf, color="#009E73", lw=0.95, ls="-.", label=r"Zipf $\propto1/(N+1)$")
        ax.set_title(
            label + "\n" + rf"$\alpha={corpora[label]['alpha']:.2f},\ D_{{KL}}={kl:.2f}$",
            fontsize=9,
            pad=4,
        )
        ax.set_xlabel(r"$N$")
        ax.set_ylabel(r"count$(N)$")
        ax.grid(True, which="both", color="#D9D9D9", lw=0.5, alpha=0.7)
    for ax in axes.flat[len(labels):]:
        ax.axis("off")
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.subplots_adjust(left=0.07, right=0.995, top=0.965, bottom=0.07, hspace=0.80, wspace=0.28)
    save(fig, "corpus_frequency", "corpus_frequency")

    fig, axes = plt.subplots(rows, 2, figsize=(6.9, 1.7 * rows + 0.55), squeeze=False)
    for ax, label in zip(axes.flat, labels):
        data = counts[label]
        xs = np.asarray(sorted(data))
        ys = np.asarray([data[n] for n in xs])
        hundred = (xs > 0) & (xs % 100 == 0)
        ten = (xs > 0) & (xs % 10 == 0) & ~hundred
        other = ~(hundred | ten)
        ax.semilogy(xs[other], ys[other], ".", color="#BBBBBB", ms=1.2, alpha=0.40, rasterized=True)
        ax.semilogy(xs[ten], ys[ten], "o", color="#56B4E9", ms=2.8, mfc="none", mew=0.6)
        ax.semilogy(xs[hundred], ys[hundred], "s", color="#CC79A7", ms=3.3)
        ax.set_title(label, fontsize=9)
        ax.set_xlabel(r"$N$")
        ax.set_ylabel(r"count$(N)$")
        ax.grid(True, which="both", color="#D9D9D9", lw=0.5, alpha=0.7)
    for ax in axes.flat[len(labels):]:
        ax.axis("off")
    fig.legend(
        handles=[
            Line2D([], [], marker=".", color="#BBBBBB", ls="none", label="other"),
            Line2D([], [], marker="o", color="#56B4E9", mfc="none", ls="none", label="10-multiple"),
            Line2D([], [], marker="s", color="#CC79A7", ls="none", label="100-multiple"),
        ],
        loc="lower center",
        ncol=3,
        frameon=False,
    )
    fig.subplots_adjust(left=0.07, right=0.995, top=0.985, bottom=0.07, hspace=0.55, wspace=0.28)
    save(fig, "round_numbers", "round_numbers")

    with (DATA / "corpus_alpha.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("dataset", "alpha", "alpha_r2", "method", "counts_path"),
        )
        writer.writeheader()
        for label, item in corpora.items():
            writer.writerow(
                {
                    "dataset": label,
                    "alpha": item["alpha"],
                    "alpha_r2": item["alpha_r2"],
                    "method": item["method"],
                    "counts_path": item["counts"].relative_to(ROOT),
                }
            )


def plot_alpha_beta(experiments: dict[str, dict[str, dict]], corpora: dict[str, dict]) -> None:
    selection, points = [], []
    estimator_points = []
    log_payloads = load_log_spacing_payloads("numeric_independent")
    for model_name, (model, corpus) in MODEL_META.items():
        numeric = [
            experiments[name][model_name]
            for name in ("numeric_independent", "numeric_paired")
        ]
        controls = [
            experiments[name][model_name]
            for name in (
                "letters_random_independent",
                "letters_random_paired",
                "letters_related",
            )
        ]
        numeric_rho = min(item["best_layer_metrics"]["pca_rho"]["mean"] for item in numeric)
        numeric_ev = min(item["best_layer_metrics"]["pca_ev"]["mean"] for item in numeric)
        control_rho = max(item["best_layer_metrics"]["pca_rho"]["mean"] for item in controls)
        r2_values = [
            float(run["metrics"]["pca_beta_r2"])
            for run in numeric[0]["evaluation_runs"]
        ]
        control_pass = (
            numeric_rho >= MIN_NUMERIC_RHO
            and numeric_ev >= MIN_NUMERIC_EV
            and numeric_rho - control_rho >= MIN_RHO_SEPARATION
        )
        r2_median = float(np.median(r2_values))
        training_stage_pass = model_name not in STAGED_TRAINING_EXCLUSIONS
        included = control_pass and r2_median > MIN_BETA_R2 and training_stage_pass
        selection.append(
            {
                "model": model,
                "model_name": model_name,
                "dataset": corpus,
                "alpha": corpora[corpus]["alpha"],
                "numeric_min_rho": numeric_rho,
                "numeric_min_ev": numeric_ev,
                "max_control_rho": control_rho,
                "rho_separation": numeric_rho - control_rho,
                "median_r2_beta": r2_median,
                "control_pass": control_pass,
                "r2_pass": r2_median > MIN_BETA_R2,
                "training_stage_pass": training_stage_pass,
                "included": included,
            }
        )
        if included:
            for run in numeric[0]["evaluation_runs"]:
                points.append(
                    {
                        "model": model,
                        "model_name": model_name,
                        "dataset": corpus,
                        "alpha": corpora[corpus]["alpha"],
                        "seed": run["seed"],
                        "beta": float(run["metrics"]["pca_beta"]),
                        "r2_beta": float(run["metrics"]["pca_beta_r2"]),
                    }
                )
            for run in log_payloads[model_name]["runs"]:
                gaps = np.asarray(run["group_gaps_pc1"], dtype=float)
                positions = np.asarray(run["spacing_positions"], dtype=float)
                estimator_points.append(
                    {
                        "model": model,
                        "dataset": corpus,
                        "seed": run["seed"],
                        "beta_expo": fit_spacing_direct(gaps, positions=positions)[0],
                        "beta_log": fit_spacing_log(gaps, positions=positions)[0],
                    }
                )

    for path, rows in (
        (DATA / "alpha_beta_model_selection.csv", selection),
        (DATA / "alpha_beta_seed_points.csv", points),
    ):
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)

    grouped = defaultdict(lambda: defaultdict(list))
    for row in points:
        grouped[row["dataset"]][row["model"]].append(row["beta"])
    corpus_medians = {
        corpus: float(np.median([np.mean(values) for values in models.values()]))
        for corpus, models in grouped.items()
    }
    with (DATA / "alpha_beta_corpus_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("dataset", "alpha", "models", "median_beta"),
        )
        writer.writeheader()
        for corpus in sorted(corpus_medians, key=lambda name: corpora[name]["alpha"]):
            writer.writerow(
                {
                    "dataset": corpus,
                    "alpha": corpora[corpus]["alpha"],
                    "models": len(grouped[corpus]),
                    "median_beta": corpus_medians[corpus],
                }
            )

    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    marker_cycle = ("o", "s", "^", "D", "P", "X", "v", "*", "h", ">")
    for corpus in sorted(grouped, key=lambda name: corpora[name]["alpha"]):
        color = CORPUS_COLORS[corpus]
        models = sorted(grouped[corpus])
        offsets = np.linspace(-0.0015, 0.0015, len(models)) if len(models) > 1 else [0]
        for index, (model, offset) in enumerate(zip(models, offsets)):
            values = np.asarray(grouped[corpus][model])
            x = corpora[corpus]["alpha"] + offset
            marker = marker_cycle[index % len(marker_cycle)]
            ax.scatter(
                x + np.linspace(-0.00015, 0.00015, len(values)),
                values,
                s=18,
                marker=marker,
                color=color,
                alpha=0.30,
                linewidths=0,
            )
            ax.vlines(x, values.min(), values.max(), color=color, lw=0.8, alpha=0.65)
            ax.scatter(
                x,
                values.mean(),
                s=54,
                marker=marker,
                color=color,
                edgecolor="white",
                linewidth=0.6,
                zorder=4,
            )
            ax.annotate(
                model,
                (x, values.mean()),
                xytext=(-4 if x > -1.32 else 4, 5 if index % 2 == 0 else -10),
                textcoords="offset points",
                ha="right" if x > -1.32 else "left",
                fontsize=9,
            )
        ax.scatter(
            corpora[corpus]["alpha"],
            corpus_medians[corpus],
            s=76,
            marker="D",
            facecolor="white",
            edgecolor=color,
            linewidth=1.5,
            zorder=5,
        )

    names = sorted(corpus_medians, key=lambda name: corpora[name]["alpha"])
    x = np.asarray([corpora[name]["alpha"] for name in names])
    y = np.asarray([corpus_medians[name] for name in names])
    fit = linregress(x, y)
    xline = np.linspace(x.min(), x.max(), 100)
    ax.plot(xline, fit.intercept + fit.slope * xline, "k--", lw=0.9)
    ax.text(
        0.02,
        0.98,
        rf"corpus medians: $r={fit.rvalue:.2f}$, "
        rf"$\rho_s={spearmanr(x, y).statistic:.2f}$",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
    )
    ax.axhline(1, color="0.55", ls=":", lw=0.8)
    ax.set_xlabel(r"signed corpus exponent $\alpha$")
    ax.set_ylabel(r"direct-fit PCA scaling factor $\beta$")
    ax.grid(True, color="#D9D9D9", lw=0.5, alpha=0.75)
    ax.legend(
        handles=[
            Line2D(
                [], [], marker="o", ls="none", color=CORPUS_COLORS[name],
                label=CORPUS_SHORT[name], markersize=4,
            )
            for name in names
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.18),
        ncol=min(3, len(names)),
        frameon=False,
    )
    fig.subplots_adjust(left=0.11, right=0.99, top=0.80, bottom=0.14)
    save(fig, "alpha_beta", "alpha_beta")

    grouped_estimators = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in estimator_points:
        for key in ("beta_expo", "beta_log"):
            grouped_estimators[row["dataset"]][row["model"]][key].append(row[key])

    corpus_estimators = []
    for corpus, models in grouped_estimators.items():
        corpus_estimators.append(
            {
                "corpus": corpus,
                "alpha": corpora[corpus]["alpha"],
                "models": len(models),
                **{
                    key: np.vstack(
                        [models[model][key] for model in sorted(models)]
                    ).mean(axis=0)
                    for key in ("beta_expo", "beta_log")
                },
            }
        )
    corpus_estimators.sort(key=lambda row: row["alpha"])

    with (DATA / "alpha_beta_filtered_corpus_estimators.csv").open(
        "w", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "corpus",
                "models",
                "alpha",
                "beta_expo_mean",
                "beta_expo_std",
                "beta_log_mean",
                "beta_log_std",
            ]
        )
        for row in corpus_estimators:
            writer.writerow(
                [
                    row["corpus"],
                    row["models"],
                    row["alpha"],
                    row["beta_expo"].mean(),
                    row["beta_expo"].std(ddof=1),
                    row["beta_log"].mean(),
                    row["beta_log"].std(ddof=1),
                ]
            )

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 4.25), sharex=True)
    for ax, key, title, ylabel in (
        (
            axes[0],
            "beta_expo",
            "(a) Direct nonlinear fit",
            r"corpus-mean scaling factor $\beta_{\mathrm{expo}}$",
        ),
        (
            axes[1],
            "beta_log",
            "(b) Log-OLS fit",
            r"corpus-mean scaling factor $\beta_{\log}$",
        ),
    ):
        x = np.asarray([row["alpha"] for row in corpus_estimators])
        y = np.asarray([row[key].mean() for row in corpus_estimators])
        for index, row in enumerate(corpus_estimators):
            values = row[key]
            ax.errorbar(
                row["alpha"],
                values.mean(),
                yerr=values.std(ddof=1),
                fmt=marker_cycle[index % len(marker_cycle)],
                color=CORPUS_COLORS[row["corpus"]],
                markeredgecolor="white",
                markeredgewidth=0.6,
                markersize=6.5,
                elinewidth=0.9,
                capsize=2.2,
                zorder=3,
            )
        fit = linregress(x, y)
        xline = np.linspace(x.min(), x.max(), 100)
        ax.plot(xline, fit.intercept + fit.slope * xline, "k--", lw=0.9)
        ax.text(
            0.02,
            0.97,
            rf"$r={fit.rvalue:.2f}$, "
            rf"$\rho_s={spearmanr(x, y).statistic:.2f}$",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9,
        )
        ax.axhline(1, color="0.50", ls=":", lw=0.8)
        ax.set_title(title, pad=5)
        ax.set_xlabel(r"signed corpus exponent $\alpha$")
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
        ax.grid(True, color="#D9D9D9", lw=0.5, alpha=0.75)

    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                marker=marker_cycle[index % len(marker_cycle)],
                ls="none",
                color=CORPUS_COLORS[row["corpus"]],
                label=CORPUS_SHORT[row["corpus"]],
                markersize=5,
            )
            for index, row in enumerate(corpus_estimators)
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    fig.subplots_adjust(left=0.08, right=0.995, bottom=0.14, top=0.82, wspace=0.23)
    save(
        fig,
        "alpha_beta",
        "alpha_beta_filtered_corpus_estimators",
        dpi=600,
    )


def latex_escape(text: str) -> str:
    return text.replace("&", r"\&").replace("_", r"\_").replace("%", r"\%")


def format_stats(values, metric: str) -> str:
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    std = float(values.std(ddof=1))
    half = float(T95_DF2 * std / math.sqrt(3))
    low, high = mean - half, mean + half
    if metric in {"pca_rho", "pca_ev"}:
        low, high = max(0, low), min(1, high)
    elif metric == "pca_beta":
        low = max(0, low)
    return rf"\shortstack{{${mean:.2f}\pm{std:.2f}$\\$[{low:.2f},{high:.2f}]$}}"


def write_table(experiments: dict[str, dict[str, dict]], corpora: dict[str, dict]) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    rows = []
    for model_name in MODEL_ORDER:
        model, corpus = MODEL_META[model_name]
        for experiment, experiment_label in EXPERIMENTS.items():
            payload = experiments[experiment][model_name]
            runs = payload["evaluation_runs"]
            row = {
                "model": model,
                "dataset": corpus,
                "alpha": corpora[corpus]["alpha"],
                "alpha_method": corpora[corpus]["method"],
                "experiment": experiment_label,
                "layer": payload["best_layer"],
            }
            for metric in ("pca_rho", "pca_ev", "pca_beta", "pca_beta_r2"):
                values = np.asarray([finite(run["metrics"][metric]) for run in runs])
                row[f"{metric}_mean"] = values.mean()
                row[f"{metric}_std"] = values.std(ddof=1)
                row[f"{metric}_ci95"] = T95_DF2 * values.std(ddof=1) / math.sqrt(3)
            rows.append(row)

    with (DATA / "all_models_five_experiments.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

    tex = TABLES / "all_models_five_experiments.tex"
    with tex.open("w") as handle:
        handle.write(r"""\begin{longtable}{@{}p{2.7cm}p{3.0cm}rp{3.35cm}rcccc@{}}
\caption{All completed model-control experiments. Each metric is reported as mean $\pm$ standard deviation with [95\% $t$ CI] over the three held-out evaluation seeds 45--47 at the frozen layer selected using seeds 42--44. All $\beta$ values use the direct nonlinear gap estimator.}
\label{tab:all-models-five-experiments}\\
\toprule
Model & Dataset & $\alpha$ & Experiment & $L^*$ & $|\rho_s|$ & $\sigma^2$ & $\beta$ & $R_\beta^2$\\
\midrule
\endfirsthead
\multicolumn{9}{c}{\tablename\ \thetable\ -- continued}\\
\toprule
Model & Dataset & $\alpha$ & Experiment & $L^*$ & $|\rho_s|$ & $\sigma^2$ & $\beta$ & $R_\beta^2$\\
\midrule
\endhead
\midrule
\multicolumn{9}{r}{Continued on next page}\\
\endfoot
\bottomrule
\endlastfoot
""")
        for model_index, model_name in enumerate(MODEL_ORDER):
            if model_index:
                handle.write(r"\midrule" + "\n")
            model, corpus = MODEL_META[model_name]
            alpha = corpora[corpus]["alpha"]
            for index, (experiment, experiment_label) in enumerate(EXPERIMENTS.items()):
                payload = experiments[experiment][model_name]
                runs = payload["evaluation_runs"]
                values = {
                    metric: [finite(run["metrics"][metric]) for run in runs]
                    for metric in ("pca_rho", "pca_ev", "pca_beta", "pca_beta_r2")
                }
                handle.write(
                    "{} & {} & {} & {} & {} & {} & {} & {} & {} \\\\\n".format(
                        latex_escape(model) if index == 0 else "",
                        latex_escape(corpus) if index == 0 else "",
                        f"${alpha:.2f}$" if index == 0 else "",
                        latex_escape(experiment_label),
                        payload["best_layer"],
                        format_stats(values["pca_rho"], "pca_rho"),
                        format_stats(values["pca_ev"], "pca_ev"),
                        format_stats(values["pca_beta"], "pca_beta"),
                        format_stats(values["pca_beta_r2"], "pca_beta_r2"),
                    )
                )
                if index < len(EXPERIMENTS) - 1:
                    handle.write(r"\cmidrule(lr){4-9}" + "\n")
        handle.write(r"\end{longtable}" + "\n")

    document = TABLES / "all_models_five_experiments_document.tex"
    document.write_text(
        r"""\documentclass[10pt]{article}
\usepackage[T1]{fontenc}
\usepackage[letterpaper,landscape,margin=0.38in]{geometry}
\usepackage{booktabs,longtable,array}
\setlength{\tabcolsep}{3.5pt}
\renewcommand{\arraystretch}{1.08}
\begin{document}
\scriptsize
\input{all_models_five_experiments.tex}
\end{document}
"""
    )


def main() -> None:
    for directory in (FIGURES, DATA, TABLES):
        directory.mkdir(parents=True, exist_ok=True)
    apply_aaai_style()
    experiments = load_payloads()
    corpora = load_corpora()
    numeric = experiments["numeric_independent"]
    plot_layer_profiles(numeric)
    plot_normalized_depth(numeric)
    write_depth_rank_tables(numeric)
    write_manifold_figure(numeric)
    write_pca_variance_table(numeric)
    plot_spacing_estimator_comparison(numeric, corpora)
    write_five_experiment_estimator_table(experiments)
    plot_pca_scatter(numeric)
    plot_tokenization()
    plot_datasets(corpora)
    plot_alpha_beta(experiments, corpora)
    write_table(experiments, corpora)
    print(f"Wrote AAAI result bundle to {OUT}")


if __name__ == "__main__":
    main()
