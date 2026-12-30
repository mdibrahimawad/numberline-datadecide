from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.stats import linregress, spearmanr, t

from number_analysis import _apply_neurips_style, _save


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/paper_figures/alpha_beta_control_r2_filtered"
MIN_RHO = 0.85
MIN_EV = 0.30
MIN_RHO_SEPARATION = 0.10
MIN_R2 = 0.30

EXPERIMENT_PATHS = {
    experiment: tuple(
        ROOT / path
        for path in (
            f"results/manifold_geometry/all23_controls_half1/{directory}/manifold_geometry_payloads.json",
            f"results/manifold_geometry/all23_controls_half2/{directory}/manifold_geometry_payloads.json",
            f"results/manifold_geometry/remaining_controls/olmo_3_32b/{directory}/manifold_geometry_payloads.json",
            f"results/manifold_geometry/remaining_controls/openllama_13b/{directory}/manifold_geometry_payloads.json",
        )
    )
    for experiment, directory in {
        "numeric_independent": "numeric_independent",
        "numeric_paired": "numeric_paired",
        "letters_independent": "letters_random_independent",
        "letters_paired": "letters_random_paired",
        "related_words": "letters_related",
    }.items()
}

MODEL_META = {
    "tiiuae/falcon-rw-1b": ("Falcon-1B", "Falcon RefinedWeb", "Falcon"),
    "tiiuae/falcon-rw-7b": ("Falcon-7B", "Falcon RefinedWeb", "Falcon"),
    "togethercomputer/RedPajama-INCITE-Base-3B-v1": ("RPJ-3B", "RedPajama-Data-1T", "RPJ"),
    "togethercomputer/RedPajama-INCITE-7B-Base": ("RPJ-7B", "RedPajama-Data-1T", "RPJ"),
    "openlm-research/open_llama_3b": ("OpenLLaMA-3B", "RedPajama-Data-1T", "OpenLLaMA"),
    "openlm-research/open_llama_7b": ("OpenLLaMA-7B", "RedPajama-Data-1T", "OpenLLaMA"),
    "openlm-research/open_llama_13b": ("OpenLLaMA-13B", "RedPajama-Data-1T", "OpenLLaMA"),
    "allenai/OLMo-7B": ("OLMo-7B", "Dolma v1.5 sample", "OLMo"),
    "allenai/OLMo-7B-Twin-2T": ("OLMo-Twin", "Dolma v1.5 sample", "OLMo"),
    "allenai/Olmo-3-1125-32B": ("OLMo-3-32B", "OLMo-3 complete training mixture", "OLMo-3"),
    "bigcode/starcoderbase-1b": ("SCB-1B", "Stack v1.2", "StarCoderBase"),
    "bigcode/starcoderbase-3b": ("SCB-3B", "Stack v1.2", "StarCoderBase"),
    "bigcode/starcoderbase-7b": ("SCB-7B", "Stack v1.2", "StarCoderBase"),
    "bigcode/starcoderbase": ("SCB-15.5B", "Stack v1.2", "StarCoderBase"),
    "LLM360/Amber": ("Amber", "AmberDatasets", "Amber"),
    "LLM360/Crystal": ("Crystal", "CrystalCoderDatasets", "Crystal"),
    "llm-jp/llm-jp-3-1.8b": ("LLM-JP-1.8B", "LLM-JP Corpus v3", "LLM-JP"),
    "llm-jp/llm-jp-3-3.7b": ("LLM-JP-3.7B", "LLM-JP Corpus v3", "LLM-JP"),
    "llm-jp/llm-jp-3-7.2b": ("LLM-JP-7.2B", "LLM-JP Corpus v3", "LLM-JP"),
    "llm-jp/llm-jp-3-13b": ("LLM-JP-13B", "LLM-JP Corpus v3", "LLM-JP"),
}

COLORS = {
    "LLM-JP Corpus v3": "#6B4C9A",
    "CrystalCoderDatasets": "#2A9DCC",
    "Falcon RefinedWeb": "#D55E00",
    "RedPajama-Data-1T": "#2E8B57",
    "AmberDatasets": "#C44E52",
    "Dolma v1.5 sample": "#8C7A1C",
    "OLMo-3 complete training mixture": "#4C78A8",
    "Stack v1.2": "#7A5195",
}
SHORT_CORPUS = {
    "LLM-JP Corpus v3": "LLM-JP",
    "CrystalCoderDatasets": "Crystal",
    "Falcon RefinedWeb": "RefinedWeb",
    "RedPajama-Data-1T": "RedPajama",
    "AmberDatasets": "Amber",
    "Dolma v1.5 sample": "Dolma",
    "OLMo-3 complete training mixture": "OLMo-3",
    "Stack v1.2": "Stack",
}
MARKERS = {
    "Falcon": "o",
    "RPJ": "s",
    "OpenLLaMA": "^",
    "OLMo": "D",
    "OLMo-3": "h",
    "StarCoderBase": "*",
    "LLM-JP": "P",
    "Amber": "X",
    "Crystal": "v",
}


def read_alphas() -> dict[str, float]:
    path = ROOT / "results/dataset_frequency_0_to_10000/all_with_redpajama/frequency_summary_0_to_10000.csv"
    with path.open() as handle:
        alpha = {
            row["dataset"]: -float(row["value_power_alpha"])
            for row in csv.DictReader(handle)
        }
    for path in (
        ROOT / "results/corpus_alpha_full/amberdatasets/summary.json",
        ROOT / "results/corpus_alpha_full/crystalcoderdatasets/summary.json",
        ROOT / "results/corpus_alpha_full/olmo-3_complete_training_mixture/summary.json",
        ROOT / "results/corpus_alpha_extended/llm-jp_corpus_v3/summary.json",
    ):
        item = json.loads(path.read_text())
        assert item["method"] == "full_pass"
        alpha[item["corpus"]] = float(item["alpha"])
    return alpha


def read_experiments() -> dict[str, dict[str, dict]]:
    experiments = {}
    for experiment, paths in EXPERIMENT_PATHS.items():
        models = {}
        for path in paths:
            payload = json.loads(path.read_text())
            for item in payload if isinstance(payload, list) else [payload]:
                assert item["config"]["spacing_fit"] == "direct"
                models[item["config"]["model_name"]] = item
        experiments[experiment] = models
    return experiments


def metric(item: dict, name: str) -> float:
    return float(item["best_layer_metrics"][name]["mean"])


def evaluation_runs(item: dict) -> list[dict]:
    runs = sorted(item["evaluation_runs"], key=lambda run: run["seed"])
    assert [run["seed"] for run in runs] == [45, 46, 47]
    return runs


def select_models(alpha: dict[str, float], experiments: dict[str, dict[str, dict]]) -> list[dict]:
    rows = []
    for model_name, (model, corpus, family) in MODEL_META.items():
        if corpus not in alpha or any(model_name not in values for values in experiments.values()):
            continue
        numeric = [experiments[name][model_name] for name in ("numeric_independent", "numeric_paired")]
        controls = [
            experiments[name][model_name]
            for name in ("letters_independent", "letters_paired", "related_words")
        ]
        numeric_min_rho = min(metric(item, "pca_rho") for item in numeric)
        numeric_min_ev = min(metric(item, "pca_ev") for item in numeric)
        max_control_rho = max(metric(item, "pca_rho") for item in controls)
        separation = numeric_min_rho - max_control_rho
        control_pass = (
            numeric_min_rho >= MIN_RHO
            and numeric_min_ev >= MIN_EV
            and separation >= MIN_RHO_SEPARATION
        )
        runs = evaluation_runs(numeric[0])
        r2_values = [float(run["metrics"]["pca_beta_r2"]) for run in runs]
        r2_median = float(np.median(r2_values))
        rows.append(
            {
                "model_name": model_name,
                "model": model,
                "family": family,
                "corpus": corpus,
                "alpha": alpha[corpus],
                "numeric_min_rho": numeric_min_rho,
                "numeric_min_ev": numeric_min_ev,
                "max_control_rho": max_control_rho,
                "rho_separation": separation,
                "r2_seed_45": r2_values[0],
                "r2_seed_46": r2_values[1],
                "r2_seed_47": r2_values[2],
                "r2_median": r2_median,
                "control_pass": control_pass,
                "r2_pass": r2_median >= MIN_R2,
                "included": control_pass and r2_median >= MIN_R2,
            }
        )
    return sorted(rows, key=lambda row: (row["alpha"], row["model"]))


def seed_rows(selection: list[dict], experiments: dict[str, dict[str, dict]]) -> list[dict]:
    rows = []
    for selected in selection:
        if not selected["included"]:
            continue
        result = experiments["numeric_independent"][selected["model_name"]]
        for run in evaluation_runs(result):
            rows.append(
                {
                    "model_name": selected["model_name"],
                    "model": selected["model"],
                    "family": selected["family"],
                    "corpus": selected["corpus"],
                    "alpha": selected["alpha"],
                    "best_layer": result["best_layer"],
                    "seed": run["seed"],
                    "beta": float(run["metrics"]["pca_beta"]),
                    "r2_beta": float(run["metrics"]["pca_beta_r2"]),
                }
            )
    return rows


def corpus_medians(rows: list[dict]) -> dict[str, float]:
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row["corpus"]][row["model"]].append(row["beta"])
    return {
        corpus: float(np.median([np.mean(seeds) for seeds in models.values()]))
        for corpus, models in grouped.items()
    }


def slope_rows(medians: dict[str, float], alpha: dict[str, float]) -> list[dict]:
    corpora = sorted(medians, key=alpha.get)
    rows = []
    for omitted in [None, *corpora]:
        keep = [corpus for corpus in corpora if corpus != omitted]
        x = np.array([alpha[corpus] for corpus in keep])
        y = np.array([medians[corpus] for corpus in keep])
        fit = linregress(x, y)
        delta = float(t.ppf(0.975, len(keep) - 2) * fit.stderr)
        rows.append(
            {
                "omitted_corpus": "none" if omitted is None else omitted,
                "n_corpora": len(keep),
                "slope": fit.slope,
                "ci95_low": fit.slope - delta,
                "ci95_high": fit.slope + delta,
                "intercept": fit.intercept,
                "pearson_r": fit.rvalue,
                "spearman_rho": spearmanr(x, y).statistic,
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def plot(rows: list[dict], selection: list[dict], alpha: dict[str, float]) -> tuple[list[dict], dict[str, float]]:
    _apply_neurips_style()
    medians = corpus_medians(rows)
    slopes = slope_rows(medians, alpha)
    fig, (ax, forest) = plt.subplots(
        1,
        2,
        figsize=(8.6, 4.35),
        gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.34},
    )

    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row["corpus"]][row["model"]].append(row)

    for corpus in sorted(grouped, key=alpha.get):
        color = COLORS[corpus]
        models = sorted(grouped[corpus])
        offsets = np.linspace(-0.002, 0.002, len(models)) if len(models) > 1 else [0.0]
        for index, (model, offset) in enumerate(zip(models, offsets)):
            model_rows = sorted(grouped[corpus][model], key=lambda row: row["seed"])
            betas = np.array([row["beta"] for row in model_rows])
            x = alpha[corpus] + float(offset)
            marker = MARKERS[model_rows[0]["family"]]
            ax.scatter(
                x + np.linspace(-0.0002, 0.0002, len(betas)),
                betas,
                s=17,
                marker=marker,
                color=color,
                alpha=0.30,
                linewidths=0,
            )
            ax.vlines(x, betas.min(), betas.max(), color=color, lw=0.8, alpha=0.60)
            ax.scatter(
                x,
                betas.mean(),
                s=48,
                marker=marker,
                color=color,
                edgecolor="white",
                linewidth=0.6,
                zorder=4,
            )
            ax.annotate(
                model,
                (x, betas.mean()),
                xytext=(4, 5 if index % 2 == 0 else -10),
                textcoords="offset points",
                fontsize=6.2,
            )
        ax.scatter(
            alpha[corpus],
            medians[corpus],
            s=68,
            marker="D",
            facecolor="white",
            edgecolor=color,
            linewidth=1.4,
            zorder=5,
        )

    corpora = sorted(medians, key=alpha.get)
    x = np.array([alpha[corpus] for corpus in corpora])
    y = np.array([medians[corpus] for corpus in corpora])
    fit = linregress(x, y)
    xline = np.linspace(x.min(), x.max(), 100)
    ax.plot(xline, fit.intercept + fit.slope * xline, "k--", lw=0.9)
    ax.text(
        0.02,
        0.98,
        rf"corpus medians: $r={fit.rvalue:.2f}$, $\rho_s={spearmanr(x, y).statistic:.2f}$",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7,
    )
    ax.text(
        0.02,
        0.03,
        r"controls passed; median $R_\beta^2\geq.30$; small: seeds; large: model means",
        transform=ax.transAxes,
        fontsize=6.2,
    )
    ax.axhline(1.0, color="0.55", ls=":", lw=0.8)
    ax.set_xlabel(r"signed corpus exponent $\alpha$")
    ax.set_ylabel(r"direct-fit PCA scaling factor $\beta$")
    ax.set_title("(a) Nested corpus--model--seed estimates", loc="left")
    ax.grid(True, ls=":", alpha=0.45)

    y_positions = np.arange(len(slopes))[::-1]
    for y_pos, row in zip(y_positions, slopes):
        color = "black" if row["omitted_corpus"] == "none" else COLORS[row["omitted_corpus"]]
        forest.errorbar(
            row["slope"],
            y_pos,
            xerr=[[row["slope"] - row["ci95_low"]], [row["ci95_high"] - row["slope"]]],
            fmt="s",
            color=color,
            markersize=4,
            capsize=3,
            lw=1,
        )
    forest.axvline(0, color="0.45", ls="--", lw=0.8)
    forest.set_yticks(
        y_positions,
        ["All corpora"]
        + [f"without {SHORT_CORPUS[row['omitted_corpus']]}" for row in slopes[1:]],
    )
    forest.set_xlabel(r"OLS slope $b$ for median $\beta=a+b\alpha$")
    forest.set_title("(b) Leave-one-corpus-out sensitivity", loc="left")
    forest.grid(True, axis="x", ls=":", alpha=0.45)

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            color=COLORS[corpus],
            label=SHORT_CORPUS[corpus],
            markersize=4,
        )
        for corpus in corpora
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=len(handles),
        bbox_to_anchor=(0.5, 1.01),
        columnspacing=1.4,
        handletextpad=0.45,
    )
    fig.subplots_adjust(top=0.84, bottom=0.16, left=0.08, right=0.985)
    _save(fig, OUT, "alpha_beta_nested_and_leave_one_corpus_out_r2_030")
    return slopes, medians


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    alpha = read_alphas()
    experiments = read_experiments()
    selection = select_models(alpha, experiments)
    rows = seed_rows(selection, experiments)
    included = [row for row in selection if row["included"]]
    assert included and all(
        row["control_pass"] and row["r2_median"] >= MIN_R2 for row in included
    )
    medians = corpus_medians(rows)
    assert len(medians) >= 3, "too few corpora for leave-one-corpus-out regression"
    slopes, medians = plot(rows, selection, alpha)
    write_csv(OUT / "model_selection.csv", selection)
    write_csv(OUT / "alpha_beta_evaluation_seed_points.csv", rows)
    write_csv(
        OUT / "alpha_beta_corpus_summary.csv",
        [
            {
                "corpus": corpus,
                "alpha": alpha[corpus],
                "n_models": len({row["model"] for row in rows if row["corpus"] == corpus}),
                "median_beta": beta,
            }
            for corpus, beta in sorted(medians.items(), key=lambda item: alpha[item[0]])
        ],
    )
    write_csv(OUT / "alpha_beta_leave_one_corpus_out_slopes.csv", slopes)
    print(f"included {len(included)}/{len(selection)} models across {len(medians)} corpora")
    for row in included:
        print(f"  {row['model']}: median R2={row['r2_median']:.3f}")


if __name__ == "__main__":
    main()
