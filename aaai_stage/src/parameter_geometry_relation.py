"""Relate model size to numerical geometry within shared-corpus families."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/geometry/joint_recomputed_extended/summary_all_23_models.csv"
OUT = ROOT / "results/geometry/parameter_geometry_relation"

# Exact unique parameter counts from each Hugging Face model configuration.
COUNTS = {
    "OpenLLaMA-3B": (3_426_473_600, 102_400_000, 102_400_000, 3_221_673_600),
    "OpenLLaMA-7B": (6_738_415_616, 131_072_000, 131_072_000, 6_476_271_616),
    "OpenLLaMA-13B": (13_015_864_320, 163_840_000, 163_840_000, 12_688_184_320),
    "INCITE-3B": (2_775_864_320, 129_105_920, 129_105_920, 2_517_652_480),
    "INCITE-7B": (6_857_302_016, 206_569_472, 206_569_472, 6_444_163_072),
    "LLM-JP-3-1.8B": (1_867_614_208, 203_948_032, 203_948_032, 1_459_718_144),
    "LLM-JP-3-3.7B": (3_782_913_024, 305_922_048, 305_922_048, 3_171_068_928),
    "LLM-JP-3-7.2B": (7_292_063_744, 407_896_064, 407_896_064, 6_476_271_616),
    "LLM-JP-3-13B": (13_707_924_480, 509_870_080, 509_870_080, 12_688_184_320),
    "LLM-JP-3-172B": (172_400_848_896, 1_226_833_920, 1_226_833_920, 169_947_181_056),
}


def _style() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "axes.linewidth": 0.75,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "pdf.fonttype": 42,
    })


def _load() -> pd.DataFrame:
    data = pd.read_csv(SOURCE)
    data = data[data["model"].isin(COUNTS)].copy()
    for index, name in enumerate(("total", "embedding", "lm_head", "body")):
        data[f"{name}_params_b"] = data["model"].map(lambda model: COUNTS[model][index] / 1e9)
    data["family"] = np.select(
        [
            data["model"].str.startswith("OpenLLaMA"),
            data["model"].str.startswith("INCITE"),
        ],
        ["OpenLLaMA", "INCITE"],
        default="LLM-JP",
    )
    return data.sort_values(["family", "body_params_b"])


def _correlations(data: pd.DataFrame) -> pd.DataFrame:
    groups = {
        "OpenLLaMA": data[data["family"] == "OpenLLaMA"],
        "RedPajama pooled": data[data["family"].isin(["OpenLLaMA", "INCITE"])],
        "LLM-JP <=13B": data[(data["family"] == "LLM-JP") & (data["total_params_b"] < 20)],
        "LLM-JP all": data[data["family"] == "LLM-JP"],
    }
    rows = []
    for group, subset in groups.items():
        x = np.log10(subset["body_params_b"])
        for metric in ("beta_mean", "rho_mean", "explained_variance_mean"):
            rows.append({
                "group": group,
                "n": len(subset),
                "metric": metric,
                "pearson_r": pearsonr(x, subset[metric]).statistic,
                "spearman_rho": spearmanr(x, subset[metric]).statistic,
            })
    return pd.DataFrame(rows)


def _plot_relations(data: pd.DataFrame) -> None:
    cohorts = (
        ("RedPajama-trained models", data[data["family"].isin(["OpenLLaMA", "INCITE"])]),
        ("LLM-JP models", data[data["family"] == "LLM-JP"]),
    )
    metrics = (
        ("beta_mean", "beta_std", r"Scaling factor $\beta$"),
        ("rho_mean", "rho_std", r"Monotonicity $|\rho_s|$"),
        ("explained_variance_mean", "explained_variance_std", r"Explained variance $\sigma^2$"),
    )
    colors = {"OpenLLaMA": "#3B6FB6", "INCITE": "#D17C28", "LLM-JP": "#4C956C"}
    markers = {"OpenLLaMA": "o", "INCITE": "s", "LLM-JP": "D"}
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 7.4), sharex="col")

    for column, (title, cohort) in enumerate(cohorts):
        for row, (metric, error, ylabel) in enumerate(metrics):
            ax = axes[row, column]
            for family, subset in cohort.groupby("family", sort=False):
                subset = subset.sort_values("body_params_b")
                ax.errorbar(
                    subset["body_params_b"], subset[metric], yerr=subset[error],
                    color=colors[family], marker=markers[family], ms=4.5, lw=1.1,
                    capsize=2.5, label=family,
                )
                for point in subset.itertuples():
                    ax.annotate(
                        point.model.replace("LLM-JP-3-", "").replace("OpenLLaMA-", "").replace("INCITE-", ""),
                        (point.body_params_b, getattr(point, metric)),
                        xytext=(3, 4), textcoords="offset points", fontsize=6.8,
                    )
            ax.set_xscale("log")
            ax.grid(True, color="#D9D9D9", lw=0.45, alpha=0.75)
            ax.set_ylabel(ylabel)
            if row == 0:
                ax.set_title(title, pad=7)
                ax.legend(frameon=False, fontsize=7, loc="best")
            if row == 2:
                ax.set_xlabel("Non-embedding transformer parameters (billions)")

    fig.suptitle("Model size and numerical geometry within shared-corpus families", y=0.995)
    fig.tight_layout()
    for suffix in (".pdf", ".png"):
        fig.savefig(OUT / f"body_parameters_vs_geometry{suffix}", dpi=400, bbox_inches="tight")
    plt.close(fig)


def _plot_composition(data: pd.DataFrame) -> None:
    data = data.sort_values("total_params_b")
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    left = np.zeros(len(data))
    for column, label, color in (
        ("embedding_params_b", "Input embeddings", "#5B8DB8"),
        ("body_params_b", "Transformer body", "#8A8A8A"),
        ("lm_head_params_b", "Untied LM head", "#D08B5B"),
    ):
        share = 100 * data[column] / data["total_params_b"]
        ax.barh(data["model"], share, left=left, label=label, color=color, height=0.68)
        left += share.to_numpy()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of model parameters (%)")
    ax.grid(True, axis="x", color="#D9D9D9", lw=0.45)
    ax.legend(frameon=False, ncol=3, loc="lower right")
    fig.tight_layout()
    for suffix in (".pdf", ".png"):
        fig.savefig(OUT / f"parameter_composition{suffix}", dpi=400, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = _load()
    assert np.allclose(
        data["total_params_b"],
        data[["embedding_params_b", "body_params_b", "lm_head_params_b"]].sum(axis=1),
    )
    data.to_csv(OUT / "parameter_geometry_data.csv", index=False)
    _correlations(data).to_csv(OUT / "parameter_geometry_correlations.csv", index=False)
    _style()
    _plot_relations(data)
    _plot_composition(data)


if __name__ == "__main__":
    main()
