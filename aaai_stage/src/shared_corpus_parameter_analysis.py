"""Relate model size to numerical geometry within shared-corpus families."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/geometry/joint_recomputed_extended/summary_all_23_models.csv"
OUT = ROOT / "results/geometry/parameter_relation"

# Exact parameter counts from each Hugging Face config, instantiated on meta.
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

# (vocabulary, hidden width, transformer layers, attention heads, KV heads)
ARCHITECTURE = {
    "OpenLLaMA-3B": (32_000, 3_200, 26, 32, 32),
    "OpenLLaMA-7B": (32_000, 4_096, 32, 32, 32),
    "OpenLLaMA-13B": (32_000, 5_120, 40, 40, 40),
    "INCITE-3B": (50_432, 2_560, 32, 32, 32),
    "INCITE-7B": (50_432, 4_096, 32, 32, 32),
    "LLM-JP-3-1.8B": (99_584, 2_048, 24, 16, 16),
    "LLM-JP-3-3.7B": (99_584, 3_072, 28, 24, 24),
    "LLM-JP-3-7.2B": (99_584, 4_096, 32, 32, 32),
    "LLM-JP-3-13B": (99_584, 5_120, 40, 40, 40),
    "LLM-JP-3-172B": (99_840, 12_288, 96, 96, 16),
}

FAMILIES = {
    "OpenLLaMA": ("OpenLLaMA-3B", "OpenLLaMA-7B", "OpenLLaMA-13B"),
    "INCITE": ("INCITE-3B", "INCITE-7B"),
    "LLM-JP": (
        "LLM-JP-3-1.8B", "LLM-JP-3-3.7B", "LLM-JP-3-7.2B",
        "LLM-JP-3-13B", "LLM-JP-3-172B",
    ),
}

COLORS = {"OpenLLaMA": "#0072B2", "INCITE": "#D55E00", "LLM-JP": "#009E73"}
METRICS = (
    ("beta_mean", "beta_std", r"Scaling factor $\beta$"),
    ("rho_mean", "rho_std", r"Monotonicity $|\rho_s|$"),
    ("explained_variance_mean", "explained_variance_std", r"Explained variance $\sigma^2$"),
)


def load_data() -> pd.DataFrame:
    data = pd.read_csv(SOURCE)
    data = data[data["model"].isin(COUNTS)].copy()
    for index, column in enumerate(("total", "embedding", "lm_head", "body")):
        data[f"{column}_params_b"] = data["model"].map(lambda model: COUNTS[model][index] / 1e9)
    for index, column in enumerate(
        ("vocab_size", "hidden_size", "transformer_layers", "attention_heads", "kv_heads")
    ):
        data[column] = data["model"].map(lambda model: ARCHITECTURE[model][index])
    data["family"] = data["model"].map(
        lambda model: next(family for family, models in FAMILIES.items() if model in models)
    )
    return data


def correlations(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    groups = {
        "OpenLLaMA": data[data["family"] == "OpenLLaMA"],
        "RedPajama pooled": data[data["family"].isin(("OpenLLaMA", "INCITE"))],
        "LLM-JP <=13B": data[(data["family"] == "LLM-JP") & (data["total_params_b"] < 20)],
        "LLM-JP all": data[data["family"] == "LLM-JP"],
    }
    for group_name, group in groups.items():
        for size in ("total_params_b", "body_params_b"):
            x = np.log10(group[size])
            for metric, _, _ in METRICS:
                pearson = pearsonr(x, group[metric])
                spearman = spearmanr(x, group[metric])
                rows.append({
                    "group": group_name,
                    "n": len(group),
                    "size_measure": size,
                    "metric": metric,
                    "pearson_r": pearson.statistic,
                    "pearson_p": pearson.pvalue,
                    "spearman_rho": spearman.statistic,
                    "spearman_p": spearman.pvalue,
                })
    return pd.DataFrame(rows)


def style() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8,
        "axes.linewidth": 0.75,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "pdf.fonttype": 42,
    })


def plot_geometry(data: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(11.8, 6.2))
    cohorts = (
        ("RedPajama-trained models", ("OpenLLaMA", "INCITE")),
        ("LLM-JP models", ("LLM-JP",)),
    )
    handles = []
    for row, (title, families) in enumerate(cohorts):
        for family in families:
            group = data[data["family"] == family].sort_values("body_params_b")
            for col, (metric, spread, ylabel) in enumerate(METRICS):
                line = axes[row, col].errorbar(
                    group["body_params_b"], group[metric], yerr=group[spread],
                    color=COLORS[family], marker="o", ms=4.5, lw=1.15,
                    capsize=2.5, label=family,
                )
                if col == 0:
                    handles.append(line)
                for _, point in group.iterrows():
                    label = point["model"].replace("OpenLLaMA-", "").replace("INCITE-", "")
                    label = label.replace("LLM-JP-3-", "")
                    axes[row, col].annotate(
                        label, (point["body_params_b"], point[metric]),
                        xytext=(3, 4), textcoords="offset points", fontsize=7,
                    )
                axes[row, col].set_ylabel(ylabel)
                axes[row, col].set_xscale("log")
                axes[row, col].grid(True, color="#D9D9D9", lw=0.45, alpha=0.75)
                if metric != "beta_mean":
                    axes[row, col].set_ylim(0.34 if metric.startswith("explained") else 0.86, 1.0)
        axes[row, 0].set_title(title, loc="left", fontweight="bold")
        for col in range(3):
            axes[row, col].set_xlabel("Transformer-body parameters (billions)")

    axes[0, 1].legend(
        [handles[0], handles[1]], ["OpenLLaMA", "INCITE"],
        loc="lower right", frameon=False,
    )
    axes[1, 1].legend([handles[-1]], ["LLM-JP"], loc="lower right", frameon=False)
    fig.suptitle("Model size and numerical geometry within shared-corpus families", y=0.995)
    fig.tight_layout()
    for suffix in (".pdf", ".png"):
        fig.savefig(OUT / f"body_parameters_vs_geometry{suffix}", dpi=400, bbox_inches="tight")
    plt.close(fig)


def plot_composition(data: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4))
    cohorts = (
        ("RedPajama-trained models", data[data["family"].isin(("OpenLLaMA", "INCITE"))]),
        ("LLM-JP models", data[data["family"] == "LLM-JP"]),
    )
    colors = ("#56B4E9", "#E69F00", "#666666")
    labels = ("Input embedding", "LM head", "Transformer body")
    for ax, (title, group) in zip(axes, cohorts):
        group = group.sort_values("total_params_b")
        left = np.zeros(len(group))
        for column, label, color in zip(
            ("embedding_params_b", "lm_head_params_b", "body_params_b"), labels, colors
        ):
            values = 100 * group[column].to_numpy() / group["total_params_b"].to_numpy()
            ax.barh(group["model"], values, left=left, color=color, label=label, height=0.65)
            left += values
        ax.set_title(title)
        ax.set_xlabel("Share of total parameters (%)")
        ax.set_xlim(0, 100)
        ax.grid(axis="x", color="#D9D9D9", lw=0.45)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, legend_labels, loc="upper center", ncol=3,
        frameon=False, bbox_to_anchor=(0.5, 1.01),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for suffix in (".pdf", ".png"):
        fig.savefig(OUT / f"parameter_composition{suffix}", dpi=400, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    data = load_data()
    assert len(data) == len(COUNTS)
    data.to_csv(OUT / "parameter_geometry_data.csv", index=False)
    correlations(data).to_csv(OUT / "parameter_geometry_correlations.csv", index=False)
    plot_geometry(data)
    plot_composition(data)


if __name__ == "__main__":
    main()
