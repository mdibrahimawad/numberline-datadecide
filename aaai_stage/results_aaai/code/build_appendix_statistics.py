from __future__ import annotations

import csv
import itertools
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import linregress, pearsonr, spearmanr, t


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.aaai_figure_style import apply_aaai_style  # noqa: E402


DATA = ROOT / "results_aaai/data"
FIGURES = ROOT / "results_aaai/figures"
TABLES = ROOT / "results_aaai/tables"
RNG = np.random.default_rng(2027)
T95_DF2 = float(t.ppf(0.975, 2))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def fit_ols(x: np.ndarray, y: np.ndarray, weights: np.ndarray | None = None):
    if weights is None:
        slope, intercept = np.polyfit(x, y, 1)
    else:
        mean_x = np.average(x, weights=weights)
        mean_y = np.average(y, weights=weights)
        slope = np.sum(weights * (x - mean_x) * (y - mean_y)) / np.sum(
            weights * (x - mean_x) ** 2
        )
        intercept = mean_y - slope * mean_x
    residual = y - (intercept + slope * x)
    r2 = 1 - np.sum(residual**2) / np.sum((y - y.mean()) ** 2)
    return float(slope), float(intercept), float(r2)


def alpha_robustness() -> list[dict]:
    rows = []
    for corpus in read_csv(DATA / "corpus_alpha.csv"):
        counts = read_csv(ROOT / corpus["counts_path"])
        n = np.asarray([int(row["number"]) for row in counts])
        count = np.asarray([int(row["count"]) for row in counts])
        keep = (n >= 1) & (n <= 10_000) & (count > 0)
        n, count = n[keep], count[keep]
        x, y = np.log(n), np.log(count)
        alpha, intercept, r2 = fit_ols(x, y)

        strata = np.digitize(n, [10, 100, 1000])
        bootstrap = []
        for _ in range(2_000):
            sampled = np.concatenate(
                [
                    RNG.choice(np.flatnonzero(strata == group), np.sum(strata == group))
                    for group in range(4)
                ]
            )
            bootstrap.append(fit_ols(x[sampled], y[sampled])[0])

        initial = np.asarray([intercept, alpha])
        robust = least_squares(
            lambda params: y - (params[0] + params[1] * x),
            initial,
            loss="soft_l1",
        ).x[1]
        weights = np.asarray([1 / np.sum(strata == group) for group in strata])
        no_round = n % 10 != 0
        no_year = (n < 1800) | (n > 2025)
        alpha_decade = fit_ols(x, y, weights)[0]
        alpha_no_round = fit_ols(x[no_round], y[no_round])[0]
        alpha_no_year = fit_ols(x[no_year], y[no_year])[0]
        rows.append(
            {
                "corpus": corpus["dataset"],
                "alpha_ols": alpha,
                "alpha_ci95_low": np.percentile(bootstrap, 2.5),
                "alpha_ci95_high": np.percentile(bootstrap, 97.5),
                "r2_ols": r2,
                "alpha_soft_l1": robust,
                "alpha_decade_weighted": alpha_decade,
                "alpha_excluding_multiples_10": alpha_no_round,
                "alpha_excluding_years_1800_2025": alpha_no_year,
                "max_absolute_shift": max(
                    abs(robust - alpha),
                    abs(alpha_decade - alpha),
                    abs(alpha_no_round - alpha),
                    abs(alpha_no_year - alpha),
                ),
            }
        )
    return rows


def association_statistics():
    retained = read_csv(DATA / "alpha_beta_filtered_corpus_estimators.csv")
    alpha = np.asarray([float(row["alpha"]) for row in retained])
    summary, bootstrap_lines = [], {}

    for label, mean_key, std_key in (
        ("nonlinear", "beta_expo_mean", "beta_expo_std"),
        ("log-linear", "beta_log_mean", "beta_log_std"),
    ):
        beta = np.asarray([float(row[mean_key]) for row in retained])
        observed_r = pearsonr(alpha, beta).statistic
        observed_rho = spearmanr(alpha, beta).statistic
        observed_slope = linregress(alpha, beta).slope

        permutations = np.asarray(list(itertools.permutations(beta)))
        perm_r = np.asarray([pearsonr(alpha, values).statistic for values in permutations])
        perm_rho = np.asarray(
            [spearmanr(alpha, values).statistic for values in permutations]
        )

        boot = []
        x_grid = np.linspace(alpha.min(), alpha.max(), 100)
        lines = []
        for _ in range(50_000):
            index = RNG.integers(0, len(alpha), len(alpha))
            x, y = alpha[index], beta[index]
            if np.unique(x).size < 2:
                continue
            fit = linregress(x, y)
            boot.append(
                (
                    pearsonr(x, y).statistic,
                    spearmanr(x, y).statistic,
                    fit.slope,
                )
            )
            lines.append(fit.intercept + fit.slope * x_grid)
        boot = np.asarray(boot)
        bootstrap_lines[label] = (x_grid, np.asarray(lines))
        summary.append(
            {
                "analysis": "retained_six",
                "estimator": label,
                "n_corpora": len(alpha),
                "p_value_method": "exact permutation",
                "pearson_r": observed_r,
                "pearson_boot_ci95_low": np.nanpercentile(boot[:, 0], 2.5),
                "pearson_boot_ci95_high": np.nanpercentile(boot[:, 0], 97.5),
                "pearson_exact_permutation_p": np.mean(
                    np.abs(perm_r) >= abs(observed_r) - 1e-12
                ),
                "spearman_rho": observed_rho,
                "spearman_boot_ci95_low": np.nanpercentile(boot[:, 1], 2.5),
                "spearman_boot_ci95_high": np.nanpercentile(boot[:, 1], 97.5),
                "spearman_exact_permutation_p": np.mean(
                    np.abs(perm_rho) >= abs(observed_rho) - 1e-12
                ),
                "ols_slope": observed_slope,
                "slope_boot_ci95_low": np.nanpercentile(boot[:, 2], 2.5),
                "slope_boot_ci95_high": np.nanpercentile(boot[:, 2], 97.5),
            }
        )

    all_models = read_csv(DATA / "alpha_beta_all_models_estimators.csv")
    grouped = defaultdict(list)
    for row in all_models:
        grouped[row["corpus"]].append(row)
    for label, key in (
        ("nonlinear", "beta_expo_mean"),
        ("log-linear", "beta_log_mean"),
    ):
        x = np.asarray([float(rows[0]["alpha"]) for rows in grouped.values()])
        y = np.asarray(
            [np.mean([float(row[key]) for row in rows]) for rows in grouped.values()]
        )
        fit = linregress(x, y)
        summary.append(
            {
                "analysis": "all_ten_sensitivity",
                "estimator": label,
                "n_corpora": len(x),
                "p_value_method": "parametric",
                "pearson_r": fit.rvalue,
                "pearson_boot_ci95_low": "",
                "pearson_boot_ci95_high": "",
                "pearson_exact_permutation_p": fit.pvalue,
                "spearman_rho": spearmanr(x, y).statistic,
                "spearman_boot_ci95_low": "",
                "spearman_boot_ci95_high": "",
                "spearman_exact_permutation_p": spearmanr(x, y).pvalue,
                "ols_slope": fit.slope,
                "slope_boot_ci95_low": "",
                "slope_boot_ci95_high": "",
            }
        )
    return retained, summary, bootstrap_lines


def leave_one_out(retained: list[dict]) -> list[dict]:
    rows = []
    for label, key in (
        ("nonlinear", "beta_expo_mean"),
        ("log-linear", "beta_log_mean"),
    ):
        for omitted in [None, *range(len(retained))]:
            keep = [i for i in range(len(retained)) if i != omitted]
            x = np.asarray([float(retained[i]["alpha"]) for i in keep])
            y = np.asarray([float(retained[i][key]) for i in keep])
            fit = linregress(x, y)
            half = t.ppf(0.975, len(x) - 2) * fit.stderr
            rows.append(
                {
                    "estimator": label,
                    "omitted_corpus": (
                        "none" if omitted is None else retained[omitted]["corpus"]
                    ),
                    "n_corpora": len(x),
                    "slope": fit.slope,
                    "slope_ci95_low": fit.slope - half,
                    "slope_ci95_high": fit.slope + half,
                    "pearson_r": fit.rvalue,
                    "spearman_rho": spearmanr(x, y).statistic,
                }
            )
    return rows


def plot_inference(retained, summary, bootstrap_lines, alpha_rows) -> None:
    apply_aaai_style()
    alpha_ci = {row["corpus"]: row for row in alpha_rows}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.15), sharex=True)
    colors = ("#6B4C9A", "#2A9DCC", "#D55E00", "#2E8B57", "#C44E52", "#8C7A1C")
    short_names = {
        "K2Datasets": "K2",
        "LLM-JP Corpus v3": "LLM-JP",
        "Falcon RefinedWeb": "RefinedWeb",
        "RedPajama-Data-1T": "RedPajama",
        "AmberDatasets": "Amber",
        "Dolma v1.5 (OLMo-7B)": "Dolma",
    }
    for ax, (label, mean_key, std_key) in zip(
        axes,
        (
            ("nonlinear", "beta_expo_mean", "beta_expo_std"),
            ("log-linear", "beta_log_mean", "beta_log_std"),
        ),
    ):
        x = np.asarray([float(row["alpha"]) for row in retained])
        y = np.asarray([float(row[mean_key]) for row in retained])
        yerr = T95_DF2 * np.asarray([float(row[std_key]) for row in retained]) / np.sqrt(3)
        xerr = np.asarray(
            [
                [
                    float(row["alpha"]) - alpha_ci[row["corpus"]]["alpha_ci95_low"]
                    for row in retained
                ],
                [
                    alpha_ci[row["corpus"]]["alpha_ci95_high"] - float(row["alpha"])
                    for row in retained
                ],
            ]
        )
        for i, row in enumerate(retained):
            ax.errorbar(
                x[i],
                y[i],
                xerr=xerr[:, i : i + 1],
                yerr=yerr[i],
                fmt="o",
                color=colors[i],
                markeredgecolor="white",
                markeredgewidth=0.5,
                capsize=2,
                zorder=3,
            )
        fit = linregress(x, y)
        grid, lines = bootstrap_lines[label]
        ax.fill_between(
            grid,
            np.nanpercentile(lines, 2.5, axis=0),
            np.nanpercentile(lines, 97.5, axis=0),
            color="0.75",
            alpha=0.35,
            linewidth=0,
        )
        ax.plot(grid, fit.intercept + fit.slope * grid, color="black", ls="--")
        stat = next(
            row
            for row in summary
            if row["analysis"] == "retained_six" and row["estimator"] == label
        )
        ax.text(
            0.03,
            0.96,
            rf"$r={stat['pearson_r']:.2f}$ "
            rf"($p_{{\rm perm}}={stat['pearson_exact_permutation_p']:.3f}$)"
            "\n"
            rf"$\rho_s={stat['spearman_rho']:.2f}$ "
            rf"($p_{{\rm perm}}={stat['spearman_exact_permutation_p']:.3f}$)",
            transform=ax.transAxes,
            va="top",
        )
        ax.set_title("(a) Direct nonlinear" if label == "nonlinear" else "(b) Log-linear")
        ax.set_xlabel(r"Corpus exponent $\alpha$")
        ax.set_ylabel(r"Corpus-mean scaling factor $\beta$")
        ax.grid(True, color="0.88")
    fig.legend(
        [
            plt.Line2D([], [], marker="o", linestyle="none", color=color)
            for color in colors
        ],
        [short_names[row["corpus"]] for row in retained],
        loc="upper center",
        ncol=6,
        frameon=False,
        bbox_to_anchor=(0.5, 1.02),
    )
    fig.subplots_adjust(left=0.09, right=0.995, top=0.83, bottom=0.18, wspace=0.30)
    for extension in ("pdf", "png"):
        for directory in (
            FIGURES / extension / "appendix_statistics",
            FIGURES / extension / "all",
        ):
            directory.mkdir(parents=True, exist_ok=True)
            fig.savefig(directory / f"alpha_beta_inference.{extension}", dpi=300)
    plt.close(fig)


def plot_control_uncertainty() -> None:
    rows = read_csv(DATA / "all_models_five_experiments.csv")
    models = list(dict.fromkeys(row["model"] for row in rows))
    experiments = list(dict.fromkeys(row["experiment"] for row in rows))
    labels = {
        "Numerals, independent contexts": "Numerals, independent",
        "Numerals, paired contexts": "Numerals, paired",
        "Random letters, independent contexts": "Letters, independent",
        "Random letters, paired contexts": "Letters, paired",
        "Related words": "Related words",
    }
    colors = ("#0072B2", "#56B4E9", "#CC79A7", "#9A5AA5", "#E69F00")
    markers = ("o", "s", "^", "D", "P")
    lookup = {(row["model"], row["experiment"]): row for row in rows}

    apply_aaai_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 7.6), sharey=True)
    base = np.arange(len(models))
    offsets = np.linspace(-0.24, 0.24, len(experiments))
    for ax, metric, ci, title, xlabel in (
        (
            axes[0],
            "pca_rho_mean",
            "pca_rho_ci95",
            r"(a) Monotonicity $|\rho_s|$",
            r"$|\rho_s|$",
        ),
        (
            axes[1],
            "pca_ev_mean",
            "pca_ev_ci95",
            r"(b) Explained variance $\sigma^2$",
            r"$\sigma^2$",
        ),
    ):
        for offset, experiment, color, marker in zip(
            offsets, experiments, colors, markers
        ):
            values = np.asarray(
                [float(lookup[(model, experiment)][metric]) for model in models]
            )
            errors = np.asarray(
                [float(lookup[(model, experiment)][ci]) for model in models]
            )
            ax.errorbar(
                values,
                base + offset,
                xerr=errors,
                fmt=marker,
                ms=3.2,
                color=color,
                capsize=1.5,
                elinewidth=0.7,
                label=labels[experiment],
            )
        ax.set_xlim(0, 1.03)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.grid(axis="x", color="0.88")
        ax.invert_yaxis()
    axes[0].set_yticks(base, models)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
    )
    fig.subplots_adjust(left=0.22, right=0.995, top=0.925, bottom=0.065, wspace=0.12)
    for extension in ("pdf", "png"):
        for directory in (
            FIGURES / extension / "appendix_statistics",
            FIGURES / extension / "all",
        ):
            directory.mkdir(parents=True, exist_ok=True)
            fig.savefig(directory / f"control_probe_uncertainty.{extension}", dpi=300)
    plt.close(fig)


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    alpha_rows = alpha_robustness()
    retained, association, bootstrap_lines = association_statistics()
    loo = leave_one_out(retained)
    write_csv(DATA / "appendix_alpha_robustness.csv", alpha_rows)
    write_csv(DATA / "appendix_alpha_beta_inference.csv", association)
    write_csv(DATA / "appendix_alpha_beta_leave_one_out.csv", loo)
    plot_inference(retained, association, bootstrap_lines, alpha_rows)
    plot_control_uncertainty()
    assert len(alpha_rows) == 10
    assert {row["analysis"] for row in association} == {
        "retained_six",
        "all_ten_sensitivity",
    }


if __name__ == "__main__":
    main()
