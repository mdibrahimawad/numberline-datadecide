"""Validate the common-gamma efficient-coding prediction on all ten corpora."""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.spacing_fit import fit_spacing_direct  # noqa: E402

DATA = ROOT / "results_aaai/data"
GROUPS = tuple(
    np.arange(lo, hi + 1, dtype=float)
    for lo, hi in ((1, 40), (80, 119), (980, 1019), (9980, 10019))
)
RNG = np.random.default_rng(20260801)


def read_all_ten() -> list[dict[str, str]]:
    with (DATA / "alpha_beta_corpus_means_estimators.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    with (DATA / "alpha_beta_all_models_estimators.csv").open() as handle:
        olmo3 = next(
            row
            for row in csv.DictReader(handle)
            if row["corpus"] == "OLMo-3 complete training mixture"
        )
    rows.append(
        {
            "corpus": olmo3["corpus"],
            "alpha": olmo3["alpha"],
            "beta_expo_mean": olmo3["beta_expo_mean"],
            "beta_expo_std": olmo3["beta_expo_std"],
            "beta_log_mean": olmo3["beta_log_mean"],
            "beta_log_std": olmo3["beta_log_std"],
        }
    )
    assert len(rows) == 10 and len({row["corpus"] for row in rows}) == 10
    return sorted(rows, key=lambda row: float(row["alpha"]))


def group_beta(q: float, estimator: str) -> float:
    means = [
        np.log(group).mean()
        if abs(q) < 1e-10
        else np.expm1(q * np.log(group)).mean() / q
        for group in GROUPS
    ]
    gaps = np.abs(np.diff(means))
    if estimator == "nonlinear":
        return fit_spacing_direct(
            gaps, positions=np.arange(1, 4), compute_r2=False
        )[0]
    return math.sqrt(gaps[2] / gaps[0])


def predicted(alpha: np.ndarray, gamma: float, estimator: str, groups: bool) -> np.ndarray:
    q = 1 + gamma * alpha
    return (
        np.asarray([group_beta(value, estimator) for value in q])
        if groups
        else 10**q
    )


def fit_gamma(
    alpha: np.ndarray,
    beta: np.ndarray,
    estimator: str,
    groups: bool,
    indices: np.ndarray,
) -> float:
    return float(
        minimize_scalar(
            lambda gamma: np.mean(
                (
                    np.log10(beta[indices])
                    - np.log10(predicted(alpha, gamma, estimator, groups)[indices])
                )
                ** 2
            ),
            bounds=(1e-6, 2),
            method="bounded",
        ).x
    )


def main() -> None:
    rows = read_all_ten()
    alpha = np.asarray([float(row["alpha"]) for row in rows])
    indices = np.arange(len(rows))
    summary, corpus_rows = [], []

    for estimator, mean_key, std_key in (
        ("nonlinear", "beta_expo_mean", "beta_expo_std"),
        ("log-linear", "beta_log_mean", "beta_log_std"),
    ):
        beta = np.asarray([float(row[mean_key]) for row in rows])
        std = np.asarray([float(row[std_key]) for row in rows])
        for construction, use_groups in (("point-decades", False), ("actual-groups", True)):
            gamma = fit_gamma(alpha, beta, estimator, use_groups, indices)
            fitted = predicted(alpha, gamma, estimator, use_groups)
            residual = np.log10(beta / fitted)
            null_residual = np.log10(beta) - np.log10(beta).mean()
            boot = [
                fit_gamma(
                    alpha,
                    beta,
                    estimator,
                    use_groups,
                    RNG.integers(0, len(rows), len(rows)),
                )
                for _ in range(2_000)
            ]
            loo = []
            for omitted in indices:
                train = indices[indices != omitted]
                loo_gamma = fit_gamma(alpha, beta, estimator, use_groups, train)
                loo.append(
                    math.log10(
                        beta[omitted]
                        / predicted(alpha, loo_gamma, estimator, use_groups)[omitted]
                    )
                )
            seed_sem_log = std / (math.sqrt(3) * beta * math.log(10))
            lack_of_fit = float(np.sum((residual / seed_sem_log) ** 2))
            summary.append(
                {
                    "estimator": estimator,
                    "construction": construction,
                    "gamma": gamma,
                    "gamma_boot_ci95_low": np.percentile(boot, 2.5),
                    "gamma_boot_ci95_high": np.percentile(boot, 97.5),
                    "r2_log_beta": 1
                    - float(residual @ residual) / float(null_residual @ null_residual),
                    "rmse_log10_beta": math.sqrt(float(residual @ residual) / len(rows)),
                    "loo_rmse_log10_beta": math.sqrt(float(np.mean(np.square(loo)))),
                    "seed_only_chi2_df9": lack_of_fit,
                    "seed_only_chi2_p": chi2.sf(lack_of_fit, len(rows) - 1),
                }
            )
            if use_groups:
                for row, observed, estimate in zip(rows, beta, fitted):
                    implied = minimize_scalar(
                        lambda value: math.log(
                            group_beta(1 + value * float(row["alpha"]), estimator)
                            / observed
                        )
                        ** 2,
                        bounds=(1e-6, 2),
                        method="bounded",
                    ).x
                    corpus_rows.append(
                        {
                            "estimator": estimator,
                            "corpus": row["corpus"],
                            "alpha": row["alpha"],
                            "observed_beta": observed,
                            "common_gamma_predicted_beta": estimate,
                            "observed_to_predicted_ratio": observed / estimate,
                            "corpus_implied_gamma": implied,
                        }
                    )

    for path, output in (
        (DATA / "efficient_coding_validation_all_ten_summary.csv", summary),
        (DATA / "efficient_coding_validation_all_ten_corpora.csv", corpus_rows),
    ):
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=output[0])
            writer.writeheader()
            writer.writerows(output)

    assert all(np.isfinite(float(value)) for row in summary for value in row.values() if not isinstance(value, str))


if __name__ == "__main__":
    main()
