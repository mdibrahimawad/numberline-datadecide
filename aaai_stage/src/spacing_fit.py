"""Spacing estimators for number-line group means."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar


def _positions(gaps: np.ndarray, positions) -> np.ndarray:
    positions = (
        np.arange(len(gaps), dtype=float)
        if positions is None
        else np.asarray(positions, dtype=float)
    )
    if positions.shape != gaps.shape or not np.all(np.isfinite(positions)):
        raise ValueError("positions must be finite and match gaps")
    return positions


def _raw_r2(gaps: np.ndarray, predicted: np.ndarray) -> float:
    ss_res = float(np.sum((gaps - predicted) ** 2))
    ss_tot = float(np.sum((gaps - gaps.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def fit_spacing_direct(
    gaps, *, positions=None, compute_r2: bool = True
) -> tuple[float, float, float]:
    """Fit d_i = scale * beta**position_i in the original gap space."""
    gaps = np.asarray(gaps, dtype=float)
    if len(gaps) < 2 or not np.all(np.isfinite(gaps)) or not np.any(gaps):
        return float("nan"), float("nan"), float("nan")

    positions = _positions(gaps, positions)

    def loss(log_beta: float) -> float:
        basis = np.exp(log_beta * positions)
        scale = np.dot(gaps, basis) / np.dot(basis, basis)
        return float(np.sum((gaps - scale * basis) ** 2))

    result = minimize_scalar(loss, bounds=(-8, 8), method="bounded")
    beta = float(np.exp(result.x))
    basis = beta**positions
    scale = float(np.dot(gaps, basis) / np.dot(basis, basis))
    if not compute_r2:
        return beta, scale, float("nan")
    return beta, scale, _raw_r2(gaps, scale * basis)


def fit_spacing_log(
    gaps, *, positions=None, compute_r2: bool = True, eps: float = 1e-8
) -> tuple[float, float, float]:
    """Fit log(d_i) = log(scale) + position_i * log(beta)."""
    gaps = np.asarray(gaps, dtype=float)
    if len(gaps) < 2 or not np.all(np.isfinite(gaps)) or not np.any(gaps):
        return float("nan"), float("nan"), float("nan")

    positions = _positions(gaps, positions)
    clipped = np.clip(gaps, eps, None)
    slope, intercept = np.polyfit(positions, np.log(clipped), 1)
    beta, scale = float(np.exp(slope)), float(np.exp(intercept))
    if not compute_r2:
        return beta, scale, float("nan")
    return beta, scale, _raw_r2(gaps, scale * beta**positions)


if __name__ == "__main__":
    beta, scale, r2 = fit_spacing_direct([2.0, 4.0, 8.0])
    assert np.isclose([beta, scale, r2], [2.0, 2.0, 1.0]).all()
    for fit in (fit_spacing_direct, fit_spacing_log):
        beta, scale, r2 = fit([2.0, 4.0, 8.0], positions=[0.0, 0.5, 1.0])
        assert np.isclose([beta, scale, r2], [4.0, 2.0, 1.0]).all()
