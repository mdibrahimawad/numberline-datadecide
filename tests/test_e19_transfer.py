import numpy as np
import pytest

from src.e19_mech import transfer_metrics


def test_perfect_association_does_not_imply_calibration():
    y = np.arange(10)
    metrics = transfer_metrics(y + 10, y)
    assert metrics["transfer_predictive_r2"] < 0
    assert metrics["r2_transfer"] == metrics["transfer_corr_squared"] == pytest.approx(1)
    assert transfer_metrics(y, y)["transfer_predictive_r2"] == 1
