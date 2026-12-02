import numpy as np

from sai.conformal import conformal_interval, conformal_quantile, interval_coverage


def test_split_conformal_test_coverage_is_near_nominal():
    rng = np.random.default_rng(2025)
    calibration_errors = rng.normal(size=(5000, 4))
    test_errors = rng.normal(size=(5000, 4))
    half_width = conformal_quantile(calibration_errors, coverage=0.9)
    lower, upper = conformal_interval(np.zeros_like(test_errors), half_width)
    coverage = interval_coverage(test_errors, lower, upper)
    assert np.all(np.abs(coverage - 0.9) <= 0.05)


def test_conformal_quantile_uses_calibration_scores_only_and_returns_per_target():
    calibration = np.asarray([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
    quantile = conformal_quantile(calibration, coverage=0.5)
    assert quantile.shape == (2,)
    assert np.allclose(quantile, [2.0, 20.0])
