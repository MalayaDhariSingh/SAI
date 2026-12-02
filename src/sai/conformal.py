"""Split-conformal intervals for scalar ensemble predictions."""

from __future__ import annotations

import numpy as np


def conformal_quantile(
    calibration_residuals: np.ndarray, coverage: float = 0.9
) -> np.ndarray:
    """Finite-sample split-conformal quantile of absolute residuals per target."""
    residuals = np.asarray(calibration_residuals, dtype=np.float64)
    if residuals.ndim != 2 or residuals.shape[0] == 0:
        raise ValueError("calibration_residuals must be a non-empty 2-D array")
    if not 0.0 < coverage < 1.0:
        raise ValueError("coverage must be between 0 and 1")
    if not np.all(np.isfinite(residuals)):
        raise ValueError("calibration_residuals must be finite")
    scores = np.abs(residuals)
    rank = min(int(np.ceil((len(scores) + 1) * coverage)), len(scores))
    return np.partition(scores, rank - 1, axis=0)[rank - 1]


def conformal_interval(
    mean: np.ndarray, half_width: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Build symmetric intervals from ensemble means and calibrated half-widths."""
    center = np.asarray(mean, dtype=np.float64)
    width = np.asarray(half_width, dtype=np.float64)
    return center - width, center + width


def interval_coverage(
    truth: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> np.ndarray:
    """Empirical marginal coverage for each scalar target."""
    truth_array = np.asarray(truth)
    return np.mean((truth_array >= lower) & (truth_array <= upper), axis=0)


def interval_mean_width(lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Mean width of each scalar prediction interval."""
    return np.mean(np.asarray(upper) - np.asarray(lower), axis=0)
