"""Regression metrics for the frozen-probe tasks."""

import numpy as np

MAD_TO_SIGMA = 1.4826


def residuals(y_true, y_pred, relative: bool = False):
    """Return (pred - true), divided by (1 + true) when `relative` (redshift)."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    res = y_pred - y_true
    return res / (1.0 + y_true) if relative else res


def sigma_mad(y_true, y_pred, relative: bool = False) -> float:
    res = residuals(y_true, y_pred, relative)
    return float(MAD_TO_SIGMA * np.median(np.abs(res - np.median(res))))


def sigma_68(y_true, y_pred, relative: bool = False) -> float:
    res = residuals(y_true, y_pred, relative)
    return float((np.percentile(res, 84) - np.percentile(res, 16)) / 2)


def outlier_rate(y_true, y_pred, threshold: float = 0.15, relative: bool = True) -> float:
    """Percentage of samples with |residual| above `threshold` (redshift: |dz|/(1+z) > 0.15)."""
    return float(100.0 * np.mean(np.abs(residuals(y_true, y_pred, relative)) > threshold))


def regression_metrics(y_true, y_pred, relative: bool = False) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    ss_res, ss_tot = np.sum(err**2), np.sum((y_true - y_true.mean()) ** 2)
    out = {
        "r2": float(1.0 - ss_res / ss_tot),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "sigma_mad": sigma_mad(y_true, y_pred, relative),
        "sigma_68": sigma_68(y_true, y_pred, relative),
    }
    if relative:
        out["outlier_pct"] = outlier_rate(y_true, y_pred)
    return out
