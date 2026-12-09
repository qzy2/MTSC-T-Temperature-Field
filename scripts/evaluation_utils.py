"""Evaluation metrics, curve-blending, rolling-window scoring, and simplex-LS helpers."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from mtsc_python_pipeline import _read_wide_csv, _unity_adjust_curves


DEFAULT_TEST_POINTS = (3, 8, 11, 35, 38, 41, 44, 50)


def compute_metrics(pred: np.ndarray, obs: np.ndarray) -> dict[str, float | int]:
    """Compute MAE, RMSE, signed bias (pred - obs), and R2."""
    error = np.asarray(pred, dtype=np.float64) - np.asarray(obs, dtype=np.float64)
    obs_arr = np.asarray(obs, dtype=np.float64)
    sse = float(np.square(error).sum())
    sst = float(np.square(obs_arr - obs_arr.mean()).sum())
    return {
        "MAE_C": float(np.abs(error).mean()),
        "RMSE_C": float(np.sqrt(sse / error.size)),
        "Bias_C": float(error.mean()),
        "R2": float(1.0 - sse / sst) if sst > 1e-12 else float("nan"),
        "n": int(error.size),
    }


def blend_forecast_curves(
    hours: np.ndarray,
    base: np.ndarray,
    residuals: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Reconstruct stitched forecast curves [origin, target_hour, point]."""
    return np.stack(
        [
            _unity_adjust_curves((base[:, p, None] + residuals[:, :, p] @ weights).T, hours)[:, hours]
            for p in range(base.shape[-1])
        ],
        axis=-1,
    )


def read_weights_csv(path: Path, hours: np.ndarray, expected_classes: int = 31) -> np.ndarray:
    """Read a weight table [Class x Time] and validate simplex normalization."""
    corner, t, classes, w = _read_wide_csv(path)
    if corner.casefold() != "class":
        raise ValueError(f"Expected 'Class' header in top-left cell, got {corner!r}")
    parsed = [int(re.search(r"(\d+)$", s)[1]) for s in classes]
    if parsed != list(range(1, expected_classes + 1)):
        raise ValueError(f"Unexpected class sequence in {path}: {classes[:5]}")
    np.testing.assert_array_equal(t, hours)
    if not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError(f"Non-finite or negative weights in {path}")
    np.testing.assert_allclose(w.sum(axis=0), 1.0, rtol=0.0, atol=2e-3)
    return w


def score_forecast_cube(
    pred: np.ndarray,
    obs: np.ndarray,
    hours: np.ndarray,
    horizon_steps: int = 11,
) -> tuple[dict[str, float | int], pd.DataFrame]:
    """Evaluate rolling forecast windows across all issue times."""
    rows, ap_list, ay_list = [], [], []
    for j, h in enumerate(hours):
        win = slice(j, j + horizon_steps)
        pj, yj = pred[j, win], obs[win]
        rows.append({"origin_h": int(h), **compute_metrics(pj, yj)})
        ap_list.append(pj.ravel())
        ay_list.append(yj.ravel())

    df = pd.DataFrame(rows)
    ap_flat, ay_flat = np.concatenate(ap_list), np.concatenate(ay_list)
    pooled = compute_metrics(ap_flat, ay_flat)
    imax, imin = df["MAE_C"].idxmax(), df["R2"].idxmin()

    summary: dict[str, float | int] = {
        "MAE_mean": float(df["MAE_C"].mean()),
        "RMSE_mean": float(df["RMSE_C"].mean()),
        "Bias_mean": float(df["Bias_C"].mean()),
        "Mean_R2": float(df["R2"].mean()),
        "MAE_max": float(df.loc[imax, "MAE_C"]),
        "MAE_max_origin_h": int(df.loc[imax, "origin_h"]),
        "R2_min": float(df.loc[imin, "R2"]),
        "R2_min_origin_h": int(df.loc[imin, "origin_h"]),
        "Pooled_MAE": float(pooled["MAE_C"]),
        "Pooled_RMSE": float(pooled["RMSE_C"]),
        "Pooled_Bias": float(pooled["Bias_C"]),
        "Pooled_SD": float((ap_flat - ay_flat).std(ddof=1)),
        "Pooled_R2": float(pooled["R2"]),
        "n_pairs": len(ap_flat),
    }
    return summary, df


def solve_simplex_ls(basis_windows: np.ndarray, obs_windows: np.ndarray) -> np.ndarray:
    """Constrained simplex least squares: min ||A w - b||_2^2 s.t. w >= 0, sum(w) = 1.

    Args:
        basis_windows: Array of shape [N, seq_len, n_sensors, n_classes].
        obs_windows: Array of shape [N, seq_len, n_sensors].
    Returns:
        Weight matrix of shape [N, n_classes].
    """
    n_samples, _, _, n_classes = basis_windows.shape
    out = np.empty((n_samples, n_classes), dtype=np.float64)
    w0 = np.full(n_classes, 1.0 / n_classes, dtype=np.float64)
    bounds = [(0.0, 1.0)] * n_classes
    cons = {
        "type": "eq",
        "fun": lambda w: float(np.sum(w) - 1.0),
        "jac": lambda w: np.ones(n_classes, dtype=np.float64),
    }
    for i in range(n_samples):
        A = basis_windows[i].reshape(-1, n_classes).astype(np.float64)
        b = obs_windows[i].reshape(-1).astype(np.float64)
        AtA = A.T @ A
        Atb = A.T @ b
        res = minimize(
            lambda w: 0.5 * float(np.sum((A @ w - b) ** 2)),
            w0,
            jac=lambda w: AtA @ w - Atb,
            method="SLSQP",
            bounds=bounds,
            constraints=cons,
            options={"ftol": 1e-10, "maxiter": 300},
        )
        w = np.clip(res.x, 0.0, None)
        w /= w.sum()
        out[i] = w
    return out
