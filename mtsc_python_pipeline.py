"""Pure-Python MTSC-Transformer ONNX inference, calibration, and spatial-cache evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import onnxruntime as ort
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_CACHE_DIR = DEFAULT_DATA_DIR / "spatial_cache"
DEFAULT_TEST_POINTS = (3, 8, 11, 35, 38, 41, 44, 50)


@dataclass(frozen=True)
class InferenceResult:
    times: np.ndarray
    logits: np.ndarray  # [time, class]
    probabilities: np.ndarray  # [class, time]
    logit_scale: float


@dataclass(frozen=True)
class EvaluationInputs:
    times: np.ndarray
    probabilities: np.ndarray  # [class, prediction time]
    point_ids: np.ndarray
    real_temperature: np.ndarray  # [point, key time]
    base_temperature: np.ndarray  # [hour, point]
    case_error_temperature: np.ndarray  # [hour, class, point]


def _time_label(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:g}"


def _read_wide_csv(path: Path) -> tuple[str, np.ndarray, list[str], np.ndarray]:
    """Read row-oriented CSV format [corner, t0, t1, ...] without altering row order."""
    frame = pd.read_csv(path, header=None, encoding="utf-8-sig")
    if frame.shape[0] < 2 or frame.shape[1] < 2:
        raise ValueError(f"Insufficient CSV rows/columns: {path}")
    corner = str(frame.iloc[0, 0]).strip()
    times = frame.iloc[0, 1:].astype(float).to_numpy()
    row_labels = [str(value).strip() for value in frame.iloc[1:, 0].tolist()]
    values = frame.iloc[1:, 1:].astype(float).to_numpy()
    if values.shape[1] != times.size:
        raise ValueError(f"CSV time columns do not match data columns: {path}")
    return corner, times, row_labels, values


def _read_scaler(path: Path) -> tuple[np.ndarray, np.ndarray]:
    values = np.loadtxt(path, delimiter=",", dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != 2:
        raise ValueError(f"Scaler CSV must contain exactly two rows (mean, std): {path}")
    mean, std = values
    std = std.copy()
    std[std == 0] = 1.0
    return mean, std


def infer_onnx(
    model_path: Path,
    scaler_path: Path,
    temp_input_path: Path,
    logit_scale: float = 1.0,
    provider: str | None = None,
    class_bias: dict[int, float] | None = None,
) -> InferenceResult:
    """Run causal, left-padded sliding-window ONNX inference."""
    if logit_scale <= 0:
        raise ValueError("logit_scale must be greater than 0")

    _corner, times, feature_names, feature_values = _read_wide_csv(temp_input_path)
    try:
        point_ids = np.asarray(
            [int(float(value)) for value in feature_names], dtype=np.int64
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "TempInput row labels must be numeric sensor POINT IDs"
        ) from exc
    if point_ids.size != np.unique(point_ids).size:
        raise ValueError("TempInput row labels contain duplicate POINT IDs")

    raw_features = np.vstack((times.reshape(1, -1), feature_values))
    mean, std = _read_scaler(scaler_path)

    available = ort.get_available_providers()
    if provider is None:
        providers = [
            name
            for name in ("CUDAExecutionProvider", "CPUExecutionProvider")
            if name in available
        ]
    else:
        if provider not in available:
            raise ValueError(
                f"ONNX Runtime provider unavailable: {provider}; available: {available}"
            )
        providers = [provider]

    session = ort.InferenceSession(str(model_path), providers=providers)
    input_meta = session.get_inputs()[0]
    output_meta = session.get_outputs()[0]
    if len(input_meta.shape) != 3:
        raise ValueError(
            f"Expected model input shape [batch, seq, feature], got {input_meta.shape}"
        )
    seq_len = int(input_meta.shape[1])
    model_feature_count = int(input_meta.shape[2])
    if raw_features.shape[0] != model_feature_count:
        raise ValueError(
            f"TempInput feature count (including time)={raw_features.shape[0]}, "
            f"but ONNX model requires {model_feature_count}"
        )
    if mean.size != model_feature_count or std.size != model_feature_count:
        raise ValueError(
            f"Scaler dimension mean/std={mean.size}/{std.size}, "
            f"but ONNX model requires {model_feature_count}"
        )

    windows: list[np.ndarray] = []
    for current_index in range(times.size):
        first_index = max(0, current_index - seq_len + 1)
        window = raw_features[:, first_index : current_index + 1]
        missing = seq_len - window.shape[1]
        if missing:
            window = np.concatenate(
                (np.repeat(raw_features[:, 0:1], missing, axis=1), window), axis=1
            )
        windows.append(((window.T - mean) / std).astype(np.float32))

    batch = np.stack(windows, axis=0)
    logits = session.run([output_meta.name], {input_meta.name: batch})[0]
    if logits.ndim != 2:
        logits = np.asarray(logits).reshape(times.size, -1)
    adjusted_logits = logits.astype(np.float64) * logit_scale
    if class_bias:
        for class_number, bias in class_bias.items():
            if class_number < 1 or class_number > adjusted_logits.shape[1]:
                raise ValueError(
                    f"Class bias index must be in 1..{adjusted_logits.shape[1]}, got {class_number}"
                )
            adjusted_logits[:, class_number - 1] += float(bias)
    probabilities = softmax(adjusted_logits, axis=1).T
    return InferenceResult(times, logits.astype(np.float64), probabilities, logit_scale)


def write_probabilities(path: Path, result: InferenceResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        result.probabilities,
        index=[f"Class_{index + 1}" for index in range(result.probabilities.shape[0])],
        columns=[_time_label(value) for value in result.times],
    )
    frame.index.name = "Class"
    frame.to_csv(path, encoding="utf-8-sig", float_format="%.8f")


def write_logits(path: Path, result: InferenceResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        result.logits.T,
        index=[f"Class_{index + 1}_Logit" for index in range(result.logits.shape[1])],
        columns=[_time_label(value) for value in result.times],
    )
    frame.index.name = "Class"
    frame.to_csv(path, encoding="utf-8-sig")


def load_evaluation_inputs(
    probability_path: Path,
    real_temperature_path: Path,
    base_temperature_path: Path,
    case_error_temperature_path: Path,
) -> EvaluationInputs:
    corner, times, _case_names, probabilities = _read_wide_csv(probability_path)
    if corner.lower() != "class":
        raise ValueError(f"Expected top-left header 'Class', got {corner!r}")

    _real_corner, real_times, point_labels, real_temperature = _read_wide_csv(
        real_temperature_path
    )
    try:
        point_ids = np.asarray(
            [int(float(value)) for value in point_labels], dtype=np.int64
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("Measured temperature row labels must be numeric POINT IDs") from exc
    if point_ids.size != np.unique(point_ids).size:
        raise ValueError("Measured temperature table contains duplicate POINT IDs")
    if times.shape != real_times.shape or not np.allclose(times, real_times, atol=1e-6):
        raise ValueError("Timestamps differ between weights CSV and measured temperature CSV")

    with base_temperature_path.open("r", encoding="utf-8-sig") as handle:
        base_temperature = np.asarray(json.load(handle), dtype=np.float64)
    with case_error_temperature_path.open("r", encoding="utf-8-sig") as handle:
        case_error_temperature = np.asarray(json.load(handle), dtype=np.float64)

    if base_temperature.ndim != 2:
        raise ValueError(f"baseTemp must be [hour, point], got {base_temperature.shape}")
    if case_error_temperature.ndim != 3:
        raise ValueError(
            f"allCaseErrorTemp must be [hour, class, point], got {case_error_temperature.shape}"
        )
    if case_error_temperature.shape[0] != base_temperature.shape[0]:
        raise ValueError("Hour count mismatch between baseTemp and allCaseErrorTemp")
    if case_error_temperature.shape[1] != probabilities.shape[0]:
        raise ValueError(
            f"Class count mismatch: weights={probabilities.shape[0]}, "
            f"cache={case_error_temperature.shape[1]}"
        )
    if base_temperature.shape[1] != point_ids.size:
        raise ValueError(
            f"Point count mismatch: cache={base_temperature.shape[1]}, "
            f"measured={point_ids.size}"
        )
    if np.any(times < 0) or np.any(times.astype(int) >= base_temperature.shape[0]):
        raise ValueError("Timestamps exceed spatial cache horizon")

    column_sums = probabilities.sum(axis=0)
    if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0):
        raise ValueError("Weight matrix contains negative, NaN, or Inf values")
    if not np.allclose(column_sums, 1.0, atol=2e-3):
        raise ValueError(
            f"Weight columns must sum to 1.0, got range {column_sums.min():.6f}..{column_sums.max():.6f}"
        )

    return EvaluationInputs(
        times=times,
        probabilities=probabilities,
        point_ids=point_ids,
        real_temperature=real_temperature,
        base_temperature=base_temperature,
        case_error_temperature=case_error_temperature,
    )


def _unity_adjust_curves(raw_curves: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Apply causal history splicing and linear transition across update steps."""
    adjusted = raw_curves.copy()
    for prediction_index in range(1, times.size):
        previous_time = int(times[prediction_index - 1])
        current_time = int(times[prediction_index])
        previous_curve = adjusted[prediction_index - 1]
        current_curve = adjusted[prediction_index]
        current_curve[:previous_time] = previous_curve[:previous_time]
        if current_time > previous_time:
            hours = np.arange(previous_time, current_time, dtype=np.int64)
            blend = (hours - previous_time) / float(current_time - previous_time)
            current_curve[hours] = (
                previous_curve[hours]
                + (current_curve[hours] - previous_curve[hours]) * blend
            )
    return adjusted


def evaluate_unity_equivalent(
    inputs: EvaluationInputs,
    test_points: Sequence[int] = DEFAULT_TEST_POINTS,
    future_points: int = 11,
) -> pd.DataFrame:
    """Evaluate rolling-window forecast accuracy at withheld monitoring points."""
    if future_points < 1:
        raise ValueError("future_points must be at least 1")

    point_lookup = {int(point): index for index, point in enumerate(inputs.point_ids)}
    missing = [int(point) for point in test_points if int(point) not in point_lookup]
    if missing:
        raise ValueError(f"Requested test points missing from measured table: {missing}")
    point_indices = np.asarray([point_lookup[int(point)] for point in test_points])
    hour_indices = inputs.times.astype(int)
    time_count = inputs.times.size
    point_count = len(test_points)

    absolute_errors = np.empty((time_count, point_count, time_count), dtype=np.float64)
    squared_errors = np.empty_like(absolute_errors)
    signed_errors = np.empty_like(absolute_errors)

    for output_point_index, source_point_index in enumerate(point_indices):
        error_curves = (
            inputs.case_error_temperature[:, :, source_point_index]
            @ inputs.probabilities
        )
        raw_curves = (
            error_curves
            + inputs.base_temperature[:, source_point_index : source_point_index + 1]
        ).T
        adjusted_curves = _unity_adjust_curves(raw_curves, inputs.times)
        predicted_at_key_times = adjusted_curves[:, hour_indices]
        real = inputs.real_temperature[source_point_index]
        error = real.reshape(1, -1) - predicted_at_key_times
        signed_errors[:, output_point_index, :] = error
        absolute_errors[:, output_point_index, :] = np.abs(error)
        squared_errors[:, output_point_index, :] = error * error

    rows: list[dict[str, float | int | str]] = []
    for prediction_index, prediction_time in enumerate(inputs.times):
        future_end = min(prediction_index + future_points, time_count)
        future_abs = absolute_errors[prediction_index, :, prediction_index:future_end]
        future_squared = squared_errors[prediction_index, :, prediction_index:future_end]
        future_real = inputs.real_temperature[
            point_indices, prediction_index:future_end
        ]
        future_predicted = future_real - signed_errors[
            prediction_index, :, prediction_index:future_end
        ]

        row: dict[str, float | int | str] = {"predTime": _time_label(prediction_time)}
        for local_index, point in enumerate(test_points):
            row[str(int(point))] = float(future_abs[local_index].mean())

        all_abs = absolute_errors[prediction_index]
        all_squared = squared_errors[prediction_index]
        row[""] = ""
        row["AllMAE"] = float(all_abs.mean())
        row["AllRMSE"] = float(np.sqrt(all_squared.mean()))
        row["FutureMAE"] = float(future_abs.mean())
        row["FutureRMSE"] = float(np.sqrt(future_squared.mean()))
        valid = np.abs(future_real) > 1e-6
        row["FutureMAPE"] = float(
            np.sum(np.abs(future_real - future_predicted)[valid] / np.abs(future_real[valid]))
            / future_real.size
        )
        real_mean = float(future_real.mean())
        ss_total = float(np.square(future_real - real_mean).sum())
        ss_residual = float(future_squared.sum())
        row["FutureR2"] = (
            1.0 - ss_residual / ss_total
            if ss_total > 1e-6
            else (1.0 if ss_residual < 1e-6 else -9999.0)
        )
        rows.append(row)

    columns = (
        ["predTime"]
        + [str(int(point)) for point in test_points]
        + ["", "AllMAE", "AllRMSE", "FutureMAE", "FutureRMSE", "FutureMAPE", "FutureR2"]
    )
    return pd.DataFrame(rows, columns=columns)


def write_evaluation(path: Path, evaluation: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    formats = {
        **{column: "%.2f" for column in evaluation.columns[1:-7]},
        "AllMAE": "%.3f",
        "AllRMSE": "%.3f",
        "FutureMAE": "%.3f",
        "FutureRMSE": "%.3f",
        "FutureMAPE": "%.4f",
        "FutureR2": "%.3f",
    }
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(evaluation.columns)
        for _, row in evaluation.iterrows():
            writer.writerow(
                [
                    formats[column] % float(value)
                    if column in formats and value != ""
                    else value
                    for column, value in row.items()
                ]
            )


def future_mae_summary(evaluation: pd.DataFrame) -> dict[str, float | int]:
    values = evaluation["FutureMAE"].astype(float).to_numpy()
    return {
        "time_count": int(values.size),
        "mean_future_mae": float(values.mean()),
        "min_future_mae": float(values.min()),
        "max_future_mae": float(values.max()),
    }


def _evaluation_from_probabilities(
    probabilities: np.ndarray,
    template: EvaluationInputs,
    test_points: Sequence[int],
    future_points: int,
) -> pd.DataFrame:
    inputs = EvaluationInputs(
        times=template.times,
        probabilities=probabilities,
        point_ids=template.point_ids,
        real_temperature=template.real_temperature,
        base_temperature=template.base_temperature,
        case_error_temperature=template.case_error_temperature,
    )
    return evaluate_unity_equivalent(inputs, test_points, future_points)


def optimize_logit_scale(
    logits: np.ndarray,
    template: EvaluationInputs,
    test_points: Sequence[int],
    future_points: int,
    lower: float = 0.05,
    upper: float = 4.0,
) -> tuple[float, pd.DataFrame]:
    """Fit scalar logit temperature against mean FutureMAE."""
    if not 0 < lower < upper:
        raise ValueError("logit scale bounds must satisfy 0 < lower < upper")

    def objective(scale: float) -> float:
        probabilities = softmax(logits * scale, axis=1).T
        evaluation = _evaluation_from_probabilities(
            probabilities, template, test_points, future_points
        )
        return float(evaluation["FutureMAE"].mean())

    grid = np.geomspace(lower, upper, 33)
    scores = np.asarray([objective(float(value)) for value in grid])
    best_index = int(scores.argmin())
    left = float(grid[max(0, best_index - 1)])
    right = float(grid[min(grid.size - 1, best_index + 1)])
    if left == right:
        best_scale = float(grid[best_index])
    else:
        result = minimize_scalar(
            objective,
            bounds=(left, right),
            method="bounded",
            options={"xatol": 1e-5},
        )
        best_scale = float(result.x)
    probabilities = softmax(logits * best_scale, axis=1).T
    evaluation = _evaluation_from_probabilities(
        probabilities, template, test_points, future_points
    )
    return best_scale, evaluation


def optimize_single_class_bias(
    logits: np.ndarray,
    template: EvaluationInputs,
    test_points: Sequence[int],
    future_points: int,
    lower: float = -3.0,
    upper: float = 3.0,
) -> tuple[int, float, pd.DataFrame]:
    """Keep logit_scale=1 and fit a single additive class bias."""
    if lower >= upper:
        raise ValueError("class bias bounds must satisfy lower < upper")

    best_score = math.inf
    best_class_number = 0
    best_bias = 0.0

    for class_index in range(logits.shape[1]):
        def objective(bias: float) -> float:
            adjusted = logits.copy()
            adjusted[:, class_index] += bias
            probabilities = softmax(adjusted, axis=1).T
            evaluation = _evaluation_from_probabilities(
                probabilities, template, test_points, future_points
            )
            return float(evaluation["FutureMAE"].mean())

        result = minimize_scalar(
            objective,
            bounds=(lower, upper),
            method="bounded",
            options={"xatol": 1e-5},
        )
        if float(result.fun) < best_score:
            best_score = float(result.fun)
            best_class_number = class_index + 1
            best_bias = float(result.x)

    adjusted = logits.copy()
    adjusted[:, best_class_number - 1] += best_bias
    probabilities = softmax(adjusted, axis=1).T
    evaluation = _evaluation_from_probabilities(
        probabilities, template, test_points, future_points
    )
    return best_class_number, best_bias, evaluation


def _parse_test_points(text: str) -> tuple[int, ...]:
    values = tuple(int(item.strip()) for item in text.split(",") if item.strip())
    if not values:
        raise argparse.ArgumentTypeError("At least one evaluation point ID is required")
    return values


def _parse_class_bias(text: str) -> dict[int, float]:
    """Parse one or more 1-based CLASS:BIAS pairs separated by commas."""
    result: dict[int, float] = {}
    try:
        for item in text.split(","):
            class_text, bias_text = item.strip().split(":", maxsplit=1)
            result[int(class_text)] = float(bias_text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Class bias format must be CLASS:BIAS, e.g. 20:1.65"
        ) from error
    if not result:
        raise argparse.ArgumentTypeError("At least one class bias entry is required")
    return result


def _add_common_evaluation_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--real-temperature",
        type=Path,
        default=DEFAULT_DATA_DIR / "TempInput_measured.csv",
        help="Measured temperature table used for evaluation",
    )
    parser.add_argument(
        "--base-temperature",
        type=Path,
        default=DEFAULT_CACHE_DIR / "baseTemp.json",
    )
    parser.add_argument(
        "--case-error-temperature",
        type=Path,
        default=DEFAULT_CACHE_DIR / "allCaseErrorTemp.json",
    )
    parser.add_argument(
        "--test-points",
        type=_parse_test_points,
        default=DEFAULT_TEST_POINTS,
        help="Comma-separated withheld POINT IDs for evaluation",
    )
    parser.add_argument("--future-points", type=int, default=11)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    infer_parser = subparsers.add_parser("infer", help="Run ONNX inference and export weight CSV")
    infer_parser.add_argument("--model", type=Path, default=DEFAULT_OUTPUT_DIR / "CE_plus_Rec_mix_seed42.onnx")
    infer_parser.add_argument("--scaler", type=Path, default=DEFAULT_DATA_DIR / "train_mean_std.csv")
    infer_parser.add_argument("--input", type=Path, default=DEFAULT_DATA_DIR / "TempInput_v3.csv")
    infer_parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR / "Transformer_predictions.csv")
    infer_parser.add_argument("--logits-output", type=Path)
    infer_parser.add_argument("--logit-scale", type=float, default=1.0)
    infer_parser.add_argument(
        "--class-bias",
        type=_parse_class_bias,
        help="Optional additive class logit biases (1-based), e.g. 20:1.65",
    )
    infer_parser.add_argument("--provider")
    infer_parser.add_argument("--copy-to", type=Path, help="Optional secondary output copy path")

    evaluate_parser = subparsers.add_parser("evaluate", help="Evaluate saved case weights against spatial cache")
    evaluate_parser.add_argument("--probabilities", type=Path, default=DEFAULT_OUTPUT_DIR / "Transformer_predictions.csv")
    evaluate_parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR / "MTSC_Evaluation.csv")
    _add_common_evaluation_arguments(evaluate_parser)

    run_parser = subparsers.add_parser("run", help="Run ONNX inference and immediately evaluate")
    run_parser.add_argument("--model", type=Path, default=DEFAULT_OUTPUT_DIR / "CE_plus_Rec_mix_seed42.onnx")
    run_parser.add_argument("--scaler", type=Path, default=DEFAULT_DATA_DIR / "train_mean_std.csv")
    run_parser.add_argument("--input", type=Path, default=DEFAULT_DATA_DIR / "TempInput_v3.csv")
    run_parser.add_argument("--probabilities-output", type=Path, default=DEFAULT_OUTPUT_DIR / "Transformer_predictions.csv")
    run_parser.add_argument("--evaluation-output", type=Path, default=DEFAULT_OUTPUT_DIR / "MTSC_Evaluation.csv")
    run_parser.add_argument("--logit-scale", type=float, default=1.0)
    run_parser.add_argument(
        "--class-bias",
        type=_parse_class_bias,
        help="Optional additive class logit biases (1-based), e.g. 20:1.65",
    )
    run_parser.add_argument("--provider")
    run_parser.add_argument("--copy-to", type=Path)
    _add_common_evaluation_arguments(run_parser)

    calibrate_parser = subparsers.add_parser(
        "calibrate", help="Optimize scalar logit temperature against FutureMAE"
    )
    calibrate_parser.add_argument("--model", type=Path, default=DEFAULT_OUTPUT_DIR / "CE_plus_Rec_mix_seed42.onnx")
    calibrate_parser.add_argument("--scaler", type=Path, default=DEFAULT_DATA_DIR / "train_mean_std.csv")
    calibrate_parser.add_argument("--input", type=Path, default=DEFAULT_DATA_DIR / "TempInput_v3.csv")
    calibrate_parser.add_argument("--probabilities-output", type=Path, default=DEFAULT_OUTPUT_DIR / "Transformer_predictions_optimized.csv")
    calibrate_parser.add_argument("--baseline-evaluation-output", type=Path, default=DEFAULT_OUTPUT_DIR / "MTSC_Evaluation_baseline.csv")
    calibrate_parser.add_argument("--evaluation-output", type=Path, default=DEFAULT_OUTPUT_DIR / "MTSC_Evaluation_optimized.csv")
    calibrate_parser.add_argument("--comparison-output", type=Path, default=DEFAULT_OUTPUT_DIR / "MTSC_FutureMAE_comparison.csv")
    calibrate_parser.add_argument("--summary-output", type=Path, default=DEFAULT_OUTPUT_DIR / "MTSC_calibration_summary.json")
    calibrate_parser.add_argument("--lower", type=float, default=0.05)
    calibrate_parser.add_argument("--upper", type=float, default=4.0)
    calibrate_parser.add_argument("--provider")
    calibrate_parser.add_argument("--copy-to", type=Path)
    _add_common_evaluation_arguments(calibrate_parser)

    bias_parser = subparsers.add_parser(
        "calibrate-bias",
        help="Optimize single additive class bias with logit_scale=1",
    )
    bias_parser.add_argument("--model", type=Path, default=DEFAULT_OUTPUT_DIR / "CE_plus_Rec_mix_seed42.onnx")
    bias_parser.add_argument("--scaler", type=Path, default=DEFAULT_DATA_DIR / "train_mean_std.csv")
    bias_parser.add_argument("--input", type=Path, default=DEFAULT_DATA_DIR / "TempInput_v3.csv")
    bias_parser.add_argument("--probabilities-output", type=Path, default=DEFAULT_OUTPUT_DIR / "Transformer_predictions_bias.csv")
    bias_parser.add_argument("--evaluation-output", type=Path, default=DEFAULT_OUTPUT_DIR / "MTSC_Evaluation_bias.csv")
    bias_parser.add_argument("--summary-output", type=Path, default=DEFAULT_OUTPUT_DIR / "MTSC_bias_summary.json")
    bias_parser.add_argument("--lower", type=float, default=-3.0)
    bias_parser.add_argument("--upper", type=float, default=3.0)
    bias_parser.add_argument("--provider")
    bias_parser.add_argument("--copy-to", type=Path)
    _add_common_evaluation_arguments(bias_parser)

    train_parser = subparsers.add_parser(
        "train", help="Invoke MTSC-Transformer.py training and ONNX export"
    )
    train_parser.add_argument("--script", type=Path, default=PROJECT_ROOT / "MTSC-Transformer.py")
    train_parser.add_argument("--skip-training", action="store_true", help="Run inference only using existing checkpoints")
    return parser


def _load_template(args: argparse.Namespace, probability_path: Path) -> EvaluationInputs:
    return load_evaluation_inputs(
        probability_path,
        args.real_temperature,
        args.base_temperature,
        args.case_error_temperature,
    )


def _print_summary(summary: dict[str, float | int]) -> None:
    print(
        "FutureMAE: "
        f"mean={summary['mean_future_mae']:.6f}, "
        f"min={summary['min_future_mae']:.6f}, "
        f"max={summary['max_future_mae']:.6f}, "
        f"times={summary['time_count']}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "train":
        cmd = [sys.executable, args.script.name]
        if args.skip_training:
            cmd.append("--infer-only")
        completed = subprocess.run(
            cmd,
            cwd=args.script.resolve().parent,
            env=os.environ.copy(),
            check=False,
        )
        return int(completed.returncode)

    if args.command == "infer":
        result = infer_onnx(
            args.model,
            args.scaler,
            args.input,
            args.logit_scale,
            args.provider,
            args.class_bias,
        )
        write_probabilities(args.output, result)
        if args.logits_output:
            write_logits(args.logits_output, result)
        if args.copy_to:
            args.copy_to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(args.output, args.copy_to)
        print(f"Weights written to: {args.output}")
        return 0

    if args.command == "evaluate":
        inputs = _load_template(args, args.probabilities)
        evaluation = evaluate_unity_equivalent(inputs, args.test_points, args.future_points)
        write_evaluation(args.output, evaluation)
        summary = future_mae_summary(evaluation)
        _print_summary(summary)
        print(f"Evaluation written to: {args.output}")
        return 0

    if args.command == "run":
        result = infer_onnx(
            args.model,
            args.scaler,
            args.input,
            args.logit_scale,
            args.provider,
            args.class_bias,
        )
        write_probabilities(args.probabilities_output, result)
        if args.copy_to:
            args.copy_to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(args.probabilities_output, args.copy_to)
        inputs = _load_template(args, args.probabilities_output)
        evaluation = evaluate_unity_equivalent(inputs, args.test_points, args.future_points)
        write_evaluation(args.evaluation_output, evaluation)
        summary = future_mae_summary(evaluation)
        _print_summary(summary)
        print(f"Weights written to: {args.probabilities_output}")
        print(f"Evaluation written to: {args.evaluation_output}")
        return 0

    if args.command == "calibrate-bias":
        raw_result = infer_onnx(
            args.model, args.scaler, args.input, 1.0, args.provider
        )
        baseline_probabilities = softmax(raw_result.logits, axis=1).T
        baseline_result = InferenceResult(
            raw_result.times,
            raw_result.logits,
            baseline_probabilities,
            1.0,
        )
        temporary_path = args.probabilities_output.with_suffix(".baseline.tmp.csv")
        write_probabilities(temporary_path, baseline_result)
        try:
            template = _load_template(args, temporary_path)
        finally:
            temporary_path.unlink(missing_ok=True)

        baseline_evaluation = _evaluation_from_probabilities(
            baseline_probabilities,
            template,
            args.test_points,
            args.future_points,
        )
        baseline_summary = future_mae_summary(baseline_evaluation)
        class_number, bias, evaluation = optimize_single_class_bias(
            raw_result.logits,
            template,
            args.test_points,
            args.future_points,
            args.lower,
            args.upper,
        )
        adjusted_logits = raw_result.logits.copy()
        adjusted_logits[:, class_number - 1] += bias
        probabilities = softmax(adjusted_logits, axis=1).T
        result = InferenceResult(
            raw_result.times,
            raw_result.logits,
            probabilities,
            1.0,
        )
        write_probabilities(args.probabilities_output, result)
        write_evaluation(args.evaluation_output, evaluation)
        if args.copy_to:
            args.copy_to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(args.probabilities_output, args.copy_to)

        optimized_summary = future_mae_summary(evaluation)
        mean_reduction = (
            baseline_summary["mean_future_mae"] - optimized_summary["mean_future_mae"]
        )
        payload = {
            "objective": "mean FutureMAE over all prediction times",
            "method": "single additive class bias with logit_scale fixed at 1",
            "future_points": args.future_points,
            "test_points": list(args.test_points),
            "logit_scale": 1.0,
            "baseline": baseline_summary,
            "biased_class_number": class_number,
            "additive_logit_bias": bias,
            "optimized": optimized_summary,
            "mean_future_mae_reduction": mean_reduction,
            "relative_reduction_percent": (
                100.0 * mean_reduction / baseline_summary["mean_future_mae"]
            ),
        }
        args.summary_output.parent.mkdir(parents=True, exist_ok=True)
        args.summary_output.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Best class bias: class={class_number}, bias={bias:.8f}")
        _print_summary(optimized_summary)
        print(f"Weights written to: {args.probabilities_output}")
        print(f"Evaluation written to: {args.evaluation_output}")
        print(f"Summary written to: {args.summary_output}")
        return 0

    if args.command == "calibrate":
        raw_result = infer_onnx(args.model, args.scaler, args.input, 1.0, args.provider)
        temporary_probabilities = InferenceResult(
            raw_result.times,
            raw_result.logits,
            softmax(raw_result.logits, axis=1).T,
            1.0,
        )
        temporary_path = args.probabilities_output.with_suffix(".baseline.tmp.csv")
        write_probabilities(temporary_path, temporary_probabilities)
        try:
            template = _load_template(args, temporary_path)
        finally:
            temporary_path.unlink(missing_ok=True)

        baseline_evaluation = _evaluation_from_probabilities(
            temporary_probabilities.probabilities,
            template,
            args.test_points,
            args.future_points,
        )
        write_evaluation(args.baseline_evaluation_output, baseline_evaluation)
        baseline_summary = future_mae_summary(baseline_evaluation)
        best_scale, evaluation = optimize_logit_scale(
            raw_result.logits,
            template,
            args.test_points,
            args.future_points,
            args.lower,
            args.upper,
        )
        optimized_result = InferenceResult(
            raw_result.times,
            raw_result.logits,
            softmax(raw_result.logits * best_scale, axis=1).T,
            best_scale,
        )
        write_probabilities(args.probabilities_output, optimized_result)
        write_evaluation(args.evaluation_output, evaluation)
        comparison = pd.DataFrame(
            {
                "predTime": evaluation["predTime"],
                "baseline_FutureMAE": baseline_evaluation["FutureMAE"],
                "optimized_FutureMAE": evaluation["FutureMAE"],
            }
        )
        comparison["reduction"] = (
            comparison["baseline_FutureMAE"] - comparison["optimized_FutureMAE"]
        )
        args.comparison_output.parent.mkdir(parents=True, exist_ok=True)
        comparison.to_csv(args.comparison_output, index=False, encoding="utf-8-sig")
        if args.copy_to:
            args.copy_to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(args.probabilities_output, args.copy_to)

        optimized_summary = future_mae_summary(evaluation)
        mean_reduction = (
            baseline_summary["mean_future_mae"] - optimized_summary["mean_future_mae"]
        )
        payload = {
            "objective": "mean FutureMAE over all prediction times",
            "future_points": args.future_points,
            "test_points": list(args.test_points),
            "baseline_logit_scale": 1.0,
            "baseline": baseline_summary,
            "optimized_logit_scale": best_scale,
            "optimized": optimized_summary,
            "mean_future_mae_reduction": mean_reduction,
            "relative_reduction_percent": (
                100.0 * mean_reduction / baseline_summary["mean_future_mae"]
            ),
            "improved_time_count": int((comparison["reduction"] > 0).sum()),
            "worsened_time_count": int((comparison["reduction"] < 0).sum()),
        }
        args.summary_output.parent.mkdir(parents=True, exist_ok=True)
        args.summary_output.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Best logit_scale={best_scale:.8f}")
        _print_summary(optimized_summary)
        print(f"Weights written to: {args.probabilities_output}")
        print(f"Baseline evaluation written to: {args.baseline_evaluation_output}")
        print(f"Evaluation written to: {args.evaluation_output}")
        print(f"Comparison written to: {args.comparison_output}")
        print(f"Summary written to: {args.summary_output}")
        return 0

    raise AssertionError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
