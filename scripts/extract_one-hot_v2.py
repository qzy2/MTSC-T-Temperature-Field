#!/usr/bin/env python3
"""Build the classification dataset from the current PCHIP (x, y, z, t) ONNX models.

Measurement points are read from Measurement.csv.  Only rows whose TYPE is
Train (case-insensitive, surrounding whitespace ignored) are used.  Their
XYZ coordinates are queried against the PCHIP ONNX surrogates.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort


PROJECT_ROOT = Path(__file__).resolve().parents[1]
import pandas as pd


def parse_case_ids(specification: str) -> list[int]:
    case_ids: set[int] = set()
    for item in specification.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            start_text, end_text = item.split("-", maxsplit=1)
            start, end = int(start_text), int(end_text)
            if end < start:
                raise ValueError(f"invalid descending case range: {item}")
            case_ids.update(range(start, end + 1))
        else:
            case_ids.add(int(item))
    if not case_ids or min(case_ids) < 0:
        raise ValueError("cases must contain one or more non-negative IDs")
    return sorted(case_ids)


def load_train_measurements(measurement_path: Path) -> tuple[list[str], np.ndarray]:
    """Return Train point IDs and XYZ coordinates in original CSV row order."""

    table = pd.read_csv(measurement_path)
    if table.shape[1] < 5:
        raise ValueError(
            f"{measurement_path}: expected at least five columns: point, X, Y, Z, TYPE"
        )

    # The file format is positional by definition; header spelling/case does not
    # affect which columns are selected.
    type_values = table.iloc[:, 4].astype("string").str.strip().str.casefold()
    train_mask = type_values.eq("train").fillna(False).to_numpy(dtype=bool)
    if not train_mask.any():
        raise ValueError(f"{measurement_path}: no rows with TYPE=Train were found")

    train_table = table.loc[train_mask]
    point_ids = train_table.iloc[:, 0].astype("string").str.strip()
    if point_ids.isna().any() or point_ids.eq("").any():
        raise ValueError(f"{measurement_path}: Train rows contain empty point IDs")
    if point_ids.duplicated().any():
        duplicates = point_ids[point_ids.duplicated()].unique().tolist()
        raise ValueError(f"{measurement_path}: duplicate Train point IDs: {duplicates[:5]}")

    try:
        coordinates = train_table.iloc[:, 1:4].apply(
            pd.to_numeric, errors="raise"
        ).to_numpy(dtype=np.float32, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{measurement_path}: X, Y and Z must be numeric") from exc
    if not np.isfinite(coordinates).all():
        raise ValueError(f"{measurement_path}: Train coordinates contain NaN or infinity")

    return point_ids.tolist(), coordinates


def build_xyzt_inputs(coordinates: np.ndarray, time_values: np.ndarray) -> np.ndarray:
    """Create time-major [x, y, z, t] input rows for all point/time pairs."""

    point_count = len(coordinates)
    inputs = np.empty((len(time_values) * point_count, 4), dtype=np.float32)
    inputs[:, :3] = np.tile(coordinates, (len(time_values), 1))
    inputs[:, 3] = np.repeat(time_values, point_count)
    return inputs


def runtime_providers() -> list[str]:
    available = set(ort.get_available_providers())
    preferred = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    providers = [provider for provider in preferred if provider in available]
    if not providers:
        raise RuntimeError("ONNX Runtime has neither CUDA nor CPU execution provider")
    return providers


def predict_case(
    model_path: Path,
    xyzt_inputs: np.ndarray,
    time_count: int,
    point_count: int,
    providers: list[str],
) -> np.ndarray:
    session = ort.InferenceSession(str(model_path), providers=providers)
    model_inputs = session.get_inputs()
    if len(model_inputs) != 1:
        raise ValueError(f"{model_path}: expected one model input, found {len(model_inputs)}")
    input_metadata = model_inputs[0]
    if len(input_metadata.shape) != 2:
        raise ValueError(
            f"{model_path}: expected input shape [batch, 4], found {input_metadata.shape}"
        )
    feature_dimension = input_metadata.shape[1]
    if isinstance(feature_dimension, int) and feature_dimension != 4:
        raise ValueError(
            f"{model_path}: expected four input features [x,y,z,t], found {feature_dimension}"
        )

    raw_output = np.asarray(
        session.run(None, {input_metadata.name: xyzt_inputs})[0], dtype=np.float32
    )
    expected_rows = time_count * point_count
    if raw_output.ndim != 2 or raw_output.shape != (expected_rows, 1):
        raise ValueError(
            f"{model_path}: expected output shape [{expected_rows}, 1], "
            f"found {list(raw_output.shape)}"
        )
    return raw_output.reshape(time_count, point_count)


def format_time(value: np.float32) -> str:
    return f"{float(value):g}"


def extract_dataset(args: argparse.Namespace) -> None:
    measurement_path = Path(args.measurement_csv)
    model_dir = Path(args.onnx_dir)
    output_path = Path(args.output_csv)
    case_ids = parse_case_ids(args.cases)

    if args.time_step <= 0:
        raise ValueError("time-step must be positive")
    if args.time_stop <= args.time_start:
        raise ValueError("time-stop must be greater than time-start")
    time_values = np.arange(
        args.time_start, args.time_stop, args.time_step, dtype=np.float32
    )
    if not len(time_values):
        raise ValueError("the requested time range contains no values")

    point_ids, coordinates = load_train_measurements(measurement_path)
    xyzt_inputs = build_xyzt_inputs(coordinates, time_values)
    providers = runtime_providers()

    print(
        f"Loaded {len(point_ids)} Train points from {measurement_path}; "
        f"time range={format_time(time_values[0])}..{format_time(time_values[-1])}, "
        f"count={len(time_values)}"
    )
    print(f"Point IDs: {', '.join(point_ids)}")
    print(f"ONNX providers: {providers}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f"{output_path.name}.writing")
    processed_cases = 0
    try:
        with temporary_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["time", *point_ids, "label"])

            for case_id in case_ids:
                model_path = model_dir / f"C{case_id}_M_model.onnx"
                if not model_path.is_file():
                    print(f"Model not found, skipped: {model_path}")
                    continue
                try:
                    predictions = predict_case(
                        model_path,
                        xyzt_inputs,
                        len(time_values),
                        len(point_ids),
                        providers,
                    )
                except Exception as exc:
                    print(f"Failed to process {model_path}: {exc}")
                    continue

                for time_value, point_predictions in zip(time_values, predictions):
                    writer.writerow(
                        [format_time(time_value), *point_predictions.tolist(), str(case_id)]
                    )
                processed_cases += 1
                print(f"Processed {model_path}")

        os.replace(temporary_path, output_path)
    finally:
        temporary_path.unlink(missing_ok=True)

    print(
        f"Saved {output_path}: {processed_cases} cases, "
        f"{processed_cases * len(time_values)} data rows, {len(point_ids)} point features"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurement-csv", default=str(PROJECT_ROOT / "data" / "Measurement.csv"))
    parser.add_argument("--onnx-dir", default=str(PROJECT_ROOT / "models" / "surrogates" / "onnx"))
    parser.add_argument("--output-csv", default=str(PROJECT_ROOT / "data" / "one-hot_dataset_v3.csv"))
    parser.add_argument(
        "--cases",
        default="1-31",
        help="comma-separated case IDs and inclusive ranges, e.g. 2 or 1,3,5-8",
    )
    parser.add_argument("--time-start", type=float, default=0.0)
    # ``time-stop`` is exclusive (``np.arange`` semantics). 673 therefore
    # produces integer samples 0..672 for the current long-horizon dataset.
    parser.add_argument("--time-stop", type=float, default=673.0)
    parser.add_argument("--time-step", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    extract_dataset(parse_args())


if __name__ == "__main__":
    main()
