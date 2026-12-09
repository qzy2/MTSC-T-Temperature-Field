from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort


CONTRACT = "xyzt-to-temperature-v2"
LAST_HOUR = 672
EXPECTED_ERROR_CASES = 31


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Unity measurement inference caches for (x,y,z,t)->temperature models."
    )
    parser.add_argument("--resource-root", required=True, type=Path)
    parser.add_argument(
        "--measurement",
        type=Path,
        help="Optional point-coordinate CSV; defaults to <resource-root>/Data/Measurement.csv",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--base-model",
        type=Path,
        help="Optional C0/base ONNX path; defaults to <resource-root>/Onnx/Base_model.onnx",
    )
    parser.add_argument(
        "--error-model-dir",
        type=Path,
        help="Optional C1..C31 ONNX directory; defaults to <resource-root>/Onnx/ErrorModels",
    )
    parser.add_argument("--batch-size", type=int, default=8192)
    return parser.parse_args()


def case_number(path: Path) -> int:
    match = re.fullmatch(r"C(\d+)_M_model\.onnx", path.name, re.IGNORECASE)
    if not match:
        raise ValueError(f"Unexpected error-model filename: {path.name}")
    return int(match.group(1))


def load_measurements(path: Path) -> tuple[np.ndarray, list[int], list[int]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No measurements in {path}")

    coordinates = np.asarray(
        [[float(row["X"]), float(row["Y"]), float(row["Z"])] for row in rows],
        dtype=np.float32,
    )
    point_ids = [int(row["POINT"]) for row in rows]
    train_ids = [
        int(row["POINT"])
        for row in rows
        if row["TYPE"].strip().casefold() == "train"
    ]
    if len(set(point_ids)) != len(point_ids):
        raise ValueError("Measurement.csv contains duplicate POINT values")
    if not train_ids:
        raise ValueError("Measurement.csv contains no TYPE=Train rows")
    return coordinates, point_ids, train_ids


def infer_model(
    model_path: Path,
    inputs: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_meta = session.get_inputs()
    output_meta = session.get_outputs()
    if len(input_meta) != 1 or len(output_meta) != 1:
        raise ValueError(f"{model_path.name}: expected one input and one output")
    if input_meta[0].shape[-1] != 4 or output_meta[0].shape[-1] != 1:
        raise ValueError(
            f"{model_path.name}: expected [batch,4]->[batch,1], "
            f"got {input_meta[0].shape}->{output_meta[0].shape}"
        )

    chunks: list[np.ndarray] = []
    for start in range(0, len(inputs), batch_size):
        output = session.run(
            None,
            {input_meta[0].name: inputs[start : start + batch_size]},
        )[0]
        chunks.append(np.asarray(output, dtype=np.float32).reshape(-1))
    values = np.concatenate(chunks)
    if len(values) != len(inputs) or not np.isfinite(values).all():
        raise ValueError(f"{model_path.name}: invalid output values")
    return values


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")

    measurements_path = args.measurement or (args.resource_root / "Data" / "Measurement.csv")
    base_model = args.base_model or (args.resource_root / "Onnx" / "Base_model.onnx")
    error_model_dir = args.error_model_dir or (args.resource_root / "Onnx" / "ErrorModels")
    error_models = sorted(
        (path for path in error_model_dir.glob("C*_M_model.onnx") if case_number(path) != 0),
        key=case_number,
    )
    actual_cases = [case_number(path) for path in error_models]
    if actual_cases != list(range(1, EXPECTED_ERROR_CASES + 1)):
        raise ValueError(f"Expected error models C1..C31, got {actual_cases}")

    coordinates, point_ids, train_ids = load_measurements(measurements_path)
    times = np.arange(LAST_HOUR + 1, dtype=np.float32)
    point_count = len(coordinates)
    xyzt = np.empty((len(times) * point_count, 4), dtype=np.float32)
    xyzt[:, :3] = np.tile(coordinates, (len(times), 1))
    xyzt[:, 3] = np.repeat(times, point_count)

    base = infer_model(base_model, xyzt, args.batch_size).reshape(len(times), point_count)
    errors = np.empty(
        (len(times), EXPECTED_ERROR_CASES, point_count),
        dtype=np.float32,
    )
    for case_index, model_path in enumerate(error_models):
        errors[:, case_index, :] = infer_model(
            model_path, xyzt, args.batch_size
        ).reshape(len(times), point_count)
        print(f"completed {model_path.name}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "baseTemp.json").open("w", encoding="utf-8") as stream:
        json.dump(base.tolist(), stream, separators=(",", ":"), allow_nan=False)
    with (args.output_dir / "allCaseErrorTemp.json").open("w", encoding="utf-8") as stream:
        json.dump(errors.tolist(), stream, separators=(",", ":"), allow_nan=False)
    metadata = {
        "Contract": CONTRACT,
        "MeasurementPointIds": point_ids,
        "TrainPointIds": train_ids,
        "MeasurementCoordinates": coordinates.tolist(),
        "TimeStepCount": len(times),
        "ErrorCaseCount": EXPECTED_ERROR_CASES,
    }
    with (args.output_dir / "spatialInferenceMetadata.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(metadata, stream, separators=(",", ":"), ensure_ascii=False)

    print(
        f"generated {len(times)} times x {point_count} measurements x "
        f"{EXPECTED_ERROR_CASES} residual cases in {args.output_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
