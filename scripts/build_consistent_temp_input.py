"""Build residual MTSC input tables from absolute temperatures and baseline cache.

MTSC-T receives case residual temperatures relative to the baseline field.
Deployment inputs are therefore computed as measured temperature minus the
baseline-model temperature at the corresponding monitoring point and timestamp.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, default=ROOT / "data" / "TempInput_v3.csv")
    parser.add_argument(
        "--measured", type=Path, default=ROOT / "data" / "TempInput_measured.csv"
    )
    parser.add_argument(
        "--measurement", type=Path, default=ROOT / "data" / "Measurement.csv"
    )
    parser.add_argument(
        "--base",
        type=Path,
        default=ROOT / "data" / "spatial_cache" / "baseTemp.json",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "TempInput_v3.csv")
    args = parser.parse_args()

    template = pd.read_csv(args.template, index_col=0)
    measured = pd.read_csv(args.measured, index_col=0)
    measurement = pd.read_csv(args.measurement)
    if "POINT" not in measurement.columns:
        raise ValueError(f"Measurement file has no POINT column: {args.measurement}")
    measurement_points = measurement["POINT"].astype(int).tolist()
    if len(measured) != len(measurement_points):
        raise ValueError(
            "Absolute-temperature rows do not match Measurement.csv: "
            f"{len(measured)} != {len(measurement_points)}"
        )
    with args.base.open("r", encoding="utf-8-sig") as handle:
        base_temperature = np.asarray(json.load(handle), dtype=np.float64)

    try:
        template_points = [int(float(value)) for value in template.index]
    except (TypeError, ValueError) as exc:
        raise ValueError("Template row labels must be integer sensor point IDs") from exc
    if len(template_points) != len(set(template_points)):
        raise ValueError("Template contains duplicate sensor point IDs")

    train_points = (
        measurement.loc[
            measurement["TYPE"].astype("string").str.strip().str.casefold().eq("train")
        ]["POINT"]
        .astype(int)
        .tolist()
    )
    if set(template_points) != set(train_points):
        raise ValueError(
            "Template point IDs must match TYPE=Train points in Measurement.csv: "
            f"template={template_points}, train={train_points}"
        )

    missing_points = [point for point in template_points if point not in measurement_points]
    if missing_points:
        raise ValueError(f"Measurement.csv is missing Train points: {missing_points}")

    times = np.asarray(template.columns, dtype=np.float64)
    integer_times = times.astype(np.int64)
    if not np.allclose(times, integer_times):
        raise ValueError("The base-temperature JSON requires integer hours")
    if integer_times.max() >= base_temperature.shape[0]:
        raise ValueError("Prediction time exceeds baseTemp.json horizon")

    point_to_row = {point: i for i, point in enumerate(measurement_points)}
    base_indices = [point_to_row[point] for point in template_points]
    measured_values = measured.iloc[base_indices].to_numpy(dtype=np.float64)

    # Backfill literal zero missing-value placeholders from the previous valid sample.
    zero_replacements = []
    for row_index, point in enumerate(template_points):
        for time_index in range(measured_values.shape[1]):
            if measured_values[row_index, time_index] == 0.0:
                if time_index == 0:
                    raise ValueError(
                        f"Cannot backfill a zero at the first timestamp for point {point}"
                    )
                measured_values[row_index, time_index] = measured_values[
                    row_index, time_index - 1
                ]
                zero_replacements.append((point, int(integer_times[time_index])))

    base_values = base_temperature[integer_times][:, base_indices].T
    residual = measured_values - base_values

    if residual.shape != template.shape:
        raise ValueError(
            f"Output shape {residual.shape} does not match template {template.shape}"
        )
    if not np.isfinite(residual).all():
        raise ValueError("Non-finite values found in residual MTSC input")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["point", *template.columns])
        for row_label, values in zip(template.index, residual):
            writer.writerow([row_label, *(f"{value:.8f}" for value in values)])

    old_values = template.to_numpy(dtype=np.float64)
    difference = residual - old_values
    print(f"output={args.output}")
    print(f"shape={residual.shape}")
    print(f"zero_replacements={zero_replacements}")
    print(f"diff_vs_template_rmse={np.sqrt(np.mean(difference ** 2)):.9f}")
    print(f"diff_vs_template_max_abs={np.max(np.abs(difference)):.9f}")
    print(f"output_zero_count={np.count_nonzero(residual == 0.0)}")


if __name__ == "__main__":
    main()
