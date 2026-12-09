"""Sensor-to-node mapping and surrogate model path helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


PROJECT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT / "data"
SURROGATE_DIR = PROJECT / "models" / "surrogates"
EXPANSION_SURROGATE_DIR = PROJECT / "models" / "surrogates_expanded"
NODE_PATH = DATA_DIR / "nodes.csv"
MEASUREMENT_PATH = DATA_DIR / "Measurement.csv"
ORIGINAL_CLASSES = tuple(f"C{i}" for i in range(1, 32))


def library_model_paths(
    library: str = "original",
    surrogate_dir: Path = SURROGATE_DIR,
    expansion_dir: Path = EXPANSION_SURROGATE_DIR,
) -> dict[str, Path]:
    """Return mapping from case name to ONNX surrogate path."""
    paths = {
        name: surrogate_dir / "onnx" / f"{name}_M_model.onnx"
        for name in ORIGINAL_CLASSES
    }
    if library == "expanded":
        paths.update(
            {
                name: expansion_dir / "onnx" / f"{name}_M_model.onnx"
                for name in ("CE1", "CE2")
            }
        )
    elif library != "original":
        raise ValueError(f"Unsupported library mode: {library}")
    return paths


def make_sensor_map(
    measurement_path: Path = MEASUREMENT_PATH,
    nodes_path: Path = NODE_PATH,
) -> pd.DataFrame:
    """Map physical sensor coordinates onto nearest FEM mesh nodes."""
    sensors = pd.read_csv(measurement_path)
    nodes = pd.read_csv(nodes_path)
    distance, index = cKDTree(nodes[["X", "Y", "Z"]]).query(sensors[["X", "Y", "Z"]])
    result = nodes.iloc[index].reset_index(drop=True)
    result.insert(0, "point", sensors["POINT"].to_numpy())
    result["role"] = sensors["TYPE"].to_numpy()
    result["sensor_to_node_m"] = distance
    if result["NodeID"].duplicated().any() or not np.isfinite(distance).all():
        raise ValueError("Sensor-to-node map is not unique and finite")
    return result
