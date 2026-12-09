#!/usr/bin/env python3
"""Train one temperature/residual network per case with (x, y, z, t) input.

The source CSV layout is unchanged: the first column contains node IDs, the
remaining column names are time points, and each data cell is one temperature
residual.  Coordinates are looked up by node ID in ``data/fem_residuals/nodes.csv``.

Validation is split by node rather than by flattened (node, time) samples.  In
this way every time point of a validation node stays out of the training set and
the validation score is not made optimistic by leaking the same node into both
sets. The default spatial knot model uses C1, shape-preserving PCHIP in time;
older global temporal bases are retained only as optional comparison modes.

Cases are scheduled in independent spawned processes.  Five models train at the
same time by default, with available CUDA devices assigned round-robin.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import MinMaxScaler

try:
    import onnx
except ImportError:  # Training can still run when only ONNX export is unavailable.
    onnx = None

try:
    import onnxruntime as ort
except ImportError:
    ort = None


INPUT_FEATURES = ("x", "y", "z", "t")
HIDDEN_DIM = 512
ONNX_COMPATIBLE_IR_VERSION = 9
ONNX_VERIFY_ATOL = 5e-5
ONNX_VERIFY_RTOL = 1e-5


@dataclass(frozen=True)
class CaseData:
    node_ids: np.ndarray
    coordinates: np.ndarray
    times: np.ndarray
    temperatures: np.ndarray


class ResidualBlock(nn.Module):
    def __init__(self, hidden_dim: int, dropout_prob: float = 0.2):
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.silu = nn.SiLU()
        self.dropout = nn.Dropout(dropout_prob)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        x = self.silu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return self.silu(x + identity)


class FourierFeatures(nn.Module):
    def __init__(self, input_dim: int, mapping_size: int = 128, scale: float = 10.0):
        super().__init__()
        self.register_buffer("_B", torch.randn(input_dim, mapping_size) * scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        projected = x @ self._B
        return torch.cat((torch.sin(projected), torch.cos(projected)), dim=-1)


class AnisotropicFourierFeatures(nn.Module):
    """Fourier features with an independent frequency scale per input axis."""

    def __init__(
        self,
        input_dim: int,
        mapping_size: int = 128,
        scales: tuple[float, ...] = (10.0, 10.0, 10.0, 2.0),
    ):
        super().__init__()
        if len(scales) != input_dim:
            raise ValueError("Fourier scale count must match input_dim")
        scale_tensor = torch.as_tensor(scales, dtype=torch.float32).reshape(input_dim, 1)
        self.register_buffer("_B", torch.randn(input_dim, mapping_size) * scale_tensor)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        projected = x @ self._B
        return torch.cat((torch.sin(projected), torch.cos(projected)), dim=-1)


class SmoothSpatioTemporalFeatures(nn.Module):
    """Spatial Fourier features with a continuous, low-frequency time basis.

    The source cases contain only 31 time knots.  Applying a random Fourier
    projection to ``t`` therefore lets the MLP oscillate between those knots
    when Unity queries every integer hour.  Keep the high-capacity spatial
    encoding, but represent time with smooth polynomial/trigonometric terms so
    the learned field has a continuous low-frequency temporal parameterization.
    """

    TIME_FEATURE_COUNT = 7

    def __init__(self, mapping_size: int = 128):
        super().__init__()
        self.spatial_features = FourierFeatures(3, mapping_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        spatial = self.spatial_features(x[:, :3])
        t = x[:, 3:4]
        time_features = torch.cat(
            (
                t,
                t.square(),
                t.pow(3),
                torch.sin(math.pi * t),
                torch.cos(math.pi * t),
                torch.sin(2.0 * math.pi * t),
                torch.cos(2.0 * math.pi * t),
            ),
            dim=-1,
        )
        return torch.cat((spatial, time_features), dim=-1)


class SeparableSpatioTemporalFeatures(nn.Module):
    """Spatial coefficients multiplied by a fixed smooth global time basis.

    The temporal basis is intentionally independent of the spatial branch.
    Retained for comparison with existing checkpoints. Differentiability alone
    does not prevent oscillation: 36 basis coefficients fitted at 31 time knots
    leave unconstrained temporal directions. Prefer the PCHIP model for sparse
    time sampling, especially across the 50.4-hour late-time gaps.
    """

    TIME_HARMONICS = 16
    TIME_FEATURE_COUNT = 4 + 2 * TIME_HARMONICS

    def __init__(self, mapping_size: int = 128):
        super().__init__()
        self.spatial_features = FourierFeatures(3, mapping_size)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        spatial = self.spatial_features(x[:, :3])
        t = x[:, 3:4]
        basis_parts = [torch.ones_like(t), t, t.square(), t.pow(3)]
        for harmonic in range(1, self.TIME_HARMONICS + 1):
            phase = math.pi * float(harmonic) * t
            basis_parts.extend((torch.sin(phase), torch.cos(phase)))
        time_basis = torch.cat(basis_parts, dim=-1)
        return spatial, time_basis


class ImprovedNN(nn.Module):
    """Fourier/residual MLP with an explicit smooth temporal parameterization."""

    def __init__(
        self,
        input_dim: int = 4,
        output_dim: int = 1,
        hidden_dim: int = HIDDEN_DIM,
        num_res_blocks: int = 4,
        dropout_prob: float = 0.2,
        temporal_mode: str = "smooth",
    ):
        super().__init__()
        mapping_size = 128
        self.separable_temporal = temporal_mode == "separable"
        if temporal_mode == "legacy":
            self.fourier_features = FourierFeatures(input_dim, mapping_size)
            feature_count = mapping_size * 2
        elif temporal_mode == "lowfreq":
            if input_dim != 4:
                raise ValueError("lowfreq temporal mode requires (x, y, z, t) input")
            self.fourier_features = AnisotropicFourierFeatures(input_dim, mapping_size)
            feature_count = mapping_size * 2
        elif temporal_mode == "smooth":
            if input_dim != 4:
                raise ValueError("smooth temporal mode requires (x, y, z, t) input")
            self.fourier_features = SmoothSpatioTemporalFeatures(mapping_size)
            feature_count = mapping_size * 2 + SmoothSpatioTemporalFeatures.TIME_FEATURE_COUNT
        elif temporal_mode == "separable":
            if input_dim != 4 or output_dim != 1:
                raise ValueError("separable temporal mode requires (x, y, z, t) -> scalar input")
            self.fourier_features = SeparableSpatioTemporalFeatures(mapping_size)
            feature_count = mapping_size * 2
        else:
            raise ValueError(f"unknown temporal_mode: {temporal_mode}")
        self.temporal_mode = temporal_mode
        self.fc1 = nn.Linear(feature_count, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.silu = nn.SiLU()
        self.dropout = nn.Dropout(dropout_prob)
        self.res_blocks = nn.ModuleList(
            ResidualBlock(hidden_dim, dropout_prob) for _ in range(num_res_blocks)
        )
        output_count = (
            SeparableSpatioTemporalFeatures.TIME_FEATURE_COUNT
            if self.separable_temporal else output_dim
        )
        self.fc4 = nn.Linear(hidden_dim, output_count)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.separable_temporal:
            spatial, time_basis = self.fourier_features(x)
            x = spatial
        else:
            x = self.fourier_features(x)
        x = self.dropout(self.silu(self.fc1(x)))
        x = self.dropout(self.silu(self.fc2(x)))
        x = self.dropout(self.silu(self.fc3(x)))
        for block in self.res_blocks:
            x = block(x)
        coefficients = self.fc4(x)
        if self.separable_temporal:
            return (coefficients * time_basis).sum(dim=-1, keepdim=True)
        return coefficients


class PchipTemperatureNN(nn.Module):
    """Spatial knot predictions with C1, shape-preserving temporal interpolation.

    No independent temporal coefficients are left unconstrained between samples.
    The contract remains normalized xyzt -> normalized scalar temperature.
    Outside the measured interval the value is clamped (not extrapolated).
    """

    def __init__(self, times, hidden_dim=HIDDEN_DIM, dropout_prob=0.0):
        super().__init__()
        knots = torch.as_tensor(times, dtype=torch.float32)
        if knots.numel() < 3 or not torch.all(knots[1:] > knots[:-1]):
            raise ValueError("PCHIP requires at least three strictly increasing times")
        self.register_buffer("knots", knots)
        self.spatial = ImprovedNN(input_dim=3, output_dim=len(knots),
                                  hidden_dim=hidden_dim, dropout_prob=dropout_prob,
                                  temporal_mode="legacy")

    def predict_knots(self, x):
        return self.spatial(x[:, :3]).float()

    def interpolate(self, values, t):
        # Safe denominators matter even in unselected torch.where branches.
        h = self.knots[1:] - self.knots[:-1]
        delta = (values[:, 1:] - values[:, :-1]) / h
        left, right = delta[:, :-1], delta[:, 1:]
        same_sign = left * right > 0
        a = torch.where(same_sign, left, torch.ones_like(left))
        b = torch.where(same_sign, right, torch.ones_like(right))
        w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
        middle = torch.where(same_sign, (w1 + w2) / (w1 / a + w2 / b),
                             torch.zeros_like(left))

        def endpoint(h0, h1, d0, d1):
            m = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
            m = torch.where(m * d0 <= 0, torch.zeros_like(m), m)
            return torch.where((d0 * d1 <= 0) & (m.abs() > 3 * d0.abs()), 3 * d0, m)

        first = endpoint(h[0], h[1], delta[:, :1], delta[:, 1:2])
        last = endpoint(h[-1], h[-2], delta[:, -1:], delta[:, -2:-1])
        slopes = torch.cat((first, middle, last), dim=1)
        t = torch.clamp(t, min=self.knots[0], max=self.knots[-1])
        index = (t >= self.knots[1:]).sum(dim=1, keepdim=True)
        index = index.clamp(max=self.knots.numel() - 2)
        width = h[index]
        u = (t - self.knots[index]) / width
        y0, y1 = values.gather(1, index), values.gather(1, index + 1)
        m0, m1 = slopes.gather(1, index), slopes.gather(1, index + 1)
        return ((2*u**3 - 3*u**2 + 1)*y0 + (u**3 - 2*u**2 + u)*width*m0
                + (-2*u**3 + 3*u**2)*y1 + (u**3 - u**2)*width*m1)

    def forward(self, x):
        return self.interpolate(self.predict_knots(x), x[:, 3:4].float())


def batch_predictions(model, inputs, targets):
    # Whole-curve training avoids evaluating the same spatial network 31 times.
    if isinstance(model, PchipTemperatureNN) and targets.shape[1] > 1:
        return model.predict_knots(inputs)
    return model(inputs).float()


class ZeroOutputNN(nn.Module):
    def forward(self, xyzt: torch.Tensor) -> torch.Tensor:
        return torch.zeros((xyzt.shape[0], 1), dtype=xyzt.dtype, device=xyzt.device)


class NormalizedInferenceNN(nn.Module):
    """Add input normalization and output de-normalization to the base model."""

    def __init__(
        self,
        base_model: nn.Module,
        input_scaler: MinMaxScaler,
        output_scaler: MinMaxScaler,
    ):
        super().__init__()
        self.base_model = base_model
        self.register_buffer(
            "input_data_min", torch.as_tensor(input_scaler.data_min_, dtype=torch.float32)
        )
        self.register_buffer(
            "input_scale", torch.as_tensor(input_scaler.scale_, dtype=torch.float32)
        )
        self.register_buffer(
            "output_data_min", torch.as_tensor(output_scaler.data_min_, dtype=torch.float32)
        )
        self.register_buffer(
            "output_scale", torch.as_tensor(output_scaler.scale_, dtype=torch.float32)
        )

    def forward(self, xyzt: torch.Tensor) -> torch.Tensor:
        normalized_input = (xyzt - self.input_data_min) * self.input_scale
        normalized_output = self.base_model(normalized_input)
        return normalized_output / self.output_scale + self.output_data_min


def _numeric_node_ids(values: pd.Series, source: Path) -> np.ndarray:
    numeric = pd.to_numeric(values, errors="raise").to_numpy(dtype=np.float64)
    if not np.isfinite(numeric).all():
        raise ValueError(f"{source}: node IDs contain NaN or infinity")
    rounded = np.rint(numeric)
    if not np.array_equal(numeric, rounded):
        raise ValueError(f"{source}: node IDs must be integers")
    return rounded.astype(np.int64)


def load_case_data(case_path: Path, nodes_path: Path) -> CaseData:
    """Load a case and join its node IDs to coordinates without assuming row order."""

    case_table = pd.read_csv(case_path)
    node_table = pd.read_csv(nodes_path)
    if case_table.shape[1] < 2:
        raise ValueError(f"{case_path}: expected a node column and at least one time column")
    if node_table.shape[1] < 4:
        raise ValueError(f"{nodes_path}: expected NodeID, X, Y and Z columns")

    node_ids = _numeric_node_ids(case_table.iloc[:, 0], case_path)
    coordinate_node_ids = _numeric_node_ids(node_table.iloc[:, 0], nodes_path)
    if pd.Index(node_ids).has_duplicates:
        raise ValueError(f"{case_path}: duplicate node IDs found")
    if pd.Index(coordinate_node_ids).has_duplicates:
        raise ValueError(f"{nodes_path}: duplicate node IDs found")

    try:
        times = np.asarray([float(name) for name in case_table.columns[1:]], dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{case_path}: every temperature column name must be a time value") from exc
    if not np.isfinite(times).all() or len(np.unique(times)) != len(times):
        raise ValueError(f"{case_path}: time values must be finite and unique")

    coordinates_all = node_table.iloc[:, 1:4].apply(pd.to_numeric, errors="raise")
    coordinate_frame = pd.DataFrame(
        coordinates_all.to_numpy(dtype=np.float32),
        index=coordinate_node_ids,
        columns=INPUT_FEATURES[:3],
    )
    missing_ids = pd.Index(node_ids).difference(coordinate_frame.index)
    if len(missing_ids):
        preview = ", ".join(map(str, missing_ids[:5]))
        raise ValueError(f"{nodes_path}: missing coordinates for node IDs {preview}")
    coordinates = coordinate_frame.loc[node_ids].to_numpy(dtype=np.float32, copy=True)

    temperatures = case_table.iloc[:, 1:].apply(pd.to_numeric, errors="raise").to_numpy(
        dtype=np.float32, copy=True
    )
    if not np.isfinite(coordinates).all():
        raise ValueError(f"{nodes_path}: coordinates contain NaN or infinity")
    if not np.isfinite(temperatures).all():
        raise ValueError(f"{case_path}: temperatures contain NaN or infinity")
    if temperatures.shape != (len(node_ids), len(times)):
        raise RuntimeError(f"{case_path}: internal shape mismatch after loading")

    order = np.argsort(times)
    return CaseData(node_ids, coordinates, times[order], temperatures[:, order])


def split_nodes(
    node_ids: np.ndarray,
    validation_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return train/validation row indices using a reproducible whole-node split."""

    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    if len(node_ids) < 2:
        raise ValueError("at least two nodes are required for a train/validation split")

    validation_count = min(
        len(node_ids) - 1,
        max(1, int(round(len(node_ids) * validation_fraction))),
    )
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(len(node_ids))
    validation_indices = np.sort(shuffled[:validation_count])
    train_indices = np.sort(shuffled[validation_count:])
    return train_indices, validation_indices


def fit_scalers(data: CaseData, train_indices: np.ndarray) -> tuple[MinMaxScaler, MinMaxScaler]:
    train_coordinates = data.coordinates[train_indices]
    input_min = np.concatenate((train_coordinates.min(axis=0), [data.times.min()])).astype(np.float32)
    input_max = np.concatenate((train_coordinates.max(axis=0), [data.times.max()])).astype(np.float32)
    input_scaler = MinMaxScaler().fit(np.stack((input_min, input_max)))

    train_temperatures = data.temperatures[train_indices].reshape(-1, 1)
    output_scaler = MinMaxScaler().fit(train_temperatures)
    return input_scaler, output_scaler


class NodeTimeBatcher:
    """Vectorized batches over the Cartesian product of nodes and times.

    v1 of this script flattened more than six million samples and passed them
    through a TensorDataset.  DataLoader then called ``__getitem__`` once per
    sample in Python, which starved the GPU.  This class stores only the compact
    node/time grids and assembles each complete batch with tensor indexing.
    """

    def __init__(
        self,
        data: CaseData,
        node_indices: np.ndarray,
        input_scaler: MinMaxScaler,
        output_scaler: MinMaxScaler,
        batch_size: int,
        storage_device: torch.device,
        compute_device: torch.device,
    ):
        input_min = input_scaler.data_min_.astype(np.float32)
        input_scale = input_scaler.scale_.astype(np.float32)
        output_min = np.float32(output_scaler.data_min_[0])
        output_scale = np.float32(output_scaler.scale_[0])

        coordinates = (
            data.coordinates[node_indices] - input_min[:3]
        ) * input_scale[:3]
        times = (data.times - input_min[3]) * input_scale[3]
        temperatures = (
            data.temperatures[node_indices] - output_min
        ) * output_scale

        self.coordinates = torch.from_numpy(
            np.ascontiguousarray(coordinates, dtype=np.float32)
        ).to(storage_device)
        self.times = torch.from_numpy(
            np.ascontiguousarray(times, dtype=np.float32)
        ).to(storage_device)
        self.temperatures = torch.from_numpy(
            np.ascontiguousarray(temperatures, dtype=np.float32)
        ).to(storage_device)
        self.batch_size = batch_size
        self.storage_device = storage_device
        self.compute_device = compute_device
        self.node_count = len(node_indices)
        self.time_count = len(data.times)
        self.sample_count = self.node_count * self.time_count

    def __len__(self) -> int:
        return self.sample_count

    @property
    def storage_bytes(self) -> int:
        tensors = (self.coordinates, self.times, self.temperatures)
        return sum(tensor.numel() * tensor.element_size() for tensor in tensors)

    def batches(self, shuffle: bool):
        order = (
            torch.randperm(self.sample_count, device=self.storage_device)
            if shuffle
            else None
        )
        try:
            for start in range(0, self.sample_count, self.batch_size):
                stop = min(start + self.batch_size, self.sample_count)
                if order is None:
                    flat_indices = torch.arange(
                        start, stop, dtype=torch.int64, device=self.storage_device
                    )
                else:
                    flat_indices = order[start:stop]

                node_indices = torch.div(
                    flat_indices, self.time_count, rounding_mode="floor"
                )
                time_indices = torch.remainder(flat_indices, self.time_count)
                batch_inputs = torch.empty(
                    (stop - start, 4),
                    dtype=torch.float32,
                    device=self.storage_device,
                )
                batch_inputs[:, :3] = self.coordinates.index_select(0, node_indices)
                batch_inputs[:, 3] = self.times.index_select(0, time_indices)
                batch_targets = self.temperatures[node_indices, time_indices].unsqueeze(1)

                if self.storage_device != self.compute_device:
                    batch_inputs = batch_inputs.to(self.compute_device)
                    batch_targets = batch_targets.to(self.compute_device)
                yield batch_inputs, batch_targets
        finally:
            del order


class NodeCurveBatcher(NodeTimeBatcher):
    def batches(self, shuffle: bool):
        order = (torch.randperm(self.node_count, device=self.storage_device) if shuffle
                 else torch.arange(self.node_count, device=self.storage_device))
        nodes_per_batch = max(1, self.batch_size // self.time_count)
        for indices in order.split(nodes_per_batch):
            xyz = self.coordinates[indices]
            inputs = torch.cat((xyz, torch.zeros_like(xyz[:, :1])), dim=1)
            yield (inputs.to(self.compute_device),
                   self.temperatures[indices].to(self.compute_device))


def choose_storage_device(requested: str, compute_device: torch.device) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if compute_device.type != "cuda":
            raise ValueError("--data-device cuda was requested, but CUDA is unavailable")
        return compute_device
    return compute_device if compute_device.type == "cuda" else torch.device("cpu")


def choose_amp_dtype(
    amp_enabled: bool,
    requested_dtype: str,
    device: torch.device,
) -> torch.dtype | None:
    if not amp_enabled or device.type != "cuda":
        return None
    if requested_dtype == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise ValueError("--amp-dtype bf16 is unsupported by this GPU")
        return torch.bfloat16
    if requested_dtype == "fp16":
        return torch.float16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def build_temporal_smoothness_grid(
    data: CaseData,
    train_indices: np.ndarray,
    input_scaler: MinMaxScaler,
    point_count: int,
    time_step: float,
    seed: int,
    device: torch.device,
    extra_coordinates: np.ndarray | None = None,
) -> tuple[torch.Tensor, int] | None:
    """Build unlabeled collocation points used only for temporal smoothness.

    No temperature labels are invented here.  The grid adds a curvature
    penalty between the original 31 supervised time knots, so sparse source
    data can still produce a stable continuous-time field when queried at
    integer hours by Unity.
    """
    if point_count <= 0 or time_step <= 0:
        return None
    rng = np.random.default_rng(seed)
    selected = np.asarray(train_indices, dtype=np.int64)
    if selected.size > point_count:
        selected = rng.choice(selected, size=point_count, replace=False)
    selected = np.sort(selected)
    times = np.arange(
        float(data.times.min()),
        float(data.times.max()) + 0.5 * time_step,
        float(time_step),
        dtype=np.float32,
    )
    input_min = input_scaler.data_min_.astype(np.float32)
    input_scale = input_scaler.scale_.astype(np.float32)
    coordinates = (
        data.coordinates[selected].astype(np.float32) - input_min[:3]
    ) * input_scale[:3]
    if extra_coordinates is not None and extra_coordinates.size:
        extra = np.asarray(extra_coordinates, dtype=np.float32).reshape(-1, 3)
        extra = (extra - input_min[:3]) * input_scale[:3]
        coordinates = np.vstack((coordinates, extra))
    normalized_times = (times - input_min[3]) * input_scale[3]
    point_total = coordinates.shape[0]
    grid = np.empty((point_total * times.size, 4), dtype=np.float32)
    grid[:, :3] = np.repeat(coordinates, times.size, axis=0)
    grid[:, 3] = np.tile(normalized_times, point_total)
    return torch.from_numpy(grid).to(device), int(times.size)


def evaluate_normalized_loss(
    model: nn.Module,
    batcher: NodeTimeBatcher,
    criterion: nn.Module,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    return_mae: bool = False,
):
    model.eval()
    total_loss = torch.zeros((), dtype=torch.float64, device=device)
    total_samples = 0
    total_absolute = torch.zeros((), dtype=torch.float64, device=device)
    with torch.no_grad():
        for inputs, targets in batcher.batches(shuffle=False):
            batch_size = len(inputs)
            with torch.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=amp_dtype is not None,
            ):
                predictions = batch_predictions(model, inputs, targets)
                loss = criterion(predictions, targets)
            total_absolute += (predictions - targets).abs().mean().double() * batch_size
            total_loss += loss.detach().to(torch.float64) * batch_size
            total_samples += batch_size
    result = float((total_loss / max(total_samples, 1)).item())
    if return_mae:
        return result, float((total_absolute / max(total_samples, 1)).item())
    return result


def train_model(
    model: nn.Module,
    train_batcher: NodeTimeBatcher,
    validation_batcher: NodeTimeBatcher,
    learning_rate: float,
    num_epochs: int,
    patience: int,
    checkpoint_interval: int,
    case_id: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    temporal_smoothness_grid: torch.Tensor | None,
    temporal_smoothness_time_count: int,
    temporal_smoothness_weight: float,
    temporal_smoothness_interval: int,
    mae_weight_normalized: float = 0.0,
    log_path: Path | None = None,
    output_scale: float = 1.0,
) -> tuple[dict[str, torch.Tensor], float, int]:
    criterion = nn.MSELoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=0,
        fused=device.type == "cuda",
    )
    gradient_scaler = torch.amp.GradScaler(
        device.type,
        enabled=amp_dtype == torch.float16,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        patience=max(1, patience // 3),
        factor=0.5,
        min_lr=1e-7,
    )
    # A warm start must not lose a better starting checkpoint.
    best_loss = evaluate_normalized_loss(model, validation_batcher, criterion, device, None)
    best_state: dict[str, torch.Tensor] | None = copy.deepcopy(model.state_dict())
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(1, num_epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        train_loss_sum = torch.zeros((), dtype=torch.float64, device=device)
        train_samples = 0
        for batch_index, (inputs, targets) in enumerate(
            train_batcher.batches(shuffle=True), start=1
        ):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=amp_dtype is not None,
            ):
                predictions = batch_predictions(model, inputs, targets)
                loss = criterion(predictions, targets)
                loss = loss + mae_weight_normalized * (predictions - targets).abs().mean()
                if (
                    temporal_smoothness_grid is not None
                    and temporal_smoothness_weight > 0
                    and batch_index % temporal_smoothness_interval == 0
                ):
                    # Dropout noise is not temporal curvature. Keep gradients,
                    # but evaluate the deterministic curve for regularization.
                    model.eval()
                    smooth_predictions = model(temporal_smoothness_grid).float()
                    model.train()
                    smooth_predictions = smooth_predictions.reshape(
                        -1, temporal_smoothness_time_count
                    )
                    first_difference = smooth_predictions[:, 1:] - smooth_predictions[:, :-1]
                    second_difference = first_difference[:, 1:] - first_difference[:, :-1]
                    loss = loss + temporal_smoothness_weight * second_difference.square().mean()
            if gradient_scaler.is_enabled():
                gradient_scaler.scale(loss).backward()
                gradient_scaler.step(optimizer)
                gradient_scaler.update()
            else:
                loss.backward()
                optimizer.step()
            train_loss_sum += loss.detach().to(torch.float64) * len(inputs)
            train_samples += len(inputs)

        train_loss = float((train_loss_sum / max(train_samples, 1)).item())
        validation_loss, validation_mae = evaluate_normalized_loss(
            model, validation_batcher, criterion, device, None, return_mae=True
        )
        scheduler.step(validation_loss)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        epoch_seconds = time.perf_counter() - epoch_start

        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epoch == 1 or epoch % checkpoint_interval == 0:
            current_lr = optimizer.param_groups[0]["lr"]
            message = (
                f"[{case_id}] Epoch {epoch}/{num_epochs}, "
                f"TrainLoss={train_loss:.6f}, ValLoss={validation_loss:.6f}, "
                f"ValMAE={validation_mae / output_scale:.6f} C, "
                f"ValRMSE={math.sqrt(validation_loss) / output_scale:.6f} C, "
                f"LR={current_lr:.3e}, Time={epoch_seconds:.2f}s, "
                f"TrainThroughput={len(train_batcher) / epoch_seconds:,.0f} node-time samples/s"
            )
            print(message)
            if log_path is not None:
                append_log(log_path, message)
        if epochs_without_improvement >= patience:
            print(f"[{case_id}] Early stopping at epoch {epoch}; best epoch={best_epoch}")
            break

    if best_state is None:
        raise RuntimeError("training ended without producing a checkpoint")
    return best_state, best_loss, best_epoch


def regression_metrics(
    model: nn.Module,
    batcher: NodeTimeBatcher,
    output_scaler: MinMaxScaler,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> tuple[float, float, float]:
    """Compute R2, RMSE and MAE in the original temperature unit, in batches."""

    output_min = float(output_scaler.data_min_[0])
    output_scale = float(output_scaler.scale_[0])
    squared_error_sum = 0.0
    absolute_error_sum = 0.0
    target_sum = 0.0
    target_squared_sum = 0.0
    count = 0

    model.eval()
    with torch.no_grad():
        for inputs, normalized_targets in batcher.batches(shuffle=False):
            with torch.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=amp_dtype is not None,
            ):
                normalized_predictions_tensor = batch_predictions(model, inputs, normalized_targets)
            normalized_predictions = (
                normalized_predictions_tensor.float().cpu().numpy().astype(np.float64, copy=False)
            )
            normalized_targets_np = (
                normalized_targets.float().cpu().numpy().astype(np.float64, copy=False)
            )
            predictions = normalized_predictions / output_scale + output_min
            targets = normalized_targets_np / output_scale + output_min
            errors = predictions - targets
            squared_error_sum += float(np.square(errors).sum())
            absolute_error_sum += float(np.abs(errors).sum())
            target_sum += float(targets.sum())
            target_squared_sum += float(np.square(targets).sum())
            count += targets.size

    mse = squared_error_sum / count
    target_ss = target_squared_sum - target_sum * target_sum / count
    r2 = float("nan") if target_ss <= 1e-12 else 1.0 - squared_error_sum / target_ss
    return r2, math.sqrt(mse), absolute_error_sum / count


def pchip_validation_report(model, batcher, data, validation_indices, output_scaler,
                            output_root, stem):
    """Separate measured-time accuracy from an interpolation-only diagnostic.

    Leave-one-knot-out uses FEM values, not network predictions. It estimates
    the limitation of interpolating this sparse sampling, NOT model validation
    at unobserved hours (which would require additional FEM results).
    """
    from scipy.interpolate import PchipInterpolator

    absolute = np.zeros(len(data.times), dtype=np.float64)
    squared = absolute.copy()
    count = 0
    model.eval()
    with torch.no_grad():
        for inputs, targets in batcher.batches(False):
            errors = ((model.predict_knots(inputs) - targets) /
                      float(output_scaler.scale_[0])).cpu().numpy().astype(np.float64)
            absolute += np.abs(errors).sum(axis=0)
            squared += np.square(errors).sum(axis=0)
            count += len(errors)
    pd.DataFrame({"time_h": data.times, "validation_mae": absolute / count,
                  "validation_rmse": np.sqrt(squared / count)}).to_csv(
        output_root / f"{stem}_validation_by_time.csv", index=False)
    # Bound diagnostic cost; node selection is deterministic and held out.
    indices = validation_indices[:min(1024, len(validation_indices))]
    temperatures = data.temperatures[indices].astype(np.float64)
    records = []
    for j in range(1, len(data.times) - 1):
        keep = np.arange(len(data.times)) != j
        estimate = PchipInterpolator(data.times[keep], temperatures[:, keep], axis=1)(data.times[j])
        error = estimate - temperatures[:, j]
        records.append({"omitted_time_h": float(data.times[j]),
                        "fem_interpolation_only_mae": float(np.abs(error).mean()),
                        "fem_interpolation_only_rmse": float(np.sqrt(np.mean(error**2)))})
    pd.DataFrame(records).to_csv(output_root / f"{stem}_fem_interpolation_diagnostic.csv", index=False)


def make_onnx_ir9_compatible(model_proto) -> None:
    unsupported_types = {onnx.TensorProto.INT4, onnx.TensorProto.UINT4}
    metadata_types = (
        onnx.ValueInfoProto,
        onnx.NodeProto,
        onnx.GraphProto,
        onnx.TensorProto,
        onnx.FunctionProto,
    )

    def visit(message) -> None:
        if isinstance(message, onnx.TensorProto) and message.data_type in unsupported_types:
            raise RuntimeError("cannot downgrade an ONNX model containing INT4/UINT4 to IR 9")
        if isinstance(message, onnx.TypeProto):
            for field_name in ("tensor_type", "sparse_tensor_type"):
                if message.HasField(field_name):
                    if getattr(message, field_name).elem_type in unsupported_types:
                        raise RuntimeError("cannot downgrade an ONNX model containing INT4/UINT4 to IR 9")
        if isinstance(message, metadata_types):
            message.ClearField("metadata_props")
        if isinstance(message, (onnx.NodeProto, onnx.FunctionProto)):
            message.ClearField("overload")
        for field, value in list(message.ListFields()):
            if field.type != field.TYPE_MESSAGE:
                continue
            if field.is_repeated:
                for child in value:
                    visit(child)
            else:
                visit(value)

    visit(model_proto)
    model_proto.ir_version = ONNX_COMPATIBLE_IR_VERSION


def export_to_onnx(
    case_id: int | str,
    model: nn.Module,
    input_scaler: MinMaxScaler,
    output_scaler: MinMaxScaler,
    example_input: np.ndarray,
    onnx_dir: Path,
    is_zero_case: bool,
) -> None:
    if onnx is None:
        print(f"[{case_id}] ONNX is not installed; skipping export")
        return

    # PyTorch's Dynamo exporter emits Unicode status symbols.  On Windows a
    # legacy GBK console can otherwise turn a successful export into an
    # encoding exception before the graph is written.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    wrapper: nn.Module
    if is_zero_case:
        wrapper = ZeroOutputNN()
    else:
        wrapper = NormalizedInferenceNN(model.cpu(), input_scaler, output_scaler)
    wrapper.eval()

    input_min = input_scaler.data_min_.astype(np.float32)
    input_max = input_scaler.data_max_.astype(np.float32)
    input_midpoint = (input_min + input_max) * np.float32(0.5)
    # A batch larger than one keeps the exported batch dimension dynamic.  It
    # also verifies representative points across the complete input domain.
    example = torch.as_tensor(
        np.stack((example_input, input_min, input_midpoint, input_max)),
        dtype=torch.float32,
    )
    onnx_dir.mkdir(parents=True, exist_ok=True)
    artifact_stem = f"C{case_id}" if isinstance(case_id, int) else str(case_id)
    final_path = onnx_dir / f"{artifact_stem}_M_model.onnx"
    temporary_path = onnx_dir / f"{artifact_stem}_M_model.exporting.onnx"
    temporary_data_path = Path(f"{temporary_path}.data")
    temporary_path.unlink(missing_ok=True)
    temporary_data_path.unlink(missing_ok=True)

    try:
        dynamic_batch = torch.export.Dim("batch_size", min=1)
        torch.onnx.export(
            wrapper,
            (example,),
            str(temporary_path),
            export_params=True,
            opset_version=18,
            do_constant_folding=True,
            input_names=["xyzt_input"],
            output_names=["temperature_output"],
            dynamic_shapes={"xyzt": {0: dynamic_batch}},
            dynamo=True,
            external_data=False,
        )
        exported = onnx.load(str(temporary_path), load_external_data=False)
        make_onnx_ir9_compatible(exported)
        onnx.checker.check_model(exported)
        onnx.save_model(exported, str(temporary_path), save_as_external_data=False)

        if ort is not None:
            # Cover knots, interval interiors and dynamic batches, not just
            # the global midpoint (which misses the original late-time fault).
            verify_inputs = example.numpy()
            if isinstance(model, PchipTemperatureNN):
                knots = model.knots.detach().cpu().numpy()
                normalized_times = np.concatenate((knots, (knots[:-1] + knots[1:]) / 2))
                hours = (normalized_times - input_scaler.min_[3]) / input_scaler.scale_[3]
                verify_inputs = np.tile(example_input, (len(hours), 1)).astype(np.float32)
                verify_inputs[:, 3] = hours
            with torch.no_grad():
                torch_output = wrapper(torch.from_numpy(verify_inputs)).numpy()
            session = ort.InferenceSession(str(temporary_path), providers=["CPUExecutionProvider"])
            onnx_output = session.run(None, {"xyzt_input": verify_inputs})[0]
            max_difference = float(np.max(np.abs(torch_output - onnx_output)))
            if not np.allclose(
                torch_output,
                onnx_output,
                atol=ONNX_VERIFY_ATOL,
                rtol=ONNX_VERIFY_RTOL,
            ):
                raise RuntimeError(
                    f"ONNX verification failed; max difference={max_difference:.3e}, "
                    f"atol={ONNX_VERIFY_ATOL:.1e}, rtol={ONNX_VERIFY_RTOL:.1e}"
                )
            print(
                f"[{case_id}] ONNX verification passed; "
                f"max difference={max_difference:.3e}"
            )

        os.replace(temporary_path, final_path)
        Path(f"{final_path}.data").unlink(missing_ok=True)
        print(f"[{case_id}] Exported {final_path} with input [batch, 4] and output [batch, 1]")
    except Exception as exc:
        # Match v1 behavior: an optional ONNX failure must not discard a trained
        # PyTorch model or prevent the following cases from training.
        print(f"[{case_id}] ONNX export failed: {exc}")
    finally:
        temporary_path.unlink(missing_ok=True)
        temporary_data_path.unlink(missing_ok=True)


def save_scaler_csv(scaler: MinMaxScaler, feature_names: Iterable[str], path: Path) -> None:
    pd.DataFrame(
        {
            "feature": list(feature_names),
            "data_min": scaler.data_min_,
            "data_max": scaler.data_max_,
            "scale": scaler.scale_,
            "min": scaler.min_,
        }
    ).to_csv(path, index=False)


def append_log(path: Path, message: str) -> None:
    timestamp = datetime.now().strftime("[%Y-%m-%d %H:%M:%S]")
    with path.open("a", encoding="utf-8") as stream:
        stream.write(f"{timestamp} {message}\n")


def train_case(
    case_id: int | str,
    args: argparse.Namespace,
    device: torch.device,
    dataset_stem: str | None = None,
    seed_offset: int | None = None,
) -> None:
    artifact_stem = dataset_stem or f"C{case_id}"
    split_seed = args.seed if seed_offset is None else args.seed + seed_offset
    set_reproducible_seed(split_seed)
    source_dir = Path(args.data_dir)
    output_root = Path(args.output_dir)
    pth_dir = output_root / "pth"
    scaler_dir = output_root / "scaler"
    onnx_dir = output_root / "onnx"
    for directory in (output_root, pth_dir, scaler_dir):
        directory.mkdir(parents=True, exist_ok=True)

    case_path = source_dir / f"{artifact_stem}_M.csv"
    nodes_path = source_dir / "nodes.csv"
    print(f"\n[{artifact_stem}] Loading {case_path}")
    data = load_case_data(case_path, nodes_path)
    train_indices, validation_indices = split_nodes(
        data.node_ids, args.validation_fraction, split_seed
    )
    input_scaler, output_scaler = fit_scalers(data, train_indices)

    # Saving the held-out node IDs makes the fixed, group-wise split auditable.
    pd.DataFrame({"NodeID": data.node_ids[validation_indices]}).to_csv(
        scaler_dir / f"{artifact_stem}_M_validation_nodes.csv", index=False
    )
    joblib.dump(input_scaler, scaler_dir / f"{artifact_stem}_M_input_scaler.joblib")
    joblib.dump(output_scaler, scaler_dir / f"{artifact_stem}_M_output_scaler.joblib")
    save_scaler_csv(
        input_scaler, INPUT_FEATURES, scaler_dir / f"{artifact_stem}_M_input_scaler.csv"
    )
    save_scaler_csv(
        output_scaler, ("temperature",), scaler_dir / f"{artifact_stem}_M_output_scaler.csv"
    )

    print(
        f"[{artifact_stem}] Nodes: train={len(train_indices)}, validation={len(validation_indices)}; "
        f"samples: train={len(train_indices) * len(data.times):,}, "
        f"validation={len(validation_indices) * len(data.times):,}"
    )
    example_input = np.concatenate((data.coordinates[0], [data.times[0]])).astype(np.float32)
    is_zero_case = bool(np.all(data.temperatures == 0))

    if is_zero_case:
        model = ZeroOutputNN()
        torch.save(model.state_dict(), pth_dir / f"{artifact_stem}_M_model.pth")
        zero_metadata = {
            "case_id": case_id,
            "dataset_stem": artifact_stem,
            "source_file": case_path.name,
            "model_type": "ZeroOutputNN",
            "input_features": list(INPUT_FEATURES),
            "output_features": ["temperature"],
            "input_shape": [None, 4],
            "output_shape": [None, 1],
            "temporal_mode": args.temporal_mode,
            "validation_method": "seeded whole-node holdout; all times for a node stay together",
            "validation_fraction": args.validation_fraction,
            "seed": split_seed,
        }
        with (pth_dir / f"{artifact_stem}_M_model.json").open("w", encoding="utf-8") as stream:
            json.dump(zero_metadata, stream, ensure_ascii=False, indent=2)
        append_log(output_root / "training.log", f"{artifact_stem}_M_model, ZeroOutputNN")
        export_to_onnx(
            artifact_stem,
            model,
            input_scaler,
            output_scaler,
            example_input,
            onnx_dir,
            is_zero_case=True,
        )
        return

    storage_device = choose_storage_device(args.data_device, device)
    amp_dtype = choose_amp_dtype(args.amp, args.amp_dtype, device)
    batcher_class = NodeCurveBatcher if args.temporal_mode == "pchip" else NodeTimeBatcher
    train_batcher = batcher_class(
        data,
        train_indices,
        input_scaler,
        output_scaler,
        args.batch_size,
        storage_device,
        device,
    )
    validation_batcher = batcher_class(
        data,
        validation_indices,
        input_scaler,
        output_scaler,
        args.batch_size,
        storage_device,
        device,
    )
    stored_megabytes = (train_batcher.storage_bytes + validation_batcher.storage_bytes) / 1024**2
    amp_name = str(amp_dtype).removeprefix("torch.") if amp_dtype is not None else "off"
    print(
        f"[{artifact_stem}] Vectorized data device={storage_device}, compact data={stored_megabytes:.1f} MB, "
        f"batch_size={args.batch_size:,}, AMP={amp_name}"
    )

    extra_coordinates = None
    if args.temporal_smoothness_coordinates is not None:
        coordinate_table = pd.read_csv(args.temporal_smoothness_coordinates)
        if coordinate_table.shape[1] < 4:
            raise ValueError(
                f"{args.temporal_smoothness_coordinates}: expected POINT,X,Y,Z columns"
            )
        extra_coordinates = coordinate_table.iloc[:, 1:4].apply(
            pd.to_numeric, errors="raise"
        ).to_numpy(dtype=np.float32)

    smoothness_info = build_temporal_smoothness_grid(
        data,
        train_indices,
        input_scaler,
        args.temporal_smoothness_points,
        args.temporal_smoothness_step,
        split_seed,
        device,
        extra_coordinates,
    ) if args.temporal_smoothness_weight > 0 else None
    if smoothness_info is None:
        smoothness_grid, smoothness_time_count = None, 0
    else:
        smoothness_grid, smoothness_time_count = smoothness_info
    print(
        f"[{artifact_stem}] Temporal smoothness: weight={args.temporal_smoothness_weight:.3g}, "
        f"points={args.temporal_smoothness_points}, step={args.temporal_smoothness_step:g} h, "
        f"interval={args.temporal_smoothness_interval} batches"
    )

    if args.temporal_mode == "pchip":
        normalized_times = (data.times - input_scaler.data_min_[3]) * input_scaler.scale_[3]
        model = PchipTemperatureNN(normalized_times, args.hidden_dim, args.dropout).to(device)
        # Start from the training-only mean curve, then learn spatial departures.
        with torch.no_grad():
            model.spatial.fc4.weight.zero_()
            model.spatial.fc4.bias.copy_(train_batcher.temperatures.mean(dim=0).to(device))
    else:
        model = ImprovedNN(
            hidden_dim=args.hidden_dim,
            temporal_mode=args.temporal_mode,
            dropout_prob=args.dropout,
        ).to(device)
    if args.warm_start_root is not None:
        previous = Path(args.warm_start_root)
        for suffix, scaler in (("input", input_scaler), ("output", output_scaler)):
            saved = joblib.load(previous / "scaler" / f"{artifact_stem}_M_{suffix}_scaler.joblib")
            if not (np.array_equal(saved.scale_, scaler.scale_) and
                    np.array_equal(saved.min_, scaler.min_)):
                raise ValueError("warm start requires identical input/output scalers")
        state = torch.load(previous / "pth" / f"{artifact_stem}_M_model.pth",
                           map_location=device, weights_only=True)
        if isinstance(model, PchipTemperatureNN) and not torch.equal(state["knots"], model.knots):
            raise ValueError("warm start time knots do not match the current data")
        model.load_state_dict(state, strict=True)
        print(f"[{artifact_stem}] Warm start from {previous}; optimizer/scheduler restart")
    start_time = time.time()
    best_state, best_loss, best_epoch = train_model(
        model,
        train_batcher,
        validation_batcher,
        args.learning_rate,
        args.epochs,
        args.patience,
        args.checkpoint_interval,
        artifact_stem,
        device,
        amp_dtype,
        smoothness_grid,
        smoothness_time_count,
        args.temporal_smoothness_weight,
        args.temporal_smoothness_interval,
        args.mae_loss_weight * float(output_scaler.scale_[0]),
        output_root / f"{artifact_stem}_epochs.log",
        float(output_scaler.scale_[0]),
    )
    model.load_state_dict(best_state)

    train_r2, train_rmse, train_mae = regression_metrics(
        model, train_batcher, output_scaler, device, None
    )
    validation_r2, validation_rmse, validation_mae = regression_metrics(
        model, validation_batcher, output_scaler, device, None
    )
    elapsed = time.time() - start_time
    if isinstance(model, PchipTemperatureNN):
        pchip_validation_report(model, validation_batcher, data, validation_indices,
                                output_scaler, output_root, artifact_stem)
    print(
        f"[{artifact_stem}] Train R2={train_r2:.6f}, RMSE={train_rmse:.6f}, MAE={train_mae:.6f}; "
        f"Validation R2={validation_r2:.6f}, RMSE={validation_rmse:.6f}, "
        f"MAE={validation_mae:.6f}"
    )

    model_path = pth_dir / f"{artifact_stem}_M_model.pth"
    torch.save(model.state_dict(), model_path)
    metadata = {
        "case_id": case_id,
        "dataset_stem": artifact_stem,
        "source_file": case_path.name,
        "input_features": list(INPUT_FEATURES),
        "output_features": ["temperature"],
        "input_shape": [None, 4],
        "output_shape": [None, 1],
        "hidden_dim": args.hidden_dim,
        "num_res_blocks": 4,
        "dropout_probability": args.dropout,
        "mae_loss_weight_celsius": args.mae_loss_weight,
        "learning_rate": args.learning_rate,
        "maximum_epochs": args.epochs,
        "patience": args.patience,
        "warm_start_root": str(args.warm_start_root) if args.warm_start_root else None,
        "time_knots_hours": data.times.tolist(),
        "target_validation_mae": 0.1 if artifact_stem == "C0" else 0.05,
        "meets_target_validation_mae": validation_mae <= (0.1 if artifact_stem == "C0" else 0.05),
        "temporal_mode": args.temporal_mode,
        "temporal_encoding": (
            "spatial knot temperatures + C1 shape-preserving cubic Hermite interpolation"
            if args.temporal_mode == "pchip" else
            "spatial Fourier + polynomial/sinusoidal low-frequency time basis"
            if args.temporal_mode == "smooth" else (
                "anisotropic Fourier features with time scale 2.0"
                if args.temporal_mode == "lowfreq" else (
                    "spatial Fourier coefficients × fixed 16-harmonic smooth time basis"
                    if args.temporal_mode == "separable" else
                    "four-dimensional random Fourier features"
                )
            )
        ),
        "temporal_smoothness_weight": args.temporal_smoothness_weight,
        "temporal_smoothness_points": args.temporal_smoothness_points,
        "temporal_smoothness_step_hours": args.temporal_smoothness_step,
        "temporal_smoothness_interval_batches": args.temporal_smoothness_interval,
        "data_device": str(storage_device),
        "amp_dtype": amp_name,
        "batch_size": args.batch_size,
        "validation_method": "seeded whole-node holdout; all times for a node stay together",
        "validation_fraction": args.validation_fraction,
        "seed": split_seed,
        "best_epoch": best_epoch,
        "best_validation_loss_normalized": best_loss,
        "train_metrics": {"r2": train_r2, "rmse": train_rmse, "mae": train_mae},
        "validation_metrics": {
            "r2": validation_r2,
            "rmse": validation_rmse,
            "mae": validation_mae,
        },
    }
    with (pth_dir / f"{artifact_stem}_M_model.json").open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, ensure_ascii=False, indent=2)
    append_log(
        output_root / "training.log",
        (
            f"{artifact_stem}_M_model, BestValLoss(normalized): {best_loss:.6f}, "
            f"TrainR2: {train_r2:.6f}, TrainRMSE: {train_rmse:.6f}, "
            f"TrainMAE: {train_mae:.6f}, ValR2: {validation_r2:.6f}, "
            f"ValRMSE: {validation_rmse:.6f}, ValMAE: {validation_mae:.6f}, "
            f"TrainTime(s): {elapsed:.2f}, BestEpoch: {best_epoch}, "
            f"TargetValMAE: {metadata['target_validation_mae']:.3f}, "
            f"MeetsTarget: {metadata['meets_target_validation_mae']}"
        ),
    )
    export_to_onnx(
        artifact_stem,
        model,
        input_scaler,
        output_scaler,
        example_input,
        onnx_dir,
        is_zero_case=False,
    )


def parse_case_ids(specification: str) -> list[int]:
    if not specification.strip() or specification.strip().casefold() == "none":
        return []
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


def parse_named_cases(specification: str) -> list[str]:
    """Parse safe dataset stems such as ``T1,T2`` for non-C cases."""

    names: list[str] = []
    seen: set[str] = set()
    for item in specification.split(","):
        name = item.strip()
        if not name:
            continue
        if (
            not name[0].isalpha()
            or not all(character.isalnum() or character in "_-" for character in name)
        ):
            raise ValueError(
                f"invalid named case {name!r}; use letters, digits, '_' or '-' only"
            )
        if name in seen:
            raise ValueError(f"duplicate named case: {name}")
        seen.add(name)
        names.append(name)
    return names


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="./data/fem_residuals")
    parser.add_argument("--output-dir", default="./models/surrogates")
    parser.add_argument(
        "--cases",
        default="0-31",
        help="comma-separated case IDs/ranges; use 'none' when training only named cases",
    )
    parser.add_argument(
        "--named-cases",
        default="",
        help="comma-separated dataset stems such as T1,T2; files must be <stem>_M.csv",
    )
    parser.add_argument(
        "--max-concurrent-models",
        type=int,
        default=5,
        help="maximum number of models trained at the same time (default: 5)",
    )
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    # One v2 epoch already visits about 6.3 million samples, whereas v1 had only
    # 31 time samples per epoch.  Retaining v1's 15,000/1,000 defaults would make
    # the total amount of optimization needlessly enormous.
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--warm-start-root", type=Path, default=None,
                        help="compatible model directory; reuses weights, starts a new optimizer")
    parser.add_argument("--checkpoint-interval", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32768)
    parser.add_argument("--hidden-dim", type=int, default=HIDDEN_DIM)
    parser.add_argument("--dropout", type=float, default=0.0,
                        help="dropout for deterministic regression; default 0")
    parser.add_argument("--mae-loss-weight", type=float, default=0.05,
                        help="coefficient in physical loss MSE + weight * MAE (degrees C)")
    parser.add_argument(
        "--temporal-mode",
        choices=("pchip", "separable", "smooth", "lowfreq", "legacy"),
        default="pchip",
        help=(
            "pchip predicts knot temperatures with C1, no-overshoot interpolation; "
            "older time encodings are retained for comparison"
        ),
    )
    parser.add_argument(
        "--temporal-smoothness-weight",
        type=float,
        default=0.0,
        help=(
            "unlabeled temporal curvature penalty; set >0 to regularize the "
            "continuous-time field without adding dense targets"
        ),
    )
    parser.add_argument(
        "--temporal-smoothness-points",
        type=int,
        default=128,
        help="number of training coordinates used for the temporal collocation penalty",
    )
    parser.add_argument(
        "--temporal-smoothness-coordinates",
        type=Path,
        default=None,
        help=(
            "optional CSV whose columns 2-4 are X,Y,Z; these coordinates are "
            "included in the unlabeled temporal smoothness grid"
        ),
    )
    parser.add_argument(
        "--temporal-smoothness-step",
        type=float,
        default=1.0,
        help="unlabeled collocation spacing in hours",
    )
    parser.add_argument(
        "--temporal-smoothness-interval",
        type=int,
        default=8,
        help="apply the curvature penalty every N training batches",
    )
    parser.add_argument(
        "--data-device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="where compact node/time tensors are stored; auto keeps them on CUDA when available",
    )
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="enable CUDA mixed precision (default: off for accurate regression)",
    )
    parser.add_argument(
        "--amp-dtype",
        choices=("auto", "bf16", "fp16"),
        default="auto",
        help="mixed-precision dtype; auto prefers bf16 on supported GPUs",
    )
    return parser.parse_args()


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_case_worker(
    case_id: int | str,
    args: argparse.Namespace,
    device_name: str,
    concurrent_worker_count: int,
    dataset_stem: str | None = None,
    seed_offset: int | None = None,
) -> str:
    """Run one case in an isolated spawned process and return its artifact name."""

    # Prevent five CPU workers from each claiming every CPU core.  GPU kernels
    # are unaffected, while data preparation and ONNX export remain responsive.
    worker_threads = max(1, (os.cpu_count() or 1) // concurrent_worker_count)
    torch.set_num_threads(worker_threads)

    device = torch.device(device_name)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("high")

    artifact_stem = dataset_stem or f"C{case_id}"
    print(f"[{artifact_stem}] Worker started on {device}; CPU threads={worker_threads}")
    try:
        train_case(
            case_id,
            args,
            device,
            dataset_stem=dataset_stem,
            seed_offset=seed_offset,
        )
        return artifact_stem
    finally:
        # A process can be reused for a later case.  Release references and the
        # CUDA caching allocator so the next model does not inherit stale memory.
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def available_training_devices() -> list[str]:
    if not torch.cuda.is_available():
        return ["cpu"]
    return [f"cuda:{index}" for index in range(torch.cuda.device_count())]


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.patience <= 0 or args.batch_size <= 0:
        raise ValueError("epochs, patience and batch-size must be positive")
    if args.learning_rate <= 0 or args.checkpoint_interval <= 0:
        raise ValueError("learning-rate and checkpoint-interval must be positive")
    if args.max_concurrent_models <= 0:
        raise ValueError("max-concurrent-models must be positive")
    if not 0 <= args.dropout < 1 or args.mae_loss_weight < 0:
        raise ValueError("dropout must be in [0,1); mae-loss-weight must be nonnegative")
    if (
        args.temporal_smoothness_weight < 0
        or args.temporal_smoothness_points < 0
        or args.temporal_smoothness_step <= 0
        or args.temporal_smoothness_interval <= 0
    ):
        raise ValueError(
            "temporal smoothness weight/points must be non-negative, "
            "step and interval must be positive"
        )
    case_ids = parse_case_ids(args.cases)
    named_cases = parse_named_cases(args.named_cases)
    if not case_ids and not named_cases:
        raise ValueError("at least one numeric case or named case is required")

    tasks: list[tuple[int | str, str | None, int | None]] = [
        (case_id, None, None) for case_id in case_ids
    ]
    for index, dataset_stem in enumerate(named_cases, start=1):
        # Keep named-case validation splits deterministic and distinct from C0..C31.
        tasks.append((dataset_stem, dataset_stem, 1000 + index))

    task_labels = [dataset_stem or f"C{case_id}" for case_id, dataset_stem, _ in tasks]
    duplicate_labels = sorted(
        label for label in set(task_labels) if task_labels.count(label) > 1
    )
    if duplicate_labels:
        raise ValueError(
            "numeric and named cases would write the same artifacts: "
            + ", ".join(duplicate_labels)
        )

    devices = available_training_devices()
    worker_count = min(args.max_concurrent_models, len(tasks))
    assignments = [
        (case_id, dataset_stem, seed_offset, devices[index % len(devices)])
        for index, (case_id, dataset_stem, seed_offset) in enumerate(tasks)
    ]
    print(
        f"Training {len(tasks)} models with up to {worker_count} concurrent workers; "
        f"devices={devices}"
    )
    if len(devices) == 1 and devices[0].startswith("cuda") and worker_count > 1:
        print(
            f"{worker_count} concurrent models will share {devices[0]}; "
            "reduce --batch-size or --max-concurrent-models if CUDA runs out of memory"
        )

    # Keep the one-worker path simple for debugging.  The default five-worker
    # path uses spawn explicitly, which is safe for CUDA on Windows and Linux.
    failures: list[tuple[str, Exception]] = []
    if worker_count == 1:
        for case_id, dataset_stem, seed_offset, device_name in assignments:
            label = dataset_stem or f"C{case_id}"
            try:
                completed = train_case_worker(
                    case_id,
                    args,
                    device_name,
                    worker_count,
                    dataset_stem,
                    seed_offset,
                )
                print(f"[scheduler] Completed {completed}")
            except Exception as exc:
                print(f"[scheduler] Failed {label}: {exc}", file=sys.stderr)
                failures.append((label, exc))
    else:
        spawn_context = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=worker_count,
            mp_context=spawn_context,
        ) as executor:
            future_to_label = {}
            for case_id, dataset_stem, seed_offset, device_name in assignments:
                label = dataset_stem or f"C{case_id}"
                future = executor.submit(
                    train_case_worker,
                    case_id,
                    args,
                    device_name,
                    worker_count,
                    dataset_stem,
                    seed_offset,
                )
                future_to_label[future] = label

            for future in as_completed(future_to_label):
                label = future_to_label[future]
                try:
                    completed = future.result()
                    print(f"[scheduler] Completed {completed}")
                except Exception as exc:
                    print(f"[scheduler] Failed {label}: {exc}", file=sys.stderr)
                    failures.append((label, exc))

    if failures:
        details = "; ".join(f"{label}: {error}" for label, error in failures)
        raise RuntimeError(f"{len(failures)} model(s) failed: {details}")


if __name__ == "__main__":
    main()
