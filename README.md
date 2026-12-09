# MTSC-T-Temperature-Field

Multivariate Time-Series Classification Transformer (**MTSC-T**) and coordinate-based residual surrogate framework for three-dimensional early-age concrete temperature-field reconstruction and rolling prediction from sparse monitoring sensors.

## Overview

The pipeline consists of two decoupled modeling stages:

1. **Spatial–Temporal Residual Surrogates (`scripts/Multi_nn_training_v2.py`)**
   - Each FEM thermal case is expressed relative to a baseline thermal field: $\Delta T_k(x, y, z, t) = T_k(x, y, z, t) - T_B(x, y, z, t)$.
   - A coordinate-based residual neural network (Min–Max normalization, Fourier spatial feature mapping, 3-layer SiLU MLP, 4 Residual Blocks, and shape-preserving PCHIP temporal interpolation over discrete FEM time knots) learns $(x, y, z, t) \mapsto \Delta T_k$ and exports ONNX models.
2. **MTSC-Transformer Case Weighting (`MTSC-Transformer.py`)**
   - A 3-layer Pre-LN Transformer encoder (`d_model=128`, `nhead=8`, `dim_feedforward=384`, `dropout=0.05`) takes a 3-step lookback window ($t_0 - 8\text{ h},\; t_0 - 4\text{ h},\; t_0$) of timestamp + 19 monitoring-point residuals, flattens the `[CLS]` token and encoded sequence tokens, and outputs convex combination weights $\mathbf{w}(t_0)$ via Softmax.
   - Trained across a 5-seed ensemble (`42–46`) under a strict zero-overlap temporal-block split and a composite loss combining label-smoothed cross-entropy ($\epsilon = 0.2$) with convex-mixture reconstruction loss ($\lambda_{\mathrm{rec}} = 0.02$).
   - The reconstructed temperature field at target location $\mathbf{x}$ and forecast time $t_0 + \Delta t$ is obtained by linear superposition:
     $$T(\mathbf{x}, t_0 + \Delta t) = T_B(\mathbf{x}, t_0 + \Delta t) + \sum_{k=1}^{K} w_k(t_0)\,\Delta T_k(\mathbf{x}, t_0 + \Delta t).$$

## Repository Structure

```text
MTSC-T-Temperature-Field/
├── MTSC-Transformer.py                 # Main 5-seed MTSC-T training, ONNX export & ensemble inference
├── mtsc_python_pipeline.py             # Pure-Python ONNX inference, calibration & cache evaluation CLI
├── requirements.txt
├── data/
│   ├── one-hot_dataset_v3.csv          # 0–672 h hourly residual dataset (31 cases × 19 input points)
│   ├── TempInput_v3.csv                # Field monitoring residual input (4–212 h, 4 h interval)
│   ├── TempInput-T1.csv                # Benchmark test case T1 residual input (24 key times, 0–672 h)
│   ├── TempInput-T2.csv                # Benchmark test case T2 residual input (24 key times, 0–672 h)
│   └── train_mean_std.csv              # Feature-wise Z-score mean/std from the grouped training split
└── scripts/
    ├── mtsc_model.py                   # TransformerClassifier module definition
    ├── Multi_nn_training_v2.py         # Coordinate-based PCHIP surrogate trainer & ONNX exporter
    ├── extract_one-hot_v2.py           # Extract sensor residual sequences from surrogate ONNX models
    ├── extract_one_hot_helpers.py      # Sensor-to-mesh mapping & surrogate path helpers
    ├── generate_unity_spatial_cache.py # Precompute baseTemp.json & allCaseErrorTemp.json caches
    ├── build_consistent_temp_input.py  # Compute residual TempInput from measured temperatures & base cache
    ├── train_library_expansion.py      # Multi-seed CE classifier trainer for expanded case libraries
    └── evaluation_utils.py             # Rolling-window metrics, curve blending & simplex-LS helpers
```

## Installation

```bash
pip install -r requirements.txt
```

Python 3.10+ is recommended (PyTorch with CUDA is optional for GPU-accelerated training; CPU execution is supported for both training and ONNX inference).

## Quick Start

### 1. Train the 5-Seed MTSC-T Ensemble & Run Inference

```bash
python MTSC-Transformer.py
```

By default, this command:
1. Loads `data/one-hot_dataset_v3.csv` and constructs the strict zero-overlap temporal-block split.
2. Trains 5 independent seeds (`42–46`) using `CE_plus_Rec_mix` ($\lambda_{\mathrm{rec}} = 0.02$).
3. Saves checkpoints (`.pth`), training histories, ONNX exports (`.onnx`), and normalization parameters (`train_mean_std.csv`) under `outputs/`.
4. Generates ensemble case-weight tables for `data/TempInput_v3.csv`, `data/TempInput-T1.csv`, and `data/TempInput-T2.csv`.

To run inference only from previously trained checkpoints:

```bash
python MTSC-Transformer.py --infer-only --inputs data/TempInput_v3.csv data/TempInput-T1.csv data/TempInput-T2.csv
```

### 2. Run Standalone ONNX Inference

```bash
python mtsc_python_pipeline.py infer \
  --model outputs/CE_plus_Rec_mix_seed42.onnx \
  --scaler data/train_mean_std.csv \
  --input data/TempInput_v3.csv \
  --output outputs/Transformer_predictions.csv
```

### 3. Optional: Train Surrogates & Rebuild Datasets from Full FEM Exports

If full-mesh nodal FEM residual CSVs (`nodes.csv`, `C0_M.csv`–`C31_M.csv`) and `Measurement.csv` are placed under `data/fem_residuals/` and `data/`:

```bash
# Train coordinate-based PCHIP surrogates and export ONNX models
python scripts/Multi_nn_training_v2.py --data-dir ./data/fem_residuals --output-dir ./models/surrogates

# Extract hourly residual sequences at monitoring coordinates
python scripts/extract_one-hot_v2.py --measurement-csv ./data/Measurement.csv --onnx-dir ./models/surrogates/onnx --output-csv ./data/one-hot_dataset_v3.csv
```

## Data Formats

- **`data/one-hot_dataset_v3.csv`**: Columns `time`, 19 monitoring `POINT` IDs (`1, 2, 4, 5, 6, 7, 9, 10, 12, 33, 34, 36, 37, 39, 40, 42, 43, 49, 51`), and integer `label` (`1–31`).
- **`data/TempInput_*.csv`**: Row-oriented residual table where row 0 lists timestamps (`point, t_0, t_1, ...`) and subsequent rows list residual temperatures ($T_{\text{obs}} - T_{\text{baseline}}$, in °C) for each input sensor `POINT` ID.
- **`data/train_mean_std.csv`**: Two-row CSV containing the feature-wise mean (row 1) and standard deviation (row 2) across the 20 input channels (`time` + 19 sensors).
