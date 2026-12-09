"""MTSC-Transformer training, ONNX export, and multi-seed ensemble inference.

Trains a 5-seed ensemble of 3-layer Pre-LN Transformer classifiers using a
strict zero-overlap temporal-block holdout split and composite loss:
    L = L_CE(label_smoothing=0.2) + lambda_rec * L_rec_mix

If an optional interior collocation basis (`.npz`) is provided, mixture
reconstruction is evaluated on both the 19 sensor residual histories and interior
collocation points; otherwise, mixture reconstruction uses the 19 sensor
trajectories directly from `data/one-hot_dataset_v3.csv`.
"""

from __future__ import annotations

import argparse
import copy
from itertools import combinations
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from scripts.mtsc_model import TransformerClassifier


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

SEQ_LEN = 3
STEP_HOURS = 4
HISTORY_OFFSETS = np.array([8, 4, 0], dtype=int)
FUTURE_LEADS = (12, 24)
DEFAULT_SEEDS = (42, 43, 44, 45, 46)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_dataset_and_basis(
    dataset_path: Path,
    basis_npz: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, list[int], int]:
    """Load `one-hot_dataset_v3.csv` into [num_classes, 673, 1+n_sensors] traces."""
    df = pd.read_csv(dataset_path)
    sensor_ids = [int(c) for c in df.columns[1:-1]]
    labels = sorted(df["label"].astype(int).unique().tolist())
    num_classes = len(labels)
    if labels != list(range(1, num_classes + 1)):
        raise ValueError(f"Expected contiguous class labels 1..{num_classes}, got {labels[:5]}")

    case_traces = []
    expected_times = None
    for label in labels:
        sub = df[df["label"] == label].sort_values("time")
        times = sub["time"].to_numpy()
        if expected_times is None:
            expected_times = times
        else:
            np.testing.assert_array_equal(times, expected_times)
        case_traces.append(sub.iloc[:, :-1].to_numpy(dtype=np.float64))

    traces = np.stack(case_traces)  # [K, T, 1 + S]
    sensor_basis = traces[:, :, 1:].transpose(1, 2, 0).astype(np.float32)  # [T, S, K]

    if basis_npz is not None and basis_npz.is_file():
        npz = np.load(basis_npz)
        np.testing.assert_array_equal(npz["hours"], expected_times)
        probe_basis = npz["basis"][:, len(sensor_ids) :, :num_classes].astype(np.float32)
        full_basis = np.concatenate((sensor_basis, probe_basis), axis=1)
    else:
        full_basis = sensor_basis
    return traces, full_basis, sensor_ids, num_classes


def build_grouped_splits(
    traces: np.ndarray,
    num_classes: int,
    scaler_out: Path | None = None,
):
    """Build strictly disjoint temporal-block splits and disjoint case pairs."""
    n_hours = traces.shape[1]
    n_features = traces.shape[2]

    val_target_hours = {
        h
        for b in range(0, n_hours - 1, 96)
        for h in range(b + 48, min(b + 60, n_hours))
        if h % STEP_HOURS == 0 and h >= STEP_HOURS
    }
    test_target_hours = {
        h
        for b in range(0, n_hours - 1, 96)
        for h in range(b + 72, min(b + 84, n_hours))
        if h % STEP_HOURS == 0 and h >= STEP_HOURS
    }
    assert val_target_hours.isdisjoint(test_target_hours)

    def phase_windows(phase: int):
        stamps = np.arange(phase, n_hours, STEP_HOURS)
        positions = np.arange(len(stamps))
        w_time = stamps[np.maximum(positions[:, None] - np.array([2, 1, 0]), 0)]
        labels = np.repeat(np.arange(num_classes), len(stamps))
        w_vals = traces[:, w_time, :].reshape(-1, SEQ_LEN, n_features)
        w_hrs = np.tile(w_time, (num_classes, 1))
        return w_vals, labels, w_hrs

    x4, y4, h4 = phase_windows(STEP_HOURS)
    val_mask = np.isin(h4[:, -1], sorted(val_target_hours))
    test_mask = np.isin(h4[:, -1], sorted(test_target_hours))
    val_x, val_y, val_h = x4[val_mask], y4[val_mask], h4[val_mask]
    test_x, test_y, test_h = x4[test_mask], y4[test_mask], h4[test_mask]

    forbidden = set(np.unique(val_h).tolist()) | set(np.unique(test_h).tolist())
    train_xs, train_ys, train_hs = [], [], []
    for ph in range(1, STEP_HOURS + 1):
        xp, yp, hp = phase_windows(ph)
        keep = ~np.any(np.isin(hp, list(forbidden)), axis=1)
        train_xs.append(xp[keep])
        train_ys.append(yp[keep])
        train_hs.append(hp[keep])
    train_x = np.concatenate(train_xs)
    train_y = np.concatenate(train_ys)
    train_h = np.concatenate(train_hs)

    train_support = set(np.unique(train_h).tolist())
    assert train_support.isdisjoint(forbidden)

    pairs = np.asarray(list(combinations(range(num_classes), 2)))
    shuffled = pairs[np.random.default_rng(1702).permutation(len(pairs))]
    n_hold = len(shuffled) // 8
    val_pairs = shuffled[:n_hold]
    test_pairs = shuffled[n_hold : 2 * n_hold]
    train_pairs = shuffled[2 * n_hold :]

    max_mix_hour = n_hours - max(FUTURE_LEADS) - 1
    mix_train_origins = np.array(
        [
            t
            for t in range(int(HISTORY_OFFSETS[0]), max_mix_hour + 1)
            if all((t + off) not in forbidden for off in (-8, -4, 0, *FUTURE_LEADS))
        ],
        dtype=int,
    )

    mean = train_x.reshape(-1, n_features).mean(axis=0)
    std = train_x.reshape(-1, n_features).std(axis=0)
    std[std == 0] = 1.0
    if scaler_out is not None:
        scaler_out.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(scaler_out, np.vstack([mean, std]), delimiter=",", fmt="%.10f")

    def to_ds(wx, wy, wh):
        std_x = (wx - mean) / std
        return TensorDataset(
            torch.as_tensor(std_x, dtype=torch.float32),
            torch.as_tensor(wy, dtype=torch.long),
            torch.as_tensor(wh, dtype=torch.long),
            torch.as_tensor(wx[:, :, 1:], dtype=torch.float32),
        )

    datasets = (
        to_ds(train_x, train_y, train_h),
        to_ds(val_x, val_y, val_h),
        to_ds(test_x, test_y, test_h),
    )
    split_info = {
        "n_train_windows": int(len(train_y)),
        "n_val_windows": int(len(val_y)),
        "n_test_windows": int(len(test_y)),
        "val_target_hours": sorted(val_target_hours),
        "test_target_hours": sorted(test_target_hours),
        "mix_train_origins": mix_train_origins,
        "pairs": {"train": train_pairs, "val": val_pairs, "test": test_pairs},
        "mean": mean.astype(np.float32),
        "std": std.astype(np.float32),
    }
    return datasets, split_info


def blend_case_values(
    values: torch.Tensor, a: torch.Tensor, b: torch.Tensor, fraction: torch.Tensor
) -> torch.Tensor:
    n = values.shape[0]
    a_idx = a.reshape(n, *([1] * (values.ndim - 1))).expand(*values.shape[:-1], 1)
    b_idx = b.reshape(n, *([1] * (values.ndim - 1))).expand(*values.shape[:-1], 1)
    frac = fraction.reshape(n, *([1] * (values.ndim - 2)))
    return torch.lerp(
        values.gather(-1, a_idx).squeeze(-1),
        values.gather(-1, b_idx).squeeze(-1),
        frac,
    )


def sample_mixed_batch_gpu(
    full_basis: torch.Tensor,
    n_sensors: int,
    gen: torch.Generator,
    pair_pool_t: torch.Tensor,
    origins_t: torch.Tensor,
    batch_size: int,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    hist_off_t: torch.Tensor,
    lead_off_t: torch.Tensor,
    with_future: bool,
):
    device = full_basis.device
    dtype = full_basis.dtype

    t_idx = torch.randint(0, len(origins_t), (batch_size,), device=device, generator=gen)
    p_idx = torch.randint(0, len(pair_pool_t), (batch_size,), device=device, generator=gen)
    sampled_times = origins_t[t_idx]
    pairs = pair_pool_t[p_idx]
    a, b = pairs[:, 0], pairs[:, 1]
    fraction = 0.05 + 0.90 * torch.rand(
        (batch_size,), device=device, dtype=dtype, generator=gen
    )

    hours = sampled_times[:, None] - hist_off_t[None, :]
    input_basis = full_basis[hours, :n_sensors, :]
    history_truth = blend_case_values(input_basis, a, b, fraction)

    time_feat = hours.to(dtype).unsqueeze(-1)
    raw_feat = torch.cat((time_feat, history_truth), dim=-1)
    std_feat = (raw_feat - mean_t) / std_t

    offsets = lead_off_t if with_future else lead_off_t[:1]
    colloc_slice = slice(n_sensors, None) if full_basis.shape[1] > n_sensors else slice(0, n_sensors)
    probe_basis = full_basis[sampled_times[:, None] + offsets[None, :], colloc_slice, :]
    probe_truth = blend_case_values(probe_basis, a, b, fraction)
    return std_feat, input_basis, history_truth, probe_basis, probe_truth


def mix_reconstruction_errors(logits: torch.Tensor, mix_data):
    _, input_basis, hist_truth, probe_basis, probe_truth = mix_data
    weights = logits.float().softmax(dim=-1)
    hist_pred = torch.einsum("btsk,bk->bts", input_basis, weights)
    probe_pred = torch.einsum("blnk,bk->bln", probe_basis, weights)
    hist_mae = (hist_pred - hist_truth).abs().mean()
    curr_mae = (probe_pred[:, 0] - probe_truth[:, 0]).abs().mean()
    fut_mae = (
        (probe_pred[:, 1:] - probe_truth[:, 1:]).abs().mean()
        if probe_pred.shape[1] > 1
        else None
    )
    return hist_mae, curr_mae, fut_mae


@torch.inference_mode()
def evaluate_split(
    model: nn.Module,
    loader: DataLoader,
    ce: nn.Module,
    full_basis: torch.Tensor,
    n_sensors: int,
    mix_data,
    mode: str,
    lam_rec: float,
    device: torch.device,
):
    model.eval()
    sensor_basis = full_basis[:, :n_sensors, :]
    ce_sum, rec_sum, correct, count = 0.0, 0.0, 0, 0
    all_preds, all_labels = [], []

    for x, y, hours, target in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        hours = hours.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(x)
            loss_ce = ce(logits, y)
        probs = logits.float().softmax(dim=1)
        fitted = torch.einsum("btsk,bk->bts", sensor_basis[hours], probs)
        rec = (fitted - target).abs().mean()
        n = y.numel()
        ce_sum += float(loss_ce) * n
        rec_sum += float(rec) * n
        preds = logits.argmax(dim=1)
        correct += int((preds == y).sum())
        count += n
        all_preds.append(preds.cpu().numpy())
        all_labels.append(y.cpu().numpy())

    pure_ce = ce_sum / count
    pure_rec = rec_sum / count
    acc = correct / count

    with torch.autocast(device.type, enabled=device.type == "cuda"):
        mix_logits = model(mix_data[0])
    mix_hist_mae, mix_curr_mae, _ = mix_reconstruction_errors(mix_logits, mix_data)
    mix_hist_val = float(mix_hist_mae)
    mix_curr_val = float(mix_curr_mae)

    if mode == "CE_only":
        sel_score = pure_ce
    elif mode == "CE_plus_Rec_pure":
        sel_score = pure_ce + lam_rec * pure_rec
    elif mode == "CE_plus_Rec_mix":
        sel_score = pure_ce + lam_rec * 0.5 * (mix_hist_val + mix_curr_val)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    return {
        "ce": pure_ce,
        "pure_rec_mae": pure_rec,
        "acc": acc,
        "mix_hist_mae": mix_hist_val,
        "mix_curr_mae": mix_curr_val,
        "sel_score": sel_score,
        "preds": np.concatenate(all_preds),
        "labels": np.concatenate(all_labels),
    }


def export_onnx(model: nn.Module, num_features: int, onnx_path: Path) -> None:
    model_cpu = copy.deepcopy(model).to("cpu").eval()
    dummy_input = torch.randn(2, SEQ_LEN, num_features, dtype=torch.float32)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    dynamic_batch = torch.export.Dim("batch_size", min=1)
    torch.onnx.export(
        model_cpu,
        (dummy_input,),
        str(onnx_path),
        export_params=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_shapes={"x": {0: dynamic_batch}},
        opset_version=18,
        dynamo=True,
        external_data=False,
    )


def train_seed(
    seed: int,
    mode: str,
    lam_rec: float,
    epochs: int,
    patience: int,
    batch_size: int,
    lr: float,
    datasets,
    full_basis: torch.Tensor,
    n_sensors: int,
    num_classes: int,
    gpu_consts: dict,
    out_dir: Path,
    device: torch.device,
    export_onnx_models: bool = True,
) -> dict:
    set_seed(seed)
    num_features = n_sensors + 1
    mean_t = gpu_consts["mean_t"]
    std_t = gpu_consts["std_t"]
    hist_off_t = gpu_consts["hist_off_t"]
    lead_off_t = gpu_consts["lead_off_t"]
    sensor_basis = full_basis[:, :n_sensors, :]

    gen_val = torch.Generator(device=device).manual_seed(1703)
    mix_val = sample_mixed_batch_gpu(
        full_basis, n_sensors, gen_val, gpu_consts["val_pairs"],
        gpu_consts["val_origins"], 768, mean_t, std_t, hist_off_t, lead_off_t, False,
    )
    gen_test = torch.Generator(device=device).manual_seed(1704)
    mix_test = sample_mixed_batch_gpu(
        full_basis, n_sensors, gen_test, gpu_consts["test_pairs"],
        gpu_consts["test_origins"], 512, mean_t, std_t, hist_off_t, lead_off_t, False,
    )

    loaders = [
        DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(i == 0),
            pin_memory=(device.type == "cuda"),
        )
        for i, ds in enumerate(datasets)
    ]

    model = TransformerClassifier(num_features, num_classes, seq_len=SEQ_LEN).to(device)
    ce = nn.CrossEntropyLoss(label_smoothing=0.2)
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optim,
        max_lr=lr,
        epochs=epochs,
        steps_per_epoch=len(loaders[0]),
        pct_start=0.1,
        div_factor=10,
        final_div_factor=100,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    gen_tr = torch.Generator(device=device).manual_seed(seed + 1000)

    best_val, best_epoch, best_state = float("inf"), 0, None
    history = []
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_ce, tr_rec, tr_n, n_steps = 0.0, 0.0, 0, 0
        for x, y, hours, target in loaders[0]:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            hours = hours.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            bsz = len(y)
            optim.zero_grad(set_to_none=True)

            if mode == "CE_plus_Rec_mix":
                mix_tr = sample_mixed_batch_gpu(
                    full_basis, n_sensors, gen_tr, gpu_consts["train_pairs"],
                    gpu_consts["mix_train_origins"], batch_size, mean_t, std_t,
                    hist_off_t, lead_off_t, True,
                )
                feat_cat = torch.cat((x, mix_tr[0]), dim=0)
                with torch.autocast(device.type, enabled=(device.type == "cuda")):
                    logits_cat = model(feat_cat)
                    logits_pure, logits_mix = logits_cat[:bsz], logits_cat[bsz:]
                    loss_ce = ce(logits_pure, y)
                m_hist, m_curr, m_fut = mix_reconstruction_errors(logits_mix, mix_tr)
                rec_loss = (m_hist + m_curr + m_fut) / 3.0
                loss = loss_ce + lam_rec * rec_loss
            else:
                with torch.autocast(device.type, enabled=(device.type == "cuda")):
                    logits_pure = model(x)
                    loss_ce = ce(logits_pure, y)
                probs_pure = logits_pure.float().softmax(dim=1)
                fitted = torch.einsum("btsk,bk->bts", sensor_basis[hours], probs_pure)
                rec_loss = (fitted - target).abs().mean()
                loss = loss_ce + lam_rec * rec_loss if mode == "CE_plus_Rec_pure" else loss_ce

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at seed={seed}, epoch={epoch}")
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optim)
            scaler.update()
            scheduler.step()

            tr_n += bsz
            n_steps += 1
            tr_ce += float(loss_ce.detach()) * bsz
            tr_rec += float(rec_loss.detach())

        val_m = evaluate_split(
            model, loaders[1], ce, full_basis, n_sensors, mix_val, mode, lam_rec, device
        )
        history.append(
            {
                "epoch": epoch,
                "train_ce": tr_ce / tr_n,
                "train_rec_mae_C": tr_rec / n_steps,
                "val_ce": val_m["ce"],
                "val_pure_rec_mae_C": val_m["pure_rec_mae"],
                "val_mix_hist_mae_C": val_m["mix_hist_mae"],
                "val_mix_curr_mae_C": val_m["mix_curr_mae"],
                "val_sel_score": val_m["sel_score"],
                "val_acc": val_m["acc"],
            }
        )
        if val_m["sel_score"] < best_val - 1e-7:
            best_val = val_m["sel_score"]
            best_epoch = epoch
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
        if epoch - best_epoch >= patience:
            break

    assert best_state is not None
    ckpt_path = out_dir / f"{mode}_seed{seed}.pth"
    hist_path = out_dir / f"training_history_{mode}_seed{seed}.csv"
    torch.save(best_state, ckpt_path)
    pd.DataFrame(history).to_csv(hist_path, index=False, float_format="%.6f")

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    if export_onnx_models:
        export_onnx(model, num_features, out_dir / f"{mode}_seed{seed}.onnx")

    test_m = evaluate_split(
        model, loaders[2], ce, full_basis, n_sensors, mix_test, mode, lam_rec, device
    )
    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "epochs_run": epoch,
        "train_sec": round(time.perf_counter() - t0, 2),
        "val_sel_score": float(best_val),
        "val_acc": float(history[best_epoch - 1]["val_acc"]),
        "test_ce": float(test_m["ce"]),
        "test_acc": float(test_m["acc"]),
        "test_mix_curr_mae_C": float(test_m["mix_curr_mae"]),
        "ckpt_path": ckpt_path,
    }


def build_causal_windows(times: np.ndarray, residual_arr: np.ndarray) -> np.ndarray:
    """Build [N, 3, 1+S] causal lookback windows [t0-8, t0-4, t0].

    Uses discrete causal left-padding for uniform 4 h time grids and PCHIP
    interpolation when timestamps use sparse non-4 h intervals (e.g., 0, 10, ..., 672).
    """
    diffs = np.diff(times)
    if len(diffs) > 0 and np.allclose(diffs, STEP_HOURS, atol=1e-4):
        x = np.column_stack((times, residual_arr.T))
        pos = np.arange(len(x))[:, None] - np.array([2, 1, 0])
        return x[pos.clip(min=0)].astype(np.float32)

    interp = PchipInterpolator(times.astype(np.float64), residual_arr.astype(np.float64), axis=1)
    win_hours = (times[:, None] - HISTORY_OFFSETS[None, :]).clip(min=float(times[0]))
    res_win = np.transpose(interp(win_hours), (1, 2, 0)).astype(np.float32)
    return np.concatenate((win_hours[:, :, None].astype(np.float32), res_win), axis=-1)


@torch.inference_mode()
def run_ensemble_inference(
    ckpt_paths: list[Path],
    scaler_path: Path,
    temp_input_path: Path,
    output_csv: Path,
    num_classes: int,
    device: torch.device,
) -> None:
    """Average Softmax case weights across checkpoints for a residual TempInput CSV."""
    scaler = np.loadtxt(scaler_path, delimiter=",", dtype=np.float32)
    mean, std = scaler[0], scaler[1].copy()
    std[std == 0] = 1.0

    df_in = pd.read_csv(temp_input_path, index_col=0)
    times = np.asarray([float(c) for c in df_in.columns], dtype=np.float64)
    res_arr = df_in.to_numpy(dtype=np.float32)  # [S, N]
    windows = build_causal_windows(times, res_arr)
    x_std = torch.as_tensor((windows - mean) / std, dtype=torch.float32, device=device)

    prob_sum = np.zeros((len(times), num_classes), dtype=np.float64)
    num_features = windows.shape[-1]
    for ck in ckpt_paths:
        model = TransformerClassifier(num_features, num_classes, seq_len=SEQ_LEN).to(device)
        model.load_state_dict(torch.load(ck, map_location=device, weights_only=True))
        model.eval()
        prob_sum += model(x_std).softmax(dim=1).cpu().numpy()

    probs = (prob_sum / len(ckpt_paths)).T
    cols = [str(int(t)) if float(t).is_integer() else f"{t:g}" for t in times]
    out_df = pd.DataFrame(
        probs,
        index=[f"Class_{i}" for i in range(1, num_classes + 1)],
        columns=cols,
    )
    out_df.index.name = "Class"
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, float_format="%.8f", encoding="utf-8-sig")
    print(f"Saved ensemble weights ({len(ckpt_paths)} seeds) -> {output_csv}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATA_DIR / "one-hot_dataset_v3.csv")
    parser.add_argument("--basis-npz", type=Path, default=DATA_DIR / "reconstruction_basis.npz")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--scaler", type=Path, default=DATA_DIR / "train_mean_std.csv")
    parser.add_argument(
        "--mode",
        choices=("CE_plus_Rec_mix", "CE_only", "CE_plus_Rec_pure"),
        default="CE_plus_Rec_mix",
    )
    parser.add_argument("--lambda-rec", type=float, default=0.02)
    parser.add_argument("--seeds", default="42,43,44,45,46")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--num-classes", type=int, default=31)
    parser.add_argument("--no-onnx", action="store_true", help="Skip ONNX export after training")
    parser.add_argument("--infer-only", action="store_true", help="Run inference only from saved checkpoints")
    parser.add_argument(
        "--inputs",
        nargs="*",
        type=Path,
        default=[
            DATA_DIR / "TempInput_v3.csv",
            DATA_DIR / "TempInput-T1.csv",
            DATA_DIR / "TempInput-T2.csv",
        ],
        help="Residual TempInput CSVs to score after training or with --infer-only",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.infer_only:
        ckpts = [args.output_dir / f"{args.mode}_seed{sd}.pth" for sd in seeds]
        missing = [str(p) for p in ckpts if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing checkpoints for --infer-only: {missing}")
        for inp in args.inputs:
            if inp.is_file():
                out_csv = args.output_dir / f"weights_{inp.stem}.csv"
                run_ensemble_inference(ckpts, args.scaler, inp, out_csv, args.num_classes, device)
        return

    basis_arg = args.basis_npz if args.basis_npz.is_file() else None
    traces, full_basis_np, sensor_ids, num_classes = load_dataset_and_basis(
        args.dataset, basis_arg
    )
    n_sensors = len(sensor_ids)
    if basis_arg is None:
        print(
            f"[info] Optional interior basis not found ({args.basis_npz}); "
            f"using {n_sensors} sensor trajectories from {args.dataset.name} for mixture reconstruction."
        )
    datasets, split_info = build_grouped_splits(
        traces, num_classes, scaler_out=args.output_dir / "train_mean_std.csv"
    )
    full_basis = torch.as_tensor(full_basis_np, dtype=torch.float32, device=device)

    gpu_consts = {
        "mean_t": torch.as_tensor(split_info["mean"], dtype=torch.float32, device=device),
        "std_t": torch.as_tensor(split_info["std"], dtype=torch.float32, device=device),
        "hist_off_t": torch.as_tensor(HISTORY_OFFSETS, dtype=torch.long, device=device),
        "lead_off_t": torch.as_tensor((0, *FUTURE_LEADS), dtype=torch.long, device=device),
        "train_pairs": torch.as_tensor(split_info["pairs"]["train"], dtype=torch.long, device=device),
        "val_pairs": torch.as_tensor(split_info["pairs"]["val"], dtype=torch.long, device=device),
        "test_pairs": torch.as_tensor(split_info["pairs"]["test"], dtype=torch.long, device=device),
        "mix_train_origins": torch.as_tensor(split_info["mix_train_origins"], dtype=torch.long, device=device),
        "val_origins": torch.as_tensor(split_info["val_target_hours"], dtype=torch.long, device=device),
        "test_origins": torch.as_tensor(split_info["test_target_hours"], dtype=torch.long, device=device),
    }

    summaries = []
    ckpts = []
    for sd in seeds:
        rec = train_seed(
            seed=sd,
            mode=args.mode,
            lam_rec=args.lambda_rec,
            epochs=args.epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            lr=args.lr,
            datasets=datasets,
            full_basis=full_basis,
            n_sensors=n_sensors,
            num_classes=num_classes,
            gpu_consts=gpu_consts,
            out_dir=args.output_dir,
            device=device,
            export_onnx_models=not args.no_onnx,
        )
        ckpts.append(rec.pop("ckpt_path"))
        summaries.append(rec)
        print(
            f"seed={sd}: best_epoch={rec['best_epoch']}, "
            f"val_acc={rec['val_acc']:.4f}, test_acc={rec['test_acc']:.4f}, "
            f"test_mix_curr_mae={rec['test_mix_curr_mae_C']:.4f} C"
        )

    (args.output_dir / "training_summary.json").write_text(
        json.dumps(summaries, indent=2), encoding="utf-8"
    )
    scaler_to_use = args.output_dir / "train_mean_std.csv"
    for inp in args.inputs:
        if inp.is_file():
            out_csv = args.output_dir / f"weights_{inp.stem}.csv"
            run_ensemble_inference(ckpts, scaler_to_use, inp, out_csv, num_classes, device)


if __name__ == "__main__":
    main()
