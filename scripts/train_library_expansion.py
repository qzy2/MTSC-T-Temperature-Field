"""Train original or expanded MTSC-T classifiers from ONNX surrogate models."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from torch import nn

from scripts.extract_one_hot_helpers import library_model_paths, make_sensor_map
from scripts.mtsc_model import TransformerClassifier


PROJECT = Path(__file__).resolve().parents[1]
OUT_ROOT = PROJECT / "outputs" / "library_expansion"
SEEDS = (42, 43, 44, 45, 46)
STEP = 10
SEQ_LEN = 3
EPOCHS = 150
BATCH_SIZE = 512
VAL_BLOCKS = ((80, 119), (480, 519))
TEST_BLOCKS = ((260, 299),)


def session_for(path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )


def make_training_data(paths: dict[str, Path], coordinates: np.ndarray):
    hours = np.arange(673, dtype=np.float32)
    points = len(coordinates)
    query = np.column_stack(
        (np.tile(coordinates, (len(hours), 1)), np.repeat(hours, points))
    )
    trajectories = []
    for path in paths.values():
        session = session_for(path)
        temperature = session.run(None, {session.get_inputs()[0].name: query})[0]
        trajectories.append(np.column_stack((hours, temperature.reshape(len(hours), points))))
    trajectories = np.stack(trajectories)
    if not np.isfinite(trajectories).all():
        raise ValueError("Non-finite training trajectory")

    sectors = np.zeros(len(hours), dtype=int)
    for kind, blocks in ((1, VAL_BLOCKS), (2, TEST_BLOCKS)):
        for start, end in blocks:
            sectors[start : end + 1] = kind
    indices = np.arange(2 * STEP, len(hours), 2)[:, None] - STEP * np.arange(2, -1, -1)
    groups = [
        np.array(
            [np.all(sectors[window[0] : window[-1] + 1] == kind) for window in indices]
        )
        for kind in range(3)
    ]
    results = []
    for mask in groups:
        n_windows = int(mask.sum())
        inputs = trajectories[:, indices[mask], :].reshape(-1, SEQ_LEN, points + 1)
        results.append((inputs, np.repeat(np.arange(len(paths)), n_windows)))
    summary = {
        label: indices[mask, -1].tolist()
        for label, mask in zip(("train", "validation", "test"), groups)
    }
    return results, summary


def train_one(groups, seed: int, destination: Path, labels: list[str], device, epochs: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    mean = groups[0][0].mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    std = groups[0][0].std(axis=(0, 1), dtype=np.float64).astype(np.float32)
    std[std == 0] = 1.0
    data = [
        (
            torch.as_tensor((x - mean) / std, device=device),
            torch.as_tensor(y, device=device),
        )
        for x, y in groups
    ]
    num_features = groups[0][0].shape[-1]
    model = TransformerClassifier(num_features, len(labels), seq_len=SEQ_LEN).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.2)
    x, y = data[0]
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=8e-4,
        epochs=epochs,
        steps_per_epoch=(len(y) + BATCH_SIZE - 1) // BATCH_SIZE,
        pct_start=0.1,
        div_factor=10,
        final_div_factor=100,
    )
    best_loss, best_epoch, best_state = float("inf"), 0, None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in torch.randperm(len(y), device=device).split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x[idx]), y[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
        model.eval()
        with torch.inference_mode():
            val_logits = model(data[1][0])
            val_loss = float(criterion(val_logits, data[1][1]))
            val_accuracy = float((val_logits.argmax(1) == data[1][1]).float().mean())
        history.append((epoch, val_loss, val_accuracy))
        if val_loss < best_loss:
            best_loss, best_epoch, best_state = (
                val_loss,
                epoch,
                copy.deepcopy(model.state_dict()),
            )
        if epoch % 25 == 0:
            print(
                f"{destination.name} seed={seed}: {epoch}/{epochs}, val loss={val_loss:.4f}",
                flush=True,
            )
    if best_state is None:
        raise RuntimeError("No finite validation loss")

    model.load_state_dict(best_state)
    with torch.inference_mode():
        prediction = model(data[2][0]).argmax(1)
        test_accuracy = float((prediction == data[2][1]).float().mean())

    destination.mkdir(parents=True, exist_ok=True)
    torch.save(
        {key: val.cpu() for key, val in best_state.items()},
        destination / f"seed_{seed}.pth",
    )
    np.savez(destination / f"seed_{seed}_scaler.npz", mean=mean, std=std)
    pd.DataFrame(
        history, columns=["epoch", "validation_loss", "validation_accuracy"]
    ).to_csv(destination / f"seed_{seed}_history.csv", index=False)
    info = {
        "seed": seed,
        "selected_epoch": best_epoch,
        "validation_loss": best_loss,
        "known_case_test_accuracy": test_accuracy,
        "counts": [len(g[1]) for g in groups],
    }
    (destination / f"seed_{seed}.json").write_text(
        json.dumps(info, indent=2), encoding="utf-8"
    )
    print(
        f"{destination.name} seed={seed}: selected epoch {best_epoch}; "
        f"test accuracy {test_accuracy:.3f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", choices=("original", "expanded"))
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--output-dir", type=Path, default=OUT_ROOT)
    args = parser.parse_args()

    destination = args.output_dir / args.library
    paths = library_model_paths(args.library)
    destination.mkdir(parents=True, exist_ok=True)
    sensor_map = make_sensor_map()
    xyz = sensor_map.loc[sensor_map["role"].eq("Train"), ["X", "Y", "Z"]].to_numpy(
        dtype=np.float32
    )
    groups, split = make_training_data(paths, xyz)
    (destination / "protocol.json").write_text(
        json.dumps(
            {
                "classes": list(paths),
                "window_step_hours": STEP,
                "window_end_hours": split,
                "epochs": args.epochs,
                "seeds": list(SEEDS),
                "batch_size": BATCH_SIZE,
                "label_smoothing": 0.2,
                "surrogate_sha256": {
                    name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for name, path in paths.items()
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    for seed in SEEDS:
        train_one(groups, seed, destination, list(paths), device, args.epochs)


if __name__ == "__main__":
    main()
