"""Train scalar baselines/ensemble and FNO/CNN field surrogates."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import joblib

from .dataset import RESULTS, SEED
from .models import (
    CNNDecoder,
    FNO2d,
    ScalarMLP,
    field_checkpoint,
    field_inputs,
    scalar_checkpoint,
)


def _train_scalar(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    *,
    epochs: int,
) -> tuple[list[dict[str, torch.Tensor]], np.ndarray, np.ndarray, list[float]]:
    y_mean = y_train.mean(axis=0)
    y_std = np.maximum(y_train.std(axis=0), 1e-8)
    yt = torch.tensor((y_train - y_mean) / y_std, dtype=torch.float32)
    xv = torch.tensor(x_val, dtype=torch.float32)
    yv = torch.tensor((y_val - y_mean) / y_std, dtype=torch.float32)
    xt = torch.tensor(x_train, dtype=torch.float32)
    states: list[dict[str, torch.Tensor]] = []
    curves: list[float] = []
    for member in range(5):
        torch.manual_seed(SEED + member)
        model = ScalarMLP()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
        best_loss = float("inf")
        best_state = model.state_dict()
        member_curve: list[float] = []
        generator = torch.Generator().manual_seed(SEED + member)
        for _ in range(epochs):
            order = torch.randperm(len(xt), generator=generator)
            model.train()
            for indices in order.split(64):
                optimizer.zero_grad()
                loss = torch.nn.functional.mse_loss(model(xt[indices]), yt[indices])
                loss.backward()
                optimizer.step()
            model.eval()
            with torch.no_grad():
                val_loss = float(torch.nn.functional.mse_loss(model(xv), yv))
            member_curve.append(val_loss)
            if val_loss < best_loss:
                best_loss = val_loss
                best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        states.append(best_state)
        curves.append(float(np.mean(member_curve)))
    return states, y_mean.astype(np.float32), y_std.astype(np.float32), curves


def _train_field(
    architecture: str,
    x_train: np.ndarray,
    fields_train: np.ndarray,
    x_val: np.ndarray,
    fields_val: np.ndarray,
    *,
    epochs: int,
    field_scale: float,
) -> tuple[dict[str, torch.Tensor], list[float]]:
    torch.manual_seed(SEED + (1 if architecture == "cnn" else 0))
    model = FNO2d() if architecture == "fno" else CNNDecoder()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-6)
    train_x = field_inputs(x_train)
    val_x = field_inputs(x_val)
    target_train = torch.tensor(fields_train / field_scale, dtype=torch.float32)
    target_val = torch.tensor(fields_val / field_scale, dtype=torch.float32)
    best_loss = float("inf")
    best_state = model.state_dict()
    curve: list[float] = []
    generator = torch.Generator().manual_seed(SEED)
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(train_x), generator=generator)
        for indices in order.split(32):
            optimizer.zero_grad()
            prediction = model(train_x[indices])
            loss = torch.nn.functional.mse_loss(
                torch.log1p(prediction), torch.log1p(target_train[indices])
            )
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(
                torch.nn.functional.mse_loss(
                    torch.log1p(model(val_x)), torch.log1p(target_val)
                )
            )
        curve.append(val_loss)
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    return best_state, curve


def train_models(*, quick: bool = False, data_path: Path | None = None) -> dict[str, object]:
    started = time.perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data_path = data_path or RESULTS / "dataset.npz"
    data = np.load(data_path)
    split = data["split"]
    x, y, fields = data["X"], data["y"], data["fields"]
    train = split == "train"
    val = split == "val"
    test = split == "test"
    ood = split == "ood"
    epochs = 18 if quick else 45
    field_epochs = 8 if quick else 25
    scalar_states, y_mean, y_std, scalar_curve = _train_scalar(
        x[train], y[train], x[val], y[val], epochs=epochs
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "states": scalar_states,
            "y_mean": torch.from_numpy(y_mean),
            "y_std": torch.from_numpy(y_std),
            "seed": SEED,
        },
        scalar_checkpoint(RESULTS),
    )
    gradient_boosting = make_pipeline(
        StandardScaler(),
        MultiOutputRegressor(
            HistGradientBoostingRegressor(
                max_iter=40 if quick else 80,
                max_leaf_nodes=15,
                l2_regularization=1.0,
                random_state=SEED,
            )
        ),
    )
    gradient_boosting.fit(x[train], y[train])
    joblib.dump(gradient_boosting, RESULTS / "gradient_boosting.joblib")
    field_scale = max(float(np.percentile(fields[train].max(axis=(1, 2)), 90)), 1.0)
    field_curves: dict[str, list[float]] = {}
    field_rmse: dict[str, float] = {}
    for architecture in ("fno", "cnn"):
        state, curve = _train_field(
            architecture,
            x[train],
            fields[train],
            x[val],
            fields[val],
            epochs=field_epochs,
            field_scale=field_scale,
        )
        torch.save(
            {"state": state, "field_scale_kg": field_scale, "seed": SEED},
            field_checkpoint(RESULTS, architecture),
        )
        field_curves[architecture] = curve
        field_rmse[architecture] = float(
            np.sqrt(np.mean((fields[test] - _predict_field_batch(x[test], architecture, field_scale, state)) ** 2))
        )
    gbm_test = gradient_boosting.predict(x[test])
    gbm_ood = gradient_boosting.predict(x[ood])
    metrics = {
        "train_runs": int(train.sum()),
        "validation_runs": int(val.sum()),
        "calibration_runs": int((split == "calibration").sum()),
        "test_runs": int(test.sum()),
        "ood_runs": int(ood.sum()),
        "quick_mode": quick,
        "scalar_ensemble_epochs": epochs,
        "field_epochs": field_epochs,
        "gbm_test_rmse_by_target": np.sqrt(np.mean((gbm_test - y[test]) ** 2, axis=0)).tolist(),
        "gbm_ood_rmse_by_target": np.sqrt(np.mean((gbm_ood - y[ood]) ** 2, axis=0)).tolist(),
        "field_rmse_kg_by_cell": field_rmse,
    }
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    axes[0].plot(scalar_curve)
    axes[0].set(title="Scalar ensemble validation loss", xlabel="Epoch", ylabel="MSE")
    for architecture, curve in field_curves.items():
        axes[1].plot(curve, label=architecture.upper())
    axes[1].set(title="Field model validation loss", xlabel="Epoch", ylabel="Log-field MSE")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(RESULTS / "training_curves.png", dpi=150)
    plt.close(figure)
    metrics["elapsed_seconds"] = time.perf_counter() - started
    (RESULTS / "training_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    return metrics


def _predict_field_batch(
    x: np.ndarray, architecture: str, field_scale: float, state: dict[str, torch.Tensor]
) -> np.ndarray:
    model = FNO2d() if architecture == "fno" else CNNDecoder()
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        predictions = [model(batch).numpy() for batch in field_inputs(x).split(32)]
    return np.concatenate(predictions) * field_scale


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--data", type=Path, default=None)
    args = parser.parse_args()
    print(json.dumps(train_models(quick=args.quick, data_path=args.data), indent=2))


if __name__ == "__main__":
    main()
