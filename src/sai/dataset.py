"""Reproducible Latin-hypercube sampling and parallel simulator runs."""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from scipy.stats import qmc

from .physics import Grid
from .simulator import InjectionConfig, result_targets, simulate

SEED = 2025
ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"


def encode_config(config: InjectionConfig) -> np.ndarray:
    """Scale six design variables and encode month continuously."""
    phase = 2.0 * np.pi * (config.start_month - 1) / 12.0
    return np.asarray(
        [
            config.latitude_deg / 60.0,
            (config.altitude_km - 23.0) / 7.0,
            np.log(config.rate_tg_yr) / np.log(50.0),
            1.0 if config.material == "silica" else -1.0,
            (config.radius_nm - 175.0) / 125.0,
            np.sin(phase),
            np.cos(phase),
        ],
        dtype=np.float32,
    )


def is_out_of_distribution(config: InjectionConfig) -> bool:
    """Match the held-out high-rate and high-latitude evaluation bands."""
    return config.rate_tg_yr >= 42.0 or abs(config.latitude_deg) >= 50.0


def sample_configs(count: int, seed: int = SEED) -> list[InjectionConfig]:
    unit = qmc.LatinHypercube(d=6, seed=seed).random(count)
    configs: list[InjectionConfig] = []
    for row in unit:
        configs.append(
            InjectionConfig(
                latitude_deg=float(-60.0 + 120.0 * row[0]),
                altitude_km=float(16.0 + 14.0 * row[1]),
                rate_tg_yr=float(np.exp(np.log(1.0) + row[2] * np.log(50.0))),
                material="silica" if row[3] < 0.5 else "calcite",
                radius_nm=float(50.0 + 250.0 * row[4]),
                start_month=min(int(row[5] * 12.0) + 1, 12),
            )
        )
    return configs


def _run_one(task: tuple[dict[str, Any], int]) -> tuple[np.ndarray, np.ndarray]:
    config_data, n_years = task
    config = InjectionConfig(**config_data)
    result = simulate(config, n_years=n_years)
    return result_targets(result), result["mass_field_kg"].astype(np.float32)


def generate_dataset(
    count: int = 5000,
    *,
    quick: bool = False,
    workers: int | None = None,
    output: Path | None = None,
) -> Path:
    """Generate an ID train/validation/test set and a held-out OOD set."""
    started = time.perf_counter()
    RESULTS.mkdir(parents=True, exist_ok=True)
    output = output or RESULTS / "dataset.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    configs = sample_configs(count)
    n_years = 2 if quick else 3
    max_workers = workers or min(4, os.cpu_count() or 1)
    tasks = [(config.__dict__, n_years) for config in configs]
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        outputs = list(pool.map(_run_one, tasks, chunksize=max(1, count // (max_workers * 8))))
    targets = np.stack([item[0] for item in outputs]).astype(np.float32)
    fields = np.stack([item[1] for item in outputs]).astype(np.float32)
    x = np.stack([encode_config(config) for config in configs])
    raw = np.asarray(
        [
            [
                config.latitude_deg,
                config.altitude_km,
                config.rate_tg_yr,
                0.0 if config.material == "silica" else 1.0,
                config.radius_nm,
                config.start_month,
            ]
            for config in configs
        ],
        dtype=np.float32,
    )
    ood = np.asarray([is_out_of_distribution(config) for config in configs])
    labels = np.full(count, "ood", dtype="<U11")
    in_distribution = np.flatnonzero(~ood)
    rng = np.random.default_rng(SEED)
    rng.shuffle(in_distribution)
    n_train = int(0.7 * len(in_distribution))
    n_val = int(0.1 * len(in_distribution))
    n_calibration = int(0.1 * len(in_distribution))
    train_end = n_train
    validation_end = train_end + n_val
    calibration_end = validation_end + n_calibration
    labels[in_distribution[:train_end]] = "train"
    labels[in_distribution[train_end:validation_end]] = "val"
    labels[in_distribution[validation_end:calibration_end]] = "calibration"
    labels[in_distribution[calibration_end:]] = "test"
    np.savez_compressed(
        output,
        X=x,
        raw_inputs=raw,
        y=targets,
        fields=fields,
        split=labels,
        seed=np.asarray(SEED),
        n_years=np.asarray(n_years),
    )
    summary = {
        "runs": count,
        "splits": {
            key: int((labels == key).sum())
            for key in ("train", "val", "calibration", "test", "ood")
        },
        "workers": max_workers,
        "seed": SEED,
        "n_years": n_years,
        "quick_mode": quick,
        "elapsed_seconds": time.perf_counter() - started,
    }
    (output.parent / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Generate the 500-run demo dataset.")
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    count = args.count or (500 if args.quick else 5000)
    path = generate_dataset(count, quick=args.quick, workers=args.workers)
    print(f"Generated {count} runs: {path}")


if __name__ == "__main__":
    main()
