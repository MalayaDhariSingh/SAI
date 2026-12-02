"""Surrogate-guided constrained Bayesian search with simulator verification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm, qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern

from .dataset import RESULTS, SEED, encode_config
from .models import predict_scalar_ensemble, scalar_checkpoint
from .simulator import InjectionConfig, result_targets, simulate

# Illustrative screening cap for area-mean absorbed IR power in the 15-25 km
# layer. It is not a calibrated safety threshold; it sits below the measured
# silica 5 Tg/year reference case while above its calcite counterpart.
HEATING_LIMIT_W_M2 = 2e-3


def _candidate_pool(material: str, count: int, seed: int) -> list[InjectionConfig]:
    unit = qmc.LatinHypercube(d=5, seed=seed).random(count)
    return [
        InjectionConfig(
            latitude_deg=float(-60.0 + 120.0 * row[0]),
            altitude_km=float(16.0 + 14.0 * row[1]),
            rate_tg_yr=float(np.exp(row[2] * np.log(50.0))),
            material=material,
            radius_nm=float(50.0 + 250.0 * row[3]),
            start_month=min(int(row[4] * 12.0) + 1, 12),
        )
        for row in unit
    ]


def _expected_improvement(mean: np.ndarray, std: np.ndarray, best: float) -> np.ndarray:
    safe_std = np.maximum(std, 1e-10)
    z = (mean - best - 1e-4) / safe_std
    return (mean - best - 1e-4) * norm.cdf(z) + safe_std * norm.pdf(z)


def run_optimization(*, quick: bool = False) -> dict[str, object]:
    checkpoint = scalar_checkpoint(RESULTS)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Missing trained scalar checkpoint: {checkpoint}")
    candidate_count = 128 if quick else 512
    initial_count = 12 if quick else 24
    iterations = 16 if quick else 48
    try:
        from botorch.acquisition.analytic import ExpectedImprovement
        from botorch.fit import fit_gpytorch_mll
        from botorch.models import SingleTaskGP
        from gpytorch.mlls import ExactMarginalLogLikelihood

        import torch

        backend = "BoTorch Gaussian-process expected improvement"
    except ImportError:
        ExpectedImprovement = fit_gpytorch_mll = SingleTaskGP = ExactMarginalLogLikelihood = torch = None
        try:
            import optuna

            optuna.logging.set_verbosity(optuna.logging.WARNING)
            backend = "Optuna TPE candidate-pool search"
        except ImportError:
            optuna = None
            backend = "scikit-learn Gaussian-process expected improvement fallback"
    reports: dict[str, object] = {
        "heating_limit_w_m2": HEATING_LIMIT_W_M2,
        "method": backend,
        "materials": {},
        "predicted_pareto_front": [],
    }
    pareto: list[dict[str, object]] = []
    for material_index, material in enumerate(("silica", "calcite")):
        configs = _candidate_pool(material, candidate_count, SEED + material_index)
        x = np.stack([encode_config(config) for config in configs])
        predicted, uncertainty = predict_scalar_ensemble(x, checkpoint)
        cooling_per_tg = -predicted[:, 0] / np.asarray([c.rate_tg_yr for c in configs])
        heating = predicted[:, 1]
        feasible = heating <= HEATING_LIMIT_W_M2
        constraint_feasible = feasible.copy()
        feasible_fraction = float(feasible.mean())
        if not feasible.any():
            feasible = np.ones_like(feasible, dtype=bool)
        design = x[:, [0, 1, 2, 4, 5, 6]]
        selected = list(np.flatnonzero(feasible)[:initial_count])
        if len(selected) < initial_count:
            selected.extend(i for i in range(candidate_count) if i not in selected)
            selected = selected[:initial_count]
        kernel = ConstantKernel(1.0) * Matern(length_scale=np.ones(design.shape[1]), nu=2.5)
        gp = GaussianProcessRegressor(kernel=kernel, alpha=1e-5, normalize_y=True, optimizer=None, random_state=SEED)
        if backend.startswith("Optuna"):
            study = optuna.create_study(
                direction="maximize",
                sampler=optuna.samplers.TPESampler(seed=SEED + material_index),
            )
        for _ in range(iterations):
            remaining = [i for i in np.flatnonzero(feasible) if i not in selected]
            if not remaining:
                break
            best = float(np.max(cooling_per_tg[np.asarray(selected)[feasible[np.asarray(selected)]]]))
            if backend.startswith("BoTorch"):
                train_x = torch.as_tensor(design[selected], dtype=torch.double)
                train_y = torch.as_tensor(cooling_per_tg[selected, None], dtype=torch.double)
                model = SingleTaskGP(train_x, train_y)
                marginal = ExactMarginalLogLikelihood(model.likelihood, model)
                fit_gpytorch_mll(marginal)
                acquisition = ExpectedImprovement(model, best_f=best)
                values = acquisition(
                    torch.as_tensor(design[remaining], dtype=torch.double).unsqueeze(1)
                ).detach().cpu().numpy()
                next_index = int(remaining[int(np.argmax(values))])
            elif backend.startswith("Optuna"):
                def objective(trial: Any) -> float:
                    index = trial.suggest_int("candidate", 0, candidate_count - 1)
                    if index not in remaining:
                        return -1e6
                    return float(cooling_per_tg[index])

                study.optimize(
                    objective,
                    n_trials=1,
                )
                next_index = int(study.best_params["candidate"])
                if next_index not in remaining:
                    next_index = int(remaining[np.argmax(cooling_per_tg[remaining])])
            else:
                gp.fit(design[selected], cooling_per_tg[selected])
                mean, std = gp.predict(design, return_std=True)
                acquisition = _expected_improvement(mean, std, best)
                acquisition[~feasible] = -np.inf
                acquisition[selected] = -np.inf
                next_index = int(np.argmax(acquisition))
            selected.append(next_index)
        pareto_mask = feasible.copy()
        for i in range(candidate_count):
            dominated = (
                (heating <= heating[i])
                & (cooling_per_tg >= cooling_per_tg[i])
                & ((heating < heating[i]) | (cooling_per_tg > cooling_per_tg[i]))
            )
            pareto_mask[i] = feasible[i] and not bool(dominated.any())
        for index in np.flatnonzero(pareto_mask):
            reports["predicted_pareto_front"].append(
                {
                    "material": material,
                    "config": configs[int(index)].__dict__,
                    "predicted_cooling_per_tg": float(cooling_per_tg[index]),
                    "predicted_heating": float(heating[index]),
                }
            )
        feasible_indices = np.flatnonzero(constraint_feasible)
        if len(feasible_indices):
            order = feasible_indices[np.argsort(cooling_per_tg[feasible_indices])[::-1]][:5]
        else:
            order = np.argsort(heating)[:5]
        candidates: list[dict[str, object]] = []
        for index in order:
            config = configs[int(index)]
            verified = simulate(config, n_years=3)
            true_targets = result_targets(verified)
            record = {
                "config": config.__dict__,
                "predicted_forcing_w_m2": float(predicted[index, 0]),
                "predicted_forcing_std_w_m2": float(uncertainty[index, 0]),
                "predicted_mean_heating_power_w_m2": float(predicted[index, 1]),
                "predicted_lifetime_years": float(predicted[index, 2]),
                "predicted_cooling_per_tg": float(cooling_per_tg[index]),
                "predicted_constraint_satisfied": bool(constraint_feasible[index]),
                "verified_forcing_w_m2": float(true_targets[0]),
                "verified_mean_heating_power_w_m2": float(true_targets[1]),
                "verified_lifetime_years": float(true_targets[2]),
                "verified_cooling_per_tg": float(-true_targets[0] / config.rate_tg_yr),
                "forcing_absolute_disagreement_w_m2": float(abs(true_targets[0] - predicted[index, 0])),
            }
            candidates.append(record)
            pareto.append(
                {
                    "material": material,
                    "candidate_index": int(index),
                    "predicted_cooling_per_tg": float(cooling_per_tg[index]),
                    "predicted_heating": float(heating[index]),
                    "verified_cooling_per_tg": float(-true_targets[0] / config.rate_tg_yr),
                    "verified_heating": float(true_targets[1]),
                    "verified": True,
                }
            )
        reports["materials"][material] = {
            "candidate_pool_size": candidate_count,
            "bayesian_evaluations": len(selected),
            "feasible_pool_fraction": feasible_fraction,
            "has_feasible_candidates": bool(constraint_feasible.any()),
            "top_candidates": candidates,
        }
    reports["pareto_points"] = pareto
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "optimization.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    figure, axis = plt.subplots(figsize=(6, 4))
    for material in ("silica", "calcite"):
        front = [
            item for item in reports["predicted_pareto_front"] if item["material"] == material
        ]
        axis.scatter(
            [item["predicted_heating"] for item in front],
            [item["predicted_cooling_per_tg"] for item in front],
            label=f"{material} predicted Pareto",
            marker="o",
            facecolors="none",
        )
        points = reports["materials"][material]["top_candidates"]
        axis.scatter(
            [p["verified_mean_heating_power_w_m2"] for p in points],
            [p["verified_cooling_per_tg"] for p in points],
            label=f"{material} verified",
            marker="x",
        )
        axis.scatter(
            [p["predicted_mean_heating_power_w_m2"] for p in points],
            [p["predicted_cooling_per_tg"] for p in points],
            label=f"{material} top predictions",
            marker=".",
        )
    axis.axvline(HEATING_LIMIT_W_M2, color="black", linestyle="--", label="heating limit")
    axis.set(xlabel="Layer-mean absorbed IR power (W/m2)", ylabel="Cooling per Tg/year (W/m2)", title="Surrogate proposals and true-simulator checks")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(RESULTS / "pareto_verified.png", dpi=150)
    plt.close(figure)
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run_optimization(quick=args.quick), indent=2))


if __name__ == "__main__":
    main()
