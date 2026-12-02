"""Measure model accuracy, calibration, runtime, and generate project figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import joblib

from .materials import MATERIALS, extinction_efficiency
from .conformal import (
    conformal_interval,
    conformal_quantile,
    interval_coverage,
    interval_mean_width,
)
from .dataset import RESULTS
from .models import (
    field_checkpoint,
    predict_field,
    predict_scalar_ensemble,
    scalar_checkpoint,
)
from .physics import Grid
from .simulator import (
    InjectionConfig,
    _diagnostics,
    global_grid_mean_heating_rate_k_day,
    result_targets,
    simulate,
)

TARGET_NAMES = (
    "Forcing (W/m2)",
    "Absorbed IR power (W/m2)",
    "Lifetime (years)",
    "Effective radius (nm)",
)


def _rmse(true: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((true - predicted) ** 2)))


def evaluate(*, data_path: Path | None = None) -> dict[str, Any]:
    data = np.load(data_path or RESULTS / "dataset.npz")
    x, y, fields, split = data["X"], data["y"], data["fields"], data["split"]
    train = split == "train"
    calibration = split == "calibration"
    test = split == "test"
    ood = split == "ood"
    x_test, y_test = x[test], y[test]
    x_calibration, y_calibration = x[calibration], y[calibration]
    mean, std = predict_scalar_ensemble(x_test, scalar_checkpoint(RESULTS))
    ood_mean, ood_std = predict_scalar_ensemble(x[ood], scalar_checkpoint(RESULTS))
    calibration_mean, _ = predict_scalar_ensemble(
        x_calibration, scalar_checkpoint(RESULTS)
    )
    calibration_scores = np.abs(y_calibration - calibration_mean)
    nominal_coverage = 0.9
    half_width = conformal_quantile(calibration_scores, nominal_coverage)
    test_lower, test_upper = conformal_interval(mean, half_width)
    ood_lower, ood_upper = conformal_interval(ood_mean, half_width)
    test_conformal_coverage = interval_coverage(y_test, test_lower, test_upper)
    ood_conformal_coverage = interval_coverage(y[ood], ood_lower, ood_upper)
    test_interval_width = interval_mean_width(test_lower, test_upper)
    ood_interval_width = interval_mean_width(ood_lower, ood_upper)
    calibration_curve: dict[str, dict[str, list[float]]] = {
        "id": {"nominal": [], "empirical": []},
        "ood": {"nominal": [], "empirical": []},
    }
    for level in np.linspace(0.1, 0.9, 9):
        level_width = conformal_quantile(calibration_scores, float(level))
        id_lower, id_upper = conformal_interval(mean, level_width)
        heldout_lower, heldout_upper = conformal_interval(ood_mean, level_width)
        calibration_curve["id"]["nominal"].append(float(level))
        calibration_curve["id"]["empirical"].append(
            float(np.mean(interval_coverage(y_test, id_lower, id_upper)))
        )
        calibration_curve["ood"]["nominal"].append(float(level))
        calibration_curve["ood"]["empirical"].append(
            float(np.mean(interval_coverage(y[ood], heldout_lower, heldout_upper)))
        )
    gbm = joblib.load(RESULTS / "gradient_boosting.joblib")
    gbm_test = gbm.predict(x_test)
    gbm_ood = gbm.predict(x[ood])
    fno = predict_field(x_test, field_checkpoint(RESULTS, "fno"))
    cnn = predict_field(x_test, field_checkpoint(RESULTS, "cnn"), architecture="cnn")
    true_fields = fields[test]
    target_rmse = np.sqrt(np.mean((mean - y_test) ** 2, axis=0))
    ood_rmse = np.sqrt(np.mean((ood_mean - y[ood]) ** 2, axis=0))
    target_scale = np.maximum(y[train].std(axis=0), 1e-8)
    normalized_id_rmse = np.sqrt(np.mean(((mean - y_test) / target_scale) ** 2, axis=0))
    normalized_ood_rmse = np.sqrt(np.mean(((ood_mean - y[ood]) / target_scale) ** 2, axis=0))
    sample_config = InjectionConfig(
        latitude_deg=0, altitude_km=20, rate_tg_yr=5, radius_nm=100
    )
    silica_reference = simulate(
        InjectionConfig(**{**sample_config.__dict__, "material": "silica"}),
        n_years=3,
    )
    calcite_reference = simulate(
        InjectionConfig(**{**sample_config.__dict__, "material": "calcite"}),
        n_years=3,
    )
    reference_mass_by_altitude = silica_reference["mass_field_kg"].sum(axis=0)
    reference_mean_altitude_km = float(
        np.dot(reference_mass_by_altitude, Grid.create().altitude_km)
        / reference_mass_by_altitude.sum()
    )

    size_values: list[int] = []
    size_errors: list[float] = []
    rng = np.random.default_rng(2025)
    train_indices = np.flatnonzero(train)
    for fraction in (0.25, 0.5, 1.0):
        subset_size = max(8, int(len(train_indices) * fraction))
        selected = rng.choice(train_indices, size=min(subset_size, len(train_indices)), replace=False)
        model = make_pipeline(
            StandardScaler(),
            MultiOutputRegressor(
                HistGradientBoostingRegressor(max_iter=40, max_leaf_nodes=15, random_state=2025)
            ),
        )
        model.fit(x[selected], y[selected])
        size_values.append(len(selected))
        size_errors.append(
            float(np.sqrt(np.mean(((model.predict(x_test) - y_test) / target_scale) ** 2)))
        )
    fno_nrmse = _rmse(true_fields, fno) / max(float(fields[train].std()), 1e-12)
    cnn_nrmse = _rmse(true_fields, cnn) / max(float(fields[train].std()), 1e-12)
    mlp_nrmse = float(np.sqrt(np.mean(((mean - y_test) / target_scale) ** 2)))
    gbm_nrmse = float(np.sqrt(np.mean(((gbm_test - y_test) / target_scale) ** 2)))

    low_rate = simulate(InjectionConfig(rate_tg_yr=10.0), n_years=2)
    high_rate = simulate(InjectionConfig(rate_tg_yr=50.0), n_years=2)
    silica_check = simulate(
        InjectionConfig(rate_tg_yr=3.0, material="silica"), n_years=2
    )
    coarse_check = simulate(InjectionConfig(rate_tg_yr=2.0), n_years=2, grid=Grid.create(18, 10, 8))
    fine_check = simulate(InjectionConfig(rate_tg_yr=2.0), n_years=2, grid=Grid.create(36, 20, 8))
    shared_mass = silica_check["mass_by_size_field_kg"]
    shared_heating: dict[str, tuple[float, ...]] = {}
    for material_name in ("silica", "calcite"):
        material = MATERIALS[material_name]
        shared_heating[material_name] = _diagnostics(
            shared_mass,
            Grid.create(),
            InjectionConfig(material=material_name, rate_tg_yr=3.0),
            material.density_kg_m3,
            extinction_efficiency(Grid.create().radius_m, material),
            1,
        )
    benchmark_path = RESULTS / "benchmark.json"
    benchmark = (
        json.loads(benchmark_path.read_text(encoding="utf-8"))
        if benchmark_path.exists()
        else None
    )

    metrics: dict[str, Any] = {
        "dataset_runs": int(len(x)),
        "split_counts": {
            name: int((split == name).sum())
            for name in ("train", "val", "calibration", "test", "ood")
        },
        "conformal_prediction_intervals": {
            "nominal_coverage": nominal_coverage,
            "calibration_runs": int(calibration.sum()),
            "targets": {
                name: {
                    "half_width": float(half_width[i]),
                    "id_test_coverage": float(test_conformal_coverage[i]),
                    "ood_test_coverage": float(ood_conformal_coverage[i]),
                    "id_mean_interval_width": float(test_interval_width[i]),
                    "ood_mean_interval_width": float(ood_interval_width[i]),
                }
                for i, name in enumerate(
                    ("forcing", "heating", "lifetime", "effective_radius")
                )
            },
            "ood_coverage_below_nominal": bool(
                np.any(ood_conformal_coverage < nominal_coverage)
            ),
        },
        "scalar_targets": {
            name: {
                "id_rmse": float(target_rmse[i]),
                "ood_rmse": float(ood_rmse[i]),
                "id_normalized_rmse": float(normalized_id_rmse[i]),
                "ood_normalized_rmse": float(normalized_ood_rmse[i]),
                "ensemble_sd_coverage_id_diagnostic": float(
                    np.mean(
                        (y_test[:, i] >= mean[:, i] - 1.645 * std[:, i])
                        & (y_test[:, i] <= mean[:, i] + 1.645 * std[:, i])
                    )
                ),
                "ensemble_sd_coverage_ood_diagnostic": float(
                    np.mean(
                        (y[ood, i] >= ood_mean[:, i] - 1.645 * ood_std[:, i])
                        & (y[ood, i] <= ood_mean[:, i] + 1.645 * ood_std[:, i])
                    )
                ),
                "gbm_id_rmse": _rmse(y_test[:, i], gbm_test[:, i]),
                "gbm_ood_rmse": _rmse(y[ood, i], gbm_ood[:, i]),
            }
            for i, name in enumerate(("forcing", "heating", "lifetime", "effective_radius"))
        },
        "field": {
            "fno_rmse_kg_per_cell": _rmse(true_fields, fno),
            "cnn_rmse_kg_per_cell": _rmse(true_fields, cnn),
            "fno_normalized_rmse": fno_nrmse,
            "cnn_normalized_rmse": cnn_nrmse,
            "test_field_total_mass_rmse_kg": _rmse(true_fields.sum(axis=(1, 2)), fno.sum(axis=(1, 2))),
        },
        "model_comparison_normalized_rmse": {
            "FNO field": fno_nrmse,
            "CNN field": cnn_nrmse,
            "MLP scalar": mlp_nrmse,
            "GBM scalar": gbm_nrmse,
        },
        "benchmark": benchmark,
        "accuracy_vs_training_size": {
            "training_runs": size_values,
            "gbm_test_normalized_rmse": size_errors,
        },
        "validation": {
            "mass_balance_relative_error": abs(low_rate["mass_balance_error_kg"]) / low_rate["injected_kg"],
            "tropical_20_km_lifetime_years": low_rate["lifetime_years"],
            "forcing_per_tg_low_rate": low_rate["forcing_per_tg_yr"],
            "forcing_per_tg_high_rate": high_rate["forcing_per_tg_yr"],
            "rate_low_tg_yr": 10.0,
            "rate_high_tg_yr": 50.0,
            "effective_radius_low_rate_nm": float(result_targets(low_rate)[3]),
            "effective_radius_high_rate_nm": float(result_targets(high_rate)[3]),
            "silica_to_calcite_equal_burden_power_ratio": (
                shared_heating["silica"][1] / shared_heating["calcite"][1]
            ),
            "silica_to_calcite_equal_burden_rate_ratio": (
                shared_heating["silica"][3] / shared_heating["calcite"][3]
            ),
            "silica_to_calcite_equal_burden_peak_rate_ratio": (
                shared_heating["silica"][4] / shared_heating["calcite"][4]
            ),
            "silica_to_calcite_equal_burden_global_grid_rate_ratio": (
                global_grid_mean_heating_rate_k_day(
                    shared_heating["silica"][6], Grid.create()
                )
                / global_grid_mean_heating_rate_k_day(
                    shared_heating["calcite"][6], Grid.create()
                )
            ),
            "silica_to_calcite_equal_burden_peak_rate_ratio": (
                shared_heating["silica"][4] / shared_heating["calcite"][4]
            ),
            "reference_scenario_silica_to_calcite_power_ratio": (
                silica_reference["mean_heating_power_w_m2"]
                / calcite_reference["mean_heating_power_w_m2"]
            ),
            "reference_scenario_silica_to_calcite_rate_ratio": (
                silica_reference["mean_heating_rate_k_day"]
                / calcite_reference["mean_heating_rate_k_day"]
            ),
            "reference_scenario_silica_to_calcite_peak_rate_ratio": (
                silica_reference["max_heating_rate_k_day"]
                / calcite_reference["max_heating_rate_k_day"]
            ),
            "reference_scenario_silica_to_calcite_global_grid_rate_ratio": (
                silica_reference["global_mean_heating_rate_k_day"]
                / calcite_reference["global_mean_heating_rate_k_day"]
            ),
            "reference_scenario_silica_to_calcite_peak_rate_ratio": (
                silica_reference["max_heating_rate_k_day"]
                / calcite_reference["max_heating_rate_k_day"]
            ),
            "reference_scenarios": {
                material: {
                    "burden_tg": result["total_burden_kg"] / 1e9,
                    "effective_radius_nm": float(result_targets(result)[3]),
                    "absorbed_ir_power_w_m2": result["mean_heating_power_w_m2"],
                    "heating_rate_k_day": result["mean_heating_rate_k_day"],
                    "global_grid_mean_heating_rate_k_day": result[
                        "global_mean_heating_rate_k_day"
                    ],
                    "peak_heating_rate_k_day": result["max_heating_rate_k_day"],
                    "peak_heating_rate_k_day": result["max_heating_rate_k_day"],
                }
                for material, result in (
                    ("silica", silica_reference),
                    ("calcite", calcite_reference),
                )
            },
            "coarse_fine_forcing_absolute_difference_w_m2": abs(coarse_check["forcing_w_m2"] - fine_check["forcing_w_m2"]),
            "mid_stratosphere_mass_weighted_mean_altitude_km": reference_mean_altitude_km,
            "bottom_boundary_altitude_km": float(Grid.create().altitude_edges_km[0]),
        },
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    calibration_report = {
        "nominal_coverage": nominal_coverage,
        "calibration_runs": int(calibration.sum()),
        "targets": metrics["conformal_prediction_intervals"]["targets"],
        "coverage_curve": calibration_curve,
        "ood_coverage_below_nominal": metrics["conformal_prediction_intervals"][
            "ood_coverage_below_nominal"
        ],
    }
    (RESULTS / "calibration_metrics.json").write_text(
        json.dumps(calibration_report, indent=2), encoding="utf-8"
    )
    (RESULTS / "conformal_calibration.json").write_text(
        json.dumps(
            {
                "nominal_coverage": nominal_coverage,
                "target_names": ["forcing", "heating", "lifetime", "effective_radius"],
                "half_widths": half_width.tolist(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _make_figures(
        x_test,
        y_test,
        mean,
        gbm_test,
        true_fields,
        fno,
        cnn,
        metrics,
        size_values,
        size_errors,
        raw_inputs=data["raw_inputs"][test],
        grid=Grid.create(),
        calibration_curve=calibration_curve,
    )
    return metrics


def _make_figures(
    x_test: np.ndarray,
    y_test: np.ndarray,
    mlp: np.ndarray,
    gbm: np.ndarray,
    fields: np.ndarray,
    fno: np.ndarray,
    cnn: np.ndarray,
    metrics: dict[str, Any],
    sizes: list[int],
    size_errors: list[float],
    *,
    raw_inputs: np.ndarray,
    grid: Grid,
    calibration_curve: dict[str, dict[str, list[float]]],
) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(9, 8))
    for i, axis in enumerate(axes.flat):
        axis.scatter(y_test[:, i], mlp[:, i], s=14, alpha=0.65, label="MLP ensemble")
        axis.scatter(y_test[:, i], gbm[:, i], s=14, alpha=0.5, label="GBM")
        low = min(float(y_test[:, i].min()), float(mlp[:, i].min()), float(gbm[:, i].min()))
        high = max(float(y_test[:, i].max()), float(mlp[:, i].max()), float(gbm[:, i].max()))
        axis.plot([low, high], [low, high], "k--", linewidth=1)
        axis.set(xlabel="True", ylabel="Predicted", title=TARGET_NAMES[i])
        if i == 0:
            axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(RESULTS / "predicted_vs_true.png", dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    field_image = axes[0].pcolormesh(
        grid.latitude_edges_deg,
        grid.altitude_edges_km,
        np.log10(np.maximum(fields[0], 1e-30)).T,
        shading="auto",
        cmap="magma",
    )
    axes[0].scatter(
        float(raw_inputs[0, 0]),
        float(raw_inputs[0, 1]),
        marker="*",
        color="cyan",
        edgecolor="black",
        s=110,
    )
    axes[0].set(
        xlabel="Latitude (degrees)",
        ylabel="Altitude (km)",
        title="True simulator mass field",
        xlim=(-90, 90),
        ylim=(15, 35),
        xticks=np.arange(-90, 91, 30),
    )
    figure.colorbar(field_image, ax=axes[0], label="log10 mass per cell (kg)")
    axes[1].scatter(y_test[:, 0], mlp[:, 0], s=18, alpha=0.65)
    low = min(float(y_test[:, 0].min()), float(mlp[:, 0].min()))
    high = max(float(y_test[:, 0].max()), float(mlp[:, 0].max()))
    axes[1].plot([low, high], [low, high], "k--", linewidth=1)
    axes[1].set(
        xlabel="True forcing (W/m²)",
        ylabel="Predicted forcing (W/m²)",
        title="Surrogate vs simulator",
    )
    figure.tight_layout()
    figure.savefig(RESULTS / "hero.png", dpi=150)
    plt.close(figure)

    error = np.abs(fno[0] - fields[0])
    latitude = float(raw_inputs[0, 0])
    altitude = float(raw_inputs[0, 1])
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for axis, image, title in zip(
        axes,
        (
            np.log10(np.maximum(fields[0], 1e-30)),
            np.log10(np.maximum(fno[0], 1e-30)),
            np.log10(np.maximum(error, 1e-30)),
        ),
        ("True log mass", "FNO log mass", "Log absolute error"),
    ):
        artist = axis.pcolormesh(
            grid.latitude_edges_deg,
            grid.altitude_edges_km,
            image.T,
            shading="auto",
        )
        axis.scatter(latitude, altitude, marker="*", color="cyan", edgecolor="black", s=100)
        axis.set(
            title=title,
            xlabel="Latitude (degrees)",
            ylabel="Altitude (km)",
            xlim=(-90, 90),
            ylim=(15, 35),
            xticks=np.arange(-90, 91, 30),
            yticks=np.arange(15, 36, 5),
        )
        figure.colorbar(
            artist,
            ax=axis,
            shrink=0.75,
            label=(
                "log10 mass per cell (kg)"
                if title != "Log absolute error"
                else "log10 absolute error (kg)"
            ),
        )
    figure.tight_layout()
    figure.savefig(RESULTS / "field_error_maps.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(5, 4))
    nominal = calibration_curve["id"]["nominal"]
    axis.plot(nominal, calibration_curve["id"]["empirical"], "o-", label="ID conformal")
    axis.plot(nominal, calibration_curve["ood"]["empirical"], "s-", label="OOD conformal")
    axis.plot([0, 1], [0, 1], "k--", label="ideal")
    axis.set(xlabel="Nominal interval coverage", ylabel="Observed coverage", title="Split-conformal calibration")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(RESULTS / "calibration.png", dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    axes[0].plot(sizes, size_errors, "o-")
    axes[0].set(xlabel="Training runs", ylabel="Standardized scalar RMSE", title="GBM accuracy vs data size")
    names = list(metrics["model_comparison_normalized_rmse"])
    values = list(metrics["model_comparison_normalized_rmse"].values())
    axes[1].bar(names, values)
    axes[1].set(title="Field/scalar baseline errors", ylabel="Normalized RMSE")
    axes[1].tick_params(axis="x", labelrotation=25)
    figure.tight_layout()
    figure.savefig(RESULTS / "model_comparison.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(6, 4))
    id_errors = [metrics["scalar_targets"][name]["id_normalized_rmse"] for name in ("forcing", "heating", "lifetime", "effective_radius")]
    ood_errors = [metrics["scalar_targets"][name]["ood_normalized_rmse"] for name in ("forcing", "heating", "lifetime", "effective_radius")]
    indices = np.arange(4)
    axis.bar(indices - 0.18, id_errors, width=0.36, label="ID")
    axis.bar(indices + 0.18, ood_errors, width=0.36, label="OOD")
    axis.set_xticks(indices, ("forcing", "heating", "lifetime", "radius"))
    axis.set(ylabel="Normalized RMSE (scaled by ID train target SD)", title="In-distribution vs held-out error")
    axis.legend()
    figure.tight_layout()
    figure.savefig(RESULTS / "id_vs_ood.png", dpi=150)
    plt.close(figure)

    validation = metrics["validation"]
    figure, axes = plt.subplots(1, 4, figsize=(12, 3.4))
    axes[0].bar(
        (f"{validation['rate_low_tg_yr']:.0f} Tg/yr", f"{validation['rate_high_tg_yr']:.0f} Tg/yr"),
        (abs(validation["forcing_per_tg_low_rate"]), abs(validation["forcing_per_tg_high_rate"])),
    )
    axes[0].set(title="Cooling per Tg/year", ylabel="Absolute forcing per Tg (W/m2)")
    axes[1].bar(
        ("silica/calcite",),
        (validation["silica_to_calcite_equal_burden_power_ratio"],),
    )
    axes[1].set(title="Equal-burden heating contrast", ylabel="IR power ratio")
    axes[2].bar(("coarse/fine",), (validation["coarse_fine_forcing_absolute_difference_w_m2"],))
    axes[2].set(title="Grid refinement", ylabel="|forcing difference| (W/m2)")
    axes[3].bar(("relative mass error",), (validation["mass_balance_relative_error"],))
    axes[3].set(title="Mass budget", ylabel="Relative residual")
    figure.tight_layout()
    figure.savefig(RESULTS / "validation.png", dpi=150)
    plt.close(figure)

    opt_path = RESULTS / "optimization.json"
    if opt_path.exists():
        optimization = json.loads(opt_path.read_text(encoding="utf-8"))
        figure, axis = plt.subplots(figsize=(6, 4))
        for material, color in (("silica", "tab:blue"), ("calcite", "tab:orange")):
            candidates = optimization["materials"][material]["top_candidates"]
            axis.scatter(
                [item["verified_mean_heating_power_w_m2"] for item in candidates],
                [item["verified_cooling_per_tg"] for item in candidates],
                color=color,
                label=f"{material} verified",
            )
            axis.scatter(
                [item["predicted_mean_heating_power_w_m2"] for item in candidates],
                [item["predicted_cooling_per_tg"] for item in candidates],
                facecolors="none",
                edgecolors=color,
                label=f"{material} predicted",
            )
        axis.axvline(optimization["heating_limit_w_m2"], color="black", linestyle="--")
        axis.set(xlabel="Layer-mean absorbed IR power (W/m2)", ylabel="Cooling per Tg/year (W/m2)", title="Predicted and verified Pareto proposals")
        axis.legend(fontsize=8)
        figure.tight_layout()
        figure.savefig(RESULTS / "pareto_verified.png", dpi=150)
        plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=None)
    args = parser.parse_args()
    print(json.dumps(evaluate(data_path=args.data), indent=2))


if __name__ == "__main__":
    main()
