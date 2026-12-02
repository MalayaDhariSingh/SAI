"""Interactive Streamlit demo for the trained aerosol surrogate."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sai.dataset import (
    RESULTS,
    SEED,
    encode_config,
    is_out_of_distribution,
    sample_configs,
)
from sai.materials import MATERIALS
from sai.models import (
    FieldSurrogate,
    ScalarEnsemble,
    field_checkpoint,
    load_field_surrogate,
    load_scalar_ensemble,
    predict_field_with_model,
    predict_scalar_ensemble_with_models,
    scalar_checkpoint,
)
from sai.physics import Grid
from sai.simulator import (
    InjectionConfig,
    heating_rate_k_day,
    global_grid_mean_heating_rate_k_day,
    local_heating_rate_k_day,
    result_targets,
    simulate,
)

torch.set_num_threads(1)

st.set_page_config(page_title="SAI Surrogate Explorer", layout="wide")


@st.cache_resource
def _cached_scalar_ensemble(
    path: str, modified_ns: int, file_size: int
) -> ScalarEnsemble:
    del modified_ns, file_size
    return load_scalar_ensemble(Path(path))


@st.cache_resource
def _cached_field_surrogate(
    path: str, architecture: str, modified_ns: int, file_size: int
) -> FieldSurrogate:
    del modified_ns, file_size
    return load_field_surrogate(Path(path), architecture)

st.title("Stratospheric aerosol injection: surrogate explorer")
st.caption(
    "Educational demonstration only — this simplified simulator is not calibrated "
    "for climate intervention decisions."
)

with st.sidebar:
    latitude = st.slider("Injection latitude (°)", -60, 60, 0)
    altitude = st.slider("Injection altitude (km)", 16.0, 30.0, 20.0, 0.5)
    rate = st.slider("Injection rate (Tg/year)", 1.0, 50.0, 5.0, 1.0)
    radius = st.slider("Injected particle radius (nm)", 50.0, 300.0, 100.0, 5.0)
    month = st.selectbox("Start month", list(range(1, 13)), index=0)
    material_name = st.selectbox("Material", ("silica", "calcite"))

config = InjectionConfig(
    latitude_deg=float(latitude),
    altitude_km=float(altitude),
    rate_tg_yr=float(rate),
    material=material_name,
    radius_nm=float(radius),
    start_month=int(month),
)
current_settings = config.__dict__.copy()
if st.session_state.get("_current_settings") != current_settings:
    for key in ("true_result", "simulator_seconds", "true_config", "sweep_prediction"):
        st.session_state.pop(key, None)
    st.session_state["_current_settings"] = current_settings

ood_reasons = []
if is_out_of_distribution(config):
    if abs(config.latitude_deg) >= 50.0:
        ood_reasons.append("latitude is in the held-out |latitude| >= 50° band")
    if config.rate_tg_yr >= 42.0:
        ood_reasons.append("rate is in the held-out >=42 Tg/year band")
if not 16.0 <= config.altitude_km <= 30.0:
    ood_reasons.append("altitude outside [16, 30] km")
if config.rate_tg_yr >= 42.0:
    ood_reasons.append("rate is in the held-out >=42 Tg/year band")
if not 50.0 <= config.radius_nm <= 300.0:
    ood_reasons.append("radius outside [50, 300] nm")
if config.material not in ("silica", "calcite"):
    ood_reasons.append("material not represented in training")
if not 1 <= config.start_month <= 12:
    ood_reasons.append("month outside [1, 12]")
if ood_reasons:
    st.warning(
        "Input is outside the training domain ("
        + "; ".join(ood_reasons)
        + "). Predictions may be unreliable."
    )

with st.expander("About this demo"):
    st.write(
        "This project demonstrates a neural surrogate for a simplified "
        "latitude–altitude stratospheric aerosol simulator. It is an educational "
        "method prototype, not a calibrated climate model or deployment tool."
    )
    st.markdown(
        "[GitHub repository (URL placeholder)]"
        "(https://github.com/your-org/sai-surrogate) · "
        "[README (URL placeholder)]"
        "(https://github.com/your-org/sai-surrogate/blob/main/README.md)"
    )

calibration_path = RESULTS / "conformal_calibration.json"
benchmark_path = RESULTS / "benchmark.json"
scalar_path = scalar_checkpoint(RESULTS)
fno_path = field_checkpoint(RESULTS, "fno")
missing = [
    path
    for path in (
        scalar_path,
        fno_path,
        calibration_path,
        benchmark_path,
    )
    if not path.exists()
]
if missing:
    st.error(
        f"Model or calibration files are missing: {', '.join(str(path) for path in missing)}. "
        "Run `make all` first."
    )
    st.stop()

x = encode_config(config)[None, :]
calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
half_widths = np.asarray(calibration["half_widths"], dtype=np.float64)
benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
scalar_ensemble = _cached_scalar_ensemble(
    str(scalar_path),
    scalar_path.stat().st_mtime_ns,
    scalar_path.stat().st_size,
)
field_surrogate = _cached_field_surrogate(
    str(fno_path),
    "fno",
    fno_path.stat().st_mtime_ns,
    fno_path.stat().st_size,
)
prediction, uncertainty = predict_scalar_ensemble_with_models(x, scalar_ensemble)
field = predict_field_with_model(x, field_surrogate)[0]
grid = Grid.create()
surrogate_ms = benchmark["surrogate"]["single_query_mean_ms"]
labels = (
    "Forcing (W/m²)",
    "Layer absorbed IR power (W/m²)",
    "Lifetime (years)",
    "Effective radius (nm)",
)
columns = st.columns(4)
for index, column in enumerate(columns):
    column.metric(
        labels[index],
        f"{prediction[0, index]:.4g}",
        help=f"Deep-ensemble standard deviation: {uncertainty[0, index]:.3g}",
    )
    lower = prediction[0, index] - half_widths[index]
    upper = prediction[0, index] + half_widths[index]
    column.caption(
        f"90% prediction interval: {prediction[0, index]:.3g} ± "
        f"{half_widths[index]:.3g} [{lower:.3g}, {upper:.3g}]",
        help=(
            "Conformal intervals provide marginal coverage over the full input "
            "range; for an individual query, the actual error may be much smaller "
            "than this interval's half-width."
        ),
    )
    column.caption(f"Ensemble SD diagnostic: {uncertainty[0, index]:.3g}")
    if index == 1:
        column.caption(
            "Lower-stratosphere layer-mean heating rate: "
            f"{heating_rate_k_day(float(prediction[0, index]), grid=grid):.3g} K/day"
        )
        predicted_local_rates = local_heating_rate_k_day(
            field,
            grid,
            MATERIALS[config.material].ir_mass_absorption_m2_kg,
        )
        column.caption(
            "Global 15–35 km grid-mean heating rate: "
            f"{global_grid_mean_heating_rate_k_day(predicted_local_rates, grid):.3g} K/day"
        )
        column.caption(
            "Peak predicted cell heating rate: "
            f"{float(predicted_local_rates.max()):.3g} K/day"
        )

figure, axis = plt.subplots(figsize=(8, 4))
image = axis.pcolormesh(
    grid.latitude_edges_deg,
    grid.altitude_edges_km,
    np.log10(np.maximum(field, 1e-30)).T,
    shading="auto",
    cmap="magma",
)
axis.scatter(
    config.latitude_deg,
    config.altitude_km,
    marker="*",
    color="cyan",
    edgecolor="black",
    s=140,
    label="Injection",
)
axis.set(
    xlabel="Latitude (degrees)",
    ylabel="Altitude (km)",
    title="Predicted aerosol mass field",
    xlim=(-90, 90),
    ylim=(15, 35),
    xticks=np.arange(-90, 91, 30),
    yticks=np.arange(15, 36, 5),
)
axis.legend()
figure.colorbar(image, ax=axis, label="log10 mass per cell (kg)")
st.pyplot(figure)
plt.close(figure)

single_speed = benchmark["speedups"]["single_query"]
simulator_single = benchmark["simulator"]["sequential_mean_seconds_per_scenario"]
surrogate_sweep = benchmark["surrogate"]["sweep_10000_measured_seconds"]
simulator_sweep = benchmark["simulator"]["sweep_10000_extrapolated_seconds"]
worker_runs = benchmark["simulator"]["multiprocessing_scenario_runs"]
worker_count = benchmark["simulator"]["multiprocessing_workers"]
st.write(
    f"Single query: surrogate {surrogate_ms:.2f} ms vs simulator "
    f"{simulator_single:.3f} s ({single_speed:.1f}x)."
)
st.write(
    f"Large sweep (10,000 scalar scenarios): surrogate {surrogate_sweep:.3f} s vs "
    f"simulator {simulator_sweep:.1f} s ({benchmark['speedups']['sweep_10000_extrapolated']:.1f}x, "
    f"extrapolated from {worker_runs} runs using {worker_count} workers)."
)
amortization = benchmark["amortization"]
break_even = amortization["break_even_query_count"]
break_even_text = (
    f"{break_even:,} queries"
    if break_even is not None
    else "no break-even at measured per-query costs"
)
st.write(
    f"One-time {amortization['profile']} dataset + training cost: "
    f"{amortization['one_time_dataset_plus_training_seconds']:.1f} s; "
    f"break-even after {break_even_text}."
)

if st.button("Predict 10,000 random scenarios"):
    random_configs = sample_configs(10_000, seed=SEED + 500)
    random_x = np.stack([encode_config(item) for item in random_configs])
    prediction_start = time.perf_counter()
    sweep_predictions, _ = predict_scalar_ensemble_with_models(
        random_x, scalar_ensemble
    )
    sweep_seconds = time.perf_counter() - prediction_start
    st.session_state["sweep_prediction"] = {
        "seconds": sweep_seconds,
        "count": len(sweep_predictions),
        "mean_forcing_w_m2": float(sweep_predictions[:, 0].mean()),
        "mean_heating_power_w_m2": float(sweep_predictions[:, 1].mean()),
    }

sweep_prediction = st.session_state.get("sweep_prediction")
if sweep_prediction:
    st.success(
        f"Predicted {sweep_prediction['count']:,} scenarios in "
        f"{sweep_prediction['seconds']:.3f} s "
        f"({sweep_prediction['count'] / sweep_prediction['seconds']:,.0f} scenarios/s). "
        f"Mean forcing: {sweep_prediction['mean_forcing_w_m2']:.4g} W/m²; "
        f"mean absorbed IR power: {sweep_prediction['mean_heating_power_w_m2']:.4g} W/m²."
    )

if st.button("Run true simulator for these settings"):
    with st.spinner("Running the reference simulator..."):
        simulator_start = time.perf_counter()
        st.session_state["true_result"] = simulate(config, n_years=3)
        st.session_state["simulator_seconds"] = time.perf_counter() - simulator_start
        st.session_state["true_config"] = config.__dict__.copy()

same_settings_were_simulated = st.session_state.get("true_config") == config.__dict__
if same_settings_were_simulated and "simulator_seconds" in st.session_state:
    simulator_seconds = float(st.session_state["simulator_seconds"])
    speedup = simulator_seconds / max(surrogate_ms / 1000.0, 1e-12)
    st.write(
        f"Surrogate: {surrogate_ms:.2f} ms | Simulator: {simulator_seconds:.3f} s "
        f"| Speedup: {speedup:.1f}x"
    )
else:
    st.write(
        f"Surrogate: {surrogate_ms:.2f} ms | Simulator: click the button to measure "
        "| Speedup: pending"
    )

if same_settings_were_simulated and "true_result" in st.session_state:
    result = st.session_state["true_result"]
    st.subheader("True-simulator comparison")
    true_values = result_targets(result)
    true_columns = st.columns(4)
    for index, column in enumerate(true_columns):
        difference = true_values[index] - prediction[0, index]
        column.metric(
            labels[index],
            f"{true_values[index]:.4g}",
            f"true − surrogate {difference:+.4g}",
        )
        lower = prediction[0, index] - half_widths[index]
        upper = prediction[0, index] + half_widths[index]
        inside_interval = lower <= true_values[index] <= upper
        column.caption(
            f"{'✓ Inside' if inside_interval else '✗ Outside'} 90% prediction interval "
            f"[{lower:.4g}, {upper:.4g}]"
        )
    st.caption(
        f"True global 15–35 km grid-mean heating rate: "
        f"{result['global_mean_heating_rate_k_day']:.4g} K/day; "
        f"lower-layer 15–25 km mean: {result['mean_heating_rate_k_day']:.4g} K/day."
    )
    predicted_peak_rate = float(predicted_local_rates.max())
    st.caption(
        f"Peak grid-cell heating rate: true "
        f"{result['max_heating_rate_k_day']:.4g} K/day; predicted "
        f"{predicted_peak_rate:.4g} K/day; true − surrogate "
        f"{result['max_heating_rate_k_day'] - predicted_peak_rate:+.4g} K/day."
    )
    st.write(
        f"Absolute forcing disagreement: "
        f"{abs(result['forcing_w_m2'] - prediction[0, 0]):.4g} W/m²"
    )
