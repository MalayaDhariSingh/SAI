"""Measure scalar-surrogate latency/throughput and simulator sweep cost."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

from .dataset import RESULTS, SEED, encode_config, sample_configs
from .simulator import InjectionConfig, simulate

SWEEP_SIZE = 10_000
SCENARIO_YEARS = 3


def _simulate_payload(payload: dict[str, Any]) -> float:
    config = InjectionConfig(**payload)
    return float(simulate(config, n_years=SCENARIO_YEARS)["forcing_w_m2"])


def _mean_elapsed(function: Any, repeats: int) -> float:
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        samples.append(time.perf_counter() - start)
    return float(np.mean(samples))


def break_even_query_count(
    one_time_cost_seconds: float,
    surrogate_seconds_per_query: float,
    simulator_seconds_per_query: float,
) -> int | None:
    """Return the first integer query count with lower total surrogate cost."""
    if one_time_cost_seconds < 0.0:
        raise ValueError("one_time_cost_seconds cannot be negative")
    savings_per_query = simulator_seconds_per_query - surrogate_seconds_per_query
    if savings_per_query <= 0.0:
        return None
    return math.floor(one_time_cost_seconds / savings_per_query) + 1


def run_benchmark(
    *,
    simulator_runs: int = 20,
    batch_repeats: int = 5,
    single_repeats: int = 100,
    workers: int | None = None,
    results_dir: Path = RESULTS,
) -> dict[str, Any]:
    if simulator_runs < 20:
        raise ValueError("simulator_runs must be at least 20")
    if batch_repeats < 1 or single_repeats < 1:
        raise ValueError("repeat counts must be positive")

    import torch

    from .models import (
        field_checkpoint,
        load_field_surrogate,
        load_scalar_ensemble,
        predict_field_with_model,
        predict_scalar_ensemble_with_models,
        scalar_checkpoint,
    )

    torch.set_num_threads(1)
    ensemble = load_scalar_ensemble(scalar_checkpoint(results_dir))
    field_surrogate = load_field_surrogate(
        field_checkpoint(results_dir, "fno"), "fno"
    )
    batch_sizes = (1, 100, 1_000, SWEEP_SIZE)
    random_configs = sample_configs(SWEEP_SIZE, seed=SEED + 100)
    encoded = np.stack([encode_config(config) for config in random_configs])
    single_input = encoded[:1]
    predict_scalar_ensemble_with_models(single_input, ensemble)
    predict_field_with_model(single_input, field_surrogate)
    single_query_seconds = _mean_elapsed(
        lambda: (
            predict_scalar_ensemble_with_models(single_input, ensemble),
            predict_field_with_model(single_input, field_surrogate),
        ),
        single_repeats,
    )
    batch_timings: dict[int, float] = {}
    batch_throughput: dict[int, float] = {}

    for batch_size in batch_sizes:
        batch = encoded[:batch_size]
        predict_scalar_ensemble_with_models(batch, ensemble)
        repeats = single_repeats if batch_size == 1 else batch_repeats
        elapsed = _mean_elapsed(
            lambda batch=batch: predict_scalar_ensemble_with_models(batch, ensemble),
            repeats,
        )
        batch_timings[batch_size] = elapsed
        batch_throughput[batch_size] = batch_size / elapsed

    single_scenario = sample_configs(1, seed=SEED + 101)[0]
    _simulate_payload(single_scenario.__dict__)
    simulator_configs = sample_configs(simulator_runs, seed=SEED + 102)
    serial_times: list[float] = []
    for config in simulator_configs:
        start = time.perf_counter()
        _simulate_payload(config.__dict__)
        serial_times.append(time.perf_counter() - start)
    serial_seconds_per_scenario = float(np.mean(serial_times))

    worker_count = workers or min(2, os.cpu_count() or 1)
    worker_count = min(worker_count, simulator_runs)
    with ProcessPoolExecutor(max_workers=worker_count) as pool:
        list(pool.map(_simulate_payload, [single_scenario.__dict__]))
        start = time.perf_counter()
        list(pool.map(_simulate_payload, [item.__dict__ for item in simulator_configs]))
        parallel_wall_seconds = time.perf_counter() - start
    multiprocessing_seconds_per_scenario = parallel_wall_seconds / simulator_runs

    simulator_sweep_extrapolated = multiprocessing_seconds_per_scenario * SWEEP_SIZE
    surrogate_sweep_seconds = batch_timings[SWEEP_SIZE]
    dataset_summary_path = results_dir / "dataset_summary.json"
    training_metrics_path = results_dir / "training_metrics.json"
    if not dataset_summary_path.exists() or not training_metrics_path.exists():
        raise FileNotFoundError(
            "Benchmark amortization requires dataset_summary.json and "
            "training_metrics.json; run dataset generation and training first."
        )
    dataset_summary = json.loads(dataset_summary_path.read_text(encoding="utf-8"))
    training_metrics = json.loads(training_metrics_path.read_text(encoding="utf-8"))
    try:
        generation_seconds = float(dataset_summary["elapsed_seconds"])
        training_seconds = float(training_metrics["elapsed_seconds"])
        dataset_runs = int(dataset_summary["runs"])
        dataset_quick_mode = bool(dataset_summary["quick_mode"])
        training_quick_mode = bool(training_metrics["quick_mode"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "Dataset and training logs lack elapsed-time/profile fields; "
            "rerun data generation and training with the current version."
        ) from error
    one_time_seconds = generation_seconds + training_seconds
    profile = (
        "quick"
        if dataset_quick_mode and training_quick_mode
        else "full"
        if not dataset_quick_mode and not training_quick_mode
        else "mixed"
    )
    break_even_queries = break_even_query_count(
        one_time_seconds,
        single_query_seconds,
        serial_seconds_per_scenario,
    )
    benchmark: dict[str, Any] = {
        "scenario_years": SCENARIO_YEARS,
        "random_seed": SEED + 100,
        "surrogate": {
            "type": "single query includes scalar ensemble and FNO; sweeps batch the scalar ensemble",
            "single_query_mean_ms": single_query_seconds * 1000.0,
            "scalar_ensemble_single_query_mean_ms": batch_timings[1] * 1000.0,
            "batch_repeats": batch_repeats,
            "single_query_repeats": single_repeats,
            "batches": [
                {
                    "scenarios": size,
                    "mean_seconds": batch_timings[size],
                    "scenarios_per_second": batch_throughput[size],
                }
                for size in batch_sizes
            ],
            "sweep_10000_measured_seconds": surrogate_sweep_seconds,
        },
        "simulator": {
            "sequential_scenario_runs": simulator_runs,
            "sequential_mean_seconds_per_scenario": serial_seconds_per_scenario,
            "multiprocessing_scenario_runs": simulator_runs,
            "multiprocessing_workers": worker_count,
            "multiprocessing_wall_seconds": parallel_wall_seconds,
            "multiprocessing_mean_seconds_per_scenario": multiprocessing_seconds_per_scenario,
            "sweep_10000_extrapolated_seconds": simulator_sweep_extrapolated,
            "extrapolation_note": (
                f"Linear extrapolation from {simulator_runs} measured runs using "
                f"{worker_count} multiprocessing workers; not a 10,000-run execution."
            ),
        },
        "speedups": {
            "single_query": serial_seconds_per_scenario / single_query_seconds,
            "sweep_10000_extrapolated": simulator_sweep_extrapolated
            / max(surrogate_sweep_seconds, 1e-12),
        },
        "amortization": {
            "profile": profile,
            "dataset_runs": dataset_runs,
            "dataset_quick_mode": dataset_quick_mode,
            "training_quick_mode": training_quick_mode,
            "dataset_generation_seconds": generation_seconds,
            "training_seconds_including_all_ensemble_members": training_seconds,
            "one_time_dataset_plus_training_seconds": one_time_seconds,
            "break_even_query_count": break_even_queries,
            "break_even_definition": (
                "Minimum integer N satisfying one_time_cost + N*surrogate_time "
                "< N*simulator_time; null means there is no break-even."
            ),
            "single_query_cost_basis": (
                "Combined scalar ensemble and FNO inference, measured as the "
                "single-query workload above."
            ),
        },
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "benchmark.json").write_text(
        json.dumps(benchmark, indent=2), encoding="utf-8"
    )
    _write_figure(benchmark, results_dir / "benchmark.png")
    return benchmark


def _write_figure(benchmark: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    batches = benchmark["surrogate"]["batches"]
    figure, axes = plt.subplots(1, 3, figsize=(13, 4))

    single_ms = benchmark["surrogate"]["single_query_mean_ms"]
    simulator_ms = benchmark["simulator"]["sequential_mean_seconds_per_scenario"] * 1000.0
    axes[0].bar(("Surrogate", "Simulator"), (single_ms, simulator_ms))
    axes[0].set(
        ylabel="Mean time per scenario (ms)",
        title=f"Single query: {benchmark['speedups']['single_query']:.1f}×",
    )

    surrogate_sweep = benchmark["surrogate"]["sweep_10000_measured_seconds"]
    simulator_sweep = benchmark["simulator"]["sweep_10000_extrapolated_seconds"]
    axes[1].bar(
        ("Surrogate measured", "Simulator extrapolated"),
        (surrogate_sweep, simulator_sweep),
    )
    axes[1].set_yscale("log")
    axes[1].tick_params(axis="x", labelrotation=15)
    axes[1].set(
        ylabel="Time for 10,000 scenarios (s, log scale)",
        title=f"Large sweep: {benchmark['speedups']['sweep_10000_extrapolated']:.1f}×",
    )

    axes[2].plot(
        [item["scenarios"] for item in batches],
        [item["scenarios_per_second"] for item in batches],
        "o-",
    )
    axes[2].set_xscale("log")
    axes[2].set(
        xlabel="Batch size (scenarios)",
        ylabel="Surrogate throughput (scenarios/s)",
        title="Batched ensemble throughput",
    )
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    figure.savefig(path.with_name("speedup.png"), dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulator-runs", type=int, default=20)
    parser.add_argument("--batch-repeats", type=int, default=5)
    parser.add_argument("--single-repeats", type=int, default=100)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    print(
        json.dumps(
            run_benchmark(
                simulator_runs=args.simulator_runs,
                batch_repeats=args.batch_repeats,
                single_repeats=args.single_repeats,
                workers=args.workers,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
