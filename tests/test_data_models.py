import json

import numpy as np
import torch

from sai.dataset import encode_config, is_out_of_distribution, sample_configs
from sai.models import (
    CNNDecoder,
    FNO2d,
    ScalarEnsemble,
    ScalarMLP,
    field_inputs,
    predict_scalar_ensemble_with_models,
)
from sai.simulator import InjectionConfig


def test_latin_hypercube_sampling_is_reproducible_and_in_bounds():
    first = sample_configs(20)
    second = sample_configs(20)
    assert first == second
    assert all(-60 <= item.latitude_deg <= 60 for item in first)
    assert all(1 <= item.start_month <= 12 for item in first)
    assert all(item.material in {"silica", "calcite"} for item in first)


def test_demo_ood_boundary_matches_held_out_evaluation_bands():
    assert not is_out_of_distribution(InjectionConfig(latitude_deg=49.9, rate_tg_yr=41.9))
    assert is_out_of_distribution(InjectionConfig(latitude_deg=50.0))
    assert is_out_of_distribution(InjectionConfig(rate_tg_yr=42.0))


def test_dataset_split_reserves_independent_calibration_data(tmp_path):
    from sai.dataset import generate_dataset

    output = generate_dataset(40, quick=True, workers=1, output=tmp_path / "small.npz")
    data = np.load(output)
    summary = json.loads(
        (tmp_path / "dataset_summary.json").read_text(encoding="utf-8")
    )
    assert summary["runs"] == 40
    split = data["split"]
    assert set(split) >= {"train", "val", "calibration", "test", "ood"}
    assert all(np.count_nonzero(split == name) > 0 for name in ("train", "val", "calibration", "test", "ood"))
    raw = data["raw_inputs"]
    expected_ood = (raw[:, 2] >= 42.0) | (np.abs(raw[:, 0]) >= 50.0)
    assert np.array_equal(split == "ood", expected_ood)
    for left, right in (
        ("train", "calibration"),
        ("val", "calibration"),
        ("test", "calibration"),
    ):
        assert not np.any((split == left) & (split == right))


def test_feature_encoding_and_field_models_have_expected_shapes():
    x = np.stack(
        [
            encode_config(InjectionConfig()),
            encode_config(InjectionConfig(material="calcite", start_month=7)),
        ]
    )
    inputs = field_inputs(x)
    assert inputs.shape == (2, 9, 36, 20)
    assert not np.array_equal(x[0], x[1])
    assert FNO2d()(inputs).shape == (2, 36, 20)
    assert CNNDecoder()(inputs).shape == (2, 36, 20)


def test_batched_ensemble_predictions_match_individual_predictions():
    torch.manual_seed(2025)
    members = tuple(ScalarMLP().eval() for _ in range(5))
    ensemble = ScalarEnsemble(
        members,
        torch.tensor([0.0, 0.1, 1.0, 200.0]),
        torch.tensor([1.0, 0.5, 0.2, 20.0]),
    )
    x = np.stack(
        [
            encode_config(InjectionConfig()),
            encode_config(InjectionConfig(material="calcite", rate_tg_yr=12.0)),
            encode_config(InjectionConfig(latitude_deg=-45.0, radius_nm=250.0)),
        ]
    )
    batch_mean, batch_std = predict_scalar_ensemble_with_models(x, ensemble)
    one_at_a_time = [
        predict_scalar_ensemble_with_models(row[None, :], ensemble)
        for row in x
    ]
    expected_mean = np.concatenate([result[0] for result in one_at_a_time])
    expected_std = np.concatenate([result[1] for result in one_at_a_time])
    np.testing.assert_allclose(batch_mean, expected_mean, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(batch_std, expected_std, rtol=1e-6, atol=1e-6)
