"""Scalar neural ensemble and compact field-surrogate architectures."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


class ScalarMLP(nn.Module):
    def __init__(self, input_dim: int = 7, output_dim: int = 4) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


@dataclass(frozen=True)
class ScalarEnsemble:
    members: tuple[ScalarMLP, ...]
    y_mean: torch.Tensor
    y_std: torch.Tensor


@dataclass(frozen=True)
class FieldSurrogate:
    model: nn.Module
    scale_kg: float


class SpectralConv2d(nn.Module):
    """Low-mode Fourier mixing followed by a learned inverse transform."""

    def __init__(self, channels: int, modes_lat: int = 8, modes_alt: int = 6) -> None:
        super().__init__()
        self.modes_lat = modes_lat
        self.modes_alt = modes_alt
        scale = 0.02
        self.weights = nn.Parameter(
            scale
            * torch.randn(
                channels, channels, modes_lat, modes_alt, dtype=torch.cfloat
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, n_lat, n_alt = x.shape
        transformed = torch.fft.rfft2(x)
        out = torch.zeros_like(transformed)
        m_lat = min(self.modes_lat, n_lat)
        m_alt = min(self.modes_alt, transformed.shape[-1])
        out[:, :, :m_lat, :m_alt] = torch.einsum(
            "bixy,ioxy->boxy",
            transformed[:, :, :m_lat, :m_alt],
            self.weights[:, :, :m_lat, :m_alt],
        )
        return torch.fft.irfft2(out, s=(n_lat, n_alt))


class FNO2d(nn.Module):
    def __init__(self, input_channels: int = 9, width: int = 12) -> None:
        super().__init__()
        self.lift = nn.Conv2d(input_channels, width, 1)
        self.spectral = nn.ModuleList(SpectralConv2d(width) for _ in range(2))
        self.local = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in range(2))
        self.project = nn.Sequential(nn.Conv2d(width, 32, 1), nn.GELU(), nn.Conv2d(32, 1, 1))
        self.positive = nn.Softplus()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.lift(x)
        for spectral, local in zip(self.spectral, self.local):
            x = torch.nn.functional.gelu(spectral(x) + local(x))
        return self.positive(self.project(x)).squeeze(1)


class CNNDecoder(nn.Module):
    def __init__(self, input_channels: int = 9, width: int = 16) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(input_channels, width, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(width, 1, 1),
            nn.Softplus(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(1)


def field_inputs(x: np.ndarray, n_lat: int = 36, n_alt: int = 20) -> torch.Tensor:
    """Broadcast design variables and geographic coordinates over the grid."""
    values = torch.as_tensor(x, dtype=torch.float32)
    lat = torch.linspace(-1.0, 1.0, n_lat).view(1, 1, n_lat, 1).expand(len(x), 1, n_lat, n_alt)
    alt = torch.linspace(-1.0, 1.0, n_alt).view(1, 1, 1, n_alt).expand(len(x), 1, n_lat, n_alt)
    params = values[:, :, None, None].expand(len(x), values.shape[1], n_lat, n_alt)
    return torch.cat((params, lat, alt), dim=1)


def _torch_load(path: Path) -> dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=True)


def load_scalar_ensemble(checkpoint: Path) -> ScalarEnsemble:
    payload = _torch_load(checkpoint)
    members: list[ScalarMLP] = []
    for state in payload["states"]:
        model = ScalarMLP()
        model.load_state_dict(state)
        model.cpu().eval()
        members.append(model)
    return ScalarEnsemble(
        tuple(members),
        payload["y_mean"].cpu(),
        payload["y_std"].cpu(),
    )


def predict_scalar_ensemble_with_models(
    x: np.ndarray, ensemble: ScalarEnsemble
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate every ensemble member over the complete scenario batch."""
    values = torch.as_tensor(x, dtype=torch.float32, device="cpu")
    with torch.inference_mode():
        predictions = torch.stack([model(values) for model in ensemble.members])
        predictions = (
            predictions * ensemble.y_std[None, None, :]
            + ensemble.y_mean[None, None, :]
        )
        predictions[:, :, 0].clamp_(max=0.0)
        predictions[:, :, 1:].clamp_(min=0.0)
        mean = predictions.mean(dim=0)
        std = predictions.std(dim=0, unbiased=False)
    return mean.numpy(), std.numpy()


def predict_scalar_ensemble(x: np.ndarray, checkpoint: Path) -> tuple[np.ndarray, np.ndarray]:
    return predict_scalar_ensemble_with_models(x, load_scalar_ensemble(checkpoint))


def load_field_surrogate(
    checkpoint: Path, architecture: str = "fno"
) -> FieldSurrogate:
    payload = _torch_load(checkpoint)
    model: nn.Module = FNO2d() if architecture == "fno" else CNNDecoder()
    model.load_state_dict(payload["state"])
    model.cpu().eval()
    return FieldSurrogate(model, float(payload["field_scale_kg"]))


def predict_field_with_model(x: np.ndarray, surrogate: FieldSurrogate) -> np.ndarray:
    inputs = field_inputs(x)
    with torch.inference_mode():
        return surrogate.model(inputs).numpy() * surrogate.scale_kg


def predict_field(x: np.ndarray, checkpoint: Path, architecture: str = "fno") -> np.ndarray:
    return predict_field_with_model(
        x, load_field_surrogate(checkpoint, architecture)
    )


def scalar_checkpoint(results_dir: Path) -> Path:
    return results_dir / "scalar_ensemble.pt"


def field_checkpoint(results_dir: Path, architecture: str = "fno") -> Path:
    return results_dir / f"{architecture}.pt"
