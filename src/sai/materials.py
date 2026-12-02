"""Material properties and visible-band extinction approximations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Material:
    name: str
    density_kg_m3: float
    refractive_index: float
    ir_mass_absorption_m2_kg: float


# Order-of-magnitude assumptions, not measured/calibrated material properties.
# The tenfold contrast reflects qualitative findings that silica absorbs much
# more strongly in the thermal infrared than calcite.
MATERIALS = {
    "silica": Material("silica", 2200.0, 1.46, 1.0),
    "calcite": Material("calcite", 2710.0, 1.60, 0.1),
}


def extinction_efficiency(radius_m: np.ndarray, material: Material) -> np.ndarray:
    """Return visible-band Qext; use MiePython when its public API is available."""
    wavelength_m = 550e-9
    try:
        import miepython

        values = [
            miepython.efficiencies(
                complex(material.refractive_index, 0.0), 2.0 * float(radius), wavelength_m
            )[0]
            for radius in radius_m
        ]
        return np.asarray(values, dtype=np.float64)
    except (ImportError, AttributeError, TypeError, ValueError):
        size_parameter = 2.0 * np.pi * radius_m / wavelength_m
        return 2.0 * size_parameter**4 / (1.0 + size_parameter**4)
