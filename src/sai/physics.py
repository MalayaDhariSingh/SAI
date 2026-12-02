"""Shared constants and grid construction for the reduced 2-D model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EARTH_RADIUS_M = 6.371e6
GRAVITY_M_S2 = 9.80665
BOLTZMANN_J_K = 1.380649e-23
AIR_VISCOSITY_PA_S = 1.46e-5
YEAR_S = 365.25 * 24.0 * 3600.0
AIR_DENSITY_SEA_LEVEL_KG_M3 = 1.225
AIR_SCALE_HEIGHT_KM = 7.5
STRATOSPHERE_BOTTOM_KM = 15.0
STRATOSPHERE_TOP_KM = 35.0


@dataclass(frozen=True)
class Grid:
    latitude_deg: np.ndarray
    altitude_km: np.ndarray
    radius_m: np.ndarray
    latitude_edges_deg: np.ndarray
    altitude_edges_km: np.ndarray
    cell_area_m2: np.ndarray
    cell_volume_m3: np.ndarray

    @classmethod
    def create(cls, n_lat: int = 36, n_alt: int = 20, n_size: int = 8) -> "Grid":
        lat_edges = np.linspace(-90.0, 90.0, n_lat + 1)
        lat = (lat_edges[:-1] + lat_edges[1:]) / 2.0
        z_edges = np.linspace(STRATOSPHERE_BOTTOM_KM, STRATOSPHERE_TOP_KM, n_alt + 1)
        altitude = (z_edges[:-1] + z_edges[1:]) / 2.0
        lat_edges_rad = np.deg2rad(lat_edges)
        area = 2.0 * np.pi * EARTH_RADIUS_M**2 * (
            np.sin(lat_edges_rad[1:]) - np.sin(lat_edges_rad[:-1])
        )
        dz = np.diff(z_edges)[0] * 1000.0
        radii = np.geomspace(20e-9, 1e-6, n_size)
        return cls(
            latitude_deg=lat,
            altitude_km=altitude,
            radius_m=radii,
            latitude_edges_deg=lat_edges,
            altitude_edges_km=z_edges,
            cell_area_m2=area,
            cell_volume_m3=area[:, None] * dz * np.ones((1, n_alt)),
        )


def air_density_kg_m3(altitude_km: float) -> float:
    """Exponential reference atmosphere used to scale the molecular mean free path."""
    return AIR_DENSITY_SEA_LEVEL_KG_M3 * float(np.exp(-altitude_km / AIR_SCALE_HEIGHT_KM))


def cunningham_slip(radius_m: np.ndarray, altitude_km: float) -> np.ndarray:
    """Cunningham correction from the inverse exponential air-density profile."""
    reference_density = air_density_kg_m3(15.0)
    mean_free_path = 65e-9 * reference_density / air_density_kg_m3(altitude_km)
    ratio = mean_free_path / radius_m
    return 1.0 + ratio * (1.257 + 0.4 * np.exp(-1.1 / np.maximum(ratio, 1e-12)))
