"""A deterministic, educational latitude-altitude aerosol simulator.

The model conserves sectional aerosol mass except for injection and bottom
loss. Its circulation, optics, and heating are deliberately idealized and
must not be interpreted as a calibrated climate prediction.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .materials import MATERIALS, extinction_efficiency
from .physics import (
    AIR_VISCOSITY_PA_S,
    BOLTZMANN_J_K,
    EARTH_RADIUS_M,
    GRAVITY_M_S2,
    Grid,
    YEAR_S,
    air_density_kg_m3,
    cunningham_slip,
)

LOWER_STRATOSPHERE_BOTTOM_KM = 15.0
LOWER_STRATOSPHERE_TOP_KM = 25.0
IR_UPWARD_FLUX_W_M2 = 240.0
AIR_SPECIFIC_HEAT_J_KG_K = 1004.0
SECONDS_PER_DAY = 24.0 * 3600.0


@dataclass(frozen=True)
class InjectionConfig:
    latitude_deg: float = 0.0
    altitude_km: float = 20.0
    rate_tg_yr: float = 5.0
    material: str = "silica"
    radius_nm: float = 100.0
    start_month: int = 1

    def validate(self) -> None:
        if not -90.0 <= self.latitude_deg <= 90.0:
            raise ValueError("latitude_deg must be in [-90, 90]")
        if not 15.0 <= self.altitude_km <= 35.0:
            raise ValueError("altitude_km must be in [15, 35]")
        if self.rate_tg_yr <= 0.0:
            raise ValueError("rate_tg_yr must be positive")
        if self.material not in MATERIALS:
            raise ValueError(f"unknown material: {self.material}")
        if not 20.0 <= self.radius_nm <= 1000.0:
            raise ValueError("radius_nm must be in [20, 1000]")
        if not 1 <= self.start_month <= 12:
            raise ValueError("start_month must be in [1, 12]")


def _transfer_latitude(mass: np.ndarray, velocity: np.ndarray, grid: Grid, dt_s: float) -> None:
    """Conservative upwind transfer through latitude faces."""
    lat_edges = np.deg2rad(grid.latitude_edges_deg)
    dz_m = np.diff(grid.altitude_edges_km)[0] * 1000.0
    change = np.zeros_like(mass)
    for face in range(1, len(grid.latitude_deg)):
        u = 0.5 * (velocity[face - 1] + velocity[face])
        face_area = 2.0 * np.pi * EARTH_RADIUS_M * np.cos(lat_edges[face]) * dz_m
        left_fraction = np.minimum(
            np.abs(u) * dt_s * face_area / (grid.cell_area_m2[face - 1] * dz_m), 0.25
        )
        right_fraction = np.minimum(
            np.abs(u) * dt_s * face_area / (grid.cell_area_m2[face] * dz_m), 0.25
        )
        positive = (u >= 0.0)[:, None]
        moved_left = mass[face - 1] * left_fraction[:, None] * positive
        moved_right = mass[face] * right_fraction[:, None] * ~positive
        change[face - 1] -= moved_left
        change[face] += moved_left
        change[face] -= moved_right
        change[face - 1] += moved_right
    mass += change


def _transfer_vertical(mass: np.ndarray, velocity: np.ndarray, grid: Grid, dt_s: float) -> None:
    """Conservative upwind vertical transport; outer boundaries are closed."""
    dz_m = np.diff(grid.altitude_edges_km)[0] * 1000.0
    change = np.zeros_like(mass)
    for face in range(1, mass.shape[1]):
        w = 0.5 * (velocity[:, face - 1] + velocity[:, face])
        fraction = np.minimum(np.abs(w) * dt_s / dz_m, 0.25)[:, None]
        positive = (w >= 0.0)[:, None]
        moved_up = mass[:, face - 1, :] * fraction * positive
        moved_down = mass[:, face, :] * fraction * ~positive
        change[:, face - 1, :] -= moved_up
        change[:, face, :] += moved_up
        change[:, face, :] -= moved_down
        change[:, face - 1, :] += moved_down
    mass += change


def _diffuse(
    mass: np.ndarray, grid: Grid, dt_s: float, horizontal_k: float = 5e5, vertical_k: float = 0.25
) -> None:
    """Pairwise concentration-gradient fluxes conserve mass and stay positive."""
    concentration = mass / grid.cell_volume_m3[:, :, None]
    dlat_m = EARTH_RADIUS_M * np.deg2rad(np.diff(grid.latitude_deg).mean())
    dz_m = np.diff(grid.altitude_km)[0] * 1000.0
    for i in range(mass.shape[0] - 1):
        coeff = min(horizontal_k * dt_s / dlat_m**2, 0.15)
        v0 = grid.cell_volume_m3[i, :, None]
        v1 = grid.cell_volume_m3[i + 1, :, None]
        transfer = coeff * (concentration[i] - concentration[i + 1]) * (2.0 * v0 * v1 / (v0 + v1))
        transfer = np.clip(transfer, -0.25 * mass[i + 1], 0.25 * mass[i])
        mass[i] -= transfer
        mass[i + 1] += transfer
    concentration = mass / grid.cell_volume_m3[:, :, None]
    coeff = min(vertical_k * dt_s / dz_m**2, 0.15)
    for j in range(mass.shape[1] - 1):
        v0 = grid.cell_volume_m3[:, j, None]
        v1 = grid.cell_volume_m3[:, j + 1, None]
        transfer = coeff * (concentration[:, j] - concentration[:, j + 1]) * (2.0 * v0 * v1 / (v0 + v1))
        transfer = np.clip(transfer, -0.25 * mass[:, j + 1], 0.25 * mass[:, j])
        mass[:, j] -= transfer
        mass[:, j + 1] += transfer


def _streamfunction_velocity(grid: Grid, month: int) -> tuple[np.ndarray, np.ndarray]:
    """Seasonal divergence-free residual circulation from a single streamfunction."""
    phi = np.deg2rad(grid.latitude_deg)[:, None]
    z = (grid.altitude_km[None, :] - 15.0) / 20.0
    seasonal = 1.0 + 0.25 * np.cos(2.0 * np.pi * (month - 1) / 12.0)
    w0 = 1.2e-4 * seasonal
    w = w0 * np.cos(2.0 * phi) / np.maximum(np.cos(phi), 0.2) * np.sin(np.pi * z)
    u = (w0 * np.pi * EARTH_RADIUS_M / 20_000.0) * np.sin(phi) * np.cos(np.pi * z)
    return np.broadcast_to(u, (len(grid.latitude_deg), len(grid.altitude_km))), np.broadcast_to(
        w, (len(grid.latitude_deg), len(grid.altitude_km))
    )


def _settle(
    mass: np.ndarray, grid: Grid, material_density: float, dt_s: float
) -> float:
    """Move each size section downward with Stokes-Cunningham terminal speed."""
    removed = 0.0
    dz_m = np.diff(grid.altitude_edges_km)[0] * 1000.0
    original = mass.copy()
    change = np.zeros_like(mass)
    for level in range(mass.shape[1] - 1, -1, -1):
        altitude = float(grid.altitude_km[level])
        slip = cunningham_slip(grid.radius_m, altitude)
        velocity = (
            2.0
            * material_density
            * GRAVITY_M_S2
            * grid.radius_m**2
            * slip
            / (9.0 * AIR_VISCOSITY_PA_S)
        )
        fraction = np.minimum(velocity * dt_s / dz_m, 0.8)
        moved = original[:, level, :] * fraction[None, :]
        change[:, level, :] -= moved
        if level == 0:
            removed += float(moved.sum())
        else:
            change[:, level - 1, :] += moved
    mass += change
    return removed


def _layer_heating_fields(
    mass_field_kg: np.ndarray,
    grid: Grid,
    ir_mass_absorption_m2_kg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return local absorbed flux, local K/day tendency, and air-column weights."""
    layer_bottom = np.maximum(grid.altitude_edges_km[:-1], LOWER_STRATOSPHERE_BOTTOM_KM)
    layer_top = np.minimum(grid.altitude_edges_km[1:], LOWER_STRATOSPHERE_TOP_KM)
    layer_thickness_m = np.maximum(layer_top - layer_bottom, 0.0) * 1000.0
    cell_thickness_m = np.diff(grid.altitude_edges_km) * 1000.0
    layer_fraction = np.divide(
        layer_thickness_m,
        cell_thickness_m,
        out=np.zeros_like(layer_thickness_m),
        where=cell_thickness_m > 0.0,
    )
    layer_mass_kg = mass_field_kg * layer_fraction[None, :]
    optical_depth = (
        ir_mass_absorption_m2_kg
        * layer_mass_kg
        / grid.cell_area_m2[:, None]
    )

    absorbed_flux = np.zeros_like(mass_field_kg, dtype=np.float64)
    transmitted_flux = np.ones(len(grid.latitude_deg), dtype=np.float64)
    for level in range(len(grid.altitude_km)):
        tau = optical_depth[:, level]
        absorbed_flux[:, level] = (
            IR_UPWARD_FLUX_W_M2
            * transmitted_flux
            * -np.expm1(-tau)
        )
        transmitted_flux *= np.exp(-tau)

    air_column_kg_m2 = np.asarray(
        [
            air_density_kg_m3(float(altitude)) * thickness
            for altitude, thickness in zip(grid.altitude_km, layer_thickness_m)
        ],
        dtype=np.float64,
    )
    heat_capacity_per_area = air_column_kg_m2 * AIR_SPECIFIC_HEAT_J_KG_K
    local_rate = np.divide(
        absorbed_flux * SECONDS_PER_DAY,
        heat_capacity_per_area[None, :],
        out=np.zeros_like(absorbed_flux),
        where=heat_capacity_per_area[None, :] > 0.0,
    )
    air_mass_weights = grid.cell_area_m2[:, None] * air_column_kg_m2[None, :]
    return absorbed_flux, local_rate, air_mass_weights


def local_heating_rate_k_day(
    mass_field_kg: np.ndarray,
    grid: Grid,
    ir_mass_absorption_m2_kg: float,
) -> np.ndarray:
    """Return 15–25 km local heating rates using each cell's air density."""
    _, local_rate, _ = _layer_heating_fields(
        mass_field_kg, grid, ir_mass_absorption_m2_kg
    )
    return local_rate


def _coagulate(mass: np.ndarray, grid: Grid, density: float, dt_s: float) -> None:
    """Use mass-conserving equal-size Brownian self-collisions in each section."""
    initial_mass = mass.copy()
    change = np.zeros_like(mass)
    particle_mass = 4.0 / 3.0 * np.pi * density * grid.radius_m**3
    temperature_k = 220.0
    diffusivity = BOLTZMANN_J_K * temperature_k / (
        6.0 * np.pi * AIR_VISCOSITY_PA_S * grid.radius_m
    )
    kernel = 4.0 * np.pi * (2.0 * grid.radius_m) * (2.0 * diffusivity)
    number_density = (
        initial_mass / grid.cell_volume_m3[:, :, None] / particle_mass[None, None, :]
    )
    for i, radius in enumerate(grid.radius_m):
        # K has units m^3/s; number density is #/m^3, so K*N*dt is dimensionless.
        fraction = 1.0 - np.exp(-kernel[i] * number_density[:, :, i] * dt_s)
        collided = initial_mass[:, :, i] * fraction
        change[:, :, i] -= collided
        destination = int(np.searchsorted(grid.radius_m, (2.0 * radius**3) ** (1.0 / 3.0)))
        destination = min(max(destination, i + 1), len(grid.radius_m) - 1)
        change[:, :, destination] += collided
    mass += change


def _injection_weights(config: InjectionConfig, grid: Grid) -> np.ndarray:
    lat_weight = np.exp(-0.5 * ((grid.latitude_deg - config.latitude_deg) / 7.0) ** 2)
    alt_weight = np.exp(-0.5 * ((grid.altitude_km - config.altitude_km) / 1.2) ** 2)
    weights = lat_weight[:, None] * alt_weight[None, :] * grid.cell_area_m2[:, None]
    return weights / weights.sum()


def _diagnostics(
    mass: np.ndarray,
    grid: Grid,
    config: InjectionConfig,
    material_density: float,
    qext: np.ndarray,
    month: int,
) -> tuple[float, float, float, float, float, float, np.ndarray]:
    material = MATERIALS[config.material]
    particle_mass = 4.0 / 3.0 * np.pi * material_density * grid.radius_m**3
    # Qext*pi*r^2 / particle mass is m^2/kg; mass column / area is kg/m^2.
    extinction_per_kg = qext * np.pi * grid.radius_m**2 / particle_mass
    mean_tau = global_mean_aod(mass, grid, extinction_per_kg, month)
    area_weight = grid.cell_area_m2 / grid.cell_area_m2.sum()
    # A simple linear cross-check: Pinatubo-scale AOD ~0.1 gives ~-2.5 W/m^2.
    forcing = -25.0 * mean_tau

    # Absorb upward IR sequentially through altitude cells. Cell mass divided
    # by horizontal area is kg/m^2; multiplying by m^2/kg gives optical depth.
    # Local rates divide each cell's absorbed W/m^2 by its own air-column heat
    # capacity. The global mean is air-mass weighted over the modeled layer.
    absorbed_by_cell, rate_by_cell, air_mass_weights = _layer_heating_fields(
        mass.sum(axis=2), grid, material.ir_mass_absorption_m2_kg
    )
    mean_absorbed_power = float(
        np.sum(absorbed_by_cell * grid.cell_area_m2[:, None])
        / grid.cell_area_m2.sum()
    )
    absorbed_power_by_lat_w_m2 = absorbed_by_cell.sum(axis=1)
    max_absorbed_power = float(absorbed_power_by_lat_w_m2.max())
    mean_heating_rate = float(
        np.sum(rate_by_cell * air_mass_weights) / air_mass_weights.sum()
    )
    max_heating_rate = float(rate_by_cell.max())
    total_burden = float(mass.sum())
    return (
        forcing,
        mean_absorbed_power,
        max_absorbed_power,
        mean_heating_rate,
        max_heating_rate,
        total_burden,
        rate_by_cell,
    )


def mass_extinction_efficiency_m2_kg(
    radius_m: np.ndarray, qext: np.ndarray, density_kg_m3: float
) -> np.ndarray:
    """Mass extinction efficiency in m^2/kg for spherical particles."""
    particle_mass = 4.0 / 3.0 * np.pi * density_kg_m3 * radius_m**3
    return qext * np.pi * radius_m**2 / particle_mass


def global_mean_aod(
    mass_by_size_kg: np.ndarray,
    grid: Grid,
    extinction_efficiency_m2_kg: np.ndarray,
    month: int = 1,
) -> float:
    """Compute global AOD after integrating altitude and area-weighting latitude."""
    column_mass_kg = mass_by_size_kg.sum(axis=1)
    column_extinction_area_m2 = (
        column_mass_kg * extinction_efficiency_m2_kg[None, :]
    ).sum(axis=1)
    aod_by_latitude = column_extinction_area_m2 / grid.cell_area_m2
    area_weight = grid.cell_area_m2 / grid.cell_area_m2.sum()
    latitude = np.deg2rad(grid.latitude_deg)
    declination = np.deg2rad(23.44) * np.sin(2.0 * np.pi * (month - 3) / 12.0)
    sunlight_weight = area_weight * (1.0 + 0.25 * np.sin(latitude) * np.sin(declination))
    sunlight_weight /= sunlight_weight.sum()
    return float(np.dot(aod_by_latitude, sunlight_weight))


def lower_stratosphere_air_column_kg_m2(grid: Grid) -> float:
    """Air mass per area in the 15-25 km layer for the reference atmosphere."""
    layer_bottom = np.maximum(grid.altitude_edges_km[:-1], LOWER_STRATOSPHERE_BOTTOM_KM)
    layer_top = np.minimum(grid.altitude_edges_km[1:], LOWER_STRATOSPHERE_TOP_KM)
    layer_thickness_m = np.maximum(layer_top - layer_bottom, 0.0) * 1000.0
    return float(
        sum(
            air_density_kg_m3(float(altitude)) * thickness
            for altitude, thickness in zip(grid.altitude_km, layer_thickness_m)
        )
    )


def heating_rate_k_day(heating_power_w_m2: float, grid: Grid) -> float:
    """Convert area heating power to the layer-mean temperature tendency."""
    heat_capacity_per_area = (
        lower_stratosphere_air_column_kg_m2(grid) * AIR_SPECIFIC_HEAT_J_KG_K
    )
    return heating_power_w_m2 / heat_capacity_per_area * SECONDS_PER_DAY


def global_grid_mean_heating_rate_k_day(
    local_rate_k_day: np.ndarray, grid: Grid
) -> float:
    """Air-mass-weight local rates across the complete 15–35 km model grid."""
    full_air_column_kg_m2 = np.asarray(
        [
            air_density_kg_m3(float(altitude)) * thickness
            for altitude, thickness in zip(
                grid.altitude_km,
                np.diff(grid.altitude_edges_km) * 1000.0,
            )
        ],
        dtype=np.float64,
    )
    air_mass_weights = grid.cell_area_m2[:, None] * full_air_column_kg_m2[None, :]
    return float(np.sum(local_rate_k_day * air_mass_weights) / air_mass_weights.sum())


def simulate(
    config: InjectionConfig,
    *,
    n_years: int = 3,
    grid: Grid | None = None,
) -> dict[str, Any]:
    """Run the monthly split-operator model and return a final-year mean."""
    config.validate()
    if n_years < 2:
        raise ValueError("n_years must be at least 2 to report a final-year mean")
    grid = grid or Grid.create()
    material = MATERIALS[config.material]
    qext = extinction_efficiency(grid.radius_m, material)
    mass = np.zeros((len(grid.latitude_deg), len(grid.altitude_km), len(grid.radius_m)))
    injected_total = 0.0
    removed_total = 0.0
    final_fields: list[np.ndarray] = []
    final_size_fields: list[np.ndarray] = []
    final_effective: list[np.ndarray] = []
    final_forcing: list[float] = []
    final_heating_power: list[float] = []
    final_max_heating_power: list[float] = []
    final_heating_rate: list[float] = []
    final_heating_rate_fields: list[np.ndarray] = []
    final_burden: list[float] = []
    source_weights = _injection_weights(config, grid)
    injected_bin = int(np.argmin(np.abs(np.log(grid.radius_m) - np.log(config.radius_nm * 1e-9))))
    monthly_mass = config.rate_tg_yr * 1e9 / 3.0
    for step in range(n_years * 12):
        month = step % 12 + 1
        dt_s = YEAR_S / 12.0
        if month in ((config.start_month - 1 + offset) % 12 + 1 for offset in range(3)):
            addition = source_weights * monthly_mass
            mass[:, :, injected_bin] += addition
            injected_total += monthly_mass
        u, w = _streamfunction_velocity(grid, month)
        _transfer_latitude(mass, u, grid, dt_s)
        _transfer_vertical(mass, w, grid, dt_s)
        _diffuse(mass, grid, dt_s)
        removed_total += _settle(mass, grid, material.density_kg_m3, dt_s)
        _coagulate(mass, grid, material.density_kg_m3, dt_s)
        np.maximum(mass, 0.0, out=mass)
        if step >= (n_years - 1) * 12:
            field = mass.sum(axis=2).copy()
            final_size_fields.append(mass.copy())
            weights = mass * grid.radius_m[None, None, :]
            denominator = mass.sum(axis=2)
            effective = np.divide(
                weights.sum(axis=2),
                denominator,
                out=np.full_like(denominator, config.radius_nm * 1e-9),
                where=denominator > 0.0,
            )
            (
                forcing,
                heating_power,
                max_heating_power,
                heating_rate,
                max_heating_rate,
                burden,
                heating_rate_field,
            ) = _diagnostics(
                mass, grid, config, material.density_kg_m3, qext, month
            )
            final_fields.append(field)
            final_effective.append(effective)
            final_forcing.append(forcing)
            final_heating_power.append(heating_power)
            final_max_heating_power.append(max_heating_power)
            final_heating_rate.append(heating_rate)
            final_heating_rate_fields.append(heating_rate_field)
            final_burden.append(burden)
    field_mean = np.mean(final_fields, axis=0)
    size_field_mean = np.mean(final_size_fields, axis=0)
    effective_mean = np.mean(final_effective, axis=0)
    forcing_mean = float(np.mean(final_forcing))
    burden_mean = float(np.mean(final_burden))
    mean_heating_rate_field = np.mean(final_heating_rate_fields, axis=0)
    rate_kg_yr = config.rate_tg_yr * 1e9
    return {
        "config": asdict(config),
        "mass_field_kg": field_mean,
        "mass_by_size_field_kg": size_field_mean,
        "effective_radius_field_m": effective_mean,
        "forcing_w_m2": forcing_mean,
        "forcing_per_tg_yr": forcing_mean / config.rate_tg_yr,
        "mean_heating_power_w_m2": float(np.mean(final_heating_power)),
        "max_heating_power_w_m2": float(np.mean(final_max_heating_power)),
        "mean_heating_rate_k_day": float(np.mean(final_heating_rate)),
        "global_mean_heating_rate_k_day": global_grid_mean_heating_rate_k_day(
            mean_heating_rate_field, grid
        ),
        "max_heating_rate_k_day": float(mean_heating_rate_field.max()),
        "heating_rate_field_k_day": mean_heating_rate_field,
        "lifetime_years": burden_mean / rate_kg_yr,
        "total_burden_kg": burden_mean,
        "injected_kg": injected_total,
        "removed_kg": removed_total,
        "mass_balance_error_kg": injected_total - removed_total - float(mass.sum()),
        "grid": {"latitude_deg": grid.latitude_deg, "altitude_km": grid.altitude_km},
    }


def result_targets(result: dict[str, Any]) -> np.ndarray:
    """Scalar targets: forcing, IR power, lifetime, and mass-weighted radius."""
    mass = result["mass_field_kg"]
    radius = result["effective_radius_field_m"]
    effective_radius = float(np.sum(mass * radius) / max(float(mass.sum()), 1e-30))
    return np.asarray(
        [
            result["forcing_w_m2"],
            result["mean_heating_power_w_m2"],
            result["lifetime_years"],
            effective_radius * 1e9,
        ],
        dtype=np.float64,
    )
