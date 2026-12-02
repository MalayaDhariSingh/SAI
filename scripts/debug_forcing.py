"""Print an auditable burden, extinction, AOD, and forcing budget."""

from __future__ import annotations

import numpy as np

from sai.materials import MATERIALS, extinction_efficiency
from sai.physics import Grid
from sai.simulator import (
    InjectionConfig,
    global_mean_aod,
    mass_extinction_efficiency_m2_kg,
    simulate,
)


def main() -> None:
    config = InjectionConfig(
        latitude_deg=0.0,
        altitude_km=20.0,
        rate_tg_yr=5.0,
        material="silica",
        radius_nm=100.0,
        start_month=1,
    )
    result = simulate(config, n_years=3)
    grid = Grid.create()
    material = MATERIALS[config.material]
    qext = extinction_efficiency(grid.radius_m, material)
    mee_m2_kg = mass_extinction_efficiency_m2_kg(
        grid.radius_m, qext, material.density_kg_m3
    )
    size_field_kg = result["mass_by_size_field_kg"]
    mass_by_bin_kg = size_field_kg.sum(axis=(0, 1))
    mass_weighted_radius_m = float(
        np.dot(mass_by_bin_kg, grid.radius_m) / mass_by_bin_kg.sum()
    )
    aod = global_mean_aod(size_field_kg, grid, mee_m2_kg)
    linear_cross_check = -25.0 * aod
    legacy_small_forcing = -2.0 * (1.0 - np.exp(-0.04 * aod))

    print("Fixed scenario: silica, latitude=0 deg, altitude=20 km, rate=5 Tg/yr, injected radius=100 nm")
    print(f"Steady-state burden: {result['total_burden_kg'] / 1e9:.6f} Tg")
    print(f"Requested rate x measured lifetime: {config.rate_tg_yr * result['lifetime_years']:.6f} Tg")
    print(f"Burden / (rate x lifetime): {result['total_burden_kg'] / (config.rate_tg_yr * result['lifetime_years'] * 1e9):.6f}")
    print(f"Mass-weighted effective radius: {mass_weighted_radius_m * 1e9:.2f} nm")
    print("Per-bin Mie mass extinction efficiency (m^2/g):")
    for radius_m, efficiency, bin_mass in zip(grid.radius_m, mee_m2_kg, mass_by_bin_kg):
        # m^2/kg divided by 1000 converts to m^2/g.
        print(
            f"  r={radius_m * 1e9:7.2f} nm  MEE={efficiency / 1000.0:8.4f} m^2/g"
            f"  burden={bin_mass / 1e9:8.5f} Tg"
        )
    print(f"Global-mean AOD (altitude-integrated, area/insolation weighted): {aod:.6f}")
    # AOD ~0.1 corresponds to about -2.5 W/m^2 in this simple linear check,
    # an order-of-magnitude Pinatubo-like comparison, not a calibration target.
    print(f"Linear forcing cross-check (-25 * AOD): {linear_cross_check:.6f} W/m^2")
    print(
        "Legacy response at this same AOD (-2*(1-exp(-0.04*AOD))): "
        f"{legacy_small_forcing:.6f} W/m^2"
    )
    print(f"Simulator forcing: {result['forcing_w_m2']:.6f} W/m^2")


if __name__ == "__main__":
    main()
