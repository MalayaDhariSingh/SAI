"""Audit layer infrared absorption units and material contrast."""

from __future__ import annotations

import numpy as np

from sai.materials import MATERIALS, extinction_efficiency
from sai.physics import Grid, air_density_kg_m3
from sai.simulator import (
    AIR_SPECIFIC_HEAT_J_KG_K,
    IR_UPWARD_FLUX_W_M2,
    LOWER_STRATOSPHERE_BOTTOM_KM,
    LOWER_STRATOSPHERE_TOP_KM,
    InjectionConfig,
    _diagnostics,
    global_grid_mean_heating_rate_k_day,
    simulate,
)


def main() -> None:
    grid = Grid.create()
    results = {}
    configs = {}
    for material_name in ("silica", "calcite"):
        config = InjectionConfig(
            latitude_deg=0.0,
            altitude_km=20.0,
            rate_tg_yr=5.0,
            material=material_name,
            radius_nm=100.0,
            start_month=1,
        )
        result = simulate(config, n_years=3, grid=grid)
        results[material_name] = result
        configs[material_name] = config
        material = MATERIALS[material_name]

        layer_thickness_m = np.maximum(
            0.0,
            np.minimum(grid.altitude_edges_km[1:], LOWER_STRATOSPHERE_TOP_KM)
            - np.maximum(grid.altitude_edges_km[:-1], LOWER_STRATOSPHERE_BOTTOM_KM),
        ) * 1000.0
        layer_fraction = layer_thickness_m / (
            np.diff(grid.altitude_edges_km) * 1000.0
        )
        mass_by_lat_kg = (
            result["mass_by_size_field_kg"] * layer_fraction[None, :, None]
        ).sum(axis=(1, 2))
        column_mass_by_lat_kg_m2 = mass_by_lat_kg / grid.cell_area_m2
        global_column_mass_kg_m2 = float(
            np.average(column_mass_by_lat_kg_m2, weights=grid.cell_area_m2)
        )
        old_column_proxy_kg_m2 = (
            result["total_burden_kg"]
            / grid.cell_area_m2.sum()
            * material.ir_mass_absorption_m2_kg
        )
        effective_radius_nm = float(
            np.sum(
                result["mass_field_kg"]
                * result["effective_radius_field_m"]
            )
            / result["total_burden_kg"]
            * 1e9
        )
        local_rate = result["heating_rate_field_k_day"]
        peak_level = np.unravel_index(int(np.argmax(local_rate)), local_rate.shape)
        peak_altitude_km = float(grid.altitude_km[peak_level[1]])
        peak_air_density_kg_m3 = air_density_kg_m3(peak_altitude_km)

        print(f"\n{material_name.capitalize()} at 0 deg, 20 km, 5 Tg/year, 100 nm:")
        print(f"  Burden: {result['total_burden_kg'] / 1e9:.6f} Tg")
        print(f"  Mass-weighted effective radius: {effective_radius_nm:.3f} nm")
        print(
            "  IR mass absorption coefficient: "
            f"{material.ir_mass_absorption_m2_kg:.4g} m^2/kg"
        )
        print(
            "  15-25 km layer aerosol column: "
            f"{global_column_mass_kg_m2:.8g} kg/m^2 "
            "(layer cell mass / latitude-cell area, then area-weighted)"
        )
        print(
            "  Legacy mass-column proxy (not power): "
            f"{old_column_proxy_kg_m2:.8g} kg/m^2"
        )
        print(f"  Assumed upward IR flux: {IR_UPWARD_FLUX_W_M2:.3g} W/m^2")
        print(
            "  Global-mean column absorbed IR power: "
            f"{result['mean_heating_power_w_m2']:.8g} W/m^2 "
            "(Beer-Lambert absorption, area-weighted over the layer)"
        )
        print(
            "  Peak latitude-column absorbed IR power: "
            f"{result['max_heating_power_w_m2']:.8g} W/m^2"
        )
        print(
            "  Global-grid mean heating rate (15-35 km domain): "
            f"{result['global_mean_heating_rate_k_day']:.8g} K/day "
            "(air-mass-weighted across all altitude cells; zero outside 15-25 km)"
        )
        print(
            "  Lower-stratosphere layer-mean heating rate (15-25 km): "
            f"{result['mean_heating_rate_k_day']:.8g} K/day "
            "(air-mass-weighted mean of local grid-cell rates)"
        )
        print(
            "  Peak local grid-cell heating rate: "
            f"{result['max_heating_rate_k_day']:.8g} K/day "
            f"near {peak_altitude_km:.2f} km "
            f"(rho={peak_air_density_kg_m3:.6g} kg/m^3, "
            f"cp={AIR_SPECIFIC_HEAT_J_KG_K:.0f} J/(kg K))"
        )

    silica = results["silica"]
    calcite = results["calcite"]
    print(
        "\nSilica/calcite absorbed-power ratio for their respective 5 Tg/year runs: "
        f"{silica['mean_heating_power_w_m2'] / calcite['mean_heating_power_w_m2']:.4f}"
    )
    print(
        "Silica/calcite global-grid mean heating-rate ratio for those runs: "
        f"{silica['global_mean_heating_rate_k_day'] / calcite['global_mean_heating_rate_k_day']:.4f}"
    )
    print(
        "Silica/calcite lower-layer mean heating-rate ratio for those runs: "
        f"{silica['mean_heating_rate_k_day'] / calcite['mean_heating_rate_k_day']:.4f}"
    )
    print(
        "Silica/calcite peak heating-rate ratio for those runs: "
        f"{silica['max_heating_rate_k_day'] / calcite['max_heating_rate_k_day']:.4f}"
    )

    shared_mass = silica["mass_by_size_field_kg"]
    shared_checks = {}
    for material_name in ("silica", "calcite"):
        material = MATERIALS[material_name]
        shared_checks[material_name] = _diagnostics(
            shared_mass,
            grid,
            configs[material_name],
            material.density_kg_m3,
            extinction_efficiency(grid.radius_m, material),
            1,
        )
    print(
        "Silica/calcite absorbed-power ratio at identical burden and size distribution: "
        f"{shared_checks['silica'][1] / shared_checks['calcite'][1]:.4f}"
    )
    print(
        "Silica/calcite global-mean heating-rate ratio at equal burden and size: "
        f"{shared_checks['silica'][3] / shared_checks['calcite'][3]:.4f}"
    )
    print(
        "Silica/calcite global-grid mean heating-rate ratio at equal burden and size: "
        f"{global_grid_mean_heating_rate_k_day(shared_checks['silica'][6], grid) / global_grid_mean_heating_rate_k_day(shared_checks['calcite'][6], grid):.4f}"
    )
    print(
        "Silica/calcite peak heating-rate ratio at equal burden and size: "
        f"{shared_checks['silica'][4] / shared_checks['calcite'][4]:.4f}"
    )


if __name__ == "__main__":
    main()
