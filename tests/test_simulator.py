import numpy as np

from sai.materials import MATERIALS, extinction_efficiency
from sai.physics import Grid, air_density_kg_m3
from sai.simulator import InjectionConfig, _coagulate, _diagnostics, simulate
from sai.simulator import (
    global_grid_mean_heating_rate_k_day,
    local_heating_rate_k_day,
)


def test_mass_budget_and_nonnegative_fields():
    result = simulate(InjectionConfig(rate_tg_yr=2.0), n_years=2)
    assert abs(result["mass_balance_error_kg"]) / result["injected_kg"] < 1e-10
    assert np.all(result["mass_field_kg"] >= 0.0)
    assert result["total_burden_kg"] > 0.0


def test_lifetime_is_stratospheric_order_of_magnitude():
    result = simulate(InjectionConfig(latitude_deg=0.0, altitude_km=20.0), n_years=3)
    assert 0.1 < result["lifetime_years"] < 5.0


def test_higher_rate_reduces_forcing_per_injected_tg():
    low = simulate(InjectionConfig(rate_tg_yr=10.0), n_years=2)
    high = simulate(InjectionConfig(rate_tg_yr=50.0), n_years=2)
    assert abs(high["forcing_per_tg_yr"]) < abs(low["forcing_per_tg_yr"])


def test_calcite_heating_proxy_is_lower_than_silica():
    silica = simulate(InjectionConfig(material="silica", rate_tg_yr=3.0), n_years=2)
    calcite = simulate(InjectionConfig(material="calcite", rate_tg_yr=3.0), n_years=2)
    assert calcite["mean_heating_power_w_m2"] < silica["mean_heating_power_w_m2"]
    assert silica["mean_heating_rate_k_day"] > calcite["mean_heating_rate_k_day"]


def test_calcite_heating_is_lower_at_identical_aerosol_burden():
    grid = Grid.create()
    mass = np.zeros((36, 20, 8))
    mass[18, 5, 3] = 1e9
    silica_config = InjectionConfig(material="silica")
    calcite_config = InjectionConfig(material="calcite")
    silica = _diagnostics(
        mass,
        grid,
        silica_config,
        MATERIALS["silica"].density_kg_m3,
        extinction_efficiency(grid.radius_m, MATERIALS["silica"]),
        1,
    )
    calcite = _diagnostics(
        mass,
        grid,
        calcite_config,
        MATERIALS["calcite"].density_kg_m3,
        extinction_efficiency(grid.radius_m, MATERIALS["calcite"]),
        1,
    )
    assert silica[1] / calcite[1] >= 5.0
    assert silica[3] / calcite[3] >= 5.0
    assert silica[4] / calcite[4] >= 5.0
    assert (
        global_grid_mean_heating_rate_k_day(silica[6], grid)
        / global_grid_mean_heating_rate_k_day(calcite[6], grid)
        >= 5.0
    )
    assert silica[1] > 0.0
    assert silica[3] > 0.0
    assert silica[4] > 0.0


def test_peak_heating_uses_local_altitude_air_density():
    grid = Grid.create()
    mass = np.zeros((36, 20))
    mass[18, 2] = 1e7
    mass[18, 8] = 1e7
    rates = local_heating_rate_k_day(mass, grid, 1.0)
    assert rates[18, 8] > rates[18, 2]
    assert np.count_nonzero(rates) == 2


def test_grid_refinement_is_finite_and_bounded():
    config = InjectionConfig(rate_tg_yr=2.0)
    coarse = simulate(config, n_years=2, grid=Grid.create(18, 10, 8))
    fine = simulate(config, n_years=2, grid=Grid.create(36, 20, 8))
    assert np.isfinite(coarse["forcing_w_m2"])
    assert abs(coarse["forcing_w_m2"] - fine["forcing_w_m2"]) < 1.0


def test_coagulation_conserves_sectional_mass():
    grid = Grid.create()
    mass = np.zeros((36, 20, 8))
    mass[18, 5, 3] = 1e9
    before = float(mass.sum())
    _coagulate(mass, grid, MATERIALS["silica"].density_kg_m3, 30 * 24 * 3600.0)
    assert np.isclose(float(mass.sum()), before, rtol=1e-14)
    assert np.all(mass >= 0.0)


def test_burden_matches_rate_times_reported_lifetime():
    config = InjectionConfig(rate_tg_yr=5.0, material="silica", radius_nm=100.0)
    result = simulate(config, n_years=3)
    estimated_burden = config.rate_tg_yr * result["lifetime_years"] * 1e9
    assert np.isclose(result["total_burden_kg"], estimated_burden, rtol=1e-12)
    assert 0.0 < result["mean_heating_rate_k_day"]
    assert 0.0 < result["global_mean_heating_rate_k_day"]
    assert (
        result["global_mean_heating_rate_k_day"]
        < result["mean_heating_rate_k_day"]
    )
    assert result["max_heating_rate_k_day"] >= result["mean_heating_rate_k_day"]
    assert 0.1 < abs(result["forcing_w_m2"]) < 5.0


def test_mid_stratosphere_injection_mean_altitude_stays_above_bottom():
    grid = Grid.create()
    result = simulate(
        InjectionConfig(latitude_deg=0.0, altitude_km=20.0, rate_tg_yr=5.0),
        n_years=3,
        grid=grid,
    )
    latitude_altitude_mass = result["mass_field_kg"].sum(axis=0)
    mean_altitude = float(
        np.dot(latitude_altitude_mass, grid.altitude_km) / latitude_altitude_mass.sum()
    )
    assert mean_altitude > grid.altitude_edges_km[0]


def test_reference_air_density_decreases_exponentially_with_altitude():
    assert 0.0 < air_density_kg_m3(35.0) < air_density_kg_m3(15.0)
