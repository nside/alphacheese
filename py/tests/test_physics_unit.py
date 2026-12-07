"""Unit tests for 1D stretched grid, diffusion, pH buffer, kinetics, and partitioning."""

from __future__ import annotations

import numpy as np
import pytest

from alphacheese_py.aroma.openpom import OpenPOMCatalogue, cosine_similarity, oav_weight
from alphacheese_py.sim.grid import crank_nicolson_step, make_stretched_grid
from alphacheese_py.sim.kinetics import load_strain_kinetics, monod_uptake_cap, rosso_cardinal
from alphacheese_py.sim.lp_solver import PersistentHighsSolver, load_compiled_gem
from alphacheese_py.sim.partitioning import (
    compute_headspace_oav,
    compute_nh3_headspace_ppmv,
    load_odorant_specs,
)
from alphacheese_py.sim.ph_buffer import (
    aw_from_moisture_and_nacl,
    equilibrium_surface_moisture,
    solve_ph_scalar,
)


def test_stretched_grid_geometry_and_mass_conservation() -> None:
    grid = make_stretched_grid(half_thickness_mm=20.0, n_shells=10, surface_dz_mm=0.25)
    assert grid.n_shells == 10
    assert grid.dz_mm[0] == pytest.approx(0.25, rel=0.02)
    assert np.all(np.diff(grid.dz_mm) > 0.0)
    assert grid.dz_mm.sum() == pytest.approx(20.0, rel=1e-9)
    assert grid.volume_weights.sum() == pytest.approx(1.0, rel=1e-12)

    # Pure Neumann (zero-flux) diffusion must conserve total solute mass to machine precision
    c0 = np.zeros(grid.n_shells)
    c0[0] = 100.0
    c0[-1] = 20.0
    mass0 = float(np.dot(c0, grid.dz_m))
    c1 = crank_nicolson_step(c0, grid, d_eff_m2_s=3.0e-10, dt_s=3600.0)
    mass1 = float(np.dot(c1, grid.dz_m))
    assert mass1 == pytest.approx(mass0, rel=1e-12)
    assert np.all(c1 >= 0.0)

    # 2D vectorized diffusion must match 1D solve identically and conserve mass per column
    c_mat = np.column_stack([c0, c0[::-1]])
    c_mat_1 = crank_nicolson_step(c_mat, grid, d_eff_m2_s=3.0e-10, dt_s=3600.0)
    assert np.allclose(c_mat_1[:, 0], c1, rtol=1e-12, atol=1e-12)
    assert float(np.dot(c_mat_1[:, 1], grid.dz_m)) == pytest.approx(
        float(np.dot(c_mat[:, 1], grid.dz_m)), rel=1e-12
    )

    # Stiff Robin O2 BC with implicit sink must stay strictly within [0, c_eq] (no overshoot)
    o2 = np.full(grid.n_shells, 0.05)
    o2_next = crank_nicolson_step(
        o2,
        grid,
        d_eff_m2_s=7.5e-10,
        dt_s=14400.0,
        surface_k_m_s=8.0e-5,
        surface_c_eq=0.27,
        linear_sink_s=np.full(grid.n_shells, 1e-3),
    )
    assert np.all(o2_next >= 0.0)
    assert np.all(o2_next <= 0.27 + 1e-12)


def test_ph_buffer_calibration_and_monotonicity() -> None:
    ph_milk = solve_ph_scalar(
        lactate_mM=1.5, nh4_mM=1.5, acetate_mM=0.2, propionate_mM=0.0, citrate_mM=9.0, temp_c=30.0
    )
    ph_acid = solve_ph_scalar(
        lactate_mM=130.0, nh4_mM=2.0, acetate_mM=0.5, propionate_mM=0.0, citrate_mM=9.0, temp_c=20.0
    )
    ph_rind = solve_ph_scalar(
        lactate_mM=15.0, nh4_mM=25.0, acetate_mM=0.5, propionate_mM=0.0, citrate_mM=4.0, temp_c=14.0
    )

    assert 6.60 <= ph_milk <= 6.70
    assert 5.00 <= ph_acid <= 5.25
    assert 6.80 <= ph_rind <= 7.60
    assert ph_acid < ph_milk < ph_rind


def test_aw_and_rh_coupling() -> None:
    m_high = equilibrium_surface_moisture(95.0, base_moisture=0.50)
    m_low = equilibrium_surface_moisture(75.0, base_moisture=0.50)
    assert m_high > m_low

    aw_unsalted = aw_from_moisture_and_nacl(np.array([0.48]), np.array([20.0]))[0]
    aw_salted = aw_from_moisture_and_nacl(np.array([0.48]), np.array([1000.0]))[0]
    assert aw_salted < aw_unsalted < 0.998


def test_cardinal_inhibition_edge_cases() -> None:
    # Exact boundary zeros
    assert rosso_cardinal(5.75, 5.75, 7.0, 8.8) == 0.0
    assert rosso_cardinal(5.10, 5.75, 7.0, 8.8) == 0.0
    assert rosso_cardinal(8.80, 5.75, 7.0, 8.8) == 0.0
    assert rosso_cardinal(7.00, 5.75, 7.0, 8.8) == pytest.approx(1.0, abs=1e-9)

    # Zero-concentration and fair-share edge cases
    assert monod_uptake_cap(10.0, 2.0, 0.0, 1.0, 100.0) == 0.0
    assert monod_uptake_cap(10.0, 2.0, 50.0, 1.0, 0.5) == pytest.approx(0.5)

    # B. linens must be strictly suppressed at curd pH 5.15 while D. hansenii stays active
    kins = load_strain_kinetics()
    bl = kins["brevibacterium_linens_smq1335"]
    dh = kins["debaryomyces_hansenii_lu2021"]
    assert rosso_cardinal(5.15, bl.ph_min, bl.ph_opt, bl.ph_max) == 0.0
    assert rosso_cardinal(5.15, dh.ph_min, dh.ph_opt, dh.ph_max) > 0.70


def test_partitioning_ph_speciation_and_zero_inputs() -> None:
    specs = load_odorant_specs()
    assert len(specs) >= 34

    # Zero concentration yields zero headspace and zero OAV
    z = compute_headspace_oav(specs["diacetyl"], 0.0, ph=5.2, temp_c=20.0)
    assert z.headspace_ppmv == 0.0
    assert z.oav == 0.0

    # Weak acid (butyric acid) is MORE volatile at low pH than high pH
    but_low = compute_headspace_oav(specs["butyric_acid"], 50000.0, ph=5.0, temp_c=20.0)
    but_high = compute_headspace_oav(specs["butyric_acid"], 50000.0, ph=7.0, temp_c=20.0)
    assert but_low.headspace_ppmv > but_high.headspace_ppmv * 10.0

    # Ammonia is MUCH MORE volatile at high pH than low pH
    nh3_low = compute_nh3_headspace_ppmv(20.0, ph=5.2, temp_c=20.0, specs=specs)
    nh3_high = compute_nh3_headspace_ppmv(20.0, ph=7.2, temp_c=20.0, specs=specs)
    assert nh3_high > nh3_low * 50.0


def test_lp_solver_atpm_starvation_slack_and_basis_reuse() -> None:
    gem = load_compiled_gem("debaryomyces_hansenii_lu2021")
    assert gem.atpm_lb > 0.0
    solver = PersistentHighsSolver(gem, warm_start=True)

    # Normal aerobic lactate growth
    r_grow = solver.solve({"lactate": 10.0, "o2": 20.0, "nh4": 3.0}, gamma_env=1.0)
    assert r_grow.feasible
    assert r_grow.mu > 0.10
    assert r_grow.atpm_deficit == pytest.approx(0.0, abs=1e-6)

    # Total substrate starvation: must remain FEASIBLE with mu == 0 via ATPM slack
    r_starve = solver.solve({"lactate": 0.0, "o2": 0.0, "nh4": 0.0}, gamma_env=1.0)
    assert r_starve.feasible
    assert r_starve.mu == 0.0
    assert r_starve.atpm_deficit == pytest.approx(gem.atpm_lb, rel=1e-3)

    # Recovery after starvation reuses persistent solver cleanly
    r_rec = solver.solve({"lactate": 8.0, "o2": 16.0, "nh4": 3.0}, gamma_env=1.0)
    assert r_rec.feasible
    assert r_rec.mu > 0.08


def test_openpom_coverage_and_oav_weighting() -> None:
    cat = OpenPOMCatalogue()
    specs = load_odorant_specs()
    organic = [s for s in specs.values() if s.category != "inorganic_defect"]
    hits = sum(1 for s in organic if cat.lookup(s.canonical_smiles) is not None)
    assert hits == len(organic)
    assert oav_weight(0.0) == 0.0
    assert oav_weight(0.1) == 0.0
    assert oav_weight(10.0) > oav_weight(1.0) > 0.0

    e1 = cat.lookup_unit(specs["2_heptanone"].canonical_smiles)
    e2 = cat.lookup_unit(specs["methanethiol"].canonical_smiles)
    assert e1 is not None and e2 is not None
    # Centered OpenPOM separates methyl ketones from sulfur compounds strongly
    assert cosine_similarity(e1, e2) < 0.5


def test_zero_inoculum_and_dry_cave_edge_cases() -> None:
    from alphacheese_py.sim.engine import run_simulation
    from alphacheese_py.sim.recipes import CultureSpec, GeometrySpec, RecipeSpec, StageSpec

    rec_zero = RecipeSpec(
        id="zero_inoc",
        display_name="Zero inoculum",
        expected_family=None,
        geometry=GeometrySpec(),
        cultures=[CultureSpec("lactococcus_lactis_inf517", "paste", 0.0)],
        stages=[StageSpec("hold", 24.0, 30.0, 88.0)],
    )
    s_zero = run_simulation(rec_zero)
    assert s_zero.stats["total_lp_calls"] == 0
    assert s_zero.guards["ph_at_24h"]["passed"] is False
    assert s_zero.guards["all_passed"] is False

    rec_dry = RecipeSpec(
        id="dry_cave",
        display_name="Dry cave",
        expected_family=None,
        geometry=GeometrySpec(),
        cultures=[CultureSpec("lactococcus_lactis_inf517", "paste", 0.05)],
        stages=[
            StageSpec("acid", 24.0, 30.0, 88.0),
            StageSpec("dry", 240.0, 14.0, 55.0),
        ],
    )
    s_dry = run_simulation(rec_dry)
    assert s_dry.moisture[-1, 0] < s_dry.moisture[-1, -1] - 0.10
    assert s_dry.aw[-1, 0] < s_dry.aw[-1, -1] - 0.01

