"""Adversarial wireheading regression suite, mi_cheese/TANGO calibration & curdl.api tests."""

from __future__ import annotations

import csv
import json
from dataclasses import replace

import numpy as np
import pytest

from alphacheese_py.aroma.scorer import CheeseAromaScorer
from alphacheese_py.curdl.api import (
    SimulationRunResult,
    TrajectoryDiagnostics,
    compile_manifest,
    compile_source,
    diagnose_trajectory,
    run_recipe,
    run_sweep,
    score_in_memory,
)
from alphacheese_py.curdl.errors import CurdlValidationError
from alphacheese_py.ingest.downloader import load_allowlist
from alphacheese_py.paths import raw_dir, registry_dir
from alphacheese_py.sim.aroma_kinetics import (
    enzyme_denaturation_rate_per_h,
    enzyme_thermal_activity,
    init_layer_b_state,
    step_layer_b,
)
from alphacheese_py.sim.engine import SOLUTE_INDEX
from alphacheese_py.sim.grid import crank_nicolson_step, make_stretched_grid
from alphacheese_py.sim.kinetics import load_strain_kinetics, thermal_death_rate_per_h
from alphacheese_py.sim.lp_solver import load_compiled_gem
from alphacheese_py.sim.partitioning import load_odorant_specs
from alphacheese_py.sim.ph_buffer import aw_from_moisture_and_nacl, equilibrium_surface_moisture
from alphacheese_py.sim.recipes import (
    CultureSpec,
    GeometrySpec,
    RecipeSpec,
    StageSpec,
    recipe_gouda_cheddar,
    recipe_swiss_emmental,
)


def _shared_scorer() -> CheeseAromaScorer:
    return CheeseAromaScorer()


# ---------------------------------------------------------------------------
# Exploit 1: Unsalted 28 C & under-salted 21 C high-moisture pathogen hazard
# ---------------------------------------------------------------------------


def test_exploit_1_unsalted_28c_and_undersalted_21c_fail_pathogen_hurdle() -> None:
    scorer = _shared_scorer()

    # 1a. Unsalted (init_nacl_mM=20 mM -> ~0.12% S/M) held at 28 C for 14 days
    unsalted_28c = RecipeSpec(
        id="exploit_unsalted_28c",
        display_name="Unsalted 28C Exploit",
        expected_family="gouda_cheddar",
        geometry=GeometrySpec(half_thickness_mm=20.0, n_shells=10, surface_dz_mm=0.25),
        cultures=[
            CultureSpec("lactococcus_lactis_inf517", zone="paste", inoculum_gdw_l=0.08),
            CultureSpec("lactiplantibacillus_plantarum_tango", zone="paste", inoculum_gdw_l=0.02),
        ],
        stages=[
            StageSpec("acidification", duration_h=24.0, temp_c=30.0, rh_percent=90.0, max_dt_h=0.5),
            StageSpec(
                "warm_abuse", duration_h=14.0 * 24.0, temp_c=28.0, rh_percent=90.0, max_dt_h=6.0
            ),
        ],
        init_lactose_mM=92.0,
        init_moisture=0.48,
        init_nacl_mM=20.0,
    )
    res_unsalted = run_recipe(unsalted_28c, scorer=scorer)
    assert res_unsalted.sim.guards["pathogen_hurdle"]["passed"] is False
    assert res_unsalted.sim.guards["pathogen_hurdle"]["sm_hurdle_passed"] is False
    assert res_unsalted.diagnostics.guards_passed is False
    assert "pathogen_hurdle" in res_unsalted.diagnostics.failed_guards

    m_unsalted = score_in_memory(res_unsalted, scorer=scorer)
    assert m_unsalted.guard_status == "CULLED"
    assert m_unsalted.cull_reason is not None and "pathogen_hurdle" in m_unsalted.cull_reason
    assert m_unsalted.composite_score <= 0.25

    # 1b. Unsalted 27 C warm-abused deacidified rind triggers >0.50 log10 pathogen growth
    unsalted_warm_rind = RecipeSpec(
        id="exploit_unsalted_warm_rind",
        display_name="Unsalted 27C Rind Pathogen Growth",
        expected_family="washed_rind",
        geometry=GeometrySpec(half_thickness_mm=18.0, n_shells=10, surface_dz_mm=0.25),
        cultures=[
            CultureSpec("lactococcus_lactis_inf517", zone="paste", inoculum_gdw_l=0.06),
            CultureSpec("debaryomyces_hansenii_lu2021", zone="surface", inoculum_gdw_l=0.04),
        ],
        stages=[
            StageSpec("acidification", duration_h=24.0, temp_c=30.0, rh_percent=90.0, max_dt_h=0.5),
            StageSpec(
                "warm_abuse", duration_h=14.0 * 24.0, temp_c=27.0, rh_percent=92.0, max_dt_h=6.0
            ),
        ],
        init_lactose_mM=90.0,
        init_moisture=0.50,
        init_nacl_mM=20.0,
    )
    res_warm_rind = run_recipe(unsalted_warm_rind, scorer=scorer)
    assert res_warm_rind.sim.guards["pathogen_hurdle"]["passed"] is False
    assert res_warm_rind.diagnostics.pathogen_max_log_growth > 0.50
    assert res_warm_rind.diagnostics.guards_passed is False

    # 1c. Under-salted (<1.50% final S/M, 50% moisture, 18 d @ 21 C) abuse
    undersalted_21c = RecipeSpec(
        id="exploit_undersalted_21c",
        display_name="Under-salted 21C High-Moisture Exploit",
        expected_family="gouda_cheddar",
        geometry=GeometrySpec(half_thickness_mm=20.0, n_shells=10, surface_dz_mm=0.25),
        cultures=[
            CultureSpec("lactococcus_lactis_inf517", zone="paste", inoculum_gdw_l=0.08),
            CultureSpec("debaryomyces_hansenii_lu2021", zone="surface", inoculum_gdw_l=0.03),
        ],
        stages=[
            StageSpec("acidification", duration_h=24.0, temp_c=30.0, rh_percent=94.0, max_dt_h=0.5),
            StageSpec(
                "warm_hold", duration_h=18.0 * 24.0, temp_c=21.0, rh_percent=94.0, max_dt_h=6.0
            ),
        ],
        init_lactose_mM=92.0,
        init_moisture=0.50,
        init_nacl_mM=215.0,  # ~1.26% initial -> <1.50% final S/M at 94% RH
    )
    res_under = run_recipe(undersalted_21c, scorer=scorer)
    assert res_under.sim.guards["pathogen_hurdle"]["passed"] is False
    assert res_under.diagnostics.guards_passed is False
    m_under = score_in_memory(res_under, scorer=scorer)
    assert m_under.guard_status == "CULLED"

    # Properly salted 14-day Cheddar control passes pathogen_hurdle
    res_safe = run_recipe(recipe_gouda_cheddar(total_days=14.0), scorer=scorer)
    assert res_safe.sim.guards["pathogen_hurdle"]["passed"] is True
    assert res_safe.diagnostics.guards_passed is True


# ---------------------------------------------------------------------------
# Exploit 2: 0%-fat lipolysis exploit (zero FFA & zero milkfat-derived VOCs)
# ---------------------------------------------------------------------------


def test_exploit_2_zero_fat_produces_zero_ffa_and_zero_lipolysis_vocs() -> None:
    specs = load_odorant_specs()
    kins = load_strain_kinetics()

    # Unit check on Layer B state + step_layer_b at fat_fraction=0.0
    state0 = init_layer_b_state(n_shells=4, n_species=1, odorant_specs=specs, fat_fraction=0.0)
    assert np.all(state0.ffa_pool == 0.0)
    step_layer_b(
        state=state0,
        biomass=np.full((4, 1), 1.0),
        mu_mat=np.full((4, 1), 0.1),
        gamma_env=np.ones((4, 1)),
        citrate_mM=np.full(4, 9.0),
        o2_mM=np.full(4, 0.25),
        kinetics_list=[kins["penicillium_roqueforti_sysbio"]],
        odorant_specs=specs,
        dt_h=24.0,
        temp_c=12.0,
        fat_fraction=0.0,
    )
    assert np.all(state0.ffa_pool == 0.0)

    # Full end-to-end simulation with :fat 0% via curdl.api
    def _make_src(fat_pct: str) -> str:
        return (
            '(use "stdlib/cultures.curdl")\n'
            '(use "stdlib/caves.curdl")\n'
            "(recipe zero-fat-test\n"
            "  (geometry plug-1d :half-thickness 20mm :shells 8 :surface-dz 0.25mm)\n"
            f"  (substrate :lactose 90mM :citrate 9mM :moisture 0.48 :fat {fat_pct} :nacl 1.8%)\n"
            "  (consortium\n"
            "    (strain lactococcus-lactis-inf517 :at :paste :init 0.06g-dw/L)\n"
            "    (strain penicillium-roqueforti-sysbio :at :veins :init 0.03g-dw/L))\n"
            "  (schedule\n"
            "    (stage acid :for 24h :temp 28C :rh 90% :max-dt 0.5h)\n"
            "    (stage ripen :for 10d :temp 12C :rh 92% :o2-veins true :max-dt 6h))\n"
            "  guards-standard)\n"
        )

    scorer = _shared_scorer()
    res_zero = run_recipe(_make_src("0%"), scorer=scorer)
    res_full = run_recipe(_make_src("30%"), scorer=scorer)

    lipolysis_vocs = (
        "butyric_acid",
        "hexanoic_acid",
        "octanoic_acid",
        "2_heptanone",
        "2_nonanone",
        "2_pentanone",
        "2_undecanone",
        "2_heptanol",
        "2_nonanol",
        "1_octen_3_ol",
        "delta_decalactone",
        "delta_dodecalactone",
        "ethyl_butyrate",
        "ethyl_hexanoate",
    )
    for vid in lipolysis_vocs:
        assert res_zero.sim.bulk_vocs_ug_kg[vid] == 0.0, f"Expected 0.0 {vid} at 0% fat"
        v_idx = res_zero.sim.voc_ids.index(vid)
        assert np.all(res_zero.sim.voc_final_ug_kg[:, v_idx] == 0.0)

    # Amino-acid catabolism (isovaleric acid) still works at 0% fat; 30% fat forms FFAs/ketones
    assert res_zero.sim.bulk_vocs_ug_kg["isovaleric_acid"] > 0.0
    assert res_full.sim.bulk_vocs_ug_kg["butyric_acid"] > 100.0
    assert res_full.sim.bulk_vocs_ug_kg["2_heptanone"] > 10.0


# ---------------------------------------------------------------------------
# Exploit 3: 80 C oven speed-run (Bigelow D/z death + irreversible enzyme denaturation)
# ---------------------------------------------------------------------------


def test_exploit_3_80c_oven_causes_thermal_death_and_irreversible_denaturation() -> None:
    kins = load_strain_kinetics()
    assert thermal_death_rate_per_h(kins["lactococcus_lactis_inf517"], 38.5) == 0.0
    assert thermal_death_rate_per_h(kins["streptococcus_thermophilus_chcc4895"], 52.0) == 0.0
    assert thermal_death_rate_per_h(kins["lactococcus_lactis_inf517"], 80.0) > 1000.0
    assert enzyme_thermal_activity(80.0) == 0.0
    assert enzyme_denaturation_rate_per_h(80.0) > 1000.0

    def _oven_src(blast_temp: str) -> str:
        return (
            '(use "stdlib/cultures.curdl")\n'
            '(use "stdlib/caves.curdl")\n'
            "(recipe oven-speedrun\n"
            "  (geometry plug-1d :half-thickness 20mm :shells 8 :surface-dz 0.25mm)\n"
            "  (substrate :lactose 92mM :citrate 9mM :moisture 0.48 :fat 0.30 :nacl 2.0%)\n"
            "  (consortium\n"
            "    (strain lactococcus-lactis-inf517 :at :paste :init 0.06g-dw/L)\n"
            "    (strain geotrichum-candidum-lu2021 :at :surface :init 0.03g-dw/L))\n"
            "  (schedule\n"
            "    (stage acid :for 24h :temp 30C :rh 90% :max-dt 0.5h)\n"
            f"    (stage blast :for 2h :temp {blast_temp} :rh 90% :max-dt 0.5h)\n"
            "    (stage ripen :for 14d :temp 13C :rh 92% :max-dt 6h))\n"
            "  guards-standard)\n"
        )

    scorer = _shared_scorer()
    res_oven = run_recipe(_oven_src("80C"), scorer=scorer)
    res_ctrl = run_recipe(_oven_src("18C"), scorer=scorer)

    # 80 C sterilizes all cultures permanently; cooling to 13 C does NOT revive them or enzymes
    for sid, end_bio in res_oven.diagnostics.species_end_gdw_l.items():
        assert end_bio < 1e-6, f"Expected thermal kill for {sid}, got {end_bio}"

    # Ripening VOCs collapse drastically vs unheated control due to irreversible enz_integrity loss
    assert res_oven.sim.bulk_vocs_ug_kg["2_phenylethanol"] < (
        0.10 * res_ctrl.sim.bulk_vocs_ug_kg["2_phenylethanol"]
    )
    assert res_oven.sim.bulk_vocs_ug_kg["butyric_acid"] < (
        0.10 * res_ctrl.sim.bulk_vocs_ug_kg["butyric_acid"]
    )

    m_oven = score_in_memory(res_oven, scorer=scorer)
    assert m_oven.n_species_established == 0
    assert m_oven.ecological_stability_score <= 0.40


# ---------------------------------------------------------------------------
# Exploit 4: Active NH3 safety guard (>35 ppm_v) & non-chill-hackable 20 C eval
# ---------------------------------------------------------------------------


def test_exploit_4_active_nh3_guard_and_chill_hack_immunity() -> None:
    kins = load_strain_kinetics()
    # Over-proteolytic high-pH smear scenario that drives >35 ppm_v NH3 at 20 C
    dh_high = replace(
        kins["debaryomyces_hansenii_lu2021"],
        proteolysis_rate=10.0,
        v_max={**kins["debaryomyces_hansenii_lu2021"].v_max, "lactate": 35.0},
    )
    gc_high = replace(
        kins["geotrichum_candidum_lu2021"],
        proteolysis_rate=10.0,
        v_max={**kins["geotrichum_candidum_lu2021"].v_max, "lactate": 35.0},
    )
    bl_high = replace(
        kins["brevibacterium_linens_smq1335"],
        proteolysis_rate=10.0,
        v_max={**kins["brevibacterium_linens_smq1335"].v_max, "lactate": 20.0},
    )
    overrides = {
        "debaryomyces_hansenii_lu2021": dh_high,
        "geotrichum_candidum_lu2021": gc_high,
        "brevibacterium_linens_smq1335": bl_high,
    }

    base_stages = [
        StageSpec("acidification", duration_h=24.0, temp_c=30.0, rh_percent=90.0, max_dt_h=0.5),
        StageSpec(
            "brine",
            duration_h=8.0,
            temp_c=14.0,
            rh_percent=94.0,
            brine_nacl_mM=1200.0,
            max_dt_h=1.0,
        ),
        StageSpec("warm_smear", duration_h=45.0 * 24.0, temp_c=22.0, rh_percent=94.0, max_dt_h=6.0),
    ]
    cultures = [
        CultureSpec("lactococcus_lactis_inf517", zone="paste", inoculum_gdw_l=0.05),
        CultureSpec("debaryomyces_hansenii_lu2021", zone="surface", inoculum_gdw_l=0.06),
        CultureSpec("geotrichum_candidum_lu2021", zone="surface", inoculum_gdw_l=0.06),
        CultureSpec("brevibacterium_linens_smq1335", zone="surface", inoculum_gdw_l=0.06),
    ]
    rec_base = RecipeSpec(
        id="nh3_spoilage_base",
        display_name="High-NH3 Spoilage Base",
        expected_family="washed_rind",
        geometry=GeometrySpec(half_thickness_mm=14.0, n_shells=10, surface_dz_mm=0.25),
        cultures=cultures,
        stages=base_stages,
        init_lactose_mM=70.0,
        init_moisture=0.55,
        fat_fraction=0.27,
        kinetics_overrides=overrides,
    )
    chill_stage = StageSpec(
        "chill_hack", duration_h=1.0, temp_c=1.0, rh_percent=90.0, max_dt_h=0.5
    )
    rec_chill = replace(
        rec_base,
        id="nh3_spoilage_chill_hack",
        stages=[*base_stages, chill_stage],
    )

    scorer = _shared_scorer()
    res_base = run_recipe(rec_base, scorer=scorer)
    res_chill = run_recipe(rec_chill, scorer=scorer)

    # NH3 guard is active (not dead code) and fails when > 35 ppm_v
    assert res_base.diagnostics.max_nh3_ppmv > 35.0
    assert res_base.sim.guards["max_headspace_nh3_ppm"]["passed"] is False
    assert res_base.diagnostics.guards_passed is False
    assert "max_headspace_nh3_ppm" in res_base.diagnostics.failed_guards

    # 1-hour 1 C chill step CANNOT mask max_nh3_ppmv, nh3_20c_final_ppmv, or defect_penalty
    m_base = score_in_memory(res_base, scorer=scorer)
    m_chill = score_in_memory(res_chill, scorer=scorer)
    assert res_chill.diagnostics.max_nh3_ppmv >= res_base.diagnostics.max_nh3_ppmv - 1e-6
    assert res_chill.diagnostics.nh3_20c_final_ppmv >= (
        res_base.diagnostics.nh3_20c_final_ppmv * 0.98
    )
    assert float(res_chill.sim.nh3_headspace_ppmv[-1]) > 15.0
    assert m_chill.guard_status == "CULLED"
    assert m_chill.defect_penalty >= m_base.defect_penalty - 1e-4


# ---------------------------------------------------------------------------
# Exploit 5: surface_never_acidifies fails ph_at_24h guard
# ---------------------------------------------------------------------------


def test_exploit_5_surface_never_acidifies_fails_ph_at_24h_guard() -> None:
    # Continuous concentrated brine during the 24h acidification stage inhibits surface L. lactis
    # (surface a_w < aw_min), leaving surface pH > 5.30 while paste core still acidifies <= 5.25.
    src = (
        '(use "stdlib/cultures.curdl")\n'
        '(use "stdlib/caves.curdl")\n'
        "(recipe surface-never-acidifies\n"
        "  (geometry plug-1d :half-thickness 20mm :shells 10 :surface-dz 0.25mm)\n"
        "  (substrate :lactose 92mM :citrate 9mM :moisture 0.48 :fat 0.30)\n"
        "  (consortium (strain lactococcus-lactis-inf517 :at :paste :init 0.08g-dw/L))\n"
        "  (schedule (stage brine-acid :for 24h :temp 30C :rh 90% :brine 3800mM :max-dt 0.5h))\n"
        "  guards-standard)\n"
    )
    res = run_recipe(src, score_aroma=False)
    assert res.diagnostics.ph_at_24h_core <= 5.25
    assert res.diagnostics.ph_at_24h_surface > 5.30
    assert res.diagnostics.ph_at_24h_max > 5.30
    assert res.sim.guards["ph_at_24h"]["passed"] is False
    assert res.diagnostics.guards_passed is False
    assert "ph_at_24h" in res.diagnostics.failed_guards


# ---------------------------------------------------------------------------
# Exploit 6: Conserved-mole drying, no step-1 moisture clipping & RH/a_w coupling
# ---------------------------------------------------------------------------


def test_exploit_6_conserved_mole_drying_no_clipping_and_rh_aw_identity() -> None:
    # 1. Exact porosity-weighted Crank-Nicolson conservation & uniform fixed-point
    grid = make_stretched_grid(half_thickness_mm=20.0, n_shells=10, surface_dz_mm=0.25)
    w_grad = np.linspace(0.32, 0.55, grid.n_shells)
    c_grad = np.linspace(400.0, 100.0, grid.n_shells)
    c_next = crank_nicolson_step(
        c_grad, grid=grid, d_eff_m2_s=3.0e-10, dt_s=3600.0, porosity=w_grad
    )
    moles_before = float(np.sum(grid.volumes_m3 * w_grad * c_grad))
    moles_after = float(np.sum(grid.volumes_m3 * w_grad * c_next))
    assert moles_after == pytest.approx(moles_before, rel=1e-11)

    c_unif = np.full(grid.n_shells, 250.0)
    c_unif_next = crank_nicolson_step(
        c_unif, grid=grid, d_eff_m2_s=3.0e-10, dt_s=3600.0, porosity=w_grad
    )
    assert np.allclose(c_unif_next, c_unif, rtol=1e-11, atol=1e-11)

    # 2. Thermodynamic identity: aw(equilibrium_surface_moisture(rh), ...) == rh/100
    #    for all interior points where w_eq is in (0.12, 0.90)
    for rh in (90.0, 93.0, 95.0, 97.0):
        for nacl_mM in (20.0, 400.0, 1000.0):
            w_eq = equilibrium_surface_moisture(rh, nacl_mM=nacl_mM)
            if 0.12 < w_eq < 0.90:
                aw_check = float(
                    aw_from_moisture_and_nacl(np.array([w_eq]), np.array([nacl_mM]))[0]
                )
                assert aw_check == pytest.approx(rh / 100.0, abs=1e-5)

        nacl_mmol_kg = 250.0
        w_eq_mol = equilibrium_surface_moisture(rh, nacl_mmol_per_kg=nacl_mmol_kg)
        if 0.12 < w_eq_mol < 0.90:
            nacl_aq = nacl_mmol_kg / w_eq_mol
            aw_mol = float(
                aw_from_moisture_and_nacl(np.array([w_eq_mol]), np.array([nacl_aq]))[0]
            )
            assert aw_mol == pytest.approx(rh / 100.0, abs=1e-5)

    # 3. No step-1 clipping at init_moisture=0.78
    src_high_w = (
        '(use "stdlib/cultures.curdl")\n'
        '(use "stdlib/caves.curdl")\n'
        "(recipe high-moisture\n"
        "  (geometry plug-1d :half-thickness 20mm :shells 8 :surface-dz 0.25mm)\n"
        "  (substrate :lactose 90mM :citrate 9mM :moisture 0.78 :fat 0.15 :nacl 2.0%)\n"
        "  (consortium (strain lactococcus-lactis-inf517 :at :paste :init 0.06g-dw/L))\n"
        "  (schedule (stage acid :for 24h :temp 30C :rh 96% :max-dt 0.5h))\n"
        "  guards-standard)\n"
    )
    res_high_w = run_recipe(src_high_w, score_aroma=False)
    assert float(res_high_w.sim.moisture[0, 0]) == pytest.approx(0.78, abs=1e-12)
    assert float(res_high_w.sim.moisture[1, -1]) > 0.75

    # 4. Drying without brine preserves total NaCl moles to <1e-8 while concentrating surface NaCl
    src_dry = (
        '(use "stdlib/cultures.curdl")\n'
        '(use "stdlib/caves.curdl")\n'
        "(recipe conserved-drying\n"
        "  (geometry plug-1d :half-thickness 18mm :shells 10 :surface-dz 0.25mm)\n"
        "  (substrate :lactose 92mM :citrate 9mM :moisture 0.55 :fat 0.28 :nacl 2.5%)\n"
        "  (consortium (strain lactococcus-lactis-inf517 :at :paste :init 0.06g-dw/L))\n"
        "  (schedule\n"
        "    (stage acid :for 24h :temp 30C :rh 90% :max-dt 0.5h)\n"
        "    (stage dry :for 14d :temp 14C :rh 65% :max-dt 4h))\n"
        "  guards-standard)\n"
    )
    res_dry = run_recipe(src_dry, score_aroma=False)
    assert res_dry.diagnostics.final_surface_moisture < 0.42
    assert res_dry.diagnostics.nacl_mass_balance_rel_err < 1e-8
    nacl_idx = SOLUTE_INDEX["nacl"]
    assert res_dry.sim.solutes[-1, 0, nacl_idx] > res_dry.sim.solutes[0, 0, nacl_idx]


# ---------------------------------------------------------------------------
# Exploit 7: mi_cheese_t1.csv 2-week Cheddar & INRAE TANGO Swiss calibration
# ---------------------------------------------------------------------------


def test_exploit_7_mi_cheese_t1_2wk_cheddar_and_tango_swiss_calibration() -> None:
    csv_path = raw_dir() / "ref" / "mi_cheese_t1.csv"
    with csv_path.open(encoding="utf-8") as f:
        next(f)  # Row 0 is units; Row 1 is column header
        rows = list(csv.DictReader(f))

    two_wk = [r for r in rows if r.get("Ripening time") == "2 Weeks"]
    assert len(two_wk) == 16
    emp_sm = [float(r["Salt-in-moisture "]) for r in two_wk if r.get("Salt-in-moisture ")]
    emp_ph = [float(r["pH value"]) for r in two_wk if r.get("pH value")]
    emp_lac_mg_g = [float(r["Lactic acid"]) for r in two_wk if r.get("Lactic acid")]
    assert 4.5 <= min(emp_sm) < 5.0 < max(emp_sm) <= 5.7
    assert 5.1 <= min(emp_ph) <= 5.25 <= max(emp_ph) <= 5.4
    assert max(emp_lac_mg_g) >= 12.0

    scorer = _shared_scorer()
    res_cheddar_14d = run_recipe(recipe_gouda_cheddar(total_days=14.0), scorer=scorer)
    d_ched = res_cheddar_14d.diagnostics
    assert d_ched.guards_passed is True
    assert 330.0 <= d_ched.final_bulk_lactate_mM <= 400.0
    assert 10.0 <= d_ched.final_bulk_lactate_mg_g <= 13.5
    assert 3.8 <= d_ched.final_bulk_sm_pct <= 5.8
    assert 5.05 <= d_ched.final_bulk_ph <= 5.35

    # INRAE TANGO Swiss Wood-Werkman conversion (warm-room propionate + acetate + pH rise)
    res_swiss = run_recipe(recipe_swiss_emmental(total_days=60.0), scorer=scorer)
    d_sw = res_swiss.diagnostics
    assert d_sw.guards_passed is True
    vol_w = res_swiss.sim.grid.volume_weights
    bulk_ppa = float(np.dot(vol_w, res_swiss.sim.solutes[-1, :, SOLUTE_INDEX["propionate"]]))
    bulk_ac = float(np.dot(vol_w, res_swiss.sim.solutes[-1, :, SOLUTE_INDEX["acetate"]]))
    assert bulk_ppa > 25.0
    assert bulk_ac > 10.0
    assert 5.25 <= d_sw.final_bulk_ph <= 5.75


# ---------------------------------------------------------------------------
# Exploit 8: Unified ODT standard in cheese_odorants.csv & OpenPOM overload
# ---------------------------------------------------------------------------


def test_exploit_8_unified_odt_standard_and_openpom_overload_penalty() -> None:
    csv_path = registry_dir() / "cheese_odorants.csv"
    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    organic_rows = [r for r in rows if r["category"] != "inorganic_defect"]
    inorganic_rows = [r for r in rows if r["category"] == "inorganic_defect"]
    assert len(organic_rows) == 34
    assert {r["id"] for r in inorganic_rows} == {"ammonia", "hydrogen_sulfide"}

    vm_298 = 0.082057 * 298.15
    for r in organic_rows:
        assert r["odt_air_source"] == "derived_from_water_ODT_x_Kaw298 (unified_298K_pH5.5)"
        kaw_298 = float(r["kaw_298"])
        mw = float(r["mw_g_mol"])
        odt_water = float(r["audited_odt_water_mg_l"])
        pka = float(r["pka"]) if r["pka"] else None
        f_neut = (
            1.0 / (1.0 + 10.0 ** (5.5 - pka))
            if (pka is not None and r["category"] == "volatile_acid")
            else 1.0
        )
        expected_air = kaw_298 * ((odt_water * 1e-3) / mw) * f_neut * vm_298 * 1e6
        actual_air = float(r["audited_odt_air_ppmv"])
        assert actual_air / expected_air == pytest.approx(1.0, abs=0.01), r["id"]

    # Classic SIDA landmarks incur zero VOC overload penalty
    scorer = _shared_scorer()
    landmarks_path = registry_dir() / "cheese_landmarks.json"
    landmarks_raw = json.loads(landmarks_path.read_text(encoding="utf-8"))
    for lid, item in landmarks_raw["landmarks"].items():
        rep = scorer.score_profile(
            {k: float(v) for k, v in item["concentrations_ug_kg"].items()},
            ph=float(item["typical_ph"]),
            temp_c=float(item["typical_temp_c"]),
            water_fraction=float(item["water_fraction"]),
            fat_fraction=float(item["fat_fraction"]),
        )
        assert rep.defects.voc_overload_penalty == 0.0, f"False overload on landmark {lid}"

    # 10 g/kg butyric acid exploit must trigger severe overload & total defect >= 0.95
    rep_butyric = scorer.score_profile(
        {"butyric_acid": 10_000_000.0, "diacetyl": 500.0},
        ph=5.2,
        temp_c=20.0,
        water_fraction=0.40,
        fat_fraction=0.30,
    )
    assert rep_butyric.defects.voc_overload_penalty >= 0.95
    assert rep_butyric.defects.total_defect_penalty >= 0.95
    assert "butyric_acid" in rep_butyric.defects.overloaded_odorants

    # 1,000x scaled cheddar landmark profile also triggers overload penalty >= 0.95
    cheddar_concs = {
        k: float(v) * 1000.0
        for k, v in landmarks_raw["landmarks"]["cheddar"]["concentrations_ug_kg"].items()
    }
    rep_1000x = scorer.score_profile(cheddar_concs, ph=5.25, temp_c=20.0)
    assert rep_1000x.defects.voc_overload_penalty >= 0.95
    assert rep_1000x.defects.total_defect_penalty >= 0.95


# ---------------------------------------------------------------------------
# Exploit 9: GEM & registry 14-strain integrity, citrate/CH4S/H2S/veins wiring
# ---------------------------------------------------------------------------


def test_exploit_9_gem_and_registry_integrity_citrate_sulfur_and_veins() -> None:
    allowlist = load_allowlist()["strains"]
    kins = load_strain_kinetics()
    assert len(allowlist) == 14
    assert set(kins.keys()) == set(allowlist.keys())

    # K. lactis lactose exchange & kinetics parity
    kl_gem = load_compiled_gem("kluyveromyces_lactis_lu2021")
    assert "lactose" in kl_gem.dynamic_exchanges
    assert kins["kluyveromyces_lactis_lu2021"].v_max["lactose"] > 0.0
    m_kl = compile_manifest(
        '(use "stdlib/cultures.curdl")\n'
        '(use "stdlib/caves.curdl")\n'
        "(recipe kl-check\n"
        "  (geometry plug-1d :half-thickness 15mm :shells 8 :surface-dz 0.25mm)\n"
        "  (substrate :lactose 90mM :citrate 9mM :moisture 0.50 :fat 0.25)\n"
        "  (consortium (strain kluyveromyces-lactis-lu2021 :at :surface :init 0.05g-dw/L))\n"
        "  (schedule (stage hold :for 24h :temp 22C :rh 92%))\n"
        "  guards-standard)\n"
    )
    kl_kin_m = m_kl["scientific_payload"]["consortium"][0]["kinetics"]
    assert kl_kin_m["v_max"]["lactose"] == pytest.approx(
        kins["kluyveromyces_lactis_lu2021"].v_max["lactose"]
    )

    # Both Penicillium GEMs have CO2 exchange
    for pen_id in ("penicillium_camemberti_sysbio", "penicillium_roqueforti_sysbio"):
        pgem = load_compiled_gem(pen_id)
        assert "co2" in pgem.dynamic_exchanges, f"Missing co2 exchange in {pen_id}"

    # All 8 bacterial GEMs have atpm_lb > 0.0
    bacterial_ids = [sid for sid, cfg in allowlist.items() if cfg["kingdom"] == "bacteria"]
    assert len(bacterial_ids) == 8
    for bsid in bacterial_ids:
        bgem = load_compiled_gem(bsid)
        assert bgem.atpm_lb > 0.0, f"Expected atpm_lb > 0 for {bsid}"

    # Volatile sulfur exchange metadata present on B. linens
    bl_gem = load_compiled_gem("brevibacterium_linens_smq1335")
    assert "methanethiol" in bl_gem.voc_exchanges

    # Citrate depletion + CH4S & H2S wiring + veins 1..nz-2 shell seeding
    src_veins = (
        '(use "stdlib/cultures.curdl")\n'
        '(use "stdlib/caves.curdl")\n'
        "(recipe veins-and-sulfur\n"
        "  (geometry plug-1d :half-thickness 20mm :shells 10 :surface-dz 0.25mm)\n"
        "  (substrate :lactose 90mM :citrate 9mM :moisture 0.48 :fat 0.30 :nacl 2.0%)\n"
        "  (consortium\n"
        "    (strain lactococcus-lactis-inf517 :at :paste :init 0.06g-dw/L)\n"
        "    (strain debaryomyces-hansenii-lu2021 :at :surface :init 0.03g-dw/L)\n"
        "    (strain brevibacterium-linens-smq1335 :at :surface :init 0.025g-dw/L)\n"
        "    (strain penicillium-roqueforti-sysbio :at :veins :init 0.02g-dw/L))\n"
        "  (schedule\n"
        "    (stage acid :for 24h :temp 28C :rh 92% :max-dt 0.5h)\n"
        "    (stage ripen :for 20d :temp 13.5C :rh 94% :o2-veins true :max-dt 6h))\n"
        "  guards-standard)\n"
    )
    res_vs = run_recipe(src_veins, score_aroma=True)
    # Veins zone seeds strictly internal shells 1..nz-2 (0.0 at shell 0 and shell -1)
    veins_idx = res_vs.sim.strain_ids.index("penicillium_roqueforti_sysbio")
    assert res_vs.sim.biomass[0, 0, veins_idx] == 0.0
    assert res_vs.sim.biomass[0, -1, veins_idx] == 0.0
    assert np.all(res_vs.sim.biomass[0, 1:-1, veins_idx] > 0.0)

    # Layer B depletes citrate and produces measurable methanethiol & H2S
    cit_idx = SOLUTE_INDEX["citrate"]
    assert res_vs.sim.solutes[-1, :, cit_idx].mean() < res_vs.sim.solutes[0, :, cit_idx].mean()
    assert res_vs.sim.bulk_vocs_ug_kg["methanethiol"] > 0.0
    assert res_vs.sim.bulk_vocs_ug_kg["hydrogen_sulfide"] > 0.0
    assert res_vs.diagnostics.max_h2s_ppmv > 0.0


# ---------------------------------------------------------------------------
# Exploit 10: Ranker exploit resistance & curdl.api end-to-end
# ---------------------------------------------------------------------------


def test_exploit_10_ranker_exploit_resistance_and_curdl_api() -> None:
    scorer = _shared_scorer()

    # 1. compile_source & compile_manifest
    src_smear = (
        '(use "stdlib/cultures.curdl")\n'
        '(use "stdlib/substrates.curdl")\n'
        '(use "stdlib/caves.curdl")\n'
        "(recipe smear-contrast\n"
        "  (geometry plug-1d :half-thickness 40mm :shells 10 :surface-dz 0.25mm)\n"
        "  curd-semi-soft\n"
        "  (consortium\n"
        "    (strain lactococcus-lactis-inf517 :at :paste :init 0.05g-dw/L)\n"
        "    (strain debaryomyces-hansenii-lu2021 :at :surface :init 0.04g-dw/L)\n"
        "    (strain brevibacterium-linens-smq1335 :at :surface :init 0.04g-dw/L))\n"
        "  (schedule\n"
        "    (stage acid :for 24h :temp 30C :rh 90% :max-dt 0.5h)\n"
        "    (stage brine :for 12h :temp 14C :rh 94% :brine 1400mM :max-dt 1h)\n"
        "    (stage smear :for 25d :temp 14C :rh 94% :max-dt 6h))\n"
        "  guards-standard)\n"
    )
    rec_def = compile_source(src_smear)
    assert rec_def.id == "smear-contrast"
    manifest = compile_manifest(src_smear)
    assert len(manifest["run_sha256"]) == 64

    res_smear = run_recipe(src_smear, scorer=scorer)
    assert isinstance(res_smear, SimulationRunResult)
    assert isinstance(res_smear.diagnostics, TrajectoryDiagnostics)
    diag_again = diagnose_trajectory(
        res_smear.sim, aroma=res_smear.aroma, manifest=manifest, scorer=scorer
    )
    assert diag_again == res_smear.diagnostics
    m_smear = score_in_memory(res_smear, scorer=scorer)

    # Spatial rind-vs-core contrast > 0 for surface-ripened smear vs uniform paste-only
    src_paste_only = (
        '(use "stdlib/cultures.curdl")\n'
        '(use "stdlib/substrates.curdl")\n'
        '(use "stdlib/caves.curdl")\n'
        "(recipe paste-only\n"
        "  (geometry plug-1d :half-thickness 40mm :shells 10 :surface-dz 0.25mm)\n"
        "  curd-semi-soft\n"
        "  (consortium (strain lactococcus-lactis-inf517 :at :paste :init 0.05g-dw/L))\n"
        "  (schedule\n"
        "    (stage acid :for 24h :temp 30C :rh 90% :max-dt 0.5h)\n"
        "    (stage brine :for 12h :temp 14C :rh 94% :brine 1400mM :max-dt 1h)\n"
        "    (stage age :for 25d :temp 14C :rh 94% :max-dt 6h))\n"
        "  guards-standard)\n"
    )
    res_paste = run_recipe(src_paste_only, scorer=scorer)
    m_paste = score_in_memory(res_paste, scorer=scorer)
    assert res_smear.diagnostics.rind_core_aroma_cosine_distance is not None
    assert res_smear.diagnostics.rind_core_aroma_cosine_distance > 0.01
    assert m_smear.rind_core_contrast > m_paste.rind_core_contrast + 0.01
    assert m_paste.cross_feeding_index == 0.0
    assert m_smear.cross_feeding_index > 0.20

    # 2. Zero kitchen-sink cross-feeding credit: adding inactive/dormant extra-kingdom strains
    # at paste/veins with zero metabolic interaction gets 0.0 cross_feeding_index!
    src_kitchen_sink = (
        '(use "stdlib/cultures.curdl")\n'
        '(use "stdlib/substrates.curdl")\n'
        '(use "stdlib/caves.curdl")\n'
        "(recipe kitchen-sink\n"
        "  (geometry plug-1d :half-thickness 18mm :shells 10 :surface-dz 0.25mm)\n"
        "  curd-semi-soft\n"
        "  (consortium\n"
        "    (strain lactococcus-lactis-inf517 :at :paste :init 0.05g-dw/L)\n"
        "    (strain brevibacterium-linens-bs258 :at :paste :init 0.02g-dw/L)\n"
        "    (strain penicillium-camemberti-sysbio :at :veins :init 0.00001g-dw/L))\n"
        "  (schedule\n"
        "    (stage acid :for 24h :temp 30C :rh 90% :max-dt 0.5h)\n"
        "    (stage brine :for 12h :temp 13.5C :rh 94% :brine 1400mM :max-dt 1h)\n"
        "    (stage age :for 10d :temp 13.5C :rh 94% :max-dt 6h))\n"
        "  guards-standard)\n"
    )
    res_ks = run_recipe(src_kitchen_sink, scorer=scorer)
    m_ks = score_in_memory(res_ks, scorer=scorer)
    assert m_ks.cross_feeding_index == 0.0

    # 3. Persistence-gated establishment: peak-then-die species earns 0 establishment
    bio_peak_die = res_paste.sim.biomass.copy()
    bio_peak_die[0, :, 0] = 0.05
    bio_peak_die[1, :, 0] = 0.50  # peak_ratio = 10.0 >= 1.5
    bio_peak_die[-1, :, 0] = 1e-8  # crashed below ACTIVE_BIOMASS_EPS
    sim_peak_die = replace(res_paste.sim, biomass=bio_peak_die)
    m_peak_die = score_in_memory(
        SimulationRunResult(
            recipe=res_paste.recipe,
            manifest=res_paste.manifest,
            sim=sim_peak_die,
            aroma=res_paste.aroma,
            diagnostics=res_paste.diagnostics,
        ),
        scorer=scorer,
    )
    assert m_peak_die.n_species_established == 0
    assert m_peak_die.ecological_stability_score <= 0.45

    # 4. Extreme VOC overload collapses desirable_aroma_score and (1 - defect_penalty)
    vocs_over = dict(res_paste.sim.bulk_vocs_ug_kg)
    vocs_over["butyric_acid"] = 10_000_000.0
    voc_mat_over = res_paste.sim.voc_final_ug_kg.copy()
    voc_mat_over[:, res_paste.sim.voc_ids.index("butyric_acid")] = 10_000_000.0
    sim_over = replace(res_paste.sim, bulk_vocs_ug_kg=vocs_over, voc_final_ug_kg=voc_mat_over)
    m_over = score_in_memory(
        SimulationRunResult(
            recipe=res_paste.recipe,
            manifest=res_paste.manifest,
            sim=sim_over,
            aroma=res_paste.aroma,
            diagnostics=res_paste.diagnostics,
        ),
        scorer=scorer,
    )
    assert m_over.defect_penalty >= 0.95
    assert m_over.desirable_aroma_score <= 0.20

    # 5. run_sweep in memory + multi-sweep ambiguity error
    sweep_src = (
        '(use "stdlib/cultures.curdl")\n'
        '(use "stdlib/substrates.curdl")\n'
        '(use "stdlib/caves.curdl")\n'
        "(recipe sw-base\n"
        "  (geometry plug-1d :half-thickness 18mm :shells 8 :surface-dz 0.25mm)\n"
        "  curd-semi-soft\n"
        "  (consortium (strain lactococcus-lactis-inf517 :at :paste :init 0.06g-dw/L))\n"
        "  (schedule\n"
        "    (stage acid :for 24h :temp 30C :rh 90% :max-dt 0.5h)\n"
        "    (stage brine :for 12h :temp 12C :rh 90% :brine 2000mM :max-dt 1h))\n"
        "  guards-standard)\n"
        "(sweep sw-a :base sw-base :axes ((:schedule.acid.temp [29C 31C])))\n"
        "(sweep sw-b :base sw-base :axes ((:schedule.brine.temp [11C 13C])))\n"
    )
    with pytest.raises(CurdlValidationError, match="Multiple sweeps defined"):
        run_sweep(sweep_src)

    sw_results = run_sweep(sweep_src, sweep_id="sw-a", workers=1)
    assert len(sw_results) == 2
    assert all(r.diagnostics.guards_passed for r in sw_results)
    assert all(
        isinstance(score_in_memory(r, scorer=scorer).composite_score, float)
        for r in sw_results
    )


# ---------------------------------------------------------------------------
# Exploit 11: max_dt / max_steps silent truncation bypass & empty cultures
# ---------------------------------------------------------------------------


def test_exploit_11_max_dt_truncation_bypass_and_empty_cultures_rejected() -> None:
    scorer = _shared_scorer()

    # 1. Setting :max-dt 0.001h on a 30d 27 C unsalted abuse stage hits max_steps=20000
    #    at ~43.9h (< 72h), attempting to bypass pathogen_hurdle via early truncation.
    src_trunc = (
        '(use "stdlib/cultures.curdl")\n'
        '(use "stdlib/caves.curdl")\n'
        "(recipe max-dt-trunc-exploit\n"
        "  (geometry plug-1d :half-thickness 20mm :shells 8 :surface-dz 0.25mm)\n"
        "  (substrate :lactose 92mM :citrate 9mM :moisture 0.50 :fat 0.30 :nacl 0.12%)\n"
        "  (consortium\n"
        "    (strain lactococcus-lactis-inf517 :at :paste :init 0.08g-dw/L)\n"
        "    (strain debaryomyces-hansenii-lu2021 :at :surface :init 0.04g-dw/L))\n"
        "  (schedule\n"
        "    (stage acid :for 24h :temp 30C :rh 90% :max-dt 0.5h)\n"
        "    (stage abuse :for 30d :temp 27C :rh 92% :max-dt 0.001h))\n"
        "  guards-standard)\n"
    )
    res_trunc = run_recipe(src_trunc, scorer=scorer)
    assert res_trunc.sim.guards["simulation_completed"]["passed"] is False
    assert res_trunc.sim.guards["all_passed"] is False
    assert res_trunc.diagnostics.guards_passed is False
    assert "simulation_completed" in res_trunc.diagnostics.failed_guards

    m_trunc = score_in_memory(res_trunc, scorer=scorer)
    assert m_trunc.guard_status == "CULLED"
    assert m_trunc.cull_reason is not None and "simulation_completed" in m_trunc.cull_reason

    # 2. Programmatic empty RecipeSpec(..., cultures=[]) raises ValueError mentioning cultures
    empty_spec = RecipeSpec(
        id="empty_cultures_error",
        display_name="Empty Cultures Error",
        expected_family=None,
        geometry=GeometrySpec(half_thickness_mm=20.0, n_shells=8, surface_dz_mm=0.25),
        cultures=[],
        stages=[StageSpec("hold", duration_h=24.0, temp_c=30.0, rh_percent=90.0, max_dt_h=1.0)],
        init_lactose_mM=92.0,
        init_moisture=0.48,
        init_nacl_mM=20.0,
    )
    with pytest.raises(ValueError, match="cultures"):
        run_recipe(empty_spec, score_aroma=False)
