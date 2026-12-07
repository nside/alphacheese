"""Spike 0 Validation #2: Two-stage rind succession (L. lactis -> D. hansenii -> B. linens)."""

from __future__ import annotations

import numpy as np

from alphacheese_py.sim.engine import SOLUTE_INDEX, run_simulation
from alphacheese_py.sim.recipes import recipe_rind_succession


def test_validation_2_rind_ecological_succession() -> None:
    rec = recipe_rind_succession(total_days=60.0)
    sim = run_simulation(rec, warm_start=True)

    # Zero negative mass, zero infeasible LPs, bounded dissolved O2 (no CN oscillation overshoot)
    assert float(sim.biomass.min()) >= 0.0
    assert float(sim.solutes.min()) >= 0.0
    assert float(sim.solutes[:, :, SOLUTE_INDEX["o2"]].max()) <= 0.28
    assert sim.stats["infeasible_lps"] == 0
    assert sim.guards["all_passed"] is True

    idx_24 = int(np.argmin(np.abs(sim.t_h - 24.0)))
    idx_5d = int(np.argmin(np.abs(sim.t_h - 120.0)))

    # Stage 1: L. lactis acidifies paste and surface below pH 5.3 within 24h
    assert sim.ph[idx_24, -1] <= 5.30
    assert sim.ph[idx_24, 0] <= 5.35

    # Acid-sensitive B. linens (ph_min=5.75) is suppressed during acidic early ripening
    bl_24 = float(sim.biomass[idx_24, 0, 2])
    bl_5d = float(sim.biomass[idx_5d, 0, 2])
    assert bl_5d <= bl_24 * 1.01, (
        f"B. linens should be suppressed at low pH: 24h={bl_24}, 5d={bl_5d}"
    )

    # Stage 2a: Surface D. hansenii blooms aerobically, depleting lactate & raising pH > 6.0
    dh_0 = float(sim.biomass[0, 0, 1])
    dh_max = float(np.max(sim.biomass[:, 0, 1]))
    lac_24 = float(sim.solutes[idx_24, 0, SOLUTE_INDEX["lactate"]])
    lac_end = float(sim.solutes[-1, 0, SOLUTE_INDEX["lactate"]])
    assert dh_max > dh_0 * 10.0
    assert lac_end < lac_24 * 0.50
    assert sim.final_surface_ph > 6.0

    # Stage 2b: Deacidification unlocks B. linens secondary growth (>5x over suppressed phase)
    bl_end = float(sim.biomass[-1, 0, 2])
    assert bl_end > bl_5d * 5.0, (
        f"Expected B. linens secondary bloom after surface pH > 6.0: "
        f"5d={bl_5d:.4f}, end={bl_end:.4f}, surf_pH={sim.final_surface_ph:.2f}"
    )

    # True radial rind-to-core pH gradient: surface is more alkaline than core
    assert sim.final_surface_ph > sim.final_core_ph + 0.10


def test_validation_2_negative_control_without_yeast_suppresses_b_linens() -> None:
    """Without surface D. hansenii deacidification, B. linens must remain strictly suppressed."""
    from alphacheese_py.aroma.scorer import CheeseAromaScorer
    from alphacheese_py.sim.recipes import RecipeSpec

    base = recipe_rind_succession(total_days=60.0)
    no_yeast = RecipeSpec(
        id="rind_no_yeast_ctrl",
        display_name="Negative Control (L. lactis + B. linens without D. hansenii)",
        expected_family=None,
        geometry=base.geometry,
        cultures=[c for c in base.cultures if c.strain_id != "debaryomyces_hansenii_lu2021"],
        stages=base.stages,
        init_lactose_mM=base.init_lactose_mM,
        init_moisture=base.init_moisture,
        fat_fraction=base.fat_fraction,
    )
    sim = run_simulation(no_yeast, warm_start=True)
    assert sim.final_surface_ph < 5.35
    # B. linens (index 1) must decay rather than bloom when curd stays acidic
    assert float(sim.biomass[-1, 0, 1]) < float(sim.biomass[0, 0, 1])
    # Suppressed dormant B. linens must NOT leak fake washed-rind sulfur aroma
    assert sim.bulk_vocs_ug_kg["methanethiol"] < 10.0
    scorer = CheeseAromaScorer()
    aroma = scorer.score_profile(
        sim.bulk_vocs_ug_kg,
        ph=sim.final_bulk_ph,
        temp_c=20.0,
        water_fraction=float(np.dot(sim.grid.volume_weights, sim.moisture[-1])),
        fat_fraction=no_yeast.fat_fraction,
    )
    assert aroma.nearest_family != "washed_rind"
