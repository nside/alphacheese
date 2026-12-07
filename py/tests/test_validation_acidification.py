"""Spike 0 Validation #1: 24h L. lactis Acidification, Mass Sanity & Artifact Writing."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from alphacheese_py.aroma.scorer import CheeseAromaScorer
from alphacheese_py.sim.engine import SOLUTE_INDEX, run_simulation
from alphacheese_py.sim.io import write_simulation_artifacts
from alphacheese_py.sim.recipes import recipe_acidification_24h


def test_validation_1_24h_acidification_and_mass_sanity(tmp_path: Path) -> None:
    rec = recipe_acidification_24h()
    sim = run_simulation(rec, warm_start=True)

    # Fresh milk starts near pH 6.65 and drops cleanly to <= 5.30 (~5.0-5.2) within 24h
    assert 6.60 <= sim.ph[0, -1] <= 6.70
    assert 4.95 <= sim.final_core_ph <= 5.30
    assert sim.solutes[-1, -1, SOLUTE_INDEX["lactate"]] > 110.0
    assert sim.solutes[-1, -1, SOLUTE_INDEX["lactose"]] < 5.0
    assert sim.biomass[-1, -1, 0] > rec.cultures[0].inoculum_gdw_l * 10.0

    # Exact homolactic carbon stoichiometry: dLactate / dLactose must NEVER exceed 4.0 mol/mol
    d_lcts = float(
        sim.solutes[0, -1, SOLUTE_INDEX["lactose"]] - sim.solutes[-1, -1, SOLUTE_INDEX["lactose"]]
    )
    d_lac = float(
        sim.solutes[-1, -1, SOLUTE_INDEX["lactate"]] - sim.solutes[0, -1, SOLUTE_INDEX["lactate"]]
    )
    assert d_lcts > 30.0
    assert 3.50 <= (d_lac / d_lcts) <= 4.0001, (
        f"Carbon conservation violated: dLac/dLcts = {d_lac / d_lcts:.4f} (theoretical max = 4.0)"
    )

    # Zero negative biomass or solute concentrations anywhere in space-time
    assert float(sim.biomass.min()) >= 0.0
    assert float(sim.solutes.min()) >= 0.0
    assert sim.stats["infeasible_lps"] == 0
    assert sim.guards["all_passed"] is True
    assert sim.guards["ph_at_24h"]["passed"] is True
    assert sim.guards["no_negative_mass"]["passed"] is True

    # Verify Parquet + NPZ + guards.json writer round-trips cleanly
    scorer = CheeseAromaScorer()
    aroma = scorer.score_profile(
        sim.bulk_vocs_ug_kg,
        ph=sim.final_bulk_ph,
        temp_c=20.0,
        water_fraction=float(np.dot(sim.grid.volume_weights, sim.moisture[-1])),
        fat_fraction=rec.fat_fraction,
        override_nh3_ppmv=float(sim.nh3_headspace_ppmv[-1]),
    )
    paths = write_simulation_artifacts(tmp_path / "acid24", sim, aroma)
    assert paths["trajectory_npz"].exists()
    assert paths["slices_final_parquet"].exists()
    assert paths["voc_profile_parquet"].exists()
    assert paths["guards_json"].exists()

    npz = np.load(paths["trajectory_npz"], allow_pickle=True)
    assert npz["ph"].shape == sim.ph.shape
    assert npz["voc_final_ug_kg"].shape == (rec.geometry.n_shells, len(sim.voc_ids))
    slices_tbl = pq.read_table(paths["slices_final_parquet"])
    assert slices_tbl.num_rows == rec.geometry.n_shells
    g_json = json.loads(paths["guards_json"].read_text())
    assert g_json["guards"]["all_passed"] is True
