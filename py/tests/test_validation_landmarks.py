"""Spike 0 Validation #3: OpenPOM Odor Landmark Calibration across Canonical Cheese Consortia."""

from __future__ import annotations

import numpy as np
import pytest

from alphacheese_py.aroma.scorer import CheeseAromaScorer, compute_defect_penalty
from alphacheese_py.sim.engine import run_simulation
from alphacheese_py.sim.recipes import (
    recipe_bloomy_camembert,
    recipe_blue_roquefort,
    recipe_gouda_cheddar,
    recipe_swiss_emmental,
    recipe_washed_rind,
)


def test_sida_landmarks_avoid_flavordb2_centroid_collapse() -> None:
    scorer = CheeseAromaScorer()
    ids, mat = scorer.landmark_similarity_matrix()
    assert len(ids) >= 6

    # Unrelated families must be strongly separated (unlike FlavorDB2's 0.998-1.000 collapse)
    idx = {lid: i for i, lid in enumerate(ids)}
    assert mat[idx["blue_roquefort"], idx["washed_rind"]] < 0.50
    assert mat[idx["washed_rind"], idx["gouda"]] < 0.80
    assert mat[idx["blue_roquefort"], idx["swiss_emmental"]] < 0.80


def test_explicit_nh3_and_h2s_defect_penalties() -> None:
    clean = compute_defect_penalty(nh3_ppmv=4.0, h2s_ppmv=0.0002)
    assert clean.total_defect_penalty == 0.0

    ammoniacal = compute_defect_penalty(nh3_ppmv=30.0, h2s_ppmv=0.0002)
    assert ammoniacal.nh3_penalty == pytest.approx(1.0)
    assert ammoniacal.total_defect_penalty == pytest.approx(1.0)

    rotten_egg = compute_defect_penalty(nh3_ppmv=2.0, h2s_ppmv=0.08)
    assert rotten_egg.h2s_penalty == pytest.approx(1.0)


@pytest.mark.parametrize(
    "recipe_fn",
    [
        recipe_gouda_cheddar,
        recipe_swiss_emmental,
        recipe_blue_roquefort,
        recipe_washed_rind,
        recipe_bloomy_camembert,
    ],
)
def test_validation_3_canonical_consortium_matches_cheese_family(recipe_fn) -> None:
    rec = recipe_fn()
    sim = run_simulation(rec, warm_start=True)
    assert sim.guards["all_passed"] is True

    scorer = CheeseAromaScorer()
    aroma = scorer.score_profile(
        sim.bulk_vocs_ug_kg,
        ph=sim.final_bulk_ph,
        temp_c=20.0,
        water_fraction=float(np.dot(sim.grid.volume_weights, sim.moisture[-1])),
        fat_fraction=rec.fat_fraction,
        override_nh3_ppmv=float(sim.nh3_headspace_ppmv[-1]),
    )

    assert aroma.nearest_family == rec.expected_family, (
        f"Recipe {rec.id} mapped to {aroma.nearest_landmark} ({aroma.nearest_family}) "
        f"instead of {rec.expected_family}. Similarities: {aroma.landmark_similarities}"
    )

    # Confirm margin over unrelated cheese families
    unrelated_sims = [
        sim_val
        for lid, sim_val in aroma.landmark_similarities.items()
        if scorer.landmarks[lid].family != rec.expected_family
    ]
    assert aroma.nearest_similarity > max(unrelated_sims) + 0.005

    # Mechanistic Layer A sanity checks per canonical cheese family
    from alphacheese_py.sim.engine import SOLUTE_INDEX

    vol_w = sim.grid.volume_weights
    if rec.id == "swiss_emmental":
        bulk_ppa = float(np.dot(vol_w, sim.solutes[-1, :, SOLUTE_INDEX["propionate"]]))
        assert bulk_ppa > 25.0, f"Swiss Emmental must produce Layer A propionate, got {bulk_ppa}"
        assert 5.30 <= sim.final_bulk_ph <= 5.90
    elif rec.id == "blue_roquefort":
        assert sim.final_bulk_ph > 5.40, (
            f"Blue cheese P. roqueforti should deacidify paste, got pH={sim.final_bulk_ph:.2f}"
        )
    elif rec.id == "washed_rind":
        assert sim.final_bulk_ph < 7.15
        assert sim.final_surface_ph > sim.final_core_ph + 0.08
