"""Multi-objective ecological, Goldilocks novelty, and desirability scoring for AlphaCheese."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from alphacheese_py.aroma.openpom import cosine_similarity
from alphacheese_py.aroma.scorer import AromaScoreReport, CheeseAromaScorer
from alphacheese_py.sim.engine import ACTIVE_BIOMASS_EPS, SOLUTE_INDEX, SimulationOutput
from alphacheese_py.sim.partitioning import compute_nh3_headspace_ppmv

# Desirable food-cheese OpenPOM descriptors (from catalogue.npz smell vocabulary)
DESIRABLE_DESCRIPTORS: frozenset[str] = frozenset(
    {
        "apricot",
        "berry",
        "buttery",
        "caramellic",
        "cheesy",
        "chocolate",
        "cocoa",
        "coconut",
        "cooked",
        "creamy",
        "dairy",
        "earthy",
        "floral",
        "fresh",
        "fruity",
        "garlic",
        "herbal",
        "honey",
        "lactonic",
        "malty",
        "meaty",
        "milky",
        "mushroom",
        "nutty",
        "peach",
        "ripe",
        "savory",
        "sweet",
        "toasted",
        "tropical",
    }
)

# Undesirable / harsh off-note OpenPOM descriptors
OFFNOTE_DESCRIPTORS: frozenset[str] = frozenset(
    {
        "animal",
        "burnt",
        "chemical",
        "fecal",
        "fishy",
        "medicinal",
        "metallic",
        "pungent",
        "putrid",
        "rancid",
        "sharp",
        "soapy",
        "solvent",
        "sweaty",
    }
)


@dataclass(frozen=True)
class CandidateMetrics:
    run_sha256: str
    recipe_id: str
    display_name: str
    run_dir: str
    guard_status: str  # "PASS" | "CULLED"
    cull_reason: str | None
    shape: str
    est_mass_g: float | None
    simulated_days: float
    ph_at_24h: float
    final_bulk_ph: float
    final_surface_ph: float
    final_core_ph: float
    max_nh3_ppmv: float
    ecological_stability_score: float
    cross_feeding_index: float
    novelty_distance: float  # cosine distance (1 - sim) to nearest cheese landmark
    goldilocks_novelty_score: float
    desirable_aroma_score: float
    defect_penalty: float
    composite_score: float
    pareto_rank: int | None
    nearest_landmark: str
    nearest_family: str
    nearest_similarity: float
    second_family: str
    second_family_similarity: float
    n_species_inoculated: int
    n_species_established: int
    species_growth_ratios: dict[str, float]
    top_volatiles_json: str
    top_descriptors: tuple[str, ...]
    pom_embedding: list[float]
    rind_core_contrast: float = 0.0
    final_bulk_sm_pct: float = 0.0


def goldilocks_novelty_score(
    nearest_similarity: float,
    second_family_similarity: float,
    target_distance: float = 0.14,
    sigma_low: float = 0.08,
    sigma_high: float = 0.22,
) -> float:
    """Compute Goldilocks novelty in [0, 1]: novel between cheese families, not weird non-cheese.

    - Carbon copies of existing classics (d_nearest ~ 0.00-0.03, cos > 0.97) score low.
    - Sweet-spot novelty (d_nearest ~ 0.08-0.25, cos ~ 0.75-0.92) peaks near 1.0.
    - Bizarre non-cheese odors (d_nearest > 0.45, cos < 0.55) decay back toward 0.0.
    - Candidates cleanly bridging two distinct cheese families earn an inter-family bridge bonus.
    """
    d_near = max(0.0, min(2.0, 1.0 - float(nearest_similarity)))
    if d_near <= target_distance:
        base = math.exp(-0.5 * ((d_near - target_distance) / sigma_low) ** 2)
    else:
        base = math.exp(-0.5 * ((d_near - target_distance) / sigma_high) ** 2)

    # Inter-family bridge bonus: high similarity to a second distinct family with small gap
    sim1 = max(0.0, min(1.0, float(nearest_similarity)))
    sim2 = max(0.0, min(1.0, float(second_family_similarity)))
    gap = max(0.0, sim1 - sim2)
    bridge_closeness = math.exp(-((gap / 0.12) ** 2))
    cheese_belonging = max(0.0, min(1.0, (sim2 - 0.55) / 0.35))
    bridge_bonus = 0.25 * bridge_closeness * cheese_belonging

    return float(max(0.0, min(1.0, 0.80 * base + bridge_bonus)))


def _compute_desirable_aroma_score(
    aroma: AromaScoreReport,
    scorer: CheeseAromaScorer,
    *,
    aroma_rind: AromaScoreReport | None = None,
    aroma_core: AromaScoreReport | None = None,
) -> tuple[float, tuple[str, ...]]:
    """Compute [0, 1] desirable cheese-aroma score & top descriptors from AromaScoreReport(s)."""
    if aroma_rind is not None and aroma_core is not None:
        reports: list[tuple[AromaScoreReport, float]] = [
            (aroma, 0.55),
            (aroma_rind, 0.25),
            (aroma_core, 0.20),
        ]
    elif aroma_rind is not None:
        reports = [(aroma, 0.70), (aroma_rind, 0.30)]
    else:
        reports = [(aroma, 1.0)]

    active_odorants: set[str] = set()
    desc_weights: dict[str, float] = {}
    blended_ratio = 0.0
    any_judged = False
    max_voc_overload = 0.0

    for rep, rep_weight in reports:
        max_voc_overload = max(max_voc_overload, float(rep.defects.voc_overload_penalty))
        for oid, hs in rep.headspace.items():
            if float(hs.oav) >= 1.0 and oid not in ("ammonia", "hydrogen_sulfide"):
                active_odorants.add(oid)

        pos_mass = 0.0
        neg_mass = 0.0
        for oid, raw_w in rep.weights.items():
            w = float(raw_w)
            if w <= 0.0:
                continue
            spec = scorer.specs.get(oid)
            if spec is None or not spec.in_openpom:
                continue
            smells_str = scorer.catalogue.smells(spec.canonical_smiles)
            terms = [t.strip().lower() for t in smells_str.split(",") if t.strip()]
            if not terms:
                continue
            per_term_w = w / len(terms)
            for term in terms:
                desc_weights[term] = desc_weights.get(term, 0.0) + rep_weight * per_term_w
                if term in DESIRABLE_DESCRIPTORS:
                    pos_mass += per_term_w
                elif term in OFFNOTE_DESCRIPTORS:
                    neg_mass += per_term_w

        total_judged = pos_mass + neg_mass
        if total_judged > 1e-9:
            any_judged = True
            blended_ratio += rep_weight * (pos_mass / (pos_mass + 1.35 * neg_mass))

    if not any_judged:
        return 0.0, ()

    # Complexity factor: rich cheeses have >= 4 odorants above OAV 1.0 across bulk/rind/core
    complexity = min(1.0, len(active_odorants) / 5.0)
    score = float(max(0.0, min(1.0, blended_ratio * (0.65 + 0.35 * complexity))))
    score *= 1.0 - 0.85 * max_voc_overload

    top_desc = tuple(
        k for k, _ in sorted(desc_weights.items(), key=lambda kv: kv[1], reverse=True)[:6]
    )
    return float(max(0.0, min(1.0, score))), top_desc


def _extract_zone_voc_profile(
    mask: np.ndarray,
    vol_w: np.ndarray,
    voc_final_ug_kg: np.ndarray,
    voc_ids: list[str],
    sol_final: np.ndarray,
    moist_final: np.ndarray,
) -> dict[str, float]:
    """Extract volume-weighted Layer B + Layer A VOC concentrations [ug/kg] over shell mask."""
    w_zone = vol_w[mask]
    w_sum = float(w_zone.sum())
    if w_sum <= 0.0:
        w_zone = np.full(int(np.sum(mask)), 1.0 / max(int(np.sum(mask)), 1), dtype=np.float64)
    else:
        w_zone = w_zone / w_sum

    profile: dict[str, float] = {
        vid: float(np.dot(w_zone, voc_final_ug_kg[mask, v_idx]))
        for v_idx, vid in enumerate(voc_ids)
    }

    ppa_ug_kg = float(
        np.dot(
            w_zone,
            sol_final[mask, SOLUTE_INDEX["propionate"]] * 74.079 * 1000.0 * moist_final[mask],
        )
    )
    ac_ug_kg = float(
        np.dot(
            w_zone,
            sol_final[mask, SOLUTE_INDEX["acetate"]] * 60.052 * 1000.0 * moist_final[mask],
        )
    )
    nh3_ug_kg = float(
        np.dot(w_zone, sol_final[mask, SOLUTE_INDEX["nh4"]] * 17.031 * 1000.0 * moist_final[mask])
    )

    profile["propionic_acid"] = max(profile.get("propionic_acid", 0.0), ppa_ug_kg)
    profile["acetic_acid"] = max(profile.get("acetic_acid", 0.0), ac_ug_kg)
    profile["ammonia"] = nh3_ug_kg
    return profile


def _compute_ecological_metrics(
    consortium: list[dict],
    guards_doc: dict,
    traj: dict[str, np.ndarray],
    *,
    rind_core_contrast: float = 0.0,
) -> tuple[float, float, int, int, dict[str, float]]:
    """Compute (ecological_stability_score, cross_feeding_index, n_inoc, n_est, growth_ratios)."""
    bio = np.asarray(traj["biomass"], dtype=np.float64)  # (T, Nz, Ns)
    sol = np.asarray(traj["solutes"], dtype=np.float64)  # (T, Nz, Nm)
    ph = np.asarray(traj["ph"], dtype=np.float64)  # (T, Nz)
    sim_hours = float(guards_doc.get("stats", {}).get("simulated_hours", 0.0))
    if "t_h" in traj:
        t_h = np.asarray(traj["t_h"], dtype=np.float64)
    else:
        t_h = np.linspace(0.0, sim_hours, bio.shape[0], dtype=np.float64)

    n_species = len(consortium)
    if n_species == 0 or bio.shape[2] == 0:
        return 0.0, 0.0, 0, 0, {}

    growth_ratios: dict[str, float] = {}
    est_scores: list[float] = []
    n_established = 0
    zones: set[str] = set()

    for s_idx, item in enumerate(consortium):
        sid = str(item["strain_id"])
        zones.add(str(item.get("zone", "paste")))
        x0 = float(bio[0, :, s_idx].max())
        x_peak = float(bio[:, :, s_idx].max())
        x_end = float(bio[-1, :, s_idx].max())
        peak_ratio = (x_peak / x0) if x0 > 1e-9 else 0.0
        end_ratio = (x_end / x0) if x0 > 1e-9 else 0.0
        survival_frac = (x_end / max(x_peak, 1e-12)) if x_peak > 1e-9 else 0.0
        growth_ratios[sid] = round(peak_ratio, 3)

        # Persistence-gated establishment: peak-then-die species cannot earn full credit
        if (
            peak_ratio >= 1.5
            and end_ratio >= 0.50
            and survival_frac >= 0.15
            and x_end >= ACTIVE_BIOMASS_EPS
        ):
            n_established += 1
            est_scores.append(1.0)
        elif peak_ratio >= 1.5:
            if x_end < ACTIVE_BIOMASS_EPS:
                est_scores.append(0.0)
            else:
                est_scores.append(min(0.35, 0.35 * min(1.0, end_ratio / 0.50)))
        elif x0 > 1e-9 and end_ratio >= 0.75 and x_end >= ACTIVE_BIOMASS_EPS:
            est_scores.append(0.45)
        elif x_end < ACTIVE_BIOMASS_EPS:
            est_scores.append(0.0)
        else:
            est_scores.append(
                min(0.35, max(0.0, (peak_ratio - 1.0) * 0.7)) * min(1.0, end_ratio / 0.50)
            )

    establishment_frac = float(np.mean(est_scores))

    # Acidification margin score (crisp drop below 5.30)
    ph_24 = float(guards_doc["guards"]["ph_at_24h"]["value"])
    if ph_24 <= 5.20:
        acid_score = 1.0
    elif ph_24 <= 5.30:
        acid_score = 1.0 - 0.3 * ((ph_24 - 5.20) / 0.10)
    else:
        acid_score = max(0.0, 0.7 - (ph_24 - 5.30) * 1.5)

    # Solver cleanliness (0 infeasible LPs)
    infeasible = int(guards_doc.get("stats", {}).get("infeasible_lps", 0))
    solver_ok = 1.0 if infeasible == 0 else max(0.0, 1.0 - 0.1 * infeasible)

    # Biomass persistence (avoid total late die-off across all species)
    end_bio_max = float(bio[-1].sum(axis=1).max())
    persistence = min(1.0, end_bio_max / 0.5)

    stability = float(
        max(
            0.0,
            min(
                1.0,
                0.50 * establishment_frac
                + 0.25 * acid_score
                + 0.15 * solver_ok
                + 0.10 * persistence,
            ),
        )
    )

    # Mechanistic cross-feeding & spatial niche differentiation index in [0, 1]
    # Scored strictly from measured metabolic & ecological interactions (zero kitchen-sink points)
    surf_lac_peak = float(sol[:, 0, SOLUTE_INDEX["lactate"]].max())
    surf_lac_end = float(sol[-1, 0, SOLUTE_INDEX["lactate"]])
    lac_depletion = (
        max(0.0, (surf_lac_peak - surf_lac_end) / surf_lac_peak) if surf_lac_peak > 10.0 else 0.0
    )
    ph_grad = max(0.0, float(ph[-1, 0] - ph[-1, -1]))
    ppa_bulk = float(sol[-1, :, SOLUTE_INDEX["propionate"]].mean())

    secondary_unlock = 0.0
    if n_species >= 2 and len(t_h) > 1 and float(t_h[-1]) > 24.0:
        idx_24 = max(0, min(int(np.searchsorted(t_h, 24.0, side="right")) - 1, len(t_h) - 1))
        for s_idx in range(1, n_species):
            x0_s = float(bio[0, :, s_idx].max())
            x24_s = float(bio[idx_24, :, s_idx].max())
            xpost_s = float(bio[idx_24:, :, s_idx].max())
            xend_s = float(bio[-1, :, s_idx].max())
            if x0_s > 1e-9 and xend_s >= ACTIVE_BIOMASS_EPS:
                early_ratio_s = x24_s / x0_s
                post_ratio_s = xpost_s / max(x24_s, 1e-12)
                end_ratio_s = xend_s / x0_s
                if early_ratio_s <= 1.5 and post_ratio_s >= 2.5 and end_ratio_s >= 1.5:
                    secondary_unlock = 1.0
                    break
        if ppa_bulk > 15.0:
            secondary_unlock = max(secondary_unlock, min(1.0, ppa_bulk / 30.0))

    has_multi = (n_species >= 2) or (len(zones) >= 2)
    has_interaction = (lac_depletion > 0.05) or (secondary_unlock > 0.0) or (ppa_bulk > 15.0)
    spatial_aroma_contrast = (
        min(1.0, max(0.0, rind_core_contrast) / 0.20) if (has_multi and has_interaction) else 0.0
    )

    if n_species < 2:
        cross_feeding = 0.0
    else:
        cross_feeding = float(
            max(
                0.0,
                min(
                    1.0,
                    0.30 * min(1.0, lac_depletion / 0.50)
                    + 0.25 * min(1.0, ph_grad / 0.30)
                    + 0.35 * secondary_unlock
                    + 0.25 * spatial_aroma_contrast,
                ),
            )
        )

    return stability, cross_feeding, n_species, n_established, growth_ratios


def _score_candidate_core(
    *,
    run_sha256: str,
    recipe_id: str,
    display_name: str,
    run_dir_str: str,
    shape: str,
    est_mass_g: float | None,
    consortium: list[dict],
    fat_fraction: float,
    guards_doc: dict,
    traj: dict[str, np.ndarray],
    bulk_voc_profile: dict[str, float],
    z_mm: np.ndarray,
    vol_w: np.ndarray,
    voc_final_ug_kg: np.ndarray | None,
    voc_ids: list[str] | None,
    scorer: CheeseAromaScorer | None = None,
) -> CandidateMetrics:
    """Shared deterministic scoring logic for both disk run directories and in-memory runs."""
    aroma_scorer = scorer or CheeseAromaScorer()

    guards = guards_doc["guards"]
    all_passed = bool(guards.get("all_passed", False))
    failed_guards = [
        k for k, v in guards.items() if isinstance(v, dict) and v.get("passed") is False
    ]
    guard_status = "PASS" if all_passed else "CULLED"
    cull_reason = None if all_passed else ", ".join(sorted(failed_guards))

    sim_hours = float(guards_doc.get("stats", {}).get("simulated_hours", 0.0))
    ph_at_24h = float(guards["ph_at_24h"]["value"])
    final_state = guards_doc["final_state"]
    final_bulk_ph = float(final_state["bulk_ph"])
    final_surface_ph = float(final_state["surface_ph"])
    final_core_ph = float(final_state["core_ph"])
    max_nh3_ppmv = float(guards["max_headspace_nh3_ppm"]["value"])

    sol = np.asarray(traj["solutes"], dtype=np.float64)
    moist_final = np.asarray(traj["moisture"][-1], dtype=np.float64)
    final_moisture = float(np.dot(vol_w, moist_final))

    # Non-chill-hackable NH3 defect: evaluate at 20 C on final surface TAN & pH,
    # and take max against peak trajectory NH3 so a 1h 1 C chill stage cannot mask spoilage.
    surf_nh4_mM = float(sol[-1, 0, SOLUTE_INDEX["nh4"]])
    nh3_20c_final = compute_nh3_headspace_ppmv(
        surf_nh4_mM, final_surface_ph, 20.0, aroma_scorer.specs
    )
    nh3_defect_ppmv = max(max_nh3_ppmv, nh3_20c_final)

    aroma = aroma_scorer.score_profile(
        bulk_voc_profile,
        ph=final_bulk_ph,
        temp_c=20.0,
        water_fraction=final_moisture,
        fat_fraction=fat_fraction,
        override_nh3_ppmv=nh3_defect_ppmv,
    )

    # Spatial rind (z <= 2.0 mm, always incl. shell 0) vs core (z > 5.0 mm, fallback shell -1)
    if voc_final_ug_kg is not None and voc_ids is not None and len(z_mm) > 0:
        sol_final = sol[-1]
        rind_mask = z_mm <= 2.0
        rind_mask[0] = True
        core_mask = z_mm > 5.0
        if not np.any(core_mask):
            core_mask = np.zeros_like(z_mm, dtype=bool)
            core_mask[-1] = True

        rind_vocs = _extract_zone_voc_profile(
            rind_mask, vol_w, voc_final_ug_kg, voc_ids, sol_final, moist_final
        )
        core_vocs = _extract_zone_voc_profile(
            core_mask, vol_w, voc_final_ug_kg, voc_ids, sol_final, moist_final
        )

        rind_w = vol_w[rind_mask] / max(float(vol_w[rind_mask].sum()), 1e-12)
        core_w = vol_w[core_mask] / max(float(vol_w[core_mask].sum()), 1e-12)
        rind_moisture = float(np.dot(rind_w, moist_final[rind_mask]))
        core_moisture = float(np.dot(core_w, moist_final[core_mask]))

        aroma_rind = aroma_scorer.score_profile(
            rind_vocs,
            ph=final_surface_ph,
            temp_c=20.0,
            water_fraction=rind_moisture,
            fat_fraction=fat_fraction,
            override_nh3_ppmv=nh3_defect_ppmv,
        )
        aroma_core = aroma_scorer.score_profile(
            core_vocs,
            ph=final_core_ph,
            temp_c=20.0,
            water_fraction=core_moisture,
            fat_fraction=fat_fraction,
        )
        if (
            np.linalg.norm(aroma_rind.embedding) == 0.0
            and np.linalg.norm(aroma_core.embedding) == 0.0
        ):
            rind_core_contrast = 0.0
        else:
            sim_rc = cosine_similarity(aroma_rind.embedding, aroma_core.embedding)
            rind_core_contrast = float(max(0.0, min(2.0, 1.0 - sim_rc)))
    else:
        aroma_rind = aroma
        aroma_core = aroma
        rind_core_contrast = 0.0

    # Best similarity to a landmark from a *different* cheese family (measures hybrid bridging)
    other_family_best_sim = -1.0
    other_family_name = aroma.nearest_family
    for lid, sim_val in aroma.landmark_similarities.items():
        fam = aroma_scorer.landmarks[lid].family
        if fam != aroma.nearest_family and sim_val > other_family_best_sim:
            other_family_best_sim = float(sim_val)
            other_family_name = fam
    if other_family_best_sim < 0.0:
        other_family_best_sim = 0.0

    novelty_dist = float(max(0.0, 1.0 - aroma.nearest_similarity))
    g_novelty = goldilocks_novelty_score(aroma.nearest_similarity, other_family_best_sim)

    desirable_score, top_descriptors = _compute_desirable_aroma_score(
        aroma,
        aroma_scorer,
        aroma_rind=aroma_rind,
        aroma_core=aroma_core,
    )

    # Bulk + rind defect penalty + fecal + alkaline + S/M & pathogen hurdle margin
    bulk_def = float(aroma.defects.total_defect_penalty)
    rind_def = float(aroma_rind.defects.total_defect_penalty)
    base_defect = max(bulk_def, rind_def)

    skatole_oav = max(
        float(aroma.headspace["skatole"].oav) if "skatole" in aroma.headspace else 0.0,
        float(aroma_rind.headspace["skatole"].oav) if "skatole" in aroma_rind.headspace else 0.0,
    )
    indole_oav = max(
        float(aroma.headspace["indole"].oav) if "indole" in aroma.headspace else 0.0,
        float(aroma_rind.headspace["indole"].oav) if "indole" in aroma_rind.headspace else 0.0,
    )
    fecal_pen = min(0.5, max(0.0, (skatole_oav - 40.0) / 160.0 + (indole_oav - 80.0) / 320.0))
    alkaline_pen = min(0.4, max(0.0, (final_surface_ph - 7.35) / 0.80))

    bulk_nacl_mM = float(np.dot(vol_w, sol[-1, :, SOLUTE_INDEX["nacl"]]))
    final_bulk_sm_pct = bulk_nacl_mM * 58.44 / 10000.0
    pathogen_max_log_growth = float(
        guards.get("pathogen_hurdle", {}).get("max_log10_growth", 0.0)
    )
    sm_pen = (
        min(0.50, max(0.0, (2.0 - final_bulk_sm_pct) / 2.0) * 0.50)
        if (sim_hours > 48.0 and final_bulk_sm_pct < 2.0)
        else 0.0
    )
    path_pen = (
        min(0.60, max(0.0, (pathogen_max_log_growth - 0.25) / 0.50))
        if pathogen_max_log_growth > 0.25
        else 0.0
    )
    sm_margin_pen = min(0.75, sm_pen + path_pen)

    total_defect = float(min(1.0, base_defect + fecal_pen + alkaline_pen + sm_margin_pen))

    eco_stability, cross_feed, n_inoc, n_est, growth_ratios = _compute_ecological_metrics(
        consortium,
        guards_doc,
        traj,
        rind_core_contrast=rind_core_contrast,
    )

    # Balanced composite ranking score (used for ordering within Pareto fronts)
    composite = float(
        0.30 * eco_stability
        + 0.25 * g_novelty
        + 0.25 * desirable_score
        + 0.10 * cross_feed
        + 0.10 * (1.0 - total_defect)
    )
    if not all_passed:
        composite *= 0.25

    top_volatiles = [
        {"id": vid, "oav": round(float(oav), 2), "weight": round(float(w), 3)}
        for vid, oav, w in aroma.top_contributors
    ]

    return CandidateMetrics(
        run_sha256=run_sha256,
        recipe_id=recipe_id,
        display_name=display_name,
        run_dir=run_dir_str,
        guard_status=guard_status,
        cull_reason=cull_reason,
        shape=shape,
        est_mass_g=est_mass_g,
        simulated_days=round(sim_hours / 24.0, 2),
        ph_at_24h=round(ph_at_24h, 4),
        final_bulk_ph=round(final_bulk_ph, 4),
        final_surface_ph=round(final_surface_ph, 4),
        final_core_ph=round(final_core_ph, 4),
        max_nh3_ppmv=round(max_nh3_ppmv, 4),
        ecological_stability_score=round(eco_stability, 4),
        cross_feeding_index=round(cross_feed, 4),
        novelty_distance=round(novelty_dist, 4),
        goldilocks_novelty_score=round(g_novelty, 4),
        desirable_aroma_score=round(desirable_score, 4),
        defect_penalty=round(total_defect, 4),
        composite_score=round(composite, 4),
        pareto_rank=None,
        nearest_landmark=aroma.nearest_landmark,
        nearest_family=aroma.nearest_family,
        nearest_similarity=round(float(aroma.nearest_similarity), 4),
        second_family=other_family_name,
        second_family_similarity=round(float(other_family_best_sim), 4),
        n_species_inoculated=n_inoc,
        n_species_established=n_est,
        species_growth_ratios=growth_ratios,
        top_volatiles_json=json.dumps(top_volatiles, sort_keys=True),
        top_descriptors=top_descriptors,
        pom_embedding=[float(x) for x in aroma.embedding.astype(np.float32)],
        rind_core_contrast=round(rind_core_contrast, 4),
        final_bulk_sm_pct=round(final_bulk_sm_pct, 4),
    )


def score_simulation_output(
    sim: SimulationOutput,
    manifest: dict | None = None,
    *,
    scorer: CheeseAromaScorer | None = None,
    run_dir: Path | None = None,
) -> CandidateMetrics:
    """Score an in-memory ``SimulationOutput`` without requiring disk artifacts."""
    if manifest is not None:
        run_sha256 = str(manifest.get("run_sha256") or "in_memory")
        sci = manifest.get("scientific_payload", {})
        consortium = list(sci.get("consortium", []))
        fat_fraction = float(sci.get("substrate", {}).get("fat_fraction", sim.recipe.fat_fraction))
        recipe_id = str(manifest.get("recipe_id") or sim.recipe.id)
        display_name = str(manifest.get("display_name") or sim.recipe.display_name or recipe_id)
    else:
        run_sha256 = "in_memory"
        consortium = [
            {
                "strain_id": c.strain_id,
                "zone": c.zone,
                "inoculum_gdw_l": c.inoculum_gdw_l,
            }
            for c in sim.recipe.cultures
        ]
        fat_fraction = float(sim.recipe.fat_fraction)
        recipe_id = sim.recipe.id
        display_name = sim.recipe.display_name

    guards_doc = {
        "guards": sim.guards,
        "stats": sim.stats,
        "final_state": {
            "bulk_ph": sim.final_bulk_ph,
            "surface_ph": sim.final_surface_ph,
            "core_ph": sim.final_core_ph,
        },
        "geometry": {
            "shape": sim.grid.shape,
            "est_mass_g": sim.grid.est_mass_g,
        },
    }
    traj = {
        "t_h": sim.t_h,
        "biomass": sim.biomass,
        "solutes": sim.solutes,
        "ph": sim.ph,
        "moisture": sim.moisture,
        "nh3_headspace_ppmv": sim.nh3_headspace_ppmv,
    }
    return _score_candidate_core(
        run_sha256=run_sha256,
        recipe_id=recipe_id,
        display_name=display_name,
        run_dir_str=str(run_dir.resolve()) if run_dir is not None else "",
        shape=sim.grid.shape,
        est_mass_g=sim.grid.est_mass_g,
        consortium=consortium,
        fat_fraction=fat_fraction,
        guards_doc=guards_doc,
        traj=traj,
        bulk_voc_profile={str(k): float(v) for k, v in sim.bulk_vocs_ug_kg.items()},
        z_mm=np.asarray(sim.grid.z_mm, dtype=np.float64),
        vol_w=np.asarray(sim.grid.volume_weights, dtype=np.float64),
        voc_final_ug_kg=np.asarray(sim.voc_final_ug_kg, dtype=np.float64),
        voc_ids=list(sim.voc_ids),
        scorer=scorer,
    )


def score_candidate_run(
    run_dir: Path,
    scorer: CheeseAromaScorer | None = None,
) -> CandidateMetrics:
    """Compute full multi-objective candidate metrics from a completed simulation run directory."""
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    guards_doc = json.loads((run_dir / "guards.json").read_text(encoding="utf-8"))
    voc_rows = pq.read_table(run_dir / "voc_profile.parquet").to_pylist()
    slices_rows = pq.read_table(run_dir / "slices_final.parquet").to_pylist()

    with np.load(run_dir / "trajectory.npz", allow_pickle=True) as npz:
        traj = {k: npz[k] for k in npz.files}

    run_sha256 = str(manifest["run_sha256"])
    recipe_id = str(manifest.get("recipe_id") or guards_doc.get("recipe_id", run_dir.name))
    display_name = str(guards_doc.get("display_name") or manifest.get("display_name") or recipe_id)

    geom_info = guards_doc.get("geometry", {})
    shape = str(
        geom_info.get("shape") or manifest["scientific_payload"]["geometry"].get("model", "plug_1d")
    )
    est_mass_g = (
        None if geom_info.get("est_mass_g") is None else float(geom_info["est_mass_g"])
    )
    consortium = list(manifest["scientific_payload"]["consortium"])
    fat_fraction = float(manifest["scientific_payload"]["substrate"]["fat_fraction"])

    voc_profile = {str(r["odorant_id"]): float(r["conc_ug_kg"]) for r in voc_rows}
    if "volume_weights" in traj:
        vol_w = np.asarray(traj["volume_weights"], dtype=np.float64)
    elif "volume_weight" in slices_rows[0]:
        vol_w = np.array([float(r["volume_weight"]) for r in slices_rows], dtype=np.float64)
    else:
        dz = np.array([float(r["dz_mm"]) for r in slices_rows], dtype=np.float64)
        vol_w = dz / dz.sum()

    if "z_mm" in traj:
        z_mm = np.asarray(traj["z_mm"], dtype=np.float64)
    elif "z_mm" in slices_rows[0]:
        z_mm = np.array([float(r["z_mm"]) for r in slices_rows], dtype=np.float64)
    else:
        z_mm = np.zeros(len(slices_rows), dtype=np.float64)

    voc_final_ug_kg = (
        np.asarray(traj["voc_final_ug_kg"], dtype=np.float64)
        if "voc_final_ug_kg" in traj
        else None
    )
    voc_ids = [str(x) for x in traj["voc_ids"]] if "voc_ids" in traj else None

    return _score_candidate_core(
        run_sha256=run_sha256,
        recipe_id=recipe_id,
        display_name=display_name,
        run_dir_str=str(run_dir.resolve()),
        shape=shape,
        est_mass_g=est_mass_g,
        consortium=consortium,
        fat_fraction=fat_fraction,
        guards_doc=guards_doc,
        traj=traj,
        bulk_voc_profile=voc_profile,
        z_mm=z_mm,
        vol_w=vol_w,
        voc_final_ug_kg=voc_final_ug_kg,
        voc_ids=voc_ids,
        scorer=scorer,
    )


def _dominates(a: tuple[float, ...], b: tuple[float, ...], eps: float = 1e-9) -> bool:
    """Return True iff objective vector `a` Pareto-dominates `b` (all >= and at least one >)."""
    ge_all = all(x >= y - eps for x, y in zip(a, b, strict=True))
    gt_any = any(x > y + eps for x, y in zip(a, b, strict=True))
    return ge_all and gt_any


def assign_pareto_ranks(candidates: list[CandidateMetrics]) -> list[CandidateMetrics]:
    """Assign exact non-dominated Pareto front ranks (1, 2, ...) to PASS candidates.

    Objectives maximized jointly:
      (ecological_stability_score, goldilocks_novelty_score, desirable_aroma_score,
       1.0 - defect_penalty)

    CULLED candidates receive `pareto_rank = None` and are sorted after PASS candidates.
    """
    passing = [c for c in candidates if c.guard_status == "PASS"]
    culled = [replace(c, pareto_rank=None) for c in candidates if c.guard_status != "PASS"]

    objs = [
        (
            c.ecological_stability_score,
            c.goldilocks_novelty_score,
            c.desirable_aroma_score,
            1.0 - c.defect_penalty,
        )
        for c in passing
    ]

    remaining = set(range(len(passing)))
    ranked_passing: list[CandidateMetrics] = []
    front_idx = 1

    while remaining:
        front: list[int] = []
        for i in remaining:
            if not any(_dominates(objs[j], objs[i]) for j in remaining if j != i):
                front.append(i)
        front_cands = [replace(passing[i], pareto_rank=front_idx) for i in front]
        front_cands.sort(key=lambda c: (-c.composite_score, c.recipe_id, c.run_sha256))
        ranked_passing.extend(front_cands)
        remaining -= set(front)
        front_idx += 1

    culled.sort(key=lambda c: (-c.composite_score, c.recipe_id, c.run_sha256))
    return ranked_passing + culled
