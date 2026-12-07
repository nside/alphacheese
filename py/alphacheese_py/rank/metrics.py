"""Multi-objective ecological, Goldilocks novelty, and desirability scoring for AlphaCheese."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from alphacheese_py.aroma.scorer import CheeseAromaScorer
from alphacheese_py.sim.engine import SOLUTE_INDEX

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
    voc_rows: list[dict],
    scorer: CheeseAromaScorer,
) -> tuple[float, tuple[str, ...]]:
    """Compute [0, 1] desirable cheese-aroma score & top descriptors from OpenPOM smell labels."""
    pos_mass = 0.0
    neg_mass = 0.0
    desc_weights: dict[str, float] = {}
    n_active_odorants = 0

    for row in voc_rows:
        oid = str(row["odorant_id"])
        w = float(row.get("openpom_weight", 0.0))
        oav = float(row.get("oav", 0.0))
        if oav >= 1.0 and oid not in ("ammonia", "hydrogen_sulfide"):
            n_active_odorants += 1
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
            desc_weights[term] = desc_weights.get(term, 0.0) + per_term_w
            if term in DESIRABLE_DESCRIPTORS:
                pos_mass += per_term_w
            elif term in OFFNOTE_DESCRIPTORS:
                neg_mass += per_term_w

    total_judged = pos_mass + neg_mass
    if total_judged <= 1e-9:
        return 0.0, ()

    desirability_ratio = pos_mass / (pos_mass + 1.35 * neg_mass)
    # Complexity factor: rich cheeses have >= 4 odorants above OAV 1.0
    complexity = min(1.0, n_active_odorants / 5.0)
    score = float(max(0.0, min(1.0, desirability_ratio * (0.65 + 0.35 * complexity))))

    top_desc = tuple(
        k for k, _ in sorted(desc_weights.items(), key=lambda kv: kv[1], reverse=True)[:6]
    )
    return score, top_desc


def _compute_ecological_metrics(
    manifest: dict,
    guards_doc: dict,
    traj: dict[str, np.ndarray],
) -> tuple[float, float, int, int, dict[str, float]]:
    """Compute (ecological_stability_score, cross_feeding_index, n_inoc, n_est, growth_ratios)."""
    bio = np.asarray(traj["biomass"], dtype=np.float64)  # (T, Nz, Ns)
    sol = np.asarray(traj["solutes"], dtype=np.float64)  # (T, Nz, Nm)
    ph = np.asarray(traj["ph"], dtype=np.float64)  # (T, Nz)

    consortium = manifest["scientific_payload"]["consortium"]
    n_species = len(consortium)
    if n_species == 0 or bio.shape[2] == 0:
        return 0.0, 0.0, 0, 0, {}

    growth_ratios: dict[str, float] = {}
    est_scores: list[float] = []
    n_established = 0
    active_zones: set[str] = set()
    active_kingdoms: set[str] = set()

    for s_idx, item in enumerate(consortium):
        sid = str(item["strain_id"])
        zone = str(item["zone"])
        x0 = float(bio[0, :, s_idx].max())
        x_peak = float(bio[:, :, s_idx].max())
        x_end = float(bio[-1, :, s_idx].max())
        ratio = (x_peak / x0) if x0 > 1e-9 else 0.0
        growth_ratios[sid] = round(ratio, 3)

        if ratio >= 1.5:
            n_established += 1
            est_scores.append(1.0)
            active_zones.add(zone)
            # Infer broad kingdom from strain_id / safety tier
            if any(k in sid for k in ("penicillium",)):
                active_kingdoms.add("filamentous_fungi")
            elif any(k in sid for k in ("debaryomyces", "geotrichum", "kluyveromyces", "saccharo")):
                active_kingdoms.add("yeast")
            else:
                active_kingdoms.add("bacteria")
        elif x0 > 1e-9 and (x_end / x0) >= 0.75:
            est_scores.append(0.45)
        else:
            est_scores.append(min(0.4, max(0.0, (ratio - 1.0) * 0.8)))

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

    # Cross-feeding & spatial niche differentiation index in [0, 1]
    kingdom_score = min(1.0, max(0.0, (len(active_kingdoms) - 1) / 2.0))  # 0=1k, 0.5=2k, 1.0=3k
    zone_score = 1.0 if len(active_zones) >= 2 else 0.25 * len(active_zones)

    # Genuine metabolic cross-feeding evidence:
    # (a) Surface lactate depletion -> rind deacidification gradient, OR
    # (b) Anaerobic lactate -> Layer A propionate conversion
    surf_lac_peak = float(sol[:, 0, SOLUTE_INDEX["lactate"]].max())
    surf_lac_end = float(sol[-1, 0, SOLUTE_INDEX["lactate"]])
    lac_depletion = (
        max(0.0, (surf_lac_peak - surf_lac_end) / surf_lac_peak) if surf_lac_peak > 5.0 else 0.0
    )
    ph_grad = max(0.0, float(ph[-1, 0] - ph[-1, -1]))
    ppa_bulk = float(sol[-1, :, SOLUTE_INDEX["propionate"]].mean())
    cross_feed_evidence = min(
        1.0,
        0.5 * min(1.0, lac_depletion / 0.5)
        + 0.35 * min(1.0, ph_grad / 0.25)
        + 0.55 * min(1.0, ppa_bulk / 30.0),
    )

    cross_feeding = float(
        max(
            0.0,
            min(1.0, 0.35 * kingdom_score + 0.25 * zone_score + 0.40 * cross_feed_evidence),
        )
    )

    return stability, cross_feeding, n_species, n_established, growth_ratios


def score_candidate_run(
    run_dir: Path,
    scorer: CheeseAromaScorer | None = None,
) -> CandidateMetrics:
    """Compute full multi-objective candidate metrics from a completed simulation run directory."""
    aroma_scorer = scorer or CheeseAromaScorer()

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    guards_doc = json.loads((run_dir / "guards.json").read_text(encoding="utf-8"))
    voc_rows = pq.read_table(run_dir / "voc_profile.parquet").to_pylist()
    slices_rows = pq.read_table(run_dir / "slices_final.parquet").to_pylist()

    with np.load(run_dir / "trajectory.npz", allow_pickle=True) as npz:
        traj = {k: npz[k] for k in npz.files}

    run_sha256 = str(manifest["run_sha256"])
    recipe_id = str(manifest.get("recipe_id") or guards_doc.get("recipe_id", run_dir.name))
    display_name = str(guards_doc.get("display_name") or manifest.get("display_name") or recipe_id)

    guards = guards_doc["guards"]
    all_passed = bool(guards.get("all_passed", False))
    failed_guards = [
        k for k, v in guards.items() if isinstance(v, dict) and v.get("passed") is False
    ]
    guard_status = "PASS" if all_passed else "CULLED"
    cull_reason = None if all_passed else ", ".join(sorted(failed_guards))

    geom_info = guards_doc.get("geometry", {})
    shape = str(
        geom_info.get("shape") or manifest["scientific_payload"]["geometry"].get("model", "plug_1d")
    )
    est_mass_g = (
        None if geom_info.get("est_mass_g") is None else float(geom_info["est_mass_g"])
    )

    sim_hours = float(guards_doc.get("stats", {}).get("simulated_hours", 0.0))
    ph_at_24h = float(guards["ph_at_24h"]["value"])
    final_state = guards_doc["final_state"]
    final_bulk_ph = float(final_state["bulk_ph"])
    final_surface_ph = float(final_state["surface_ph"])
    final_core_ph = float(final_state["core_ph"])
    max_nh3_ppmv = float(guards["max_headspace_nh3_ppm"]["value"])

    # Recompute exact OpenPOM embedding & landmark similarities from voc_profile.parquet
    voc_profile = {str(r["odorant_id"]): float(r["conc_ug_kg"]) for r in voc_rows}
    if "volume_weight" in slices_rows[0]:
        vol_w = np.array([float(r["volume_weight"]) for r in slices_rows], dtype=np.float64)
    else:
        dz = np.array([float(r["dz_mm"]) for r in slices_rows], dtype=np.float64)
        vol_w = dz / dz.sum()
    final_moisture = float(
        np.dot(vol_w, np.array([float(r["moisture"]) for r in slices_rows], dtype=np.float64))
    )
    fat_fraction = float(manifest["scientific_payload"]["substrate"]["fat_fraction"])
    nh3_final = float(traj["nh3_headspace_ppmv"][-1])

    aroma = aroma_scorer.score_profile(
        voc_profile,
        ph=final_bulk_ph,
        temp_c=20.0,
        water_fraction=final_moisture,
        fat_fraction=fat_fraction,
        override_nh3_ppmv=nh3_final,
    )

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

    desirable_score, top_descriptors = _compute_desirable_aroma_score(voc_rows, aroma_scorer)

    # Extended defect penalty: inorganic NH3/H2S + extreme skatole/indole + over-alkalinity
    base_defect = float(aroma.defects.total_defect_penalty)
    skatole_oav = float(aroma.headspace["skatole"].oav) if "skatole" in aroma.headspace else 0.0
    indole_oav = float(aroma.headspace["indole"].oav) if "indole" in aroma.headspace else 0.0
    fecal_pen = min(0.5, max(0.0, (skatole_oav - 40.0) / 160.0 + (indole_oav - 80.0) / 320.0))
    alkaline_pen = min(0.4, max(0.0, (final_surface_ph - 7.35) / 0.80))
    total_defect = float(min(1.0, base_defect + fecal_pen + alkaline_pen))

    eco_stability, cross_feed, n_inoc, n_est, growth_ratios = _compute_ecological_metrics(
        manifest, guards_doc, traj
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
        run_dir=str(run_dir.resolve()),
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
