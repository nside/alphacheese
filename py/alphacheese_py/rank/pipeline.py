"""Discovery sweep ranking pipeline writing ranked_candidates.parquet and pilot batch cards."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from alphacheese_py.aroma.scorer import CheeseAromaScorer
from alphacheese_py.rank.batch_card import load_commercial_cultures, render_pilot_batch_card
from alphacheese_py.rank.metrics import (
    CandidateMetrics,
    assign_pareto_ranks,
    score_candidate_run,
)

REQUIRED_RUN_FILES = ("manifest.json", "guards.json", "trajectory.npz", "voc_profile.parquet")


def _is_run_dir(path: Path) -> bool:
    return path.is_dir() and all((path / f).is_file() for f in REQUIRED_RUN_FILES)


def discover_run_dirs(inputs: list[Path]) -> list[Path]:
    """Recursively discover completed simulation run directories under `inputs`."""
    found: list[Path] = []
    seen: set[Path] = set()

    for raw in inputs:
        p = raw.resolve()
        if _is_run_dir(p):
            if p not in seen:
                seen.add(p)
                found.append(p)
            continue
        if p.is_dir():
            for guards_file in sorted(p.rglob("guards.json")):
                cand_dir = guards_file.parent.resolve()
                if cand_dir not in seen and _is_run_dir(cand_dir):
                    seen.add(cand_dir)
                    found.append(cand_dir)

    found.sort(key=lambda d: str(d))
    return found


def _safe_slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "recipe"


def write_ranked_candidates_parquet(candidates: list[CandidateMetrics], out_path: Path) -> Path:
    """Write ranked candidates to Parquet matching SPEC schema (including list<float32> POM)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema(
        [
            ("run_sha256", pa.string()),
            ("recipe_id", pa.string()),
            ("display_name", pa.string()),
            ("run_dir", pa.string()),
            ("guard_status", pa.string()),
            ("cull_reason", pa.string()),
            ("shape", pa.string()),
            ("est_mass_g", pa.float64()),
            ("simulated_days", pa.float64()),
            ("ph_at_24h", pa.float64()),
            ("final_bulk_ph", pa.float64()),
            ("final_surface_ph", pa.float64()),
            ("final_core_ph", pa.float64()),
            ("max_nh3_ppmv", pa.float64()),
            ("ecological_stability_score", pa.float64()),
            ("cross_feeding_index", pa.float64()),
            ("novelty_distance", pa.float64()),
            ("goldilocks_novelty_score", pa.float64()),
            ("desirable_aroma_score", pa.float64()),
            ("defect_penalty", pa.float64()),
            ("composite_score", pa.float64()),
            ("pareto_rank", pa.int32()),
            ("nearest_landmark", pa.string()),
            ("nearest_family", pa.string()),
            ("nearest_similarity", pa.float64()),
            ("second_family", pa.string()),
            ("second_family_similarity", pa.float64()),
            ("n_species_inoculated", pa.int32()),
            ("n_species_established", pa.int32()),
            ("top_volatiles_json", pa.string()),
            ("top_descriptors", pa.list_(pa.string())),
            ("pom_embedding", pa.list_(pa.float32())),
            ("rind_core_contrast", pa.float64()),
            ("final_bulk_sm_pct", pa.float64()),
        ]
    )

    rows = [
        {
            "run_sha256": c.run_sha256,
            "recipe_id": c.recipe_id,
            "display_name": c.display_name,
            "run_dir": c.run_dir,
            "guard_status": c.guard_status,
            "cull_reason": c.cull_reason,
            "shape": c.shape,
            "est_mass_g": c.est_mass_g,
            "simulated_days": c.simulated_days,
            "ph_at_24h": c.ph_at_24h,
            "final_bulk_ph": c.final_bulk_ph,
            "final_surface_ph": c.final_surface_ph,
            "final_core_ph": c.final_core_ph,
            "max_nh3_ppmv": c.max_nh3_ppmv,
            "ecological_stability_score": c.ecological_stability_score,
            "cross_feeding_index": c.cross_feeding_index,
            "novelty_distance": c.novelty_distance,
            "goldilocks_novelty_score": c.goldilocks_novelty_score,
            "desirable_aroma_score": c.desirable_aroma_score,
            "defect_penalty": c.defect_penalty,
            "composite_score": c.composite_score,
            "pareto_rank": c.pareto_rank,
            "nearest_landmark": c.nearest_landmark,
            "nearest_family": c.nearest_family,
            "nearest_similarity": c.nearest_similarity,
            "second_family": c.second_family,
            "second_family_similarity": c.second_family_similarity,
            "n_species_inoculated": c.n_species_inoculated,
            "n_species_established": c.n_species_established,
            "top_volatiles_json": c.top_volatiles_json,
            "top_descriptors": list(c.top_descriptors),
            "pom_embedding": c.pom_embedding,
            "rind_core_contrast": c.rind_core_contrast,
            "final_bulk_sm_pct": c.final_bulk_sm_pct,
        }
        for c in candidates
    ]

    table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(table, out_path)
    return out_path


def rank_run_directories(
    input_dirs: list[Path],
    out_dir: Path,
    *,
    top_k: int = 12,
    milk_liters: float = 3.0,
    deduplicate_by_sha: bool = True,
) -> tuple[list[CandidateMetrics], dict[str, Path]]:
    """Discover, score, Pareto-rank runs, and emit ranked_candidates.parquet + pilot batch cards."""
    run_dirs = discover_run_dirs(input_dirs)
    if not run_dirs:
        raise FileNotFoundError(
            f"No completed simulation run directories found under: {[str(p) for p in input_dirs]}"
        )

    scorer = CheeseAromaScorer()
    comm_cultures = load_commercial_cultures()

    scored: list[CandidateMetrics] = []
    seen_shas: set[str] = set()
    for rdir in run_dirs:
        cand = score_candidate_run(rdir, scorer=scorer)
        if deduplicate_by_sha:
            if cand.run_sha256 in seen_shas:
                continue
            seen_shas.add(cand.run_sha256)
        scored.append(cand)

    ranked = assign_pareto_ranks(scored)

    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    parquet_path = write_ranked_candidates_parquet(ranked, out_dir / "ranked_candidates.parquet")
    written["ranked_candidates_parquet"] = parquet_path

    # Emit Markdown pilot batch cards for top-K PASS candidates
    passing = [c for c in ranked if c.guard_status == "PASS"]
    shortlist = passing[: max(0, top_k)]
    cards_dir = out_dir / "batch_cards"
    cards_dir.mkdir(parents=True, exist_ok=True)

    card_files: list[str] = []
    for idx, cand in enumerate(shortlist, start=1):
        manifest = json.loads((Path(cand.run_dir) / "manifest.json").read_text(encoding="utf-8"))
        md = render_pilot_batch_card(
            cand,
            manifest,
            rank_position=idx,
            milk_liters=milk_liters,
            commercial_cultures=comm_cultures,
        )
        card_name = f"{idx:02d}_{_safe_slug(cand.recipe_id)}.md"
        card_path = cards_dir / card_name
        card_path.write_text(md, encoding="utf-8")
        card_files.append(str(card_path))

    summary = {
        "total_candidates": len(ranked),
        "passing_candidates": len(passing),
        "culled_candidates": len(ranked) - len(passing),
        "pareto_front_1_count": sum(1 for c in passing if c.pareto_rank == 1),
        "milk_liters": milk_liters,
        "shortlist": [
            {
                "rank": idx,
                "pareto_rank": c.pareto_rank,
                "recipe_id": c.recipe_id,
                "display_name": c.display_name,
                "run_sha256": c.run_sha256,
                "shape": c.shape,
                "est_mass_g": c.est_mass_g,
                "composite_score": c.composite_score,
                "ecological_stability_score": c.ecological_stability_score,
                "goldilocks_novelty_score": c.goldilocks_novelty_score,
                "desirable_aroma_score": c.desirable_aroma_score,
                "cross_feeding_index": c.cross_feeding_index,
                "defect_penalty": c.defect_penalty,
                "nearest_family": c.nearest_family,
                "nearest_similarity": c.nearest_similarity,
                "second_family": c.second_family,
                "second_family_similarity": c.second_family_similarity,
                "n_species_established": c.n_species_established,
                "n_species_inoculated": c.n_species_inoculated,
                "rind_core_contrast": c.rind_core_contrast,
                "final_bulk_sm_pct": c.final_bulk_sm_pct,
                "batch_card": card_files[idx - 1],
            }
            for idx, c in enumerate(shortlist, start=1)
        ],
    }
    summary_path = out_dir / "shortlist_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    written["shortlist_summary_json"] = summary_path
    written["batch_cards_dir"] = cards_dir

    return ranked, written
