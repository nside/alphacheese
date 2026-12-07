"""Unit and end-to-end tests for Milestone 2 Pareto ranker, SKUs, and 3 L pilot batch cards."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from alphacheese_py.curdl.cli import main as curdl_main
from alphacheese_py.ingest.downloader import load_allowlist
from alphacheese_py.paths import examples_dir
from alphacheese_py.rank.batch_card import load_commercial_cultures
from alphacheese_py.rank.metrics import (
    CandidateMetrics,
    assign_pareto_ranks,
    goldilocks_novelty_score,
)


def test_commercial_cultures_covers_all_allowlisted_strains() -> None:
    allowlist = load_allowlist()["strains"]
    commercial = load_commercial_cultures()
    missing = sorted(set(allowlist.keys()) - set(commercial.keys()))
    assert not missing, f"Allowlisted strains missing from commercial_cultures.toml: {missing}"
    for sid, cfg in commercial.items():
        assert cfg["commercial_skus"], f"Empty commercial_skus for {sid}"
        assert cfg["dose_per_3l"].strip(), f"Empty dose_per_3l for {sid}"
        assert cfg["application"].strip(), f"Empty application for {sid}"


def test_goldilocks_novelty_curve_and_inter_family_bridge_bonus() -> None:
    carbon_copy = goldilocks_novelty_score(nearest_similarity=0.995, second_family_similarity=0.60)
    sweet_spot = goldilocks_novelty_score(nearest_similarity=0.86, second_family_similarity=0.60)
    weird_outlier = goldilocks_novelty_score(nearest_similarity=0.35, second_family_similarity=0.25)
    bridged_hybrid = goldilocks_novelty_score(
        nearest_similarity=0.88, second_family_similarity=0.86
    )

    assert sweet_spot > carbon_copy
    assert sweet_spot > weird_outlier
    assert bridged_hybrid > sweet_spot
    assert 0.0 <= weird_outlier <= 1.0
    assert 0.0 <= bridged_hybrid <= 1.0


def _fake_cand(
    rid: str,
    *,
    status: str = "PASS",
    stab: float = 0.9,
    nov: float = 0.7,
    aroma: float = 0.8,
    defect: float = 0.0,
    comp: float = 0.8,
) -> CandidateMetrics:
    return CandidateMetrics(
        run_sha256=f"sha_{rid}",
        recipe_id=rid,
        display_name=rid,
        run_dir="/tmp/x",
        guard_status=status,
        cull_reason=None if status == "PASS" else "ph_at_24h",
        shape="wheel",
        est_mass_g=380.0,
        simulated_days=40.0,
        ph_at_24h=5.15,
        final_bulk_ph=5.8,
        final_surface_ph=6.2,
        final_core_ph=5.6,
        max_nh3_ppmv=1.0,
        ecological_stability_score=stab,
        cross_feeding_index=0.8,
        novelty_distance=0.14,
        goldilocks_novelty_score=nov,
        desirable_aroma_score=aroma,
        defect_penalty=defect,
        composite_score=comp,
        pareto_rank=None,
        nearest_landmark="cheddar",
        nearest_family="gouda_cheddar",
        nearest_similarity=0.86,
        second_family="swiss",
        second_family_similarity=0.84,
        n_species_inoculated=3,
        n_species_established=3,
        species_growth_ratios={"a": 10.0},
        top_volatiles_json="[]",
        top_descriptors=("cheesy", "nutty"),
        pom_embedding=[0.0] * 256,
    )


def test_pareto_front_dominance_and_cull_ordering() -> None:
    c_best_stab = _fake_cand("best_stab", stab=0.98, nov=0.60, aroma=0.80, defect=0.0, comp=0.82)
    c_best_nov = _fake_cand("best_nov", stab=0.85, nov=0.92, aroma=0.85, defect=0.0, comp=0.86)
    c_dominated = _fake_cand("dominated", stab=0.80, nov=0.55, aroma=0.70, defect=0.1, comp=0.68)
    c_culled = _fake_cand(
        "culled_high_nov",
        status="CULLED",
        stab=1.0,
        nov=1.0,
        aroma=1.0,
        defect=0.0,
        comp=0.25,
    )

    ranked = assign_pareto_ranks([c_dominated, c_culled, c_best_stab, c_best_nov])
    by_id = {c.recipe_id: c for c in ranked}

    assert by_id["best_stab"].pareto_rank == 1
    assert by_id["best_nov"].pareto_rank == 1
    assert by_id["dominated"].pareto_rank == 2
    assert by_id["culled_high_nov"].pareto_rank is None
    # Front 1 ordered by composite desc, then front 2, then culled last
    assert [c.recipe_id for c in ranked] == [
        "best_nov",
        "best_stab",
        "dominated",
        "culled_high_nov",
    ]


def test_cross_kingdom_discovery_file_passes_curdl_check(
    capsys: pytest.CaptureFixture[str],
) -> None:
    disc = examples_dir() / "cross_kingdom_discovery.curdl"
    rc = curdl_main(["check", str(disc)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "6 recipe(s), 6 sweep(s) verified" in out


def test_curdl_sweep_all_and_rank_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src = (
        '(use "stdlib/cultures.curdl")\n'
        '(use "stdlib/substrates.curdl")\n'
        '(use "stdlib/caves.curdl")\n'
        "(recipe fast-wheel\n"
        '  :version "0.1"\n'
        "  :seed 42\n"
        '  :display-name "Fast Wheel Pilot"\n'
        "  (geometry wheel :diameter 100mm :height 44mm)\n"
        "  curd-semi-soft\n"
        "  (consortium\n"
        "    (strain lactococcus-lactis-inf517 :at :paste :init 0.05g-dw/L)\n"
        "    (strain debaryomyces-hansenii-lu2021 :at :surface :init 0.025g-dw/L))\n"
        "  (schedule\n"
        "    (stage acid :for 24h :temp 30C :rh 90% :max-dt 0.5h)\n"
        "    (stage cool :for 24h :temp 13C :rh 92% :brine 6.0% :max-dt 2h))\n"
        "  guards-standard)\n"
        "(sweep fast-sw-a :base fast-wheel :axes ((:schedule.cool.temp [12C 14C])))\n"
        "(sweep fast-sw-b :base fast-wheel :axes ((:geometry.diameter [95mm 110mm])))\n"
    )
    f = tmp_path / "mini_disc.curdl"
    f.write_text(src, encoding="utf-8")

    sweep_dir = tmp_path / "sweeps"
    rc_sw = curdl_main(
        [
            "sweep",
            str(f),
            "--all-sweeps",
            "--allow-culled",
            "--workers",
            "2",
            "--out",
            str(sweep_dir),
        ]
    )
    capsys.readouterr()
    assert rc_sw == 0

    rank_dir = tmp_path / "ranked"
    rc_rk = curdl_main(
        [
            "rank",
            str(sweep_dir),
            "--top",
            "3",
            "--milk-liters",
            "3.0",
            "--out",
            str(rank_dir),
        ]
    )
    out = capsys.readouterr().out
    assert rc_rk == 0
    assert "Pareto front #1" in out

    pq_path = rank_dir / "ranked_candidates.parquet"
    assert pq_path.is_file()
    tbl = pq.read_table(pq_path)
    assert tbl.num_rows == 4
    rows = tbl.to_pylist()
    assert all(len(r["pom_embedding"]) == 256 for r in rows)
    assert any(r["pareto_rank"] == 1 for r in rows)

    summary = json.loads((rank_dir / "shortlist_summary.json").read_text(encoding="utf-8"))
    assert summary["total_candidates"] == 4
    assert len(summary["shortlist"]) == 3

    first_card = Path(summary["shortlist"][0]["batch_card"])
    assert first_card.is_file()
    card_md = first_card.read_text(encoding="utf-8")
    assert "Danisco Choozit" in card_md
    assert "3.0 L" in card_md
    assert "Wet-Lab Observation Log" in card_md
