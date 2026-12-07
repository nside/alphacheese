"""Command-line interface for AlphaCheese Spike 0 (ingest, run, validate, benchmark)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from alphacheese_py.aroma.scorer import CheeseAromaScorer
from alphacheese_py.ingest.build_registries import (
    build_cheese_odorants_csv,
    build_milk_base_media_toml,
)
from alphacheese_py.ingest.downloader import (
    download_ref_assets,
    verify_all_allowlisted_assets,
)
from alphacheese_py.ingest.gem_compiler import compile_core_strains
from alphacheese_py.paths import repo_root
from alphacheese_py.sim.engine import SOLUTE_INDEX, run_simulation
from alphacheese_py.sim.io import write_simulation_artifacts
from alphacheese_py.sim.recipes import (
    ALL_RECIPES,
    recipe_acidification_24h,
    recipe_bloomy_camembert,
    recipe_blue_roquefort,
    recipe_gouda_cheddar,
    recipe_rind_succession,
    recipe_swiss_emmental,
    recipe_washed_rind,
)


def cmd_ingest(args: argparse.Namespace) -> int:
    print("[1/3] Downloading & SHA-256 verifying allowlisted GEMs and OpenPOM catalogue...")
    verified = verify_all_allowlisted_assets()
    print(f"      Verified {len(verified)} assets.")

    if args.rebuild_registries:
        print(
            "[2/3] Fetching reference datasets and rebuilding "
            "milk_base_media.toml and cheese_odorants.csv..."
        )
        ref_paths = download_ref_assets()
        print(f"      Verified {len(ref_paths)} reference assets.")
        build_milk_base_media_toml()
        build_cheese_odorants_csv()
    else:
        print("[2/3] Keeping curated registries (pass --rebuild-registries to regenerate).")

    print("[3/3] Compiling allowlisted GEMs via cobra (glpk) -> sparse Parquet IR...")
    summaries = compile_core_strains(force=args.force)
    for sid, m in summaries.items():
        fba = m["live_fba_verification"]
        print(
            f"      {sid:42s} M={m['n_mets']:4d} R={m['n_rxns']:4d} "
            f"MNX={m['n_exchanges_with_mnxm']:3d}/{m['n_exchanges']:3d} "
            f"mu={fba['mu']:.4f} ({fba['condition']})"
        )
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    if args.recipe not in ALL_RECIPES:
        print(f"Unknown recipe '{args.recipe}'. Available: {sorted(ALL_RECIPES)}", file=sys.stderr)
        return 2
    rec = ALL_RECIPES[args.recipe]()
    sim = run_simulation(rec, warm_start=not args.cold_start)
    scorer = CheeseAromaScorer()
    aroma = scorer.score_profile(
        sim.bulk_vocs_ug_kg,
        ph=sim.final_bulk_ph,
        temp_c=20.0,
        water_fraction=float(np.dot(sim.grid.volume_weights, sim.moisture[-1])),
        fat_fraction=rec.fat_fraction,
        override_nh3_ppmv=float(sim.nh3_headspace_ppmv[-1]),
    )
    out_dir = Path(args.out) if args.out else (repo_root() / "runs" / rec.id)
    write_simulation_artifacts(out_dir, sim, aroma)

    print(f"Recipe:      {rec.display_name}")
    print(
        f"Wall time:   {sim.stats['wall_time_s']:.3f} s "
        f"({sim.stats['total_lp_calls']} LPs, {sim.stats['ms_per_lp']:.3f} ms/LP)"
    )
    print(
        f"Final pH:    core={sim.final_core_ph:.2f}, "
        f"surface={sim.final_surface_ph:.2f}, bulk={sim.final_bulk_ph:.2f}"
    )
    print(f"Guards:      all_passed={sim.guards['all_passed']}")
    print(
        f"Aroma match: {aroma.nearest_landmark} "
        f"({aroma.nearest_family}, cos={aroma.nearest_similarity:.4f})"
    )
    print(f"Artifacts:   {out_dir}")
    return 0 if sim.guards["all_passed"] else 1


def cmd_validate(_args: argparse.Namespace) -> int:
    all_ok = True
    scorer = CheeseAromaScorer()

    print("=== Validation 1: 24h Acidification & Mass Sanity ===")
    s1 = run_simulation(recipe_acidification_24h())
    v1_ok = (
        s1.ph[0, -1] >= 6.5
        and 4.9 <= s1.final_core_ph <= 5.3
        and s1.guards["all_passed"]
        and s1.guards["no_negative_mass"]["passed"]
    )
    min_m = s1.guards["no_negative_mass"]["min_value"]
    print(
        f"  [{'PASS' if v1_ok else 'FAIL'}] Core pH: {s1.ph[0, -1]:.2f} -> {s1.final_core_ph:.2f} "
        f"(<= 5.30), guards={s1.guards['all_passed']}, min_mass={min_m:.3e}"
    )
    all_ok &= v1_ok

    print(
        "\n=== Validation 2: Rind Ecological Succession (L. lactis -> D. hansenii -> B. linens) ==="
    )
    s2 = run_simulation(recipe_rind_succession(total_days=60.0))
    idx_24 = int(np.argmin(np.abs(s2.t_h - 24.0)))
    idx_5d = int(np.argmin(np.abs(s2.t_h - 120.0)))
    ph_24_surf = float(s2.ph[idx_24, 0])
    ph_end_surf = float(s2.ph[-1, 0])
    bl_24 = float(s2.biomass[idx_24, 0, 2])
    bl_5d = float(s2.biomass[idx_5d, 0, 2])
    bl_end = float(s2.biomass[-1, 0, 2])
    dh_0 = float(s2.biomass[0, 0, 1])
    dh_max = float(np.max(s2.biomass[:, 0, 1]))
    lac_24 = float(s2.solutes[idx_24, 0, SOLUTE_INDEX["lactate"]])
    lac_end = float(s2.solutes[-1, 0, SOLUTE_INDEX["lactate"]])
    v2_ok = (
        ph_24_surf <= 5.35
        and bl_5d <= bl_24 * 1.01  # B. linens suppressed during acidic phase (24h -> 5d)
        and dh_max > dh_0 * 10.0  # D. hansenii blooms on surface lactate
        and lac_end < lac_24 * 0.50  # surface lactate depleted
        and ph_end_surf >= 6.0  # surface deacidified > 6.0
        and bl_end > bl_5d * 5.0  # B. linens secondary growth unlocked after deacidification
        and s2.guards["all_passed"]
    )
    tag2 = "PASS" if v2_ok else "FAIL"
    print(
        f"  [{tag2}] Surf pH: 24h={ph_24_surf:.2f} -> end={ph_end_surf:.2f}; "
        f"Surf lactate: {lac_24:.1f} -> {lac_end:.1f} mM; "
        f"D. hansenii: {dh_0:.3f} -> max {dh_max:.3f}; "
        f"B. linens: 24h={bl_24:.4f} -> 5d={bl_5d:.4f} -> end={bl_end:.4f} gDW/L"
    )
    all_ok &= v2_ok

    print("\n=== Validation 3: Odor Landmark Calibration (OpenPOM OAV-Weighted) ===")
    cal_recipes = [
        recipe_gouda_cheddar(),
        recipe_swiss_emmental(),
        recipe_blue_roquefort(),
        recipe_washed_rind(),
        recipe_bloomy_camembert(),
    ]
    v3_ok = True
    for rec in cal_recipes:
        sim = run_simulation(rec)
        aroma = scorer.score_profile(
            sim.bulk_vocs_ug_kg,
            ph=sim.final_bulk_ph,
            temp_c=20.0,
            water_fraction=float(np.dot(sim.grid.volume_weights, sim.moisture[-1])),
            fat_fraction=rec.fat_fraction,
            override_nh3_ppmv=float(sim.nh3_headspace_ppmv[-1]),
        )
        ok = aroma.nearest_family == rec.expected_family and sim.guards["all_passed"]
        v3_ok &= ok
        print(
            f"  [{'PASS' if ok else 'FAIL'}] {rec.id:18s} expected={rec.expected_family:13s} "
            f"got={aroma.nearest_family:13s} "
            f"({aroma.nearest_landmark}, cos={aroma.nearest_similarity:.4f})"
        )
    all_ok &= v3_ok

    print("\n=== Validation 4: Warm-Start HiGHS 60-Day Benchmark ===")
    bench = run_benchmark()
    print(json.dumps(bench, indent=2))
    v4_ok = bench["warm_start_speedup"] > 2.0 and bench["warm_wall_time_s"] < 30.0
    print(
        f"  [{'PASS' if v4_ok else 'FAIL'}] Warm-start speedup={bench['warm_start_speedup']:.2f}x"
    )
    all_ok &= v4_ok

    return 0 if all_ok else 1


def _run_worker_60d(_idx: int) -> dict:
    """Top-level picklable worker for live multi-core ProcessPoolExecutor sweep benchmark."""
    rec = recipe_rind_succession(total_days=60.0)
    sim = run_simulation(rec, warm_start=True)
    return {
        "wall_time_s": sim.stats["wall_time_s"],
        "total_lp_calls": sim.stats["total_lp_calls"],
        "infeasible_lps": sim.stats["infeasible_lps"],
        "all_passed": sim.guards["all_passed"],
    }


def run_parallel_sweep_benchmark(n_trajectories: int | None = None) -> dict:
    """Measure live multi-core 60-day sweep throughput with single-threaded HiGHS workers."""
    n_cores = os.cpu_count() or 16
    n_tasks = n_trajectories if n_trajectories is not None else n_cores
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_cores) as pool:
        results = list(pool.map(_run_worker_60d, range(n_tasks)))
    elapsed_s = time.perf_counter() - t0
    traj_per_min = (n_tasks / max(elapsed_s, 1e-6)) * 60.0
    return {
        "n_workers": n_cores,
        "n_trajectories": n_tasks,
        "elapsed_wall_s": round(elapsed_s, 3),
        "mean_worker_wall_s": round(
            sum(r["wall_time_s"] for r in results) / max(len(results), 1), 3
        ),
        "measured_sweep_traj_per_min": round(traj_per_min, 1),
        "total_infeasible_lps": sum(r["infeasible_lps"] for r in results),
        "all_guards_passed": all(r["all_passed"] for r in results),
    }


def run_benchmark(cold_days: float = 5.0, include_parallel: bool = False) -> dict:
    """Measure 60-day warm-start timing, warm-vs-cold speedup & equivalence, and 16c throughput."""
    rec_60 = recipe_rind_succession(total_days=60.0)
    warm_60 = run_simulation(rec_60, warm_start=True)

    # Matched window for warm-vs-cold speedup & numerical equivalence verification
    rec_cmp = recipe_rind_succession(total_days=cold_days)
    warm_cmp = run_simulation(rec_cmp, warm_start=True)
    cold_cmp = run_simulation(rec_cmp, warm_start=False, cold_presolve="on")

    max_dph = float(np.max(np.abs(warm_cmp.ph - cold_cmp.ph)))
    max_dbio = float(np.max(np.abs(warm_cmp.biomass - cold_cmp.biomass)))
    max_dsol = float(np.max(np.abs(warm_cmp.solutes - cold_cmp.solutes)))

    n_cores = os.cpu_count() or 16
    speedup_lp = cold_cmp.stats["ms_per_lp"] / max(warm_cmp.stats["ms_per_lp"], 1e-6)
    speedup_wall = cold_cmp.stats["wall_time_s"] / max(warm_cmp.stats["wall_time_s"], 1e-6)
    # Conservative 0.85 parallel efficiency across single-threaded workers
    traj_per_min_16c = (60.0 / max(warm_60.stats["wall_time_s"], 1e-6)) * n_cores * 0.85

    out: dict = {
        "recipe": rec_60.id,
        "simulated_days": 60.0,
        "n_species": len(rec_60.cultures),
        "n_shells": rec_60.geometry.n_shells,
        "total_steps": warm_60.stats["total_steps"],
        "total_lp_calls": warm_60.stats["total_lp_calls"],
        "pruned_lp_skips": warm_60.stats["pruned_lp_skips"],
        "infeasible_lps": warm_60.stats["infeasible_lps"],
        "warm_wall_time_s": warm_60.stats["wall_time_s"],
        "warm_ms_per_lp": warm_60.stats["ms_per_lp"],
        "comparison_days": cold_days,
        "warm_cmp_wall_time_s": warm_cmp.stats["wall_time_s"],
        "cold_cmp_wall_time_s": cold_cmp.stats["wall_time_s"],
        "warm_cmp_ms_per_lp": warm_cmp.stats["ms_per_lp"],
        "cold_cmp_ms_per_lp": cold_cmp.stats["ms_per_lp"],
        "warm_start_speedup_lp": round(speedup_lp, 2),
        "warm_start_speedup": round(speedup_wall, 2),
        "warm_vs_cold_max_dph": max_dph,
        "warm_vs_cold_max_dbio": max_dbio,
        "warm_vs_cold_max_dsol": max_dsol,
        "cpu_cores": n_cores,
        "projected_sweep_traj_per_min_16core": round(traj_per_min_16c, 1),
    }
    if include_parallel:
        out["live_parallel_sweep"] = run_parallel_sweep_benchmark()
    return out


def cmd_benchmark(args: argparse.Namespace) -> int:
    print(json.dumps(run_benchmark(include_parallel=bool(args.parallel)), indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="alphacheese", description="AlphaCheese Spike 0 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest", help="Download, verify SHA-256, and compile core GEMs")
    p_ing.add_argument("--force", action="store_true", help="Recompile existing Parquet bundles")
    p_ing.add_argument(
        "--rebuild-registries",
        action="store_true",
        help="Regenerate cheese_odorants.csv and milk_base_media.toml from raw refs",
    )
    p_ing.set_defaults(func=cmd_ingest)

    p_run = sub.add_parser("run", help="Run a single canonical cheese recipe")
    p_run.add_argument("recipe", choices=sorted(ALL_RECIPES))
    p_run.add_argument("--out", type=str, default=None)
    p_run.add_argument("--cold-start", action="store_true")
    p_run.set_defaults(func=cmd_run)

    p_val = sub.add_parser("validate", help="Run all 4 Spike 0 validations")
    p_val.set_defaults(func=cmd_validate)

    p_b = sub.add_parser("benchmark", help="Benchmark warm-start vs cold-start 60-day HiGHS dFBA")
    p_b.add_argument(
        "--parallel",
        action="store_true",
        help="Also run live multi-core ProcessPoolExecutor 60-day sweep benchmark",
    )
    p_b.set_defaults(func=cmd_benchmark)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
