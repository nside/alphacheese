"""Unified CLI for `curdl` (`check`, `lock`, `run`, `sweep`)."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from alphacheese_py.aroma.scorer import CheeseAromaScorer
from alphacheese_py.curdl.errors import CurdlError
from alphacheese_py.curdl.evaluator import ModuleResult, RecipeDef, SweepDef, evaluate_file
from alphacheese_py.curdl.manifest import (
    build_manifest,
    build_sweep_manifests,
    verify_manifest_sha256,
    write_json_canonical,
)
from alphacheese_py.curdl.security import validate_recipe_security
from alphacheese_py.paths import repo_root
from alphacheese_py.sim.engine import run_simulation_from_manifest
from alphacheese_py.sim.io import write_simulation_artifacts


def _select_single_recipe(mod: ModuleResult, recipe_name: str | None) -> RecipeDef | None:
    if recipe_name is not None:
        if recipe_name not in mod.recipes:
            avail = sorted(mod.recipes.keys())
            print(
                f"error: Recipe '{recipe_name}' not found. Available: {avail}",
                file=sys.stderr,
            )
            return None
        return mod.recipes[recipe_name]
    if len(mod.recipes) == 1:
        return next(iter(mod.recipes.values()))
    if not mod.recipes:
        print("error: No recipes defined in file.", file=sys.stderr)
        return None
    avail = sorted(mod.recipes.keys())
    print(
        f"error: Multiple recipes defined ({avail}); specify --recipe <name>.",
        file=sys.stderr,
    )
    return None


def _select_single_sweep(mod: ModuleResult, sweep_name: str | None) -> SweepDef | None:
    if sweep_name is not None:
        if sweep_name not in mod.sweeps:
            avail = sorted(mod.sweeps.keys())
            print(
                f"error: Sweep '{sweep_name}' not found. Available: {avail}",
                file=sys.stderr,
            )
            return None
        return mod.sweeps[sweep_name]
    if len(mod.sweeps) == 1:
        return next(iter(mod.sweeps.values()))
    if not mod.sweeps:
        print("error: No sweeps defined in file.", file=sys.stderr)
        return None
    avail = sorted(mod.sweeps.keys())
    print(
        f"error: Multiple sweeps defined ({avail}); specify --sweep <name>.",
        file=sys.stderr,
    )
    return None


def cmd_check(args: argparse.Namespace) -> int:
    try:
        mod = evaluate_file(Path(args.file))
        if args.recipe is not None:
            rec = _select_single_recipe(mod, args.recipe)
            if rec is None:
                return 1
            validate_recipe_security(rec)
            print(f"OK: recipe '{rec.id}' verified.")
            return 0

        for rec in mod.recipes.values():
            validate_recipe_security(rec)
        for sw in mod.sweeps.values():
            for pt in sw.points:
                validate_recipe_security(pt.recipe)
        print(
            f"OK: {len(mod.cultures)} culture(s), {len(mod.recipes)} recipe(s), "
            f"{len(mod.sweeps)} sweep(s) verified."
        )
        return 0
    except (CurdlError, OSError) as exc:
        msg = exc.format() if isinstance(exc, CurdlError) else f"error: {exc}"
        print(msg, file=sys.stderr)
        return 1


def cmd_lock(args: argparse.Namespace) -> int:
    if args.recipe is not None and args.sweep is not None:
        print("error: --recipe and --sweep are mutually exclusive.", file=sys.stderr)
        return 1
    try:
        mod = evaluate_file(Path(args.file))

        if args.recipe is not None:
            rec = _select_single_recipe(mod, args.recipe)
            if rec is None:
                return 1
            return _write_recipe_lock(rec, args.out)

        if args.sweep is not None:
            sw = _select_single_sweep(mod, args.sweep)
            if sw is None:
                return 1
            return _write_sweep_lock(sw, args.out)

        if not mod.recipes and not mod.sweeps:
            if mod.cultures or mod.exports:
                print(
                    f"OK: module has 0 recipes and 0 sweeps ({len(mod.cultures)} cultures, "
                    f"{len(mod.exports)} exports).",
                )
                # Spec 5.3: 0 recipes and 0 sweeps -> error exit 1 for lock
            print("error: File contains 0 recipes and 0 sweeps to lock.", file=sys.stderr)
            return 1

        if len(mod.sweeps) > 1:
            print(
                f"error: Multiple sweeps defined ({sorted(mod.sweeps)}); specify --sweep <name>.",
                file=sys.stderr,
            )
            return 1
        if len(mod.sweeps) == 1:
            sw = next(iter(mod.sweeps.values()))
            return _write_sweep_lock(sw, args.out)

        if len(mod.recipes) > 1:
            print(
                f"error: Multiple recipes defined ({sorted(mod.recipes)}); "
                "specify --recipe <name>.",
                file=sys.stderr,
            )
            return 1
        rec = next(iter(mod.recipes.values()))
        return _write_recipe_lock(rec, args.out)

    except (CurdlError, OSError) as exc:
        msg = exc.format() if isinstance(exc, CurdlError) else f"error: {exc}"
        print(msg, file=sys.stderr)
        return 1


def _write_recipe_lock(rec: RecipeDef, out_arg: str | None) -> int:
    manifest = build_manifest(rec)
    if out_arg is None:
        out_path = repo_root() / "runs" / rec.id / "manifest.json"
    else:
        p = Path(out_arg)
        out_path = p if p.suffix == ".json" else (p / "manifest.json")
    write_json_canonical(out_path, manifest)
    print(manifest["run_sha256"])
    return 0


def _write_sweep_lock(sw: SweepDef, out_arg: str | None) -> int:
    sweep_manifest, point_manifests = build_sweep_manifests(sw)
    out_dir = Path(out_arg) if out_arg is not None else (repo_root() / "runs" / sw.id)
    write_json_canonical(out_dir / "sweep_manifest.json", sweep_manifest)
    for pm in point_manifests:
        write_json_canonical(out_dir / pm["recipe_id"] / "manifest.json", pm)
    print(f"Locked sweep '{sw.id}' ({len(point_manifests)} points) -> {out_dir}")
    return 0


def _execute_manifest_to_dir(
    manifest: dict,
    out_dir: Path,
    warm_start: bool,
    scorer: CheeseAromaScorer | None = None,
) -> dict:
    sim = run_simulation_from_manifest(manifest, warm_start=warm_start)
    sc = scorer or CheeseAromaScorer()
    aroma = sc.score_profile(
        sim.bulk_vocs_ug_kg,
        ph=sim.final_bulk_ph,
        temp_c=20.0,
        water_fraction=float(np.dot(sim.grid.volume_weights, sim.moisture[-1])),
        fat_fraction=sim.recipe.fat_fraction,
        override_nh3_ppmv=float(sim.nh3_headspace_ppmv[-1]),
    )
    write_simulation_artifacts(out_dir, sim, aroma=aroma, manifest=manifest)
    return {
        "sim": sim,
        "aroma": aroma,
    }


def _sweep_worker(task: tuple[dict, str, bool]) -> dict:
    manifest, out_dir_str, warm_start = task
    out_dir = Path(out_dir_str)
    res = _execute_manifest_to_dir(manifest, out_dir, warm_start=warm_start)
    sim = res["sim"]
    aroma = res["aroma"]
    sweep_meta = manifest.get("sweep") or {}
    axes_dict = sweep_meta.get("axes", {})
    axes_json = json.dumps(axes_dict, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return {
        "index": int(sweep_meta.get("index", 0)),
        "recipe_id": str(manifest["recipe_id"]),
        "run_sha256": str(manifest["run_sha256"]),
        "axes_json": axes_json,
        "all_passed": bool(sim.guards["all_passed"]),
        "ph_at_24h": float(sim.guards["ph_at_24h"]["value"]),
        "final_bulk_ph": float(sim.final_bulk_ph),
        "final_surface_ph": float(sim.final_surface_ph),
        "final_core_ph": float(sim.final_core_ph),
        "max_headspace_nh3_ppmv": float(sim.guards["max_headspace_nh3_ppm"]["value"]),
        "min_aw": float(sim.guards["aw_bounds"]["min_aw"]),
        "max_aw": float(sim.guards["aw_bounds"]["max_aw"]),
        "nearest_landmark": str(aroma.nearest_landmark),
        "nearest_family": str(aroma.nearest_family),
        "nearest_similarity": float(aroma.nearest_similarity),
        "total_defect_penalty": float(aroma.defects.total_defect_penalty),
        "wall_time_s": float(sim.stats["wall_time_s"]),
    }


def cmd_run(args: argparse.Namespace) -> int:
    in_path = Path(args.target)
    try:
        if in_path.suffix == ".json":
            manifest = json.loads(in_path.read_text(encoding="utf-8"))
            if not verify_manifest_sha256(manifest):
                print(
                    f"error: Manifest SHA-256 verification failed for {in_path}",
                    file=sys.stderr,
                )
                return 1
        else:
            mod = evaluate_file(in_path)
            rec = _select_single_recipe(mod, args.recipe)
            if rec is None:
                return 1
            manifest = build_manifest(rec)

        out_dir = (
            Path(args.out)
            if args.out is not None
            else (repo_root() / "runs" / manifest["recipe_id"])
        )
        res = _execute_manifest_to_dir(
            manifest,
            out_dir=out_dir,
            warm_start=not args.cold_start,
        )
        sim = res["sim"]
        aroma = res["aroma"]
        print(f"Recipe:      {manifest['display_name']} ({manifest['recipe_id']})")
        print(f"SHA-256:     {manifest['run_sha256']}")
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
    except (CurdlError, OSError, ValueError, KeyError) as exc:
        msg = exc.format() if isinstance(exc, CurdlError) else f"error: {exc}"
        print(msg, file=sys.stderr)
        return 1


def cmd_sweep(args: argparse.Namespace) -> int:
    try:
        mod = evaluate_file(Path(args.file))
        sw = _select_single_sweep(mod, args.sweep)
        if sw is None:
            return 1

        out_dir = Path(args.out) if args.out is not None else (repo_root() / "runs" / sw.id)
        sweep_manifest, point_manifests = build_sweep_manifests(sw)
        write_json_canonical(out_dir / "sweep_manifest.json", sweep_manifest)
        for pm in point_manifests:
            write_json_canonical(out_dir / pm["recipe_id"] / "manifest.json", pm)

        warm_start = not args.cold_start
        tasks = [(pm, str(out_dir / pm["recipe_id"]), warm_start) for pm in point_manifests]

        workers = max(1, int(args.workers))
        if workers == 1:
            scorer = CheeseAromaScorer()
            rows: list[dict] = []
            for pm, p_dir_str, ws in tasks:
                res = _execute_manifest_to_dir(pm, Path(p_dir_str), warm_start=ws, scorer=scorer)
                sim = res["sim"]
                aroma = res["aroma"]
                sweep_meta = pm.get("sweep") or {}
                axes_dict = sweep_meta.get("axes", {})
                axes_json = json.dumps(
                    axes_dict, sort_keys=True, separators=(",", ":"), ensure_ascii=False
                )
                rows.append(
                    {
                        "index": int(sweep_meta.get("index", 0)),
                        "recipe_id": str(pm["recipe_id"]),
                        "run_sha256": str(pm["run_sha256"]),
                        "axes_json": axes_json,
                        "all_passed": bool(sim.guards["all_passed"]),
                        "ph_at_24h": float(sim.guards["ph_at_24h"]["value"]),
                        "final_bulk_ph": float(sim.final_bulk_ph),
                        "final_surface_ph": float(sim.final_surface_ph),
                        "final_core_ph": float(sim.final_core_ph),
                        "max_headspace_nh3_ppmv": float(
                            sim.guards["max_headspace_nh3_ppm"]["value"]
                        ),
                        "min_aw": float(sim.guards["aw_bounds"]["min_aw"]),
                        "max_aw": float(sim.guards["aw_bounds"]["max_aw"]),
                        "nearest_landmark": str(aroma.nearest_landmark),
                        "nearest_family": str(aroma.nearest_family),
                        "nearest_similarity": float(aroma.nearest_similarity),
                        "total_defect_penalty": float(aroma.defects.total_defect_penalty),
                        "wall_time_s": float(sim.stats["wall_time_s"]),
                    }
                )
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                rows = list(pool.map(_sweep_worker, tasks))

        rows.sort(key=lambda r: int(r["index"]))
        passed_points = sum(1 for r in rows if r["all_passed"])
        all_passed = passed_points == len(rows) and len(rows) > 0

        summary_payload = {
            "sweep_id": sw.id,
            "total_points": len(rows),
            "passed_points": passed_points,
            "all_passed": all_passed,
            "results": rows,
        }
        write_json_canonical(out_dir / "sweep_summary.json", summary_payload)
        pq.write_table(pa.Table.from_pylist(rows), out_dir / "sweep_summary.parquet")

        print(
            f"Sweep '{sw.id}': {passed_points}/{len(rows)} passed "
            f"(all_passed={all_passed}) -> {out_dir}"
        )
        return 0 if all_passed else 1
    except (CurdlError, OSError, ValueError, KeyError) as exc:
        msg = exc.format() if isinstance(exc, CurdlError) else f"error: {exc}"
        print(msg, file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="curdl", description="AlphaCheese curdl compiler & CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_chk = sub.add_parser("check", help="Parse, unit-check, and validate a .curdl file")
    p_chk.add_argument("file", type=str)
    p_chk.add_argument("--recipe", type=str, default=None)
    p_chk.set_defaults(func=cmd_check)

    p_lck = sub.add_parser(
        "lock", help="Emit canonical SHA-256 manifest.json / sweep_manifest.json"
    )
    p_lck.add_argument("file", type=str)
    p_lck.add_argument("--recipe", type=str, default=None)
    p_lck.add_argument("--sweep", type=str, default=None)
    p_lck.add_argument("--out", type=str, default=None)
    p_lck.set_defaults(func=cmd_lock)

    p_run = sub.add_parser("run", help="Compile (if .curdl) and execute a simulation manifest")
    p_run.add_argument("target", type=str, help="Path to .curdl file or manifest.json")
    p_run.add_argument("--recipe", type=str, default=None)
    p_run.add_argument("--out", type=str, default=None)
    p_run.add_argument("--cold-start", action="store_true")
    p_run.set_defaults(func=cmd_run)

    p_swp = sub.add_parser("sweep", help="Expand and run a Cartesian sweep in a .curdl file")
    p_swp.add_argument("file", type=str)
    p_swp.add_argument("--sweep", type=str, default=None)
    p_swp.add_argument("--out", type=str, default=None)
    p_swp.add_argument("--workers", type=int, default=1)
    p_swp.add_argument("--cold-start", action="store_true")
    p_swp.set_defaults(func=cmd_sweep)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
