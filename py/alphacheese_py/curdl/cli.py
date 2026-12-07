"""Unified CLI for `curdl` (`check`, `lock`, `run`, `sweep`, `rank`, `observe`, `calibrate`)."""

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
from alphacheese_py.calibrate.esmda import run_esmda_calibration
from alphacheese_py.calibrate.posterior import (
    CalibrationPosterior,
    predict_with_uncertainty,
)
from alphacheese_py.curdl.errors import CurdlError
from alphacheese_py.curdl.evaluator import ModuleResult, RecipeDef, SweepDef, evaluate_file
from alphacheese_py.curdl.manifest import (
    build_manifest,
    build_sweep_manifests,
    verify_manifest_sha256,
    write_json_canonical,
)
from alphacheese_py.curdl.security import validate_recipe_security
from alphacheese_py.observe.importers import bootstrap_open_observations
from alphacheese_py.observe.store import load_observation_store, register_observation_file
from alphacheese_py.paths import repo_root
from alphacheese_py.rank.pipeline import rank_run_directories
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

        if args.posterior is not None:
            post = CalibrationPosterior.load(Path(args.posterior))
            pred = predict_with_uncertainty(
                manifest,
                post,
                n_samples=int(args.samples),
                workers=max(1, int(args.workers)),
                score_aroma=True,
            )
            pred_path = out_dir / "posterior_prediction.json"
            write_json_canonical(pred_path, pred.to_dict())
            ph24 = pred.metrics["ph_at_24h_max"]
            ph_end = pred.metrics["final_bulk_ph"]
            sm_end = pred.metrics["final_bulk_sm_pct"]
            nh3_max = pred.metrics["max_nh3_ppmv"]
            print(
                f"Posterior:   {post.posterior_id} (n={pred.n_samples}) | "
                f"P(safe)={pred.p_safe:.3f} (95% Wilson LB={pred.p_safe_wilson_lower_95:.3f})"
            )
            print(
                f"  24h pH:    {ph24.mean:.2f} +/- {ph24.std:.2f} "
                f"[p05={ph24.p05:.2f}, p95={ph24.p95:.2f}] "
                f"(GP adj={ph24.adjusted_mean:.2f} +/- {ph24.total_std:.2f})"
            )
            print(
                f"  End pH:    {ph_end.mean:.2f} +/- {ph_end.std:.2f} "
                f"[p05={ph_end.p05:.2f}, p95={ph_end.p95:.2f}] | "
                f"S/M={sm_end.mean:.2f}% +/- {sm_end.std:.2f}% | "
                f"max NH3={nh3_max.mean:.2f} [p95={nh3_max.p95:.2f}] ppm_v"
            )
            print(f"  Summary:   {pred_path}")

        return 0 if sim.guards["all_passed"] else 1
    except (CurdlError, OSError, ValueError, KeyError) as exc:
        msg = exc.format() if isinstance(exc, CurdlError) else f"error: {exc}"
        print(msg, file=sys.stderr)
        return 1


def _run_sweep_group(
    sweeps: list[SweepDef],
    base_out_dir: Path,
    workers: int,
    warm_start: bool,
    multi_sweep: bool,
) -> tuple[int, int]:
    """Execute one or more sweeps (sharing one worker pool) and write per-sweep summaries."""
    tasks: list[tuple[dict, str, bool]] = []
    sweep_meta_map: dict[str, tuple[SweepDef, Path, list[dict]]] = {}

    for sw in sweeps:
        sw_out = (base_out_dir / sw.id) if multi_sweep else base_out_dir
        sweep_manifest, point_manifests = build_sweep_manifests(sw)
        write_json_canonical(sw_out / "sweep_manifest.json", sweep_manifest)
        for pm in point_manifests:
            write_json_canonical(sw_out / pm["recipe_id"] / "manifest.json", pm)
            tasks.append((pm, str(sw_out / pm["recipe_id"]), warm_start))
        sweep_meta_map[sw.id] = (sw, sw_out, point_manifests)

    if workers == 1:
        scorer = CheeseAromaScorer()
        all_rows: list[dict] = []
        for pm, p_dir_str, ws in tasks:
            res = _execute_manifest_to_dir(pm, Path(p_dir_str), warm_start=ws, scorer=scorer)
            sim = res["sim"]
            aroma = res["aroma"]
            sweep_meta = pm.get("sweep") or {}
            axes_dict = sweep_meta.get("axes", {})
            axes_json = json.dumps(
                axes_dict, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            )
            all_rows.append(
                {
                    "sweep_id": str(sweep_meta.get("sweep_id", "")),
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
            raw_rows = list(pool.map(_sweep_worker, tasks))
        all_rows = []
        for (pm, _, _), row in zip(tasks, raw_rows, strict=True):
            sw_id = str((pm.get("sweep") or {}).get("sweep_id", ""))
            all_rows.append({"sweep_id": sw_id, **row})

    total_pts = 0
    total_passed = 0
    for sw in sweeps:
        _, sw_out, _ = sweep_meta_map[sw.id]
        rows = [
            {k: v for k, v in r.items() if k != "sweep_id"}
            for r in all_rows
            if r["sweep_id"] == sw.id
        ]
        rows.sort(key=lambda r: int(r["index"]))
        passed_points = sum(1 for r in rows if r["all_passed"])
        all_passed = passed_points == len(rows) and len(rows) > 0
        total_pts += len(rows)
        total_passed += passed_points

        summary_payload = {
            "sweep_id": sw.id,
            "total_points": len(rows),
            "passed_points": passed_points,
            "all_passed": all_passed,
            "results": rows,
        }
        write_json_canonical(sw_out / "sweep_summary.json", summary_payload)
        pq.write_table(pa.Table.from_pylist(rows), sw_out / "sweep_summary.parquet")
        print(
            f"Sweep '{sw.id}': {passed_points}/{len(rows)} passed "
            f"(all_passed={all_passed}) -> {sw_out}"
        )

    return total_passed, total_pts


def cmd_sweep(args: argparse.Namespace) -> int:
    try:
        mod = evaluate_file(Path(args.file))
        if args.all_sweeps:
            if not mod.sweeps:
                print("error: No sweeps defined in file.", file=sys.stderr)
                return 1
            sweeps = list(mod.sweeps.values())
            out_dir = (
                Path(args.out)
                if args.out is not None
                else (repo_root() / "runs" / Path(args.file).stem)
            )
            multi = len(sweeps) > 1
        else:
            sw = _select_single_sweep(mod, args.sweep)
            if sw is None:
                return 1
            sweeps = [sw]
            out_dir = Path(args.out) if args.out is not None else (repo_root() / "runs" / sw.id)
            multi = False

        workers = max(1, int(args.workers))
        passed_total, pts_total = _run_sweep_group(
            sweeps,
            base_out_dir=out_dir,
            workers=workers,
            warm_start=not args.cold_start,
            multi_sweep=multi,
        )
        if args.allow_culled:
            return 0 if passed_total > 0 else 1
        return 0 if (passed_total == pts_total and pts_total > 0) else 1
    except (CurdlError, OSError, ValueError, KeyError) as exc:
        msg = exc.format() if isinstance(exc, CurdlError) else f"error: {exc}"
        print(msg, file=sys.stderr)
        return 1


def cmd_rank(args: argparse.Namespace) -> int:
    try:
        input_dirs = [Path(p) for p in args.inputs]
        out_dir = Path(args.out) if args.out is not None else (repo_root() / "runs" / "ranked")
        ranked, written = rank_run_directories(
            input_dirs,
            out_dir=out_dir,
            top_k=int(args.top),
            milk_liters=float(args.milk_liters),
        )
        passing = [c for c in ranked if c.guard_status == "PASS"]
        culled = len(ranked) - len(passing)
        front1 = sum(1 for c in passing if c.pareto_rank == 1)
        print(
            f"Ranked {len(ranked)} unique candidates "
            f"({len(passing)} PASS, {culled} CULLED, {front1} on Pareto front #1)"
        )
        print(
            f"{'#':>2s}  {'PF':>2s}  {'Recipe ID':34s} {'Shape':8s} {'Comp':>5s} "
            f"{'Stab':>5s} {'Nov':>5s} {'Aroma':>5s} {'Def':>4s}  {'Hybrid Bridge'}"
        )
        for idx, c in enumerate(passing[: int(args.top)], start=1):
            bridge = (
                f"{c.nearest_family}({c.nearest_similarity:.2f}) / "
                f"{c.second_family}({c.second_family_similarity:.2f})"
            )
            print(
                f"{idx:2d}  {c.pareto_rank or 0:2d}  {c.recipe_id:34s} {c.shape:8s} "
                f"{c.composite_score:5.3f} {c.ecological_stability_score:5.3f} "
                f"{c.goldilocks_novelty_score:5.3f} {c.desirable_aroma_score:5.3f} "
                f"{c.defect_penalty:4.2f}  {bridge}"
            )
        print(f"Parquet:     {written['ranked_candidates_parquet']}")
        print(f"Summary:     {written['shortlist_summary_json']}")
        print(f"Batch cards: {written['batch_cards_dir']}")
        return 0
    except (CurdlError, OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def cmd_observe(args: argparse.Namespace) -> int:
    try:
        action = args.observe_cmd
        if action == "bootstrap":
            out_dir = (
                Path(args.out)
                if args.out is not None
                else (repo_root() / "runs" / "observations_open")
            )
            recs = bootstrap_open_observations(
                out_dir,
                ensure_downloads=not args.no_download,
            )
            total_meas = sum(len(r.measurements) for r in recs)
            print(
                f"Bootstrapped {len(recs)} open observation records "
                f"({total_meas} measurements) -> {out_dir}"
            )
            for r in recs:
                print(
                    f"  {r.observation_id:28s} | {r.dataset_name:21s} | "
                    f"meas={len(r.measurements):3d} | family={r.protocol.cheese_family or '-'}"
                )
            print(f"Index:       {out_dir / 'observations_index.parquet'}")
            return 0

        if action == "add":
            store_dir = (
                Path(args.store)
                if args.store is not None
                else (repo_root() / "runs" / "observations_open")
            )
            rec, saved_path = register_observation_file(Path(args.file), store_dir)
            print(
                f"Registered '{rec.observation_id}' ({rec.source_type}, "
                f"{len(rec.measurements)} measurements, {len(rec.sensory)} sensory) -> {saved_path}"
            )
            return 0

        if action == "list":
            store_dir = (
                Path(args.store)
                if args.store is not None
                else (repo_root() / "runs" / "observations_open")
            )
            recs = load_observation_store(store_dir)
            print(f"Observation store: {store_dir} ({len(recs)} records)")
            print(
                f"{'Observation ID':30s} {'Source':14s} {'Dataset':22s} "
                f"{'Meas':>5s} {'Sens':>4s} {'Max(d)':>7s}  {'Family'}"
            )
            for r in recs:
                max_d = max((m.time_h for m in r.measurements), default=0.0) / 24.0
                print(
                    f"{r.observation_id:30s} {r.source_type:14s} {r.dataset_name:22s} "
                    f"{len(r.measurements):5d} {len(r.sensory):4d} {max_d:7.1f}  "
                    f"{r.protocol.cheese_family or '-'}"
                )
            return 0

        print(f"error: Unknown observe action: {action}", file=sys.stderr)
        return 1
    except (CurdlError, OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def cmd_calibrate(args: argparse.Namespace) -> int:
    try:
        obs_dir = (
            Path(args.observations)
            if args.observations is not None
            else (repo_root() / "runs" / "observations_open")
        )
        out_dir = (
            Path(args.out)
            if args.out is not None
            else (repo_root() / "runs" / "calibration_m4a")
        )
        recs = load_observation_store(obs_dir)
        posterior, written = run_esmda_calibration(
            recs,
            out_dir=out_dir,
            n_ensemble=int(args.ensemble),
            n_steps=int(args.steps),
            workers=max(1, int(args.workers)),
            seed=int(args.seed),
        )
        pr = posterior.fit_diagnostics["prior_predictive"]
        po = posterior.fit_diagnostics["posterior_predictive"]
        print(
            f"Calibrated '{posterior.posterior_id}' on {len(posterior.observation_ids)} "
            f"observations ({posterior.n_targets} targets) in "
            f"{posterior.fit_diagnostics['wall_time_s']:.2f} s"
        )
        print(
            f"  RMS z-score:  {pr['rms_z']:.3f} -> {po['rms_z']:.3f} "
            f"(Mean |z|: {pr['mean_abs_z']:.3f} -> {po['mean_abs_z']:.3f})"
        )
        print(
            f"  90% Coverage: {pr['predictive_90pct_coverage']*100:.1f}% -> "
            f"{po['predictive_90pct_coverage']*100:.1f}%"
        )
        print("  Parameter posteriors (default -> mean [p05, p95]):")
        for sp in posterior.param_specs:
            ps = posterior.param_summaries[sp.name]
            print(
                f"    {sp.name:24s} {sp.default:8.4g} -> {ps['post_mean']:8.4g} "
                f"[{ps['post_p05']:.4g}, {ps['post_p95']:.4g}] {sp.unit}"
            )
        print(f"Posterior:   {written['posterior_json']}")
        print(f"Report:      {written['calibration_report_md']}")
        return 0
    except (CurdlError, OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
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
    p_run.add_argument(
        "--posterior",
        type=str,
        default=None,
        help="Optional posterior.json path for Bayesian uncertainty propagation",
    )
    p_run.add_argument(
        "--samples",
        type=int,
        default=12,
        help="Number of posterior ensemble draws when --posterior is set (default: 12)",
    )
    p_run.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel worker processes when --posterior is set (default: 1)",
    )
    p_run.set_defaults(func=cmd_run)

    p_swp = sub.add_parser("sweep", help="Expand and run a Cartesian sweep in a .curdl file")
    p_swp.add_argument("file", type=str)
    p_swp.add_argument("--sweep", type=str, default=None)
    p_swp.add_argument(
        "--all-sweeps",
        action="store_true",
        help="Run all sweeps defined in the file across one shared worker pool",
    )
    p_swp.add_argument(
        "--allow-culled",
        action="store_true",
        help="Exit 0 even if some exploratory sweep points are culled by safety guards",
    )
    p_swp.add_argument("--out", type=str, default=None)
    p_swp.add_argument("--workers", type=int, default=1)
    p_swp.add_argument("--cold-start", action="store_true")
    p_swp.set_defaults(func=cmd_sweep)

    p_rnk = sub.add_parser(
        "rank",
        help="Pareto-rank completed runs/sweeps and emit ranked_candidates.parquet + batch cards",
    )
    p_rnk.add_argument(
        "inputs",
        nargs="+",
        type=str,
        help="One or more completed run or sweep directories",
    )
    p_rnk.add_argument("--out", type=str, default=None)
    p_rnk.add_argument("--top", type=int, default=12, help="Number of pilot batch cards to emit")
    p_rnk.add_argument(
        "--milk-liters",
        type=float,
        default=3.0,
        help="Pilot batch milk volume [L] for batch card scaling (default: 3.0 L)",
    )
    p_rnk.set_defaults(func=cmd_rank)

    p_obs = sub.add_parser(
        "observe",
        help="Manage structured real-world and open-dataset cheese observations",
    )
    obs_sub = p_obs.add_subparsers(dest="observe_cmd", required=True)
    p_obs_boot = obs_sub.add_parser(
        "bootstrap",
        help="Import mi_cheese, INRAE TANGO, and SIDA landmark open datasets",
    )
    p_obs_boot.add_argument("--out", type=str, default=None)
    p_obs_boot.add_argument(
        "--no-download",
        action="store_true",
        help="Skip fetching missing ref assets from upstream/mirror",
    )
    p_obs_boot.set_defaults(func=cmd_observe)

    p_obs_add = obs_sub.add_parser(
        "add",
        help="Validate and register a canonical observation JSON file into the store",
    )
    p_obs_add.add_argument("file", type=str)
    p_obs_add.add_argument("--store", type=str, default=None)
    p_obs_add.set_defaults(func=cmd_observe)

    p_obs_list = obs_sub.add_parser(
        "list",
        help="List all observation records in a store",
    )
    p_obs_list.add_argument("--store", type=str, default=None)
    p_obs_list.set_defaults(func=cmd_observe)

    p_cal = sub.add_parser(
        "calibrate",
        help="Run ES-MDA Bayesian System ID + residual GP against an observation store",
    )
    p_cal.add_argument(
        "--observations",
        type=str,
        default=None,
        help="Path to observation store directory (default: runs/observations_open)",
    )
    p_cal.add_argument("--out", type=str, default=None)
    p_cal.add_argument("--ensemble", type=int, default=24, help="ES-MDA ensemble size J")
    p_cal.add_argument("--steps", type=int, default=4, help="ES-MDA assimilation steps")
    p_cal.add_argument("--workers", type=int, default=8, help="Parallel worker processes")
    p_cal.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    p_cal.set_defaults(func=cmd_calibrate)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
