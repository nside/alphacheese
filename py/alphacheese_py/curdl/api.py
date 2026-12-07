"""Programmatic in-memory API for `curdl` compilation, simulation, diagnostics, and scoring."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from alphacheese_py.aroma.openpom import cosine_similarity
from alphacheese_py.aroma.scorer import AromaScoreReport, CheeseAromaScorer
from alphacheese_py.curdl.errors import CurdlValidationError
from alphacheese_py.curdl.evaluator import RecipeDef, SweepDef, evaluate_source
from alphacheese_py.curdl.manifest import build_manifest, build_sweep_manifests
from alphacheese_py.curdl.security import validate_recipe_security
from alphacheese_py.rank.metrics import CandidateMetrics, score_simulation_output
from alphacheese_py.sim.engine import (
    SOLUTE_INDEX,
    SimulationOutput,
    run_simulation,
    run_simulation_from_manifest,
)
from alphacheese_py.sim.kinetics import StrainKinetics
from alphacheese_py.sim.partitioning import (
    compute_headspace_oav,
    compute_nh3_headspace_ppmv,
    load_odorant_specs,
)
from alphacheese_py.sim.recipes import (
    CultureSpec,
    GeometrySpec,
    GuardSpec,
    RecipeSpec,
    StageSpec,
)

_WORKER_SCORER: CheeseAromaScorer | None = None


@dataclass(frozen=True)
class TrajectoryDiagnostics:
    """Quantitative physical, safety, mass-balance, and ecological trajectory diagnostics."""

    recipe_id: str
    run_sha256: str | None
    simulated_hours: float
    ph_at_24h_core: float
    ph_at_24h_surface: float
    ph_at_24h_max: float
    final_bulk_ph: float
    final_surface_ph: float
    final_core_ph: float
    final_bulk_moisture: float
    final_surface_moisture: float
    final_core_moisture: float
    final_bulk_sm_pct: float
    final_surface_sm_pct: float
    final_core_sm_pct: float
    final_bulk_lactate_mM: float
    final_bulk_lactate_mg_g: float
    total_nacl_moles_init: float
    total_nacl_moles_final: float
    nacl_mass_balance_rel_err: float
    max_nh3_ppmv: float
    nh3_20c_final_ppmv: float
    max_h2s_ppmv: float
    min_aw: float
    max_aw: float
    pathogen_max_log_growth: float
    species_peak_gdw_l: dict[str, float]
    species_end_gdw_l: dict[str, float]
    species_growth_ratios: dict[str, float]
    rind_core_aroma_cosine_distance: float | None
    guards_passed: bool
    failed_guards: tuple[str, ...]


@dataclass(frozen=True)
class SimulationRunResult:
    """In-memory result bundle returned by `run_recipe` and `run_sweep`."""

    recipe: RecipeSpec
    manifest: dict | None
    sim: SimulationOutput
    aroma: AromaScoreReport | None
    diagnostics: TrajectoryDiagnostics


def compile_source(
    source: str,
    *,
    recipe_id: str | None = None,
    file: str = "<api>",
) -> RecipeDef:
    """Compile a `curdl` source string and select a single validated `RecipeDef`."""
    mod = evaluate_source(source, file=file)
    if recipe_id is not None:
        if recipe_id not in mod.recipes:
            avail = sorted(mod.recipes.keys())
            raise CurdlValidationError(f"Recipe '{recipe_id}' not found. Available: {avail}")
        rec = mod.recipes[recipe_id]
    elif len(mod.recipes) == 1:
        rec = next(iter(mod.recipes.values()))
    elif not mod.recipes:
        raise CurdlValidationError("No recipes defined in curdl source.")
    else:
        avail = sorted(mod.recipes.keys())
        raise CurdlValidationError(
            f"Multiple recipes defined ({avail}); specify recipe_id."
        )
    validate_recipe_security(rec)
    return rec


def compile_manifest(
    source: str,
    *,
    recipe_id: str | None = None,
    file: str = "<api>",
) -> dict:
    """Compile a `curdl` source string directly into a canonical SHA-256 manifest dict."""
    rec = compile_source(source, recipe_id=recipe_id, file=file)
    return build_manifest(rec)


def _extract_zone_vocs(
    mask: np.ndarray,
    vol_w: np.ndarray,
    voc_final_ug_kg: np.ndarray,
    voc_ids: list[str],
    sol_final: np.ndarray,
    moist_final: np.ndarray,
) -> dict[str, float]:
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
        np.dot(
            w_zone,
            sol_final[mask, SOLUTE_INDEX["nh4"]] * 17.031 * 1000.0 * moist_final[mask],
        )
    )
    profile["propionic_acid"] = max(profile.get("propionic_acid", 0.0), ppa_ug_kg)
    profile["acetic_acid"] = max(profile.get("acetic_acid", 0.0), ac_ug_kg)
    profile["ammonia"] = nh3_ug_kg
    return profile


def _compute_rind_core_cosine_distance(
    sim: SimulationOutput,
    scorer: CheeseAromaScorer,
    nh3_defect_ppmv: float,
) -> float:
    z_mm = np.asarray(sim.grid.z_mm, dtype=np.float64)
    if len(z_mm) == 0:
        return 0.0
    vol_w = np.asarray(sim.grid.volume_weights, dtype=np.float64)
    sol_final = np.asarray(sim.solutes[-1], dtype=np.float64)
    moist_final = np.asarray(sim.moisture[-1], dtype=np.float64)
    voc_final = np.asarray(sim.voc_final_ug_kg, dtype=np.float64)

    rind_mask = z_mm <= 2.0
    rind_mask[0] = True
    core_mask = z_mm > 5.0
    if not np.any(core_mask):
        core_mask = np.zeros_like(z_mm, dtype=bool)
        core_mask[-1] = True

    rind_vocs = _extract_zone_vocs(
        rind_mask, vol_w, voc_final, sim.voc_ids, sol_final, moist_final
    )
    core_vocs = _extract_zone_vocs(
        core_mask, vol_w, voc_final, sim.voc_ids, sol_final, moist_final
    )

    rind_w = vol_w[rind_mask] / max(float(vol_w[rind_mask].sum()), 1e-12)
    core_w = vol_w[core_mask] / max(float(vol_w[core_mask].sum()), 1e-12)
    rind_moisture = float(np.dot(rind_w, moist_final[rind_mask]))
    core_moisture = float(np.dot(core_w, moist_final[core_mask]))

    aroma_rind = scorer.score_profile(
        rind_vocs,
        ph=float(sim.final_surface_ph),
        temp_c=20.0,
        water_fraction=rind_moisture,
        fat_fraction=sim.recipe.fat_fraction,
        override_nh3_ppmv=nh3_defect_ppmv,
    )
    aroma_core = scorer.score_profile(
        core_vocs,
        ph=float(sim.final_core_ph),
        temp_c=20.0,
        water_fraction=core_moisture,
        fat_fraction=sim.recipe.fat_fraction,
    )

    if (
        np.linalg.norm(aroma_rind.embedding) == 0.0
        and np.linalg.norm(aroma_core.embedding) == 0.0
    ):
        return 0.0
    sim_rc = cosine_similarity(aroma_rind.embedding, aroma_core.embedding)
    return float(max(0.0, min(2.0, 1.0 - sim_rc)))


def diagnose_trajectory(
    sim: SimulationOutput,
    aroma: AromaScoreReport | None = None,
    *,
    manifest: dict | None = None,
    scorer: CheeseAromaScorer | None = None,
) -> TrajectoryDiagnostics:
    """Extract quantitative physics, safety, mass-balance, and ecological diagnostics."""
    recipe_id = (
        str(manifest.get("recipe_id") or sim.recipe.id)
        if manifest is not None
        else sim.recipe.id
    )
    run_sha256 = (
        str(manifest["run_sha256"])
        if manifest is not None and manifest.get("run_sha256") is not None
        else None
    )

    t_arr = np.asarray(sim.t_h, dtype=np.float64)
    ph_arr = np.asarray(sim.ph, dtype=np.float64)
    simulated_hours = float(
        sim.stats.get("simulated_hours", float(t_arr[-1]) if len(t_arr) > 0 else 0.0)
    )

    ph_guard = sim.guards.get("ph_at_24h", {})
    if len(t_arr) > 0 and float(t_arr[-1]) >= 24.0 - 1e-6:
        idx_24 = int(np.searchsorted(t_arr, 24.0 - 1e-6, side="left"))
        idx_24 = max(0, min(idx_24, len(t_arr) - 1))
    else:
        idx_24 = -1

    fallback_core = float(ph_arr[idx_24, -1]) if len(ph_arr) > 0 else float(sim.final_core_ph)
    fallback_surface = float(ph_arr[idx_24, 0]) if len(ph_arr) > 0 else float(sim.final_surface_ph)
    fallback_max = (
        float(np.max(ph_arr[idx_24]))
        if len(ph_arr) > 0
        else float(max(sim.final_core_ph, sim.final_surface_ph))
    )

    ph_at_24h_core = float(ph_guard["core"]) if "core" in ph_guard else fallback_core
    ph_at_24h_surface = float(ph_guard["surface"]) if "surface" in ph_guard else fallback_surface
    ph_at_24h_max = float(ph_guard["value"]) if "value" in ph_guard else fallback_max

    vol_w = np.asarray(sim.grid.volume_weights, dtype=np.float64)
    moist_init = np.asarray(sim.moisture[0], dtype=np.float64)
    moist_final = np.asarray(sim.moisture[-1], dtype=np.float64)

    final_bulk_ph = float(sim.final_bulk_ph)
    final_surface_ph = float(sim.final_surface_ph)
    final_core_ph = float(sim.final_core_ph)

    final_bulk_moisture = float(np.dot(vol_w, moist_final))
    final_surface_moisture = float(moist_final[0])
    final_core_moisture = float(moist_final[-1])

    nacl_idx = SOLUTE_INDEX["nacl"]
    nacl_init = np.asarray(sim.solutes[0, :, nacl_idx], dtype=np.float64)
    nacl_final = np.asarray(sim.solutes[-1, :, nacl_idx], dtype=np.float64)

    final_bulk_nacl_mM = float(np.dot(vol_w, nacl_final))
    final_bulk_sm_pct = final_bulk_nacl_mM * 58.44 / 10000.0
    final_surface_sm_pct = float(nacl_final[0]) * 58.44 / 10000.0
    final_core_sm_pct = float(nacl_final[-1]) * 58.44 / 10000.0

    lac_final = np.asarray(sim.solutes[-1, :, SOLUTE_INDEX["lactate"]], dtype=np.float64)
    final_bulk_lactate_mM = float(np.dot(vol_w, lac_final))
    final_bulk_lactate_mg_g = float(np.dot(vol_w, lac_final * 90.08 * moist_final / 1000.0))

    vols = np.asarray(sim.grid.volumes_m3, dtype=np.float64)
    total_nacl_moles_init = float(np.sum(vols * moist_init * nacl_init))
    total_nacl_moles_final = float(np.sum(vols * moist_final * nacl_final))
    if abs(total_nacl_moles_init) <= 1e-15 and abs(total_nacl_moles_final) <= 1e-15:
        nacl_mass_balance_rel_err = 0.0
    else:
        nacl_mass_balance_rel_err = abs(total_nacl_moles_final - total_nacl_moles_init) / max(
            abs(total_nacl_moles_init), 1e-12
        )

    nh3_guard = sim.guards.get("max_headspace_nh3_ppm", {})
    max_nh3_ppmv = float(
        nh3_guard["value"] if "value" in nh3_guard else np.max(sim.nh3_headspace_ppmv)
    )

    specs = scorer.specs if scorer is not None else load_odorant_specs()
    surf_nh4 = float(sim.solutes[-1, 0, SOLUTE_INDEX["nh4"]])
    nh3_20c_final_ppmv = float(
        compute_nh3_headspace_ppmv(surf_nh4, final_surface_ph, 20.0, specs)
    )

    h2s_spec = specs.get("hydrogen_sulfide")
    if h2s_spec is not None:
        bulk_h2s = (
            float(aroma.defects.h2s_ppmv)
            if aroma is not None
            else compute_headspace_oav(
                spec=h2s_spec,
                conc_ug_kg=float(sim.bulk_vocs_ug_kg.get("hydrogen_sulfide", 0.0)),
                ph=final_bulk_ph,
                temp_c=20.0,
                water_fraction=final_bulk_moisture,
                fat_fraction=sim.recipe.fat_fraction,
            ).headspace_ppmv
        )
        max_h2s_ppmv = float(bulk_h2s)
        if "hydrogen_sulfide" in sim.voc_ids:
            h2s_idx = sim.voc_ids.index("hydrogen_sulfide")
            for z in range(sim.grid.n_shells):
                shell_h2s = compute_headspace_oav(
                    spec=h2s_spec,
                    conc_ug_kg=float(sim.voc_final_ug_kg[z, h2s_idx]),
                    ph=float(sim.ph[-1, z]),
                    temp_c=20.0,
                    water_fraction=float(moist_final[z]),
                    fat_fraction=sim.recipe.fat_fraction,
                ).headspace_ppmv
                if shell_h2s > max_h2s_ppmv:
                    max_h2s_ppmv = float(shell_h2s)
    else:
        max_h2s_ppmv = float(aroma.defects.h2s_ppmv) if aroma is not None else 0.0

    aw_guard = sim.guards.get("aw_bounds", {})
    min_aw = float(aw_guard["min_aw"] if "min_aw" in aw_guard else np.min(sim.aw))
    max_aw = float(aw_guard["max_aw"] if "max_aw" in aw_guard else np.max(sim.aw))

    pathogen_max_log_growth = float(
        sim.guards.get("pathogen_hurdle", {}).get("max_log10_growth", 0.0)
    )

    bio = np.asarray(sim.biomass, dtype=np.float64)
    species_peak_gdw_l: dict[str, float] = {}
    species_end_gdw_l: dict[str, float] = {}
    species_growth_ratios: dict[str, float] = {}
    for s_idx, sid in enumerate(sim.strain_ids):
        x0 = float(bio[0, :, s_idx].max()) if bio.shape[0] > 0 else 0.0
        x_peak = float(bio[:, :, s_idx].max()) if bio.shape[0] > 0 else 0.0
        x_end = float(bio[-1, :, s_idx].max()) if bio.shape[0] > 0 else 0.0
        ratio = (x_peak / x0) if x0 > 1e-9 else 0.0
        species_peak_gdw_l[sid] = max(species_peak_gdw_l.get(sid, 0.0), x_peak)
        species_end_gdw_l[sid] = max(species_end_gdw_l.get(sid, 0.0), x_end)
        species_growth_ratios[sid] = max(species_growth_ratios.get(sid, 0.0), ratio)

    rind_core_dist: float | None
    if aroma is not None:
        sc = scorer or CheeseAromaScorer()
        nh3_defect_ppmv = max(max_nh3_ppmv, nh3_20c_final_ppmv)
        rind_core_dist = _compute_rind_core_cosine_distance(sim, sc, nh3_defect_ppmv)
    else:
        rind_core_dist = None

    guards_passed = bool(sim.guards.get("all_passed", False))
    failed_guards = tuple(
        sorted(
            k
            for k, v in sim.guards.items()
            if isinstance(v, dict) and v.get("passed") is False
        )
    )

    return TrajectoryDiagnostics(
        recipe_id=recipe_id,
        run_sha256=run_sha256,
        simulated_hours=simulated_hours,
        ph_at_24h_core=ph_at_24h_core,
        ph_at_24h_surface=ph_at_24h_surface,
        ph_at_24h_max=ph_at_24h_max,
        final_bulk_ph=final_bulk_ph,
        final_surface_ph=final_surface_ph,
        final_core_ph=final_core_ph,
        final_bulk_moisture=final_bulk_moisture,
        final_surface_moisture=final_surface_moisture,
        final_core_moisture=final_core_moisture,
        final_bulk_sm_pct=final_bulk_sm_pct,
        final_surface_sm_pct=final_surface_sm_pct,
        final_core_sm_pct=final_core_sm_pct,
        final_bulk_lactate_mM=final_bulk_lactate_mM,
        final_bulk_lactate_mg_g=final_bulk_lactate_mg_g,
        total_nacl_moles_init=total_nacl_moles_init,
        total_nacl_moles_final=total_nacl_moles_final,
        nacl_mass_balance_rel_err=nacl_mass_balance_rel_err,
        max_nh3_ppmv=max_nh3_ppmv,
        nh3_20c_final_ppmv=nh3_20c_final_ppmv,
        max_h2s_ppmv=max_h2s_ppmv,
        min_aw=min_aw,
        max_aw=max_aw,
        pathogen_max_log_growth=pathogen_max_log_growth,
        species_peak_gdw_l=species_peak_gdw_l,
        species_end_gdw_l=species_end_gdw_l,
        species_growth_ratios=species_growth_ratios,
        rind_core_aroma_cosine_distance=rind_core_dist,
        guards_passed=guards_passed,
        failed_guards=failed_guards,
    )


def _recipe_spec_from_kwargs(kwargs: dict) -> RecipeSpec:
    data = dict(kwargs)
    if isinstance(data.get("geometry"), dict):
        data["geometry"] = GeometrySpec(**data["geometry"])
    if isinstance(data.get("cultures"), (list, tuple)):
        data["cultures"] = [
            c if isinstance(c, CultureSpec) else CultureSpec(**c)
            for c in data["cultures"]
        ]
    if isinstance(data.get("stages"), (list, tuple)):
        data["stages"] = [
            s if isinstance(s, StageSpec) else StageSpec(**s)
            for s in data["stages"]
        ]
    if isinstance(data.get("guards"), dict):
        data["guards"] = GuardSpec(**data["guards"])
    if isinstance(data.get("kinetics_overrides"), dict):
        data["kinetics_overrides"] = {
            k: (v if isinstance(v, StrainKinetics) else StrainKinetics(**v))
            for k, v in data["kinetics_overrides"].items()
        }
    return RecipeSpec(**data)


def run_recipe(
    recipe: RecipeDef | RecipeSpec | dict | str,
    *,
    recipe_id: str | None = None,
    warm_start: bool = True,
    max_steps: int = 20000,
    score_aroma: bool = True,
    scorer: CheeseAromaScorer | None = None,
) -> SimulationRunResult:
    """Run a `curdl` source, `RecipeDef`, `RecipeSpec`, manifest, or kwargs dict in memory."""
    manifest: dict | None = None

    if isinstance(recipe, str):
        rec_def = compile_source(recipe, recipe_id=recipe_id)
        manifest = build_manifest(rec_def)
        sim = run_simulation_from_manifest(
            manifest, warm_start=warm_start, max_steps=max_steps
        )
    elif isinstance(recipe, RecipeDef):
        validate_recipe_security(recipe)
        manifest = build_manifest(recipe)
        sim = run_simulation_from_manifest(
            manifest, warm_start=warm_start, max_steps=max_steps
        )
    elif isinstance(recipe, RecipeSpec):
        sim = run_simulation(recipe, warm_start=warm_start, max_steps=max_steps)
    elif isinstance(recipe, dict):
        if "scientific_payload" in recipe:
            manifest = recipe
            sim = run_simulation_from_manifest(
                manifest, warm_start=warm_start, max_steps=max_steps
            )
        else:
            spec = _recipe_spec_from_kwargs(recipe)
            sim = run_simulation(spec, warm_start=warm_start, max_steps=max_steps)
    else:
        raise TypeError(
            "Expected RecipeDef | RecipeSpec | dict | str for 'recipe', "
            f"got {type(recipe).__name__}"
        )

    sc: CheeseAromaScorer | None = scorer
    aroma: AromaScoreReport | None = None
    if score_aroma:
        if sc is None:
            sc = CheeseAromaScorer()
        bulk_water = float(np.dot(sim.grid.volume_weights, sim.moisture[-1]))
        aroma = sc.score_profile(
            sim.bulk_vocs_ug_kg,
            ph=sim.final_bulk_ph,
            temp_c=20.0,
            water_fraction=bulk_water,
            fat_fraction=sim.recipe.fat_fraction,
            override_nh3_ppmv=float(sim.nh3_headspace_ppmv[-1]),
        )

    diagnostics = diagnose_trajectory(sim, aroma=aroma, manifest=manifest, scorer=sc)
    return SimulationRunResult(
        recipe=sim.recipe,
        manifest=manifest,
        sim=sim,
        aroma=aroma,
        diagnostics=diagnostics,
    )


def _select_single_sweep_or_raise(
    sweeps: dict[str, SweepDef],
    sweep_id: str | None,
) -> SweepDef:
    if sweep_id is not None:
        if sweep_id not in sweeps:
            avail = sorted(sweeps.keys())
            raise CurdlValidationError(f"Sweep '{sweep_id}' not found. Available: {avail}")
        return sweeps[sweep_id]
    if len(sweeps) == 1:
        return next(iter(sweeps.values()))
    if not sweeps:
        raise CurdlValidationError("No sweeps defined in curdl source.")
    avail = sorted(sweeps.keys())
    raise CurdlValidationError(f"Multiple sweeps defined ({avail}); specify sweep_id.")


def _run_sweep_point_worker(task: tuple[dict, bool, bool]) -> SimulationRunResult:
    global _WORKER_SCORER
    pm, warm_start, score_aroma = task
    if score_aroma and _WORKER_SCORER is None:
        _WORKER_SCORER = CheeseAromaScorer()
    return run_recipe(
        pm,
        warm_start=warm_start,
        score_aroma=score_aroma,
        scorer=_WORKER_SCORER if score_aroma else None,
    )


def run_sweep(
    source: str,
    *,
    sweep_id: str | None = None,
    workers: int = 1,
    warm_start: bool = True,
    score_aroma: bool = True,
    file: str = "<api>",
) -> list[SimulationRunResult]:
    """Compile and execute all Cartesian sweep points in memory (no disk artifacts)."""
    mod = evaluate_source(source, file=file)
    sw = _select_single_sweep_or_raise(mod.sweeps, sweep_id)
    _, point_manifests = build_sweep_manifests(sw)

    if workers <= 1:
        sc = CheeseAromaScorer() if score_aroma else None
        return [
            run_recipe(
                pm,
                warm_start=warm_start,
                score_aroma=score_aroma,
                scorer=sc,
            )
            for pm in point_manifests
        ]

    tasks = [(pm, warm_start, score_aroma) for pm in point_manifests]
    with ProcessPoolExecutor(max_workers=int(workers)) as pool:
        return list(pool.map(_run_sweep_point_worker, tasks))


def score_in_memory(
    result: SimulationRunResult,
    *,
    scorer: CheeseAromaScorer | None = None,
) -> CandidateMetrics:
    """Compute multi-objective `CandidateMetrics` from an in-memory `SimulationRunResult`."""
    return score_simulation_output(result.sim, manifest=result.manifest, scorer=scorer)
