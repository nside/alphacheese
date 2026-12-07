"""Posterior artifact container and uncertainty-aware forward simulation (`curdl calibrate`)."""

from __future__ import annotations

import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from alphacheese_py.aroma.scorer import CheeseAromaScorer
from alphacheese_py.calibrate.params import (
    DEFAULT_CALIBRATION_SPECS,
    ParameterSpec,
    apply_params_to_kinetics,
)
from alphacheese_py.calibrate.residual_gp import MetricResidualGP, make_gp_feature_vector
from alphacheese_py.curdl.api import SimulationRunResult, run_recipe
from alphacheese_py.curdl.evaluator import RecipeDef
from alphacheese_py.curdl.manifest import build_manifest, write_json_canonical
from alphacheese_py.sim.kinetics import StrainKinetics, load_strain_kinetics
from alphacheese_py.sim.recipes import RecipeSpec, recipe_from_manifest

POSTERIOR_SCHEMA_VERSION = "0.1"


@dataclass(frozen=True)
class MetricUncertaintySummary:
    """Posterior predictive distribution summary for one scalar trajectory output."""

    metric: str
    mean: float
    std: float
    p05: float
    p50: float
    p95: float
    gp_residual_bias: float = 0.0
    gp_residual_std: float = 0.0

    @property
    def adjusted_mean(self) -> float:
        return self.mean + self.gp_residual_bias

    @property
    def total_std(self) -> float:
        return float(math.sqrt(self.std**2 + self.gp_residual_std**2))

    def to_dict(self) -> dict[str, float | str]:
        return {
            "metric": self.metric,
            "mean": round(self.mean, 5),
            "std": round(self.std, 5),
            "p05": round(self.p05, 5),
            "p50": round(self.p50, 5),
            "p95": round(self.p95, 5),
            "gp_residual_bias": round(self.gp_residual_bias, 5),
            "gp_residual_std": round(self.gp_residual_std, 5),
            "adjusted_mean": round(self.adjusted_mean, 5),
            "total_std": round(self.total_std, 5),
        }


@dataclass(frozen=True)
class PosteriorPrediction:
    """Uncertainty-propagated simulation result across posterior parameter samples."""

    recipe_id: str
    n_samples: int
    p_safe: float
    p_safe_wilson_lower_95: float
    guard_pass_probs: dict[str, float]
    metrics: dict[str, MetricUncertaintySummary]
    posterior_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe_id": self.recipe_id,
            "posterior_id": self.posterior_id,
            "n_samples": self.n_samples,
            "p_safe": round(self.p_safe, 5),
            "p_safe_wilson_lower_95": round(self.p_safe_wilson_lower_95, 5),
            "guard_pass_probs": {k: round(v, 5) for k, v in sorted(self.guard_pass_probs.items())},
            "metrics": {k: v.to_dict() for k, v in sorted(self.metrics.items())},
        }


@dataclass(frozen=True)
class CalibrationPosterior:
    """Versioned Bayesian posterior ensemble + sim-to-real residual GP (`posterior.json`)."""

    schema_version: str
    posterior_id: str
    created_utc: str
    seed: int
    n_ensemble: int
    n_assimilation_steps: int
    observation_ids: tuple[str, ...]
    n_targets: int
    param_specs: tuple[ParameterSpec, ...]
    ensemble_params: tuple[dict[str, float], ...]
    param_summaries: dict[str, dict[str, float]]
    fit_diagnostics: dict[str, Any]
    residual_gps: dict[str, MetricResidualGP]

    def posterior_mean_params(self) -> dict[str, float]:
        return {
            sp.name: float(self.param_summaries[sp.name]["post_mean"])
            for sp in self.param_specs
        }

    def select_ensemble_samples(self, n_samples: int) -> list[dict[str, float]]:
        """Deterministically draw `n_samples` stratified members from the posterior ensemble."""
        total = len(self.ensemble_params)
        if total == 0:
            raise ValueError("Posterior ensemble is empty")
        k = max(1, min(int(n_samples), total))
        if k == total:
            return list(self.ensemble_params)
        idxs = np.linspace(0, total - 1, num=k, dtype=int)
        return [self.ensemble_params[int(i)] for i in idxs]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "posterior_id": self.posterior_id,
            "created_utc": self.created_utc,
            "seed": self.seed,
            "n_ensemble": self.n_ensemble,
            "n_assimilation_steps": self.n_assimilation_steps,
            "observation_ids": list(self.observation_ids),
            "n_targets": self.n_targets,
            "param_specs": [sp.to_dict() for sp in self.param_specs],
            "param_summaries": self.param_summaries,
            "ensemble_params": [
                {k: round(float(v), 6) for k, v in sorted(ep.items())}
                for ep in self.ensemble_params
            ],
            "fit_diagnostics": self.fit_diagnostics,
            "residual_gps": {
                k: gp.to_dict() for k, gp in sorted(self.residual_gps.items())
            },
        }

    def save(self, path: Path) -> Path:
        write_json_canonical(path, self.to_dict())
        return path

    @classmethod
    def load(cls, path: Path) -> CalibrationPosterior:
        raw = json.loads(path.read_text(encoding="utf-8"))
        specs = tuple(
            ParameterSpec.from_dict(s) for s in raw.get("param_specs", [])
        ) or DEFAULT_CALIBRATION_SPECS
        return cls(
            schema_version=str(raw.get("schema_version", POSTERIOR_SCHEMA_VERSION)),
            posterior_id=str(raw["posterior_id"]),
            created_utc=str(raw["created_utc"]),
            seed=int(raw["seed"]),
            n_ensemble=int(raw["n_ensemble"]),
            n_assimilation_steps=int(raw["n_assimilation_steps"]),
            observation_ids=tuple(str(x) for x in raw.get("observation_ids", [])),
            n_targets=int(raw["n_targets"]),
            param_specs=specs,
            ensemble_params=tuple(
                {str(k): float(v) for k, v in ep.items()}
                for ep in raw.get("ensemble_params", [])
            ),
            param_summaries=dict(raw.get("param_summaries", {})),
            fit_diagnostics=dict(raw.get("fit_diagnostics", {})),
            residual_gps={
                str(k): MetricResidualGP.from_dict(v)
                for k, v in raw.get("residual_gps", {}).items()
            },
        )


def _wilson_lower_bound(successes: int, total: int, z: float = 1.959964) -> float:
    """One-sided/two-sided 95% Wilson score lower bound for posterior safety probability."""
    if total <= 0:
        return 0.0
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = p + (z * z) / (2.0 * total)
    margin = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)
    return float(max(0.0, (center - margin) / denom))


def _resolve_recipe_spec(recipe: RecipeDef | RecipeSpec | dict | str) -> RecipeSpec:
    if isinstance(recipe, RecipeSpec):
        return recipe
    if isinstance(recipe, RecipeDef):
        return recipe_from_manifest(build_manifest(recipe))
    if isinstance(recipe, dict):
        if "scientific_payload" in recipe:
            return recipe_from_manifest(recipe)
        raise TypeError("Expected RecipeSpec, RecipeDef, manifest dict, or curdl source str")
    if isinstance(recipe, str):
        from alphacheese_py.curdl.api import compile_manifest

        return recipe_from_manifest(compile_manifest(recipe))
    raise TypeError(f"Unsupported recipe type: {type(recipe).__name__}")


def _eval_posterior_sample(
    task: tuple[RecipeSpec, dict[str, float], bool],
) -> SimulationRunResult:
    base_recipe, params, score_aroma = task
    base_kin: dict[str, StrainKinetics] = (
        dict(base_recipe.kinetics_overrides)
        if base_recipe.kinetics_overrides
        else load_strain_kinetics()
    )
    kin_overrides, buf_scale = apply_params_to_kinetics(params, base_kinetics=base_kin)
    mod_recipe = replace(
        base_recipe,
        kinetics_overrides=kin_overrides,
        buffer_capacity_scale=base_recipe.buffer_capacity_scale * buf_scale,
    )
    return run_recipe(mod_recipe, warm_start=True, score_aroma=score_aroma)


def predict_with_uncertainty(
    recipe: RecipeDef | RecipeSpec | dict | str,
    posterior: CalibrationPosterior,
    *,
    n_samples: int = 12,
    workers: int = 1,
    score_aroma: bool = True,
) -> PosteriorPrediction:
    """Propagate calibrated posterior ensemble + residual GP through a recipe simulation."""
    spec = _resolve_recipe_spec(recipe)
    samples = posterior.select_ensemble_samples(n_samples)
    tasks = [(spec, p, score_aroma) for p in samples]

    if workers <= 1 or len(tasks) == 1:
        scorer = CheeseAromaScorer() if score_aroma else None
        results: list[SimulationRunResult] = []
        base_kin = (
            dict(spec.kinetics_overrides)
            if spec.kinetics_overrides
            else load_strain_kinetics()
        )
        for p in samples:
            kin_ov, buf_scale = apply_params_to_kinetics(p, base_kinetics=base_kin)
            mod_rec = replace(
                spec,
                kinetics_overrides=kin_ov,
                buffer_capacity_scale=spec.buffer_capacity_scale * buf_scale,
            )
            results.append(
                run_recipe(mod_rec, warm_start=True, score_aroma=score_aroma, scorer=scorer)
            )
    else:
        with ProcessPoolExecutor(max_workers=min(int(workers), len(tasks))) as pool:
            results = list(pool.map(_eval_posterior_sample, tasks))

    n = len(results)
    n_safe = sum(1 for r in results if r.diagnostics.guards_passed)

    guard_names: set[str] = set()
    for r in results:
        for gk, gv in r.sim.guards.items():
            if isinstance(gv, dict) and "passed" in gv:
                guard_names.add(gk)
    guard_pass_probs = {
        gk: sum(1 for r in results if bool(r.sim.guards.get(gk, {}).get("passed", False))) / n
        for gk in sorted(guard_names)
    }

    # Build physical context vector for sim-to-real residual GP lookup
    total_h = sum(st.duration_h for st in spec.stages)
    mean_temp = (
        sum(st.temp_c * st.duration_h for st in spec.stages) / max(total_h, 1e-6)
        if spec.stages
        else 14.0
    )
    mean_sm = float(np.mean([r.diagnostics.final_bulk_sm_pct for r in results]))
    gp_feat_end = make_gp_feature_vector(
        time_h=total_h,
        temp_c=mean_temp,
        init_moisture=spec.init_moisture,
        init_sm_pct=mean_sm,
    )
    gp_feat_24h = make_gp_feature_vector(
        time_h=24.0,
        temp_c=spec.stages[0].temp_c if spec.stages else 30.0,
        init_moisture=spec.init_moisture,
        init_sm_pct=spec.init_nacl_mM * 58.44 / 10000.0,
    )

    series_map: dict[str, tuple[list[float], str | None, np.ndarray | None]] = {
        "ph_at_24h_max": (
            [r.diagnostics.ph_at_24h_max for r in results],
            "ph",
            gp_feat_24h,
        ),
        "final_bulk_ph": (
            [r.diagnostics.final_bulk_ph for r in results],
            "ph",
            gp_feat_end,
        ),
        "final_surface_ph": (
            [r.diagnostics.final_surface_ph for r in results],
            None,
            None,
        ),
        "final_core_ph": (
            [r.diagnostics.final_core_ph for r in results],
            None,
            None,
        ),
        "final_bulk_sm_pct": (
            [r.diagnostics.final_bulk_sm_pct for r in results],
            "sm_pct",
            gp_feat_end,
        ),
        "final_bulk_lactate_mg_g": (
            [r.diagnostics.final_bulk_lactate_mg_g for r in results],
            "lactate_mg_g",
            gp_feat_end,
        ),
        "max_nh3_ppmv": (
            [r.diagnostics.max_nh3_ppmv for r in results],
            None,
            None,
        ),
        "min_aw": (
            [r.diagnostics.min_aw for r in results],
            None,
            None,
        ),
        "pathogen_max_log_growth": (
            [r.diagnostics.pathogen_max_log_growth for r in results],
            None,
            None,
        ),
    }
    if score_aroma and all(r.aroma is not None for r in results):
        series_map["nearest_similarity"] = (
            [float(r.aroma.nearest_similarity) for r in results if r.aroma is not None],
            None,
            None,
        )

    metrics: dict[str, MetricUncertaintySummary] = {}
    for m_name, (vals, gp_key, feat) in series_map.items():
        arr = np.asarray(vals, dtype=np.float64)
        gp_bias = 0.0
        gp_std = 0.0
        if gp_key is not None and feat is not None and gp_key in posterior.residual_gps:
            gp_bias, gp_std = posterior.residual_gps[gp_key].predict(feat)
        metrics[m_name] = MetricUncertaintySummary(
            metric=m_name,
            mean=float(np.mean(arr)),
            std=float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
            p05=float(np.percentile(arr, 5)),
            p50=float(np.percentile(arr, 50)),
            p95=float(np.percentile(arr, 95)),
            gp_residual_bias=gp_bias,
            gp_residual_std=gp_std,
        )

    return PosteriorPrediction(
        recipe_id=spec.id,
        n_samples=n,
        p_safe=n_safe / n,
        p_safe_wilson_lower_95=_wilson_lower_bound(n_safe, n),
        guard_pass_probs=guard_pass_probs,
        metrics=metrics,
        posterior_id=posterior.posterior_id,
    )
