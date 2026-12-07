"""Canonical SHA-256 `manifest.json` and `sweep_manifest.json` builder & verifier."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from alphacheese_py import paths
from alphacheese_py.curdl.errors import CurdlValidationError
from alphacheese_py.curdl.evaluator import RecipeDef, SweepDef
from alphacheese_py.curdl.units import canonical_float

REGISTRY_HASH_FILES = (
    "cheese_landmarks.json",
    "cheese_odorants.csv",
    "gras_allowlist.toml",
    "milk_base_media.toml",
    "solutes.toml",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_registry_hashes(reg_dir: Path | None = None) -> dict[str, str]:
    """Compute SHA-256 digests for all 5 canonical files in `registry/`."""
    rdir = reg_dir or paths.registry_dir()
    out: dict[str, str] = {}
    for fname in REGISTRY_HASH_FILES:
        fpath = rdir / fname
        if not fpath.is_file():
            raise CurdlValidationError(f"Missing required registry file: {fpath}")
        out[fname] = _sha256_file(fpath)
    return out


def _canonicalize_obj(obj: object) -> object:
    """Recursively normalize all floats in a JSON structure via `canonical_float`."""
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return canonical_float(obj)
    if isinstance(obj, dict):
        return {str(k): _canonicalize_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_canonicalize_obj(v) for v in obj]
    return obj


def compute_payload_sha256(scientific_payload: dict) -> str:
    """Compute deterministic lowercase SHA-256 hex digest over `scientific_payload`."""
    canonical_payload = _canonicalize_obj(scientific_payload)
    try:
        canonical_bytes = json.dumps(
            canonical_payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise CurdlValidationError(f"Failed to serialize scientific_payload: {exc}") from exc
    return hashlib.sha256(canonical_bytes).hexdigest()


def _build_geometry_payload(recipe: RecipeDef) -> dict:
    geo = recipe.geometry
    out: dict[str, object] = {
        "model": geo.model,
        "half_thickness_mm": canonical_float(geo.half_thickness_mm),
        "n_shells": int(geo.n_shells),
        "surface_dz_mm": canonical_float(geo.surface_dz_mm),
    }
    if geo.diameter_mm is not None:
        out["diameter_mm"] = canonical_float(geo.diameter_mm)
    if geo.height_mm is not None:
        out["height_mm"] = canonical_float(geo.height_mm)
    if geo.length_mm is not None:
        out["length_mm"] = canonical_float(geo.length_mm)
    if geo.width_mm is not None:
        out["width_mm"] = canonical_float(geo.width_mm)
    if geo.base_mm is not None:
        out["base_mm"] = canonical_float(geo.base_mm)
    if geo.model == "pyramid":
        out["top_mm"] = canonical_float(geo.top_mm)
    return out


def build_scientific_payload(recipe: RecipeDef, reg_dir: Path | None = None) -> dict:
    """Construct the canonical `scientific_payload` dict for `recipe`."""
    payload = {
        "version": recipe.version,
        "seed": int(recipe.seed),
        "expected_family": recipe.expected_family,
        "geometry": _build_geometry_payload(recipe),
        "substrate": {
            "init_lactose_mM": canonical_float(recipe.substrate.init_lactose_mM),
            "init_citrate_mM": canonical_float(recipe.substrate.init_citrate_mM),
            "init_nacl_mM": canonical_float(recipe.substrate.init_nacl_mM),
            "init_moisture": canonical_float(recipe.substrate.init_moisture),
            "fat_fraction": canonical_float(recipe.substrate.fat_fraction),
        },
        "consortium": [
            {
                "strain_id": item.culture.strain_id,
                "zone": item.zone,
                "inoculum_gdw_l": canonical_float(item.inoculum_gdw_l),
                "sbml_sha256": item.culture.sbml_sha256,
                "safety_tier": item.culture.safety_tier,
                "kinetics": {
                    "t_min": canonical_float(item.culture.t_min),
                    "t_opt": canonical_float(item.culture.t_opt),
                    "t_max": canonical_float(item.culture.t_max),
                    "ph_min": canonical_float(item.culture.ph_min),
                    "ph_opt": canonical_float(item.culture.ph_opt),
                    "ph_max": canonical_float(item.culture.ph_max),
                    "aw_min": canonical_float(item.culture.aw_min),
                    "aw_opt": canonical_float(item.culture.aw_opt),
                    "decay_rate_h": canonical_float(item.culture.decay_rate_h),
                    "proteolysis_rate": canonical_float(item.culture.proteolysis_rate),
                    "lipolysis_rate": canonical_float(item.culture.lipolysis_rate),
                    "v_max": {
                        k: canonical_float(v) for k, v in item.culture.v_max.items()
                    },
                    "ks": {k: canonical_float(v) for k, v in item.culture.ks.items()},
                    "voc_rates_ug_gdw_h": {
                        k: canonical_float(v)
                        for k, v in sorted(item.culture.voc_rates_ug_gdw_h.items())
                    },
                },
            }
            for item in recipe.consortium.strains
        ],
        "schedule": [
            {
                "name": st.name,
                "duration_h": canonical_float(st.duration_h),
                "temp_c": _canonicalize_obj(st.temp_c),
                "rh_percent": _canonicalize_obj(st.rh_percent),
                "brine": _canonicalize_obj(st.brine),
                "o2_vein_penetration": bool(st.o2_vein_penetration),
                "max_dt_h": canonical_float(st.max_dt_h),
            }
            for st in recipe.schedule.stages
        ],
        "guards": {
            "ph_at_24h_max": canonical_float(recipe.guards.ph_at_24h_max),
            "max_headspace_nh3_ppmv": canonical_float(recipe.guards.max_headspace_nh3_ppmv),
            "min_aw": canonical_float(recipe.guards.min_aw),
            "max_aw": canonical_float(recipe.guards.max_aw),
            "require_no_negative_mass": bool(recipe.guards.require_no_negative_mass),
            "require_allowlist": bool(recipe.guards.require_allowlist),
        },
        "registry_hashes": compute_registry_hashes(reg_dir=reg_dir),
    }
    return _canonicalize_obj(payload)  # type: ignore[return-value]


def build_manifest(
    recipe: RecipeDef,
    sweep_meta: dict | None = None,
    reg_dir: Path | None = None,
) -> dict:
    """Build canonical `manifest.json` dict with deterministic `run_sha256`."""
    payload = build_scientific_payload(recipe, reg_dir=reg_dir)
    run_sha256 = compute_payload_sha256(payload)
    return {
        "schema_version": "0.1",
        "run_sha256": run_sha256,
        "recipe_id": recipe.id,
        "display_name": recipe.display_name,
        "scientific_payload": payload,
        "sweep": _canonicalize_obj(sweep_meta) if sweep_meta is not None else None,
    }


def verify_manifest_sha256(manifest: dict) -> bool:
    """Return True iff `manifest['run_sha256']` matches `manifest['scientific_payload']`."""
    if "scientific_payload" not in manifest or "run_sha256" not in manifest:
        return False
    expected = compute_payload_sha256(manifest["scientific_payload"])
    return manifest["run_sha256"] == expected


def build_sweep_manifests(
    sweep: SweepDef,
    reg_dir: Path | None = None,
) -> tuple[dict, list[dict]]:
    """Build `(sweep_manifest_dict, point_manifest_dicts)` for a compiled `SweepDef`."""
    # Precompute registry hashes once
    reg_hashes = compute_registry_hashes(reg_dir=reg_dir)
    point_manifests: list[dict] = []
    points_index: list[dict] = []

    for pt in sweep.points:
        sweep_meta = {
            "sweep_id": sweep.id,
            "index": int(pt.index),
            "axes": _canonicalize_obj(pt.axes),
        }
        payload = build_scientific_payload(pt.recipe, reg_dir=reg_dir)
        payload["registry_hashes"] = dict(reg_hashes)
        run_sha256 = compute_payload_sha256(payload)
        pm = {
            "schema_version": "0.1",
            "run_sha256": run_sha256,
            "recipe_id": pt.recipe.id,
            "display_name": pt.recipe.display_name,
            "scientific_payload": payload,
            "sweep": sweep_meta,
        }
        point_manifests.append(pm)
        points_index.append(
            {
                "index": int(pt.index),
                "recipe_id": pt.recipe.id,
                "run_sha256": run_sha256,
                "manifest_path": f"{pt.recipe.id}/manifest.json",
                "axes": sweep_meta["axes"],
            }
        )

    sweep_manifest = {
        "schema_version": "0.1",
        "sweep_id": sweep.id,
        "base_recipe_id": sweep.base_recipe.id,
        "axes": [
            {
                "selector": f":{ax.selector}",
                "values": _canonicalize_obj(list(ax.values)),
            }
            for ax in sweep.axes
        ],
        "points": points_index,
    }
    return sweep_manifest, point_manifests


def write_json_canonical(path: Path, data: dict) -> Path:
    """Write deterministic formatted JSON to `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return path
