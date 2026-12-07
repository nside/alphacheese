"""Deterministic Parquet + NPZ + guards.json trajectory artifact writer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from alphacheese_py.aroma.scorer import AromaScoreReport
from alphacheese_py.sim.engine import SimulationOutput


def write_simulation_artifacts(
    out_dir: Path,
    sim: SimulationOutput,
    aroma: AromaScoreReport | None = None,
    manifest: dict | None = None,
) -> dict[str, Path]:
    """Write trajectory.npz, slices_final.parquet, voc_profile.parquet, guards.json, manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    # 1. trajectory.npz
    npz_path = out_dir / "trajectory.npz"
    np.savez_compressed(
        npz_path,
        t_h=sim.t_h,
        z_mm=sim.grid.z_mm,
        dz_mm=sim.grid.dz_mm,
        volume_weights=sim.grid.volume_weights,
        biomass=sim.biomass,
        solutes=sim.solutes,
        ph=sim.ph,
        aw=sim.aw,
        moisture=sim.moisture,
        nh3_headspace_ppmv=sim.nh3_headspace_ppmv,
        voc_final_ug_kg=sim.voc_final_ug_kg,
        voc_ids=np.array(sim.voc_ids),
        strain_ids=np.array(sim.strain_ids),
        solute_ids=np.array(sim.solute_ids),
    )
    written["trajectory_npz"] = npz_path

    # 2. slices_final.parquet
    slice_rows: list[dict] = []
    vol_weights = sim.grid.volume_weights
    for z in range(sim.grid.n_shells):
        row: dict[str, object] = {
            "shell": z,
            "z_mm": float(sim.grid.z_mm[z]),
            "dz_mm": float(sim.grid.dz_mm[z]),
            "volume_weight": float(vol_weights[z]),
            "ph": float(sim.ph[-1, z]),
            "aw": float(sim.aw[-1, z]),
            "moisture": float(sim.moisture[-1, z]),
        }
        for s_idx, sid in enumerate(sim.strain_ids):
            row[f"bio_{sid}"] = float(sim.biomass[-1, z, s_idx])
        for m_idx, mid in enumerate(sim.solute_ids):
            row[f"sol_{mid}_mM"] = float(sim.solutes[-1, z, m_idx])
        slice_rows.append(row)
    slices_path = out_dir / "slices_final.parquet"
    pq.write_table(pa.Table.from_pylist(slice_rows), slices_path)
    written["slices_final_parquet"] = slices_path

    # 3. voc_profile.parquet
    voc_rows: list[dict] = []
    if aroma is not None:
        for oid, hs in aroma.headspace.items():
            voc_rows.append(
                {
                    "odorant_id": oid,
                    "conc_ug_kg": hs.conc_ug_kg,
                    "neutral_frac": hs.neutral_frac,
                    "kaw_t": hs.kaw_t,
                    "headspace_ppmv": hs.headspace_ppmv,
                    "oav": hs.oav,
                    "openpom_weight": float(aroma.weights.get(oid, 0.0)),
                }
            )
    else:
        for oid, val in sim.bulk_vocs_ug_kg.items():
            voc_rows.append({"odorant_id": oid, "conc_ug_kg": float(val)})
    voc_path = out_dir / "voc_profile.parquet"
    pq.write_table(pa.Table.from_pylist(voc_rows), voc_path)
    written["voc_profile_parquet"] = voc_path

    # 4. guards.json (includes summary metrics + geometry S/V + aroma calibration if scored)
    geom_summary: dict[str, object] = {
        "shape": sim.grid.shape,
        "max_depth_mm": round(sim.grid.length_m * 1e3, 3),
        "n_shells": sim.grid.n_shells,
        "sv_ratio_per_m": round(sim.grid.sv_ratio_per_m, 3),
    }
    if sim.grid.total_volume_cm3 is not None:
        geom_summary["volume_cm3"] = round(sim.grid.total_volume_cm3, 2)
    if sim.grid.surface_area_cm2 is not None:
        geom_summary["surface_area_cm2"] = round(sim.grid.surface_area_cm2, 2)
    if sim.grid.est_mass_g is not None:
        geom_summary["est_mass_g"] = round(sim.grid.est_mass_g, 1)

    payload: dict[str, object] = {
        "recipe_id": sim.recipe.id,
        "display_name": sim.recipe.display_name,
        "geometry": geom_summary,
        "guards": sim.guards,
        "stats": sim.stats,
        "final_state": {
            "bulk_ph": round(sim.final_bulk_ph, 4),
            "surface_ph": round(sim.final_surface_ph, 4),
            "core_ph": round(sim.final_core_ph, 4),
        },
    }
    if aroma is not None:
        payload["aroma"] = {
            "nearest_landmark": aroma.nearest_landmark,
            "nearest_family": aroma.nearest_family,
            "nearest_similarity": round(aroma.nearest_similarity, 4),
            "landmark_similarities": {
                k: round(v, 4) for k, v in aroma.landmark_similarities.items()
            },
            "defects": {
                "nh3_ppmv": round(aroma.defects.nh3_ppmv, 4),
                "nh3_oav": round(aroma.defects.nh3_oav, 4),
                "h2s_ppmv": round(aroma.defects.h2s_ppmv, 6),
                "voc_overload_penalty": round(aroma.defects.voc_overload_penalty, 4),
                "overloaded_odorants": list(aroma.defects.overloaded_odorants),
                "total_defect_penalty": round(aroma.defects.total_defect_penalty, 4),
            },
            "top_contributors": [
                {"id": k, "oav": round(oav, 2), "weight": round(w, 3)}
                for k, oav, w in aroma.top_contributors
            ],
        }
    guards_path = out_dir / "guards.json"
    guards_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    written["guards_json"] = guards_path

    if manifest is not None:
        manifest_path = out_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        written["manifest_json"] = manifest_path

    return written
