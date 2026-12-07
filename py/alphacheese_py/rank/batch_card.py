"""Hardware-agnostic wet-lab pilot batch card generator (default 3 L milk scale)."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

from alphacheese_py.paths import registry_dir
from alphacheese_py.rank.metrics import CandidateMetrics


def load_commercial_cultures(path: Path | None = None) -> dict[str, dict]:
    """Load purchasable starter culture SKU mapping from registry/commercial_cultures.toml."""
    p = path or (registry_dir() / "commercial_cultures.toml")
    with p.open("rb") as f:
        return tomllib.load(f)["cultures"]


def _c_to_f(temp_c: float) -> float:
    return temp_c * 9.0 / 5.0 + 32.0


def _format_duration(hours: float) -> str:
    if hours >= 48.0:
        return f"{hours / 24.0:.1f} d ({hours:.0f} h)"
    return f"{hours:.1f} h"


def _format_temp_spec(stage: dict) -> str:
    spec = stage.get("temp_c")
    if isinstance(spec, dict):
        kind = spec.get("kind")
        if kind == "const":
            t = float(spec["value"])
            return f"{t:.1f} C ({_c_to_f(t):.0f} F)"
        if kind == "ramp":
            t0 = float(spec["start"])
            t1 = float(spec["end"])
            over = float(spec["over_h"])
            return (
                f"Ramp {t0:.1f} -> {t1:.1f} C "
                f"({_c_to_f(t0):.0f} -> {_c_to_f(t1):.0f} F) over {_format_duration(over)}"
            )
        if kind == "pulse":
            b = float(spec["base"])
            p = float(spec["peak"])
            at_h = float(spec["at_h"])
            for_h = float(spec["for_h"])
            return (
                f"Pulse {b:.1f} -> {p:.1f} C "
                f"({_c_to_f(b):.0f} -> {_c_to_f(p):.0f} F) at {_format_duration(at_h)} "
                f"for {_format_duration(for_h)}"
            )
    t = float(spec)
    return f"{t:.1f} C ({_c_to_f(t):.0f} F)"


def _format_rh_spec(stage: dict) -> str:
    spec = stage.get("rh_percent")
    if isinstance(spec, dict):
        kind = spec.get("kind")
        if kind == "const":
            return f"{float(spec['value']):.0f}%"
        if kind == "ramp":
            return (
                f"Ramp {float(spec['start']):.0f}% -> {float(spec['end']):.0f}% "
                f"over {_format_duration(float(spec['over_h']))}"
            )
        if kind == "pulse":
            return (
                f"Pulse {float(spec['base']):.0f}% -> {float(spec['peak']):.0f}% "
                f"at {_format_duration(float(spec['at_h']))}"
            )
    return f"{float(spec):.0f}%"


def _format_brine_spec(stage: dict) -> str:
    spec = stage.get("brine")
    if isinstance(spec, dict):
        kind = spec.get("kind", "none")
        if kind == "none":
            return "None"
        if kind == "const":
            mM = float(spec["nacl_mM"])
            pct = mM * 58.44 / 10000.0
            return f"Brine bath ({pct:.1f}% w/w NaCl, {mM:.0f} mM)"
        if kind == "every":
            period_h = float(spec["period_h"])
            mM = float(spec["nacl_mM"])
            pct = mM * 58.44 / 10000.0
            return f"Surface wash every {_format_duration(period_h)} ({pct:.1f}% brine)"
        if kind == "pulse":
            peak_mM = float(spec.get("peak_nacl_mM", spec.get("peak", 0.0)))
            pct = peak_mM * 58.44 / 10000.0
            return f"Brine pulse ({pct:.1f}% NaCl) for {_format_duration(float(spec['for_h']))}"
    return "None"


def _format_geometry_summary(geom: dict, est_mass_g: float | None, milk_liters: float) -> list[str]:
    model = str(geom.get("model", "plug_1d"))
    lines: list[str] = []
    if model == "wheel":
        dims = f"Wheel: {geom['diameter_mm']:.0f} mm diameter x {geom['height_mm']:.0f} mm height"
    elif model == "log":
        dims = f"Log: {geom['diameter_mm']:.0f} mm diameter x {geom['length_mm']:.0f} mm length"
    elif model == "sphere":
        dims = f"Sphere / Curd: {geom['diameter_mm']:.0f} mm diameter"
    elif model == "brick":
        dims = (
            f"Brick: {geom['length_mm']:.0f} x {geom['width_mm']:.0f} x "
            f"{geom['height_mm']:.0f} mm"
        )
    elif model == "pyramid":
        top_mm = float(geom.get("top_mm", 0.0))
        dims = (
            f"Pyramid: {geom['base_mm']:.0f} mm base, {top_mm:.0f} mm top, "
            f"{geom['height_mm']:.0f} mm height"
        )
    else:
        dims = f"1D Slab (`plug_1d`): half-thickness {geom['half_thickness_mm']:.1f} mm"

    lines.append(f"- **Shape:** {dims}")
    expected_yield_lo = milk_liters * 105.0
    expected_yield_hi = milk_liters * 155.0
    if est_mass_g is not None:
        fit_note = (
            "Good single-batch fit"
            if expected_yield_lo * 0.7 <= est_mass_g <= expected_yield_hi * 1.25
            else (
                f"Makes ~{max(1, round((expected_yield_lo + expected_yield_hi) / 2 / est_mass_g))} "
                f"pieces per {milk_liters:.1f} L batch"
                if est_mass_g < expected_yield_lo * 0.7
                else f"Needs ~{est_mass_g / 130.0:.1f} L milk for full size (or scale mold down)"
            )
        )
        lines.append(
            f"- **Estimated Mass:** ~{est_mass_g:.0f} g per unit "
            f"({milk_liters:.1f} L milk typically yields ~{expected_yield_lo:.0f}-"
            f"{expected_yield_hi:.0f} g curd; *{fit_note}*)"
        )
    else:
        lines.append(
            f"- **Target Batch Yield ({milk_liters:.1f} L milk):** "
            f"~{expected_yield_lo:.0f}-{expected_yield_hi:.0f} g curd"
        )
    return lines


def render_pilot_batch_card(
    candidate: CandidateMetrics,
    manifest: dict,
    *,
    rank_position: int,
    milk_liters: float = 3.0,
    commercial_cultures: dict[str, dict] | None = None,
) -> str:
    """Render a hardware-agnostic Markdown wet-lab pilot batch card for `candidate`."""
    comm_map = commercial_cultures or load_commercial_cultures()
    sci = manifest["scientific_payload"]
    sub = sci["substrate"]
    geom = sci["geometry"]
    consortium = sci["consortium"]
    stages = sci["schedule"]
    scale_factor = milk_liters / 3.0

    top_vocs = json.loads(candidate.top_volatiles_json)
    voc_summary = ", ".join(f"`{v['id']}` (OAV {v['oav']:.1f})" for v in top_vocs[:5]) or "None"
    desc_summary = ", ".join(candidate.top_descriptors) if candidate.top_descriptors else "N/A"

    dry_nacl_mM = float(sub.get("init_nacl_mM", 0.0))
    dry_salt_pct = dry_nacl_mM * 58.44 / 10000.0
    dry_salt_g = (milk_liters * 130.0) * (dry_salt_pct / 100.0) if dry_nacl_mM > 50.0 else 0.0

    lines: list[str] = [
        f"# Pilot Batch Card #{rank_position}: {candidate.display_name}",
        "",
        f"- **Recipe ID:** `{candidate.recipe_id}`",
        f"- **Locked SHA-256:** `{candidate.run_sha256[:16]}...` (`{candidate.run_sha256}`)",
        f"- **Pareto Rank:** `{candidate.pareto_rank}` | **Composite Score:** "
        f"`{candidate.composite_score:.3f}` | **Guards:** `{candidate.guard_status}`",
        f"- **Batch Scale:** `{milk_liters:.1f} L` whole milk (hardware-agnostic: works in a 3 L "
        f"Fromaggio custom recipe or standard stovetop vat + cave ripening box)",
        "",
        "## 1. Why This Candidate Ranked High",
        "",
        f"- **Hybrid Odor Niche:** Bridges **`{candidate.nearest_family}`** "
        f"(nearest landmark `{candidate.nearest_landmark}`, "
        f"cos `{candidate.nearest_similarity:.3f}`) "
        f"and **`{candidate.second_family}`** (cos `{candidate.second_family_similarity:.3f}`)",
        f"- **Scores:** Stability `{candidate.ecological_stability_score:.3f}` | "
        f"Goldilocks Novelty `{candidate.goldilocks_novelty_score:.3f}` | "
        f"Desirable Aroma `{candidate.desirable_aroma_score:.3f}` | "
        f"Cross-Feeding `{candidate.cross_feeding_index:.3f}` | "
        f"Rind-Core Contrast `{candidate.rind_core_contrast:.3f}` | "
        f"Defect Penalty `{candidate.defect_penalty:.3f}`",
        f"- **Active Consortium:** `{candidate.n_species_established}/"
        f"{candidate.n_species_inoculated}` inoculated species proliferated",
        f"- **Top Predicted Aroma Drivers:** {voc_summary}",
        f"- **Predicted OpenPOM Descriptors:** {desc_summary}",
        "",
        "## 2. Shape, Milk & Curd Target",
        "",
    ]
    lines.extend(_format_geometry_summary(geom, candidate.est_mass_g, milk_liters))
    lines.extend(
        [
            f"- **Target Pressed Curd:** `{float(sub['init_moisture']) * 100:.0f}%` moisture, "
            f"`{float(sub['fat_fraction']) * 100:.0f}%` fat",
            "- **Dry Salting (Pre-Press):** "
            + (
                f"`{dry_salt_pct:.2f}%` (~{dry_salt_g:.1f} g non-iodized salt mixed into curd)"
                if dry_salt_g > 0.5
                else "None (salted via post-press brine / wash schedule below)"
            ),
            "",
            "## 3. Purchasable Cultures & Dosing "
            f"(Scaled for {milk_liters:.1f} L Milk)",
            "",
            "| Strain (Allowlist) | Safety Tier | Zone | Suggested Commercial SKU(s) | "
            f"Approx. Dose ({milk_liters:.1f} L) | Sim Growth |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )

    for item in consortium:
        sid = str(item["strain_id"])
        zone = str(item["zone"])
        tier = str(item["safety_tier"])
        comm = comm_map.get(sid, {})
        skus = "; ".join(comm.get("commercial_skus", [sid])[:2])
        dose_3l = str(comm.get("dose_per_3l", f"{float(item['inoculum_gdw_l']):.3f} g-dw/L"))
        dose_str = dose_3l if abs(scale_factor - 1.0) < 0.05 else f"{scale_factor:.2f}x ({dose_3l})"
        gr = candidate.species_growth_ratios.get(sid, 0.0)
        status_tag = f"{gr:.1f}x" if gr >= 1.5 else f"{gr:.2f}x (low)"
        lines.append(
            f"| `{sid}` | `{tier}` | `{zone}` | {skus} | {dose_str} | {status_tag} |"
        )

    lines.extend(["", "### Culture Application Notes", ""])
    for item in consortium:
        sid = str(item["strain_id"])
        comm = comm_map.get(sid, {})
        app = comm.get("application", "Follow vendor DVI inoculation instructions.")
        lines.append(f"- **`{sid}` (`{item['zone']}`):** {app}")

    lines.extend(
        [
            "",
            "## 4. Make-Day & Aging Schedule",
            "",
            "| Stage | Duration | Temperature | Cave RH | Brine / Wash | Notes |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for st in stages:
        notes = "Pierce wheel (O2 veins)" if st.get("o2_vein_penetration") else "-"
        lines.append(
            f"| `{st['name']}` | {_format_duration(float(st['duration_h']))} | "
            f"{_format_temp_spec(st)} | {_format_rh_spec(st)} | "
            f"{_format_brine_spec(st)} | {notes} |"
        )

    lines.extend(
        [
            "",
            "## 5. Predicted Checkpoints (For Spear pH Probe & Sensory Audit)",
            "",
            f"- **24 h Core pH Target:** `{candidate.ph_at_24h:.2f}` "
            f"(safety guard requires `<= {float(sci['guards']['ph_at_24h_max']):.2f}`)",
            f"- **End-of-Ripening ({candidate.simulated_days:.1f} d) pH:** "
            f"Surface `{candidate.final_surface_ph:.2f}` | Core `{candidate.final_core_ph:.2f}` | "
            f"Bulk `{candidate.final_bulk_ph:.2f}` | Bulk S/M `{candidate.final_bulk_sm_pct:.2f}%`",
            f"- **Peak Headspace NH3:** `{candidate.max_nh3_ppmv:.2f} ppm_v` "
            f"(guard `<= {float(sci['guards']['max_headspace_nh3_ppmv']):.0f} ppm_v`)",
            "- **Food-Safety Reminder:** Every strain above is allowlist-curated (`hdcA`/`tyrDC` "
            "absent), *but* always verify Day-1 pH drops `<= 5.3` with a calibrated pH probe and "
            "discard any batch showing off-color wild mold, putrid odor, or stalled acidification.",
            "",
            "## 6. Wet-Lab Observation Log (Fill In During Pilot Make)",
            "",
            "| Checkpoint | Date | Measured Core pH | Measured Surface pH | "
            "Rind / Texture Notes | Aroma / Tasting Notes |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
            "| 6 h (drain/press) | | | | | |",
            "| 24 h (post-acid) | | | | | |",
            "| Day 7 | | | | | |",
            "| Day 21 | | | | | |",
            f"| Final (Day {candidate.simulated_days:.0f}) | | | | | |",
            "",
        ]
    )

    return "\n".join(lines)
