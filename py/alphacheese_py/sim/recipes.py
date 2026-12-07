"""Canonical Spike 0 cheese recipe definitions for validation and benchmarking."""

from __future__ import annotations

from dataclasses import dataclass, field

from alphacheese_py.sim.grid import SUPPORTED_SHAPES, compute_max_depth_mm
from alphacheese_py.sim.kinetics import StrainKinetics


@dataclass(frozen=True)
class GeometrySpec:
    half_thickness_mm: float = 20.0
    n_shells: int = 10
    surface_dz_mm: float = 0.25
    shape: str = "plug_1d"
    diameter_mm: float | None = None
    height_mm: float | None = None
    length_mm: float | None = None
    width_mm: float | None = None
    base_mm: float | None = None
    top_mm: float = 0.0


@dataclass(frozen=True)
class CultureSpec:
    strain_id: str
    zone: str  # "paste" | "surface" | "veins"
    inoculum_gdw_l: float


@dataclass(frozen=True)
class StageSpec:
    name: str
    duration_h: float
    temp_c: float
    rh_percent: float
    brine_nacl_mM: float | None = None  # if set, surface NaCl exchanges with brine bath
    o2_vein_penetration: bool = (
        False  # if True (pierced Blue cheese), O2 diffuses into internal veins
    )
    max_dt_h: float = 4.0
    temp_curve: dict | None = None
    rh_curve: dict | None = None
    brine_curve: dict | None = None


@dataclass(frozen=True)
class GuardSpec:
    ph_at_24h_max: float = 5.30
    max_headspace_nh3_ppmv: float = 35.0
    min_aw: float = 0.80
    max_aw: float = 0.999
    require_no_negative_mass: bool = True
    require_allowlist: bool = True


@dataclass(frozen=True)
class RecipeSpec:
    id: str
    display_name: str
    expected_family: str | None
    geometry: GeometrySpec
    cultures: list[CultureSpec]
    stages: list[StageSpec]
    init_lactose_mM: float = 95.0  # pressed curd aqueous lactose (~3.2% aq -> ~350 mM lactate)
    init_citrate_mM: float = 9.0
    init_moisture: float = 0.48
    fat_fraction: float = 0.30
    guards: GuardSpec = field(default_factory=GuardSpec)
    init_nacl_mM: float = 20.0
    kinetics_overrides: dict[str, StrainKinetics] | None = None
    buffer_capacity_scale: float = 1.0


def _eval_scalar_curve(curve: dict, tau_h: float, stage_duration_h: float) -> float:
    kind = curve["kind"]
    if kind == "const":
        return float(curve["value"])
    if kind == "ramp":
        start = float(curve["start"])
        end = float(curve["end"])
        over_h = float(curve["over_h"])
        eff_dur = min(over_h, stage_duration_h)
        if eff_dur <= 0.0 or tau_h >= eff_dur:
            return end
        if tau_h <= 0.0:
            return start
        frac = tau_h / eff_dur
        return start + frac * (end - start)
    if kind == "pulse":
        base = float(curve["base"])
        peak = float(curve["peak"])
        at_h = float(curve["at_h"])
        for_h = float(curve["for_h"])
        if at_h <= tau_h < at_h + for_h:
            return peak
        return base
    raise ValueError(f"Unknown scalar curve kind: {kind}")


def _eval_brine_curve(curve: dict, tau_h: float) -> float | None:
    kind = curve["kind"]
    if kind == "none":
        return None
    if kind == "const":
        return float(curve["nacl_mM"])
    if kind == "every":
        period_h = float(curve["period_h"])
        for_h = float(curve["for_h"])
        nacl_mM = float(curve["nacl_mM"])
        if period_h <= 0.0 or for_h <= 0.0:
            return None
        phase = tau_h % period_h if tau_h >= 0.0 else 0.0
        if phase < for_h:
            return nacl_mM
        return None
    if kind == "pulse":
        base_nacl = float(curve["base_nacl_mM"])
        peak_nacl = float(curve["peak_nacl_mM"])
        at_h = float(curve["at_h"])
        for_h = float(curve["for_h"])
        if at_h <= tau_h < at_h + for_h:
            return peak_nacl
        return base_nacl if base_nacl > 0.0 else None
    raise ValueError(f"Unknown brine curve kind: {kind}")


def eval_stage_conditions(stage: StageSpec, tau_h: float) -> tuple[float, float, float | None]:
    """Evaluate (temp_c, rh_percent, brine_nacl_mM) at stage-local time `tau_h`."""
    temp_c = (
        _eval_scalar_curve(stage.temp_curve, tau_h, stage.duration_h)
        if stage.temp_curve is not None
        else float(stage.temp_c)
    )
    rh_percent = (
        _eval_scalar_curve(stage.rh_curve, tau_h, stage.duration_h)
        if stage.rh_curve is not None
        else float(stage.rh_percent)
    )
    brine_nacl_mM = (
        _eval_brine_curve(stage.brine_curve, tau_h)
        if stage.brine_curve is not None
        else stage.brine_nacl_mM
    )
    return temp_c, rh_percent, brine_nacl_mM


def stage_curve_breakpoints(stage: StageSpec) -> list[float]:
    """Return sorted internal stage-local breakpoints in (0, stage.duration_h)."""
    pts: set[float] = set()
    dur = float(stage.duration_h)

    for curve in (stage.temp_curve, stage.rh_curve):
        if curve is None:
            continue
        kind = curve["kind"]
        if kind == "ramp":
            over_h = float(curve["over_h"])
            if 0.0 < over_h < dur:
                pts.add(over_h)
        elif kind == "pulse":
            at_h = float(curve["at_h"])
            end_h = at_h + float(curve["for_h"])
            if 0.0 < at_h < dur:
                pts.add(at_h)
            if 0.0 < end_h < dur:
                pts.add(end_h)

    if stage.brine_curve is not None:
        bkind = stage.brine_curve["kind"]
        if bkind == "pulse":
            at_h = float(stage.brine_curve["at_h"])
            end_h = at_h + float(stage.brine_curve["for_h"])
            if 0.0 < at_h < dur:
                pts.add(at_h)
            if 0.0 < end_h < dur:
                pts.add(end_h)
        elif bkind == "every":
            period_h = float(stage.brine_curve["period_h"])
            for_h = float(stage.brine_curve["for_h"])
            if period_h > 0.0 and for_h > 0.0:
                k = 0
                while k * period_h < dur:
                    t_start = k * period_h
                    t_end = t_start + for_h
                    if 0.0 < t_start < dur:
                        pts.add(t_start)
                    if 0.0 < t_end < dur:
                        pts.add(t_end)
                    k += 1

    return sorted(pts)


def recipe_from_manifest(manifest: dict) -> RecipeSpec:
    """Construct a simulator `RecipeSpec` from a canonical `curdl` manifest dict."""
    payload = manifest["scientific_payload"]
    geom_d = payload["geometry"]
    shape = str(geom_d.get("model", "plug_1d"))
    if shape not in SUPPORTED_SHAPES:
        raise ValueError(
            f"Unsupported geometry model: {shape!r} (expected one of {SUPPORTED_SHAPES})"
        )
    diameter_mm = None if geom_d.get("diameter_mm") is None else float(geom_d["diameter_mm"])
    height_mm = None if geom_d.get("height_mm") is None else float(geom_d["height_mm"])
    length_mm = None if geom_d.get("length_mm") is None else float(geom_d["length_mm"])
    width_mm = None if geom_d.get("width_mm") is None else float(geom_d["width_mm"])
    base_mm = None if geom_d.get("base_mm") is None else float(geom_d["base_mm"])
    top_mm = 0.0 if geom_d.get("top_mm") is None else float(geom_d["top_mm"])
    half_thickness_mm = (
        float(geom_d["half_thickness_mm"])
        if geom_d.get("half_thickness_mm") is not None
        else compute_max_depth_mm(
            shape,
            diameter_mm=diameter_mm,
            height_mm=height_mm,
            length_mm=length_mm,
            width_mm=width_mm,
            base_mm=base_mm,
            top_mm=top_mm,
        )
    )
    geometry = GeometrySpec(
        half_thickness_mm=half_thickness_mm,
        n_shells=int(geom_d["n_shells"]),
        surface_dz_mm=float(geom_d["surface_dz_mm"]),
        shape=shape,
        diameter_mm=diameter_mm,
        height_mm=height_mm,
        length_mm=length_mm,
        width_mm=width_mm,
        base_mm=base_mm,
        top_mm=top_mm,
    )

    sub_d = payload["substrate"]
    init_lactose_mM = float(sub_d["init_lactose_mM"])
    init_citrate_mM = float(sub_d["init_citrate_mM"])
    init_nacl_mM = float(sub_d.get("init_nacl_mM", 20.0))
    init_moisture = float(sub_d["init_moisture"])
    fat_fraction = float(sub_d["fat_fraction"])

    cultures: list[CultureSpec] = []
    kinetics_overrides: dict[str, StrainKinetics] = {}
    for item in payload["consortium"]:
        sid = str(item["strain_id"])
        cultures.append(
            CultureSpec(
                strain_id=sid,
                zone=str(item["zone"]),
                inoculum_gdw_l=float(item["inoculum_gdw_l"]),
            )
        )
        kin_d = item.get("kinetics")
        if kin_d is not None:
            kinetics_overrides[sid] = StrainKinetics(
                strain_id=sid,
                t_min=float(kin_d["t_min"]),
                t_opt=float(kin_d["t_opt"]),
                t_max=float(kin_d["t_max"]),
                ph_min=float(kin_d["ph_min"]),
                ph_opt=float(kin_d["ph_opt"]),
                ph_max=float(kin_d["ph_max"]),
                aw_min=float(kin_d["aw_min"]),
                aw_opt=float(kin_d["aw_opt"]),
                v_max={str(k): float(v) for k, v in kin_d["v_max"].items()},
                ks={str(k): float(v) for k, v in kin_d["ks"].items()},
                decay_rate_h=float(kin_d["decay_rate_h"]),
                proteolysis_rate=float(kin_d["proteolysis_rate"]),
                lipolysis_rate=float(kin_d["lipolysis_rate"]),
                voc_rates_ug_gdw_h={
                    str(k): float(v) for k, v in kin_d.get("voc_rates_ug_gdw_h", {}).items()
                },
            )

    stages: list[StageSpec] = []
    for st in payload["schedule"]:
        dur_h = float(st["duration_h"])
        raw_temp = st["temp_c"]
        temp_curve = (
            dict(raw_temp)
            if isinstance(raw_temp, dict)
            else {"kind": "const", "value": float(raw_temp)}
        )
        raw_rh = st["rh_percent"]
        rh_curve = (
            dict(raw_rh)
            if isinstance(raw_rh, dict)
            else {"kind": "const", "value": float(raw_rh)}
        )
        raw_brine = st.get("brine", {"kind": "none"})
        brine_curve = dict(raw_brine) if isinstance(raw_brine, dict) else {"kind": "none"}

        temp_0 = _eval_scalar_curve(temp_curve, 0.0, dur_h)
        rh_0 = _eval_scalar_curve(rh_curve, 0.0, dur_h)
        brine_0 = _eval_brine_curve(brine_curve, 0.0)
        stages.append(
            StageSpec(
                name=str(st["name"]),
                duration_h=dur_h,
                temp_c=temp_0,
                rh_percent=rh_0,
                brine_nacl_mM=brine_0,
                o2_vein_penetration=bool(st.get("o2_vein_penetration", False)),
                max_dt_h=float(st.get("max_dt_h", 4.0)),
                temp_curve=temp_curve,
                rh_curve=rh_curve,
                brine_curve=brine_curve,
            )
        )

    g_d = payload["guards"]
    guards = GuardSpec(
        ph_at_24h_max=float(g_d["ph_at_24h_max"]),
        max_headspace_nh3_ppmv=float(g_d["max_headspace_nh3_ppmv"]),
        min_aw=float(g_d["min_aw"]),
        max_aw=float(g_d["max_aw"]),
        require_no_negative_mass=bool(g_d.get("require_no_negative_mass", True)),
        require_allowlist=bool(g_d.get("require_allowlist", True)),
    )

    recipe_id = str(manifest["recipe_id"])
    display_name = str(manifest.get("display_name") or recipe_id)
    expected_family = payload.get("expected_family")
    return RecipeSpec(
        id=recipe_id,
        display_name=display_name,
        expected_family=str(expected_family) if expected_family is not None else None,
        geometry=geometry,
        cultures=cultures,
        stages=stages,
        init_lactose_mM=init_lactose_mM,
        init_citrate_mM=init_citrate_mM,
        init_moisture=init_moisture,
        fat_fraction=fat_fraction,
        guards=guards,
        init_nacl_mM=init_nacl_mM,
        kinetics_overrides=kinetics_overrides or None,
    )


def recipe_acidification_24h() -> RecipeSpec:
    """Validation Test #1: 24h homolactic L. lactis core acidification."""
    return RecipeSpec(
        id="acidification_24h",
        display_name="24h L. lactis Acidification & Mass Sanity",
        expected_family=None,
        geometry=GeometrySpec(half_thickness_mm=20.0, n_shells=10, surface_dz_mm=0.25),
        cultures=[
            CultureSpec("lactococcus_lactis_inf517", zone="paste", inoculum_gdw_l=0.05),
        ],
        stages=[
            StageSpec(
                name="acidification", duration_h=24.0, temp_c=30.0, rh_percent=88.0, max_dt_h=0.5
            ),
        ],
        init_lactose_mM=92.0,
        init_moisture=0.48,
        fat_fraction=0.30,
    )


def recipe_rind_succession(total_days: float = 45.0) -> RecipeSpec:
    """Validation Test #2: Two-stage rind ecological succession.

    Paste L. lactis acidifies curd to pH ~5.1 (suppressing acid-sensitive B. linens ph_min=5.75).
    Surface D. hansenii then consumes surface lactate aerobically, raising rind pH > 6.0
    and unlocking B. linens secondary growth.
    """
    return RecipeSpec(
        id="rind_succession",
        display_name="Rind Ecological Succession (L. lactis -> D. hansenii -> B. linens)",
        expected_family="washed_rind",
        geometry=GeometrySpec(half_thickness_mm=20.0, n_shells=10, surface_dz_mm=0.25),
        cultures=[
            CultureSpec("lactococcus_lactis_inf517", zone="paste", inoculum_gdw_l=0.05),
            CultureSpec("debaryomyces_hansenii_lu2021", zone="surface", inoculum_gdw_l=0.03),
            CultureSpec("brevibacterium_linens_smq1335", zone="surface", inoculum_gdw_l=0.015),
        ],
        stages=[
            StageSpec(
                name="acidification", duration_h=24.0, temp_c=30.0, rh_percent=90.0, max_dt_h=0.5
            ),
            StageSpec(
                name="brining",
                duration_h=12.0,
                temp_c=14.0,
                rh_percent=92.0,
                brine_nacl_mM=1750.0,
                max_dt_h=1.0,
            ),
            StageSpec(
                name="rind_ripening",
                duration_h=max(24.0, total_days * 24.0 - 36.0),
                temp_c=14.0,
                rh_percent=94.0,
                max_dt_h=4.0,
            ),
        ],
        init_lactose_mM=90.0,
        init_moisture=0.50,
        fat_fraction=0.27,
    )


def recipe_gouda_cheddar(total_days: float = 60.0) -> RecipeSpec:
    """Canonical Gouda/Cheddar-type semi-hard LAB + NSLAB consortium (60d)."""
    return RecipeSpec(
        id="gouda_cheddar",
        display_name="Gouda / Cheddar-Type (L. lactis + L. plantarum)",
        expected_family="gouda_cheddar",
        geometry=GeometrySpec(half_thickness_mm=30.0, n_shells=10, surface_dz_mm=0.25),
        cultures=[
            CultureSpec("lactococcus_lactis_inf517", zone="paste", inoculum_gdw_l=0.08),
            CultureSpec("lactiplantibacillus_plantarum_tango", zone="paste", inoculum_gdw_l=0.02),
        ],
        stages=[
            StageSpec(
                name="acidification", duration_h=24.0, temp_c=30.0, rh_percent=90.0, max_dt_h=0.5
            ),
            StageSpec(
                name="brining",
                duration_h=36.0,
                temp_c=12.0,
                rh_percent=85.0,
                brine_nacl_mM=3600.0,
                max_dt_h=1.0,
            ),
            StageSpec(
                name="aging",
                duration_h=max(24.0, total_days * 24.0 - 60.0),
                temp_c=12.0,
                rh_percent=85.0,
                max_dt_h=6.0,
            ),
        ],
        init_lactose_mM=92.0,
        init_moisture=0.42,
        fat_fraction=0.31,
    )


def recipe_swiss_emmental(total_days: float = 60.0) -> RecipeSpec:
    """Canonical Swiss/Emmental-type consortium with warm-room propionic fermentation (60d)."""
    return RecipeSpec(
        id="swiss_emmental",
        display_name="Swiss / Emmental-Type (L. lactis + S. thermophilus + P. freudenreichii)",
        expected_family="swiss",
        geometry=GeometrySpec(half_thickness_mm=35.0, n_shells=10, surface_dz_mm=0.25),
        cultures=[
            CultureSpec("lactococcus_lactis_inf517", zone="paste", inoculum_gdw_l=0.11),
            CultureSpec("streptococcus_thermophilus_chcc4895", zone="paste", inoculum_gdw_l=0.05),
            CultureSpec(
                "propionibacterium_freudenreichii_tango", zone="paste", inoculum_gdw_l=0.14
            ),
        ],
        stages=[
            StageSpec(
                name="acidification", duration_h=24.0, temp_c=33.0, rh_percent=90.0, max_dt_h=0.5
            ),
            StageSpec(
                name="pre_ripening_brine",
                duration_h=18.0,
                temp_c=12.0,
                rh_percent=85.0,
                brine_nacl_mM=1900.0,
                max_dt_h=1.0,
            ),
            StageSpec(
                name="cold_rest", duration_h=10.0 * 24.0, temp_c=12.0, rh_percent=85.0, max_dt_h=6.0
            ),
            StageSpec(
                name="warm_room_eyes",
                duration_h=30.0 * 24.0,
                temp_c=24.5,
                rh_percent=84.0,
                max_dt_h=6.0,
            ),
            StageSpec(
                name="cold_cellar",
                duration_h=max(24.0, total_days * 24.0 - 42.0 - 40.0 * 24.0),
                temp_c=11.0,
                rh_percent=84.0,
                max_dt_h=6.0,
            ),
        ],
        init_lactose_mM=80.0,
        init_moisture=0.44,
        fat_fraction=0.30,
    )


def recipe_blue_roquefort(total_days: float = 60.0) -> RecipeSpec:
    """Canonical Blue-type consortium (L. lactis + pierced internal P. roqueforti veins, 60d)."""
    return RecipeSpec(
        id="blue_roquefort",
        display_name="Blue-Type (L. lactis + P. roqueforti Aerated Veins)",
        expected_family="blue",
        geometry=GeometrySpec(half_thickness_mm=25.0, n_shells=10, surface_dz_mm=0.25),
        cultures=[
            CultureSpec("lactococcus_lactis_inf517", zone="paste", inoculum_gdw_l=0.05),
            CultureSpec("penicillium_roqueforti_sysbio", zone="veins", inoculum_gdw_l=0.025),
        ],
        stages=[
            StageSpec(
                name="acidification", duration_h=24.0, temp_c=28.0, rh_percent=90.0, max_dt_h=0.5
            ),
            StageSpec(
                name="salting",
                duration_h=12.0,
                temp_c=11.0,
                rh_percent=92.0,
                brine_nacl_mM=1800.0,
                max_dt_h=1.0,
            ),
            StageSpec(
                name="pierced_blue_ripening",
                duration_h=total_days * 24.0 - 36.0,
                temp_c=10.5,
                rh_percent=93.0,
                o2_vein_penetration=True,
                max_dt_h=6.0,
            ),
        ],
        init_lactose_mM=90.0,
        init_moisture=0.45,
        fat_fraction=0.31,
    )


def recipe_washed_rind(total_days: float = 60.0) -> RecipeSpec:
    """Canonical Washed-Rind smear consortium (L. lactis, D. hansenii, G. candidum, B. linens)."""
    return RecipeSpec(
        id="washed_rind",
        display_name="Washed-Rind Smear (L. lactis + D. hansenii + G. candidum + B. linens)",
        expected_family="washed_rind",
        geometry=GeometrySpec(half_thickness_mm=18.0, n_shells=10, surface_dz_mm=0.25),
        cultures=[
            CultureSpec("lactococcus_lactis_inf517", zone="paste", inoculum_gdw_l=0.05),
            CultureSpec("debaryomyces_hansenii_lu2021", zone="surface", inoculum_gdw_l=0.025),
            CultureSpec("geotrichum_candidum_lu2021", zone="surface", inoculum_gdw_l=0.015),
            CultureSpec("brevibacterium_linens_smq1335", zone="surface", inoculum_gdw_l=0.02),
        ],
        stages=[
            StageSpec(
                name="acidification", duration_h=24.0, temp_c=30.0, rh_percent=90.0, max_dt_h=0.5
            ),
            StageSpec(
                name="brine_wash",
                duration_h=12.0,
                temp_c=13.5,
                rh_percent=94.0,
                brine_nacl_mM=1300.0,
                max_dt_h=1.0,
            ),
            StageSpec(
                name="smear_ripening",
                duration_h=total_days * 24.0 - 36.0,
                temp_c=13.5,
                rh_percent=94.0,
                max_dt_h=5.0,
            ),
        ],
        init_lactose_mM=90.0,
        init_moisture=0.50,
        fat_fraction=0.27,
    )


def recipe_bloomy_camembert(total_days: float = 45.0) -> RecipeSpec:
    """Canonical Bloomy-Rind Camembert consortium (L. lactis + G. candidum + P. camemberti, 45d)."""
    return RecipeSpec(
        id="bloomy_camembert",
        display_name="Bloomy-Rind (L. lactis + G. candidum + P. camemberti)",
        expected_family="bloomy_rind",
        geometry=GeometrySpec(half_thickness_mm=16.0, n_shells=10, surface_dz_mm=0.25),
        cultures=[
            CultureSpec("lactococcus_lactis_inf517", zone="paste", inoculum_gdw_l=0.08),
            CultureSpec("geotrichum_candidum_lu2021", zone="surface", inoculum_gdw_l=0.008),
            CultureSpec("penicillium_camemberti_sysbio", zone="surface", inoculum_gdw_l=0.06),
        ],
        stages=[
            StageSpec(
                name="acidification", duration_h=24.0, temp_c=28.0, rh_percent=90.0, max_dt_h=0.5
            ),
            StageSpec(
                name="salting",
                duration_h=12.0,
                temp_c=12.0,
                rh_percent=92.0,
                brine_nacl_mM=1100.0,
                max_dt_h=1.0,
            ),
            StageSpec(
                name="bloomy_ripening",
                duration_h=total_days * 24.0 - 36.0,
                temp_c=11.5,
                rh_percent=92.0,
                max_dt_h=5.0,
            ),
        ],
        init_lactose_mM=85.0,
        init_moisture=0.52,
        fat_fraction=0.24,
    )


ALL_RECIPES = {
    "acidification_24h": recipe_acidification_24h,
    "rind_succession": recipe_rind_succession,
    "gouda_cheddar": recipe_gouda_cheddar,
    "swiss_emmental": recipe_swiss_emmental,
    "blue_roquefort": recipe_blue_roquefort,
    "washed_rind": recipe_washed_rind,
    "bloomy_camembert": recipe_bloomy_camembert,
}
