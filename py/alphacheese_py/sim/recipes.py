"""Canonical Spike 0 cheese recipe definitions for validation and benchmarking."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class GeometrySpec:
    half_thickness_mm: float = 20.0
    n_shells: int = 10
    surface_dz_mm: float = 0.25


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


@dataclass(frozen=True)
class GuardSpec:
    ph_at_24h_max: float = 5.30
    max_headspace_nh3_ppmv: float = 35.0
    min_aw: float = 0.80
    max_aw: float = 0.999


@dataclass(frozen=True)
class RecipeSpec:
    id: str
    display_name: str
    expected_family: str | None
    geometry: GeometrySpec
    cultures: list[CultureSpec]
    stages: list[StageSpec]
    init_lactose_mM: float = 38.0  # pressed curd aqueous lactose (~1.3% w/w)
    init_citrate_mM: float = 9.0
    init_moisture: float = 0.48
    fat_fraction: float = 0.30
    guards: GuardSpec = field(default_factory=GuardSpec)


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
        init_lactose_mM=34.0,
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
                brine_nacl_mM=1400.0,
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
        init_lactose_mM=34.0,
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
            CultureSpec("lactococcus_lactis_inf517", zone="paste", inoculum_gdw_l=0.05),
            CultureSpec("lactiplantibacillus_plantarum_tango", zone="paste", inoculum_gdw_l=0.02),
        ],
        stages=[
            StageSpec(
                name="acidification", duration_h=24.0, temp_c=30.0, rh_percent=85.0, max_dt_h=0.5
            ),
            StageSpec(
                name="brining",
                duration_h=12.0,
                temp_c=12.0,
                rh_percent=85.0,
                brine_nacl_mM=1200.0,
                max_dt_h=1.0,
            ),
            StageSpec(
                name="aging",
                duration_h=total_days * 24.0 - 36.0,
                temp_c=12.0,
                rh_percent=85.0,
                max_dt_h=6.0,
            ),
        ],
        init_lactose_mM=34.0,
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
            CultureSpec("lactococcus_lactis_inf517", zone="paste", inoculum_gdw_l=0.04),
            CultureSpec("streptococcus_thermophilus_chcc4895", zone="paste", inoculum_gdw_l=0.03),
            CultureSpec(
                "propionibacterium_freudenreichii_tango", zone="paste", inoculum_gdw_l=0.03
            ),
        ],
        stages=[
            StageSpec(
                name="acidification", duration_h=24.0, temp_c=34.0, rh_percent=85.0, max_dt_h=0.5
            ),
            StageSpec(
                name="pre_ripening_brine",
                duration_h=12.0,
                temp_c=12.0,
                rh_percent=85.0,
                brine_nacl_mM=800.0,
                max_dt_h=1.0,
            ),
            StageSpec(
                name="cold_rest", duration_h=10.0 * 24.0, temp_c=12.0, rh_percent=85.0, max_dt_h=6.0
            ),
            StageSpec(
                name="warm_room_eyes",
                duration_h=28.0 * 24.0,
                temp_c=23.0,
                rh_percent=84.0,
                max_dt_h=6.0,
            ),
            StageSpec(
                name="cold_cellar",
                duration_h=max(24.0, total_days * 24.0 - 36.0 - 38.0 * 24.0),
                temp_c=11.0,
                rh_percent=84.0,
                max_dt_h=6.0,
            ),
        ],
        init_lactose_mM=34.0,
        init_moisture=0.40,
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
        init_lactose_mM=34.0,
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
        init_lactose_mM=34.0,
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
            CultureSpec("lactococcus_lactis_inf517", zone="paste", inoculum_gdw_l=0.05),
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
        init_lactose_mM=34.0,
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
