"""Forward calibration benchmarks mapping open datasets (`mi_cheese`, TANGO) to dFBA simulations."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from alphacheese_py.calibrate.params import apply_params_to_kinetics
from alphacheese_py.calibrate.residual_gp import make_gp_feature_vector
from alphacheese_py.observe.schema import MeasurementPoint, ObservationRecord
from alphacheese_py.sim.engine import SOLUTE_INDEX, SimulationOutput, run_simulation
from alphacheese_py.sim.kinetics import StrainKinetics, load_strain_kinetics
from alphacheese_py.sim.recipes import (
    CultureSpec,
    GeometrySpec,
    GuardSpec,
    RecipeSpec,
    StageSpec,
)

# Physical conversion constants for aligning open datasets to simulation state variables
# ~3e9 CFU/gDW (0.33 pg dry weight per bacterial cell, standard dairy LAB/Propionibacteria)
LOG10_CFU_PER_GDW: float = 9.48
# Mature Cheddar saturated free amino acids (~35,000 mg/kg at Layer B faa_pool = 1.0)
FAA_POOL_SATURATION_MG_KG: float = 35000.0

# Calibration-eligible metrics supported by the Layer A + B forward evaluator
CALIBRATABLE_METRICS: frozenset[str] = frozenset(
    {
        "ph",
        "moisture_frac",
        "sm_pct",
        "lactate_mg_g",
        "citrate_mg_g",
        "lactose_mg_g",
        "total_faa_mg_kg",
        "biomass_log10_cfu_g",
    }
)


@dataclass(frozen=True)
class CalibrationTarget:
    """Single scalar empirical target aligned with a forward simulation output."""

    target_id: str
    observation_id: str
    benchmark_id: str
    metric: str
    time_h: float
    zone: str
    species_id: str | None
    y_obs: float
    sigma_eff: float
    unit: str
    gp_features: tuple[float, ...]


@dataclass(frozen=True)
class BenchmarkScenario:
    """Runnable forward simulation scenario paired with its extracted empirical targets."""

    benchmark_id: str
    observation_id: str
    base_recipe: RecipeSpec
    base_buffer_scale: float
    targets: tuple[CalibrationTarget, ...]


def _build_tango_lactis_recipe() -> tuple[RecipeSpec, float]:
    """INRAE TANGO L. lactis monoculture acidification & growth (79h @ 30 C, milk matrix)."""
    # Initial CFU ~2.5e6 CFU/g -> ~0.00083 gDW/L; milk buffer ~0.38x pressed curd
    rec = RecipeSpec(
        id="cal_tango_growth_lactis",
        display_name="TANGO L. lactis GrowthExp",
        expected_family="gouda_cheddar",
        geometry=GeometrySpec(half_thickness_mm=15.0, n_shells=4, surface_dz_mm=0.5),
        cultures=[
            CultureSpec("lactococcus_lactis_inf517", zone="paste", inoculum_gdw_l=0.0010),
        ],
        stages=[
            StageSpec("growth_phase", duration_h=20.0, temp_c=30.0, rh_percent=99.0, max_dt_h=0.5),
            StageSpec("late_acid", duration_h=60.0, temp_c=30.0, rh_percent=99.0, max_dt_h=2.0),
        ],
        init_lactose_mM=140.0,
        init_citrate_mM=9.0,
        init_moisture=0.88,
        fat_fraction=0.035,
        init_nacl_mM=18.0,
        guards=GuardSpec(ph_at_24h_max=5.30, min_aw=0.80, max_aw=0.999),
    )
    return rec, 0.38


def _build_tango_plantarum_recipe() -> tuple[RecipeSpec, float]:
    """INRAE TANGO L. plantarum monoculture acidification & growth (79h @ 30 C, milk matrix)."""
    rec = RecipeSpec(
        id="cal_tango_growth_plantarum",
        display_name="TANGO L. plantarum GrowthExp",
        expected_family="gouda_cheddar",
        geometry=GeometrySpec(half_thickness_mm=15.0, n_shells=4, surface_dz_mm=0.5),
        cultures=[
            CultureSpec("lactiplantibacillus_plantarum_tango", zone="paste", inoculum_gdw_l=0.0015),
        ],
        stages=[
            StageSpec("growth_phase", duration_h=20.0, temp_c=30.0, rh_percent=99.0, max_dt_h=0.5),
            StageSpec("late_acid", duration_h=60.0, temp_c=30.0, rh_percent=99.0, max_dt_h=2.0),
        ],
        init_lactose_mM=140.0,
        init_citrate_mM=9.0,
        init_moisture=0.88,
        fat_fraction=0.035,
        init_nacl_mM=18.0,
        guards=GuardSpec(ph_at_24h_max=5.30, min_aw=0.80, max_aw=0.999),
    )
    return rec, 0.38


def _build_tango_community_recipe() -> tuple[RecipeSpec, float]:
    """INRAE TANGO 3-species Swiss-style experimental cheese (49d = 1176h)."""
    # Initial inocula from community_data_tango.tsv:
    # lactis 10^5.7 -> ~0.00017 gDW/L; plantarum 10^5.2 -> ~0.000053; freud 10^6.1 @19.5h -> 0.00042
    rec = RecipeSpec(
        id="cal_tango_community_swiss",
        display_name="TANGO 3-Species Swiss Community (49d)",
        expected_family="swiss",
        geometry=GeometrySpec(
            half_thickness_mm=20.0, n_shells=4, surface_dz_mm=0.5, shape="plug_1d"
        ),
        cultures=[
            CultureSpec("lactococcus_lactis_inf517", zone="paste", inoculum_gdw_l=0.0003),
            CultureSpec("lactiplantibacillus_plantarum_tango", zone="paste", inoculum_gdw_l=0.0001),
            CultureSpec(
                "propionibacterium_freudenreichii_tango", zone="paste", inoculum_gdw_l=0.0004
            ),
        ],
        stages=[
            StageSpec("acid_moul", duration_h=40.0, temp_c=30.0, rh_percent=92.0, max_dt_h=1.0),
            StageSpec(
                "brine_demoul",
                duration_h=10.0,
                temp_c=14.0,
                rh_percent=92.0,
                brine_nacl_mM=750.0,
                max_dt_h=2.0,
            ),
            StageSpec("warm_room", duration_h=622.0, temp_c=22.0, rh_percent=90.0, max_dt_h=12.0),
            StageSpec("cellar", duration_h=504.0, temp_c=12.0, rh_percent=90.0, max_dt_h=12.0),
        ],
        init_lactose_mM=74.0,
        init_citrate_mM=9.0,
        init_moisture=0.47,
        fat_fraction=0.29,
        init_nacl_mM=30.0,
        guards=GuardSpec(ph_at_24h_max=5.30, min_aw=0.80, max_aw=0.999),
    )
    return rec, 1.0


def _build_mi_cheese_recipe(obs: ObservationRecord) -> tuple[RecipeSpec, float]:
    """Melkonian et al. (2023) mi_cheese Tier 1 Cheddar knockout (12 months = 8760h)."""
    cult_name = obs.observation_id.removeprefix("mi_cheese_cheddar_")
    init_m = obs.protocol.init_moisture or 0.364
    init_f = obs.protocol.init_fat or 0.330
    init_sm = obs.protocol.init_sm_pct or 5.10
    # Real Cheddar: cheddaring/acidification occurs unsalted first (Hours 0-24),
    # then dry-salted milled curds (~12mm slab scale) rapidly equilibrate to ~5.1% S/M.
    target_nacl_mM = init_sm * 10000.0 / 58.44
    salting_brine_mM = min(5200.0, target_nacl_mM * 3.8)

    cultures = [
        CultureSpec("lactococcus_lactis_chcc10675", zone="paste", inoculum_gdw_l=0.06),
    ]
    if cult_name != "All-ST":
        cultures.append(
            CultureSpec("streptococcus_thermophilus_chcc4895", zone="paste", inoculum_gdw_l=0.04)
        )
    if cult_name != "All-LB":
        cultures.append(
            CultureSpec("lactiplantibacillus_plantarum_tango", zone="paste", inoculum_gdw_l=0.005)
        )

    rec = RecipeSpec(
        id=f"cal_{obs.observation_id}",
        display_name=f"mi_cheese Cheddar ({cult_name})",
        expected_family="gouda_cheddar",
        geometry=GeometrySpec(half_thickness_mm=14.0, n_shells=4, surface_dz_mm=0.5),
        cultures=cultures,
        stages=[
            StageSpec("acidification", duration_h=24.0, temp_c=32.0, rh_percent=95.0, max_dt_h=0.5),
            StageSpec(
                "dry_salting",
                duration_h=22.0,
                temp_c=14.0,
                rh_percent=94.0,
                brine_nacl_mM=salting_brine_mM,
                max_dt_h=1.0,
            ),
            StageSpec(
                "early_aging_2wk",
                duration_h=290.0,
                temp_c=9.0,
                rh_percent=94.0,
                max_dt_h=12.0,
            ),
            StageSpec(
                "long_aging_12mo",
                duration_h=8430.0,
                temp_c=9.0,
                rh_percent=94.0,
                max_dt_h=48.0,
            ),
        ],
        init_lactose_mM=96.0,
        init_citrate_mM=28.0,  # ~1.9 mg/g citric acid in 36.4% moisture Cheddar
        init_moisture=init_m,
        fat_fraction=init_f,
        init_nacl_mM=20.0,
        guards=GuardSpec(ph_at_24h_max=5.30, min_aw=0.80, max_aw=0.999),
    )
    return rec, 1.0


def build_benchmark_scenarios(
    records: list[ObservationRecord],
) -> list[BenchmarkScenario]:
    """Build runnable forward calibration benchmarks from loaded observation records."""
    scenarios: list[BenchmarkScenario] = []

    for rec in records:
        oid = rec.observation_id
        if oid == "tango_growth_lactis":
            recipe, b_scale = _build_tango_lactis_recipe()
            # Subsample informative pH + CFU trajectory points (skip t=0 initial anchor)
            selected = _select_tango_growth_points(rec, min_time_h=3.0)
        elif oid == "tango_growth_plantarum":
            recipe, b_scale = _build_tango_plantarum_recipe()
            selected = _select_tango_growth_points(rec, min_time_h=5.0)
        elif oid == "tango_community_swiss":
            recipe, b_scale = _build_tango_community_recipe()
            selected = [
                m
                for m in rec.measurements
                if m.metric == "biomass_log10_cfu_g" and m.time_h >= 40.0
            ]
        elif oid in (
            "mi_cheese_cheddar_All",
            "mi_cheese_cheddar_All-ST",
            "mi_cheese_cheddar_All-LB",
        ):
            recipe, b_scale = _build_mi_cheese_recipe(rec)
            selected = _select_mi_cheese_points(rec)
        else:
            continue

        if not selected:
            continue

        temp_c = rec.protocol.ripening_temp_c or 14.0
        init_m = rec.protocol.init_moisture or recipe.init_moisture
        init_sm = rec.protocol.init_sm_pct or (recipe.init_nacl_mM * 58.44 / 10000.0)

        targets: list[CalibrationTarget] = []
        for idx, mp in enumerate(selected):
            # Inflate sigma modestly for biological / model-discrepancy balance
            sig = _calibration_sigma(mp)
            feat = make_gp_feature_vector(
                time_h=mp.time_h,
                temp_c=temp_c,
                init_moisture=init_m,
                init_sm_pct=init_sm,
            )
            tid = f"{oid}:{mp.metric}:{mp.species_id or 'bulk'}:{int(mp.time_h)}h:{idx}"
            targets.append(
                CalibrationTarget(
                    target_id=tid,
                    observation_id=oid,
                    benchmark_id=recipe.id,
                    metric=mp.metric,
                    time_h=mp.time_h,
                    zone=mp.zone,
                    species_id=mp.species_id,
                    y_obs=mp.value,
                    sigma_eff=sig,
                    unit=mp.unit,
                    gp_features=tuple(float(v) for v in feat),
                )
            )

        scenarios.append(
            BenchmarkScenario(
                benchmark_id=recipe.id,
                observation_id=oid,
                base_recipe=recipe,
                base_buffer_scale=b_scale,
                targets=tuple(targets),
            )
        )

    return scenarios


def _select_tango_growth_points(
    rec: ObservationRecord,
    *,
    min_time_h: float,
) -> list[MeasurementPoint]:
    # Pick evenly spaced informative timestamps to avoid over-weighting dense early hours
    ph_pts = sorted(
        (m for m in rec.measurements if m.metric == "ph" and m.time_h >= min_time_h),
        key=lambda m: m.time_h,
    )
    chosen_ph: list[MeasurementPoint] = []
    if len(ph_pts) > 6:
        n_ph = len(ph_pts)
        idxs = sorted({0, n_ph // 4, n_ph // 2, (3 * n_ph) // 4, n_ph - 2, n_ph - 1})
        chosen_ph = [ph_pts[i] for i in idxs]
    else:
        chosen_ph = ph_pts

    cfu_pts = sorted(
        (
            m
            for m in rec.measurements
            if m.metric == "biomass_log10_cfu_g" and m.time_h >= min_time_h
        ),
        key=lambda m: m.time_h,
    )
    if len(cfu_pts) > 4:
        idxs = sorted({0, len(cfu_pts) // 2, len(cfu_pts) - 1})
        chosen_cfu = [cfu_pts[i] for i in idxs]
    else:
        chosen_cfu = cfu_pts

    return chosen_ph + chosen_cfu


def _select_mi_cheese_points(rec: ObservationRecord) -> list[MeasurementPoint]:
    allowed_species = {
        "lactococcus_lactis_chcc10675",
        "streptococcus_thermophilus_chcc4895",
    }
    out: list[MeasurementPoint] = []
    for mp in rec.measurements:
        if mp.metric not in CALIBRATABLE_METRICS:
            continue
        if mp.metric == "biomass_log10_cfu_g" and mp.species_id not in allowed_species:
            continue
        # For All-ST, skip thermophilic CFU=0 (absent by knockout)
        if (
            rec.observation_id == "mi_cheese_cheddar_All-ST"
            and mp.species_id == "streptococcus_thermophilus_chcc4895"
        ):
            continue
        out.append(mp)
    return out


def _calibration_sigma(mp: MeasurementPoint) -> float:
    """Observation + structural discrepancy floor preventing single metrics from dominating."""
    floors = {
        "ph": 0.08,
        "moisture_frac": 0.02,
        "sm_pct": 0.30,
        "lactate_mg_g": 1.20,
        "citrate_mg_g": 0.35,
        "lactose_mg_g": 0.80,
        "total_faa_mg_kg": 2800.0,
        "biomass_log10_cfu_g": 0.45,
    }
    return float(max(mp.effective_sigma, floors.get(mp.metric, 0.1)))


def extract_predicted_value(
    sim: SimulationOutput,
    target: CalibrationTarget,
) -> float:
    """Extract the simulated quantity corresponding to `target` via linear interpolation in time."""
    t_arr = np.asarray(sim.t_h, dtype=np.float64)
    vol_w = np.asarray(sim.grid.volume_weights, dtype=np.float64)

    def _interp_1d(series: np.ndarray) -> float:
        return float(np.interp(target.time_h, t_arr, series))

    def _zone_weights() -> np.ndarray:
        z_mm = np.asarray(sim.grid.z_mm, dtype=np.float64)
        if target.zone in ("surface", "rind_0_2mm"):
            mask = z_mm <= 2.0
            mask[0] = True
            w = vol_w * mask
            return w / max(float(w.sum()), 1e-12)
        if target.zone == "core":
            w = np.zeros_like(vol_w)
            w[-1] = 1.0
            return w
        return vol_w

    zw = _zone_weights()
    m = target.metric

    if m == "ph":
        series = sim.ph @ zw
        return _interp_1d(series)

    if m == "moisture_frac":
        series = sim.moisture @ zw
        return _interp_1d(series)

    if m == "sm_pct":
        nacl = sim.solutes[:, :, SOLUTE_INDEX["nacl"]] @ zw
        return _interp_1d(nacl * 58.44 / 10000.0)

    if m == "lactate_mg_g":
        lac_mM = sim.solutes[:, :, SOLUTE_INDEX["lactate"]]
        # mg/g cheese = mM_aq * MW(90.08) * moisture_frac / 1000
        series = (lac_mM * 90.08 * sim.moisture / 1000.0) @ zw
        return _interp_1d(series)

    if m == "citrate_mg_g":
        cit_mM = sim.solutes[:, :, SOLUTE_INDEX["citrate"]]
        series = (cit_mM * 192.12 * sim.moisture / 1000.0) @ zw
        return _interp_1d(series)

    if m == "lactose_mg_g":
        lcts_mM = sim.solutes[:, :, SOLUTE_INDEX["lactose"]]
        series = (lcts_mM * 342.30 * sim.moisture / 1000.0) @ zw
        return _interp_1d(series)

    if m == "total_faa_mg_kg":
        if sim.faa_pool is None:
            return 0.0
        series = (sim.faa_pool @ zw) * FAA_POOL_SATURATION_MG_KG
        return _interp_1d(series)

    if m == "biomass_log10_cfu_g":
        if target.species_id is None or target.species_id not in sim.strain_ids:
            return 0.0
        s_idx = sim.strain_ids.index(target.species_id)
        bio_gdw_l = sim.biomass[:, :, s_idx] @ zw
        x_val = max(_interp_1d(bio_gdw_l), 1e-8)
        return float(math.log10(x_val) + LOG10_CFU_PER_GDW)

    raise ValueError(f"Unsupported calibration target metric: {m}")


def evaluate_benchmarks_for_params(
    params: dict[str, float],
    scenarios: list[BenchmarkScenario],
    *,
    base_kinetics: dict[str, StrainKinetics] | None = None,
) -> np.ndarray:
    """Run all benchmark scenarios for `params` and return concatenated prediction vector."""
    base = base_kinetics if base_kinetics is not None else load_strain_kinetics()
    kin_overrides, buf_mult = apply_params_to_kinetics(params, base_kinetics=base)

    preds: list[float] = []
    for sc in scenarios:
        recipe = replace(
            sc.base_recipe,
            kinetics_overrides=kin_overrides,
            buffer_capacity_scale=sc.base_buffer_scale * buf_mult,
        )
        sim = run_simulation(recipe, warm_start=True)
        for tgt in sc.targets:
            preds.append(extract_predicted_value(sim, tgt))

    return np.asarray(preds, dtype=np.float64)
