"""1D spatial dFBA + Layer B aroma + physicochemical ripening simulation engine (Spike 0)."""

from __future__ import annotations

import hashlib
import json
import math
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from alphacheese_py.ingest.downloader import load_allowlist
from alphacheese_py.ingest.gem_compiler import compile_strain
from alphacheese_py.paths import registry_dir
from alphacheese_py.sim.aroma_kinetics import (
    INIT_CASEIN_N_MM,
    enzyme_thermal_activity,
    init_layer_b_state,
    merge_layer_a_into_bulk_vocs,
    step_layer_b,
)
from alphacheese_py.sim.grid import (
    StretchedGrid1D,
    crank_nicolson_step,
    diffusivity_at_temp,
    make_stretched_grid,
)
from alphacheese_py.sim.kinetics import (
    StrainKinetics,
    environmental_activity,
    load_strain_kinetics,
    rosso_aw,
    rosso_cardinal,
    thermal_death_rate_per_h,
)
from alphacheese_py.sim.lp_solver import PersistentHighsSolver, load_compiled_gem
from alphacheese_py.sim.partitioning import (
    ammonia_pka,
    compute_nh3_headspace_ppmv,
    load_odorant_specs,
)
from alphacheese_py.sim.ph_buffer import (
    CaseinBufferParams,
    aw_from_moisture_and_nacl,
    equilibrium_surface_moisture,
    scaled_buffer_params,
    solve_ph_profile,
)
from alphacheese_py.sim.recipes import (
    RecipeSpec,
    eval_stage_conditions,
    recipe_from_manifest,
    stage_curve_breakpoints,
)

SOLUTE_ORDER: list[str] = [
    "lactose",
    "lactate",
    "o2",
    "co2",
    "nh4",
    "propionate",
    "acetate",
    "citrate",
    "nacl",
]
SOLUTE_INDEX: dict[str, int] = {k: i for i, k in enumerate(SOLUTE_ORDER)}
NON_GAS_SOLUTE_INDICES: tuple[int, ...] = tuple(
    i for i, k in enumerate(SOLUTE_ORDER) if k not in ("o2", "co2")
)

# Active-slice pruning biomass threshold [gDW/L]
ACTIVE_BIOMASS_EPS = 1e-5
# Biomass carrying capacities [gDW/L]: per-species niche limit + total biofilm ceiling
MAX_SPECIES_BIOMASS_GDW_L = 6.5
MAX_SHELL_BIOMASS_GDW_L = 20.0
# Calibrated surface moisture mass-transfer coefficient [m/s] (~10-15% wheel moisture loss / 60d)
MOISTURE_SURFACE_K_M_S = 2.8e-9
# Calibrated fungal casein deamination coefficient [h^-1 / (gDW/L)]
FUNGAL_DEAM_COEFF = 0.0038


def _pathogen_mu_shell(
    temp_c: float,
    ph_z: float,
    aw_z: float,
    nacl_z_mM: float,
    lac_z: float,
    ac_z: float,
    prop_z: float,
    x_tot_z: float,
    *,
    t_min: float,
    t_opt: float,
    t_max: float,
    ph_min: float,
    ph_opt: float,
    ph_max: float,
    aw_min: float,
    aw_opt: float,
    mu_max: float,
    mic_hlac: float,
    mic_hac: float,
    mic_hprop: float | None,
    sm_max_pct: float,
) -> float:
    """Interactive Mejlholm & Dalgaard (psi) + Jameson competitive exclusion growth rate [h^-1]."""
    g_t = rosso_cardinal(temp_c, t_min, t_opt, t_max)
    if g_t <= 0.0:
        return 0.0
    g_ph = rosso_cardinal(ph_z, ph_min, ph_opt, ph_max)
    if g_ph <= 0.0:
        return 0.0
    g_aw = rosso_aw(aw_z, aw_min, aw_opt)
    if g_aw <= 0.0:
        return 0.0

    sm_pct = max(0.0, nacl_z_mM) * 58.44e-3 / 10.0
    g_sm = max(0.0, 1.0 - sm_pct / sm_max_pct)
    if g_sm <= 0.0:
        return 0.0

    hlac = lac_z / (1.0 + 10.0 ** (ph_z - 3.86)) if lac_z > 0.0 else 0.0
    hac = ac_z / (1.0 + 10.0 ** (ph_z - 4.76)) if ac_z > 0.0 else 0.0
    hprop = prop_z / (1.0 + 10.0 ** (ph_z - 4.87)) if prop_z > 0.0 else 0.0
    acid_ratio = (
        hlac / mic_hlac + hac / mic_hac + (hprop / mic_hprop if mic_hprop is not None else 0.0)
    )
    g_acid = max(0.0, 1.0 - acid_ratio)
    if g_acid <= 0.0:
        return 0.0

    gammas = (g_t, g_ph, g_aw, g_sm, g_acid)
    phis = [1.0 - math.sqrt(g) for g in gammas]
    prod_one_minus_phi = 1.0
    for phi in phis:
        prod_one_minus_phi *= 1.0 - phi
    if prod_one_minus_phi <= 1e-12:
        return 0.0
    psi = sum(phi * (1.0 - phi) for phi in phis) / (2.0 * prod_one_minus_phi)
    if psi >= 1.0:
        return 0.0
    xi = 1.0 if psi <= 0.5 else 2.0 * (1.0 - psi)

    # Jameson competitive exclusion (breaks down above 24 C -> 0 protection at >= 26 C)
    x_crit = 3.0
    if temp_c <= 24.0:
        t_protect = 1.0
    elif temp_c >= 26.0:
        t_protect = 0.0
    else:
        t_protect = (26.0 - temp_c) / 2.0
    gamma_jameson = max(0.0, 1.0 - (x_tot_z / x_crit) * t_protect)

    return float(mu_max * g_t * g_ph * g_aw * g_acid * g_sm * xi * gamma_jameson)


def load_solutes_registry(path: Path | None = None) -> dict:
    p = path or (registry_dir() / "solutes.toml")
    with p.open("rb") as f:
        return tomllib.load(f)["solutes"]


@dataclass
class SimulationOutput:
    recipe: RecipeSpec
    grid: StretchedGrid1D
    strain_ids: list[str]
    solute_ids: list[str]
    t_h: np.ndarray  # shape (Nt,)
    biomass: np.ndarray  # shape (Nt, Nz, Ns)
    solutes: np.ndarray  # shape (Nt, Nz, Nm)
    ph: np.ndarray  # shape (Nt, Nz)
    aw: np.ndarray  # shape (Nt, Nz)
    moisture: np.ndarray  # shape (Nt, Nz)
    nh3_headspace_ppmv: np.ndarray  # shape (Nt,)
    bulk_vocs_ug_kg: dict[str, float]
    voc_final_ug_kg: np.ndarray  # shape (Nz, N_voc)
    voc_ids: list[str]
    final_bulk_ph: float
    final_surface_ph: float
    final_core_ph: float
    guards: dict
    stats: dict
    faa_pool: np.ndarray | None = None  # shape (Nt, Nz)


def run_simulation(
    recipe: RecipeSpec,
    warm_start: bool = True,
    max_steps: int = 20000,
    cold_presolve: str = "on",
    buffer_params: CaseinBufferParams | None = None,
) -> SimulationOutput:
    """Execute full 1D spatial dFBA + Layer B aroma simulation for `recipe`."""
    t_wall_start = time.perf_counter()

    # 1. Food-safety allowlist & mandatory guard verification (fail-closed)
    if not recipe.guards.require_allowlist:
        raise PermissionError("require_allowlist guard cannot be disabled!")
    if not recipe.guards.require_no_negative_mass:
        raise ValueError("require_no_negative_mass guard cannot be disabled!")
    if recipe.guards.ph_at_24h_max > 5.30 or recipe.guards.ph_at_24h_max <= 3.0:
        raise ValueError(
            f"Guard ph_at_24h_max={recipe.guards.ph_at_24h_max} "
            "violates mandatory safety range (3.0, 5.30]."
        )
    if (
        recipe.guards.max_headspace_nh3_ppmv > 35.0
        or recipe.guards.max_headspace_nh3_ppmv <= 0.0
    ):
        raise ValueError(
            f"Guard max_headspace_nh3_ppmv={recipe.guards.max_headspace_nh3_ppmv} "
            "violates mandatory safety range (0.0, 35.0]."
        )
    if (
        recipe.guards.min_aw < 0.75
        or recipe.guards.max_aw > 0.999
        or recipe.guards.min_aw >= recipe.guards.max_aw
    ):
        raise ValueError(
            f"Guard aw bounds [{recipe.guards.min_aw}, {recipe.guards.max_aw}] invalid."
        )
    if not (0.10 <= recipe.init_moisture <= 0.95):
        raise ValueError(
            f"Invalid init_moisture={recipe.init_moisture}; must be within [0.10, 0.95]."
        )
    if not recipe.cultures:
        raise ValueError("RecipeSpec.cultures must contain at least one culture")

    allowlist = load_allowlist()
    allowed_strains = allowlist["strains"]
    for cult in recipe.cultures:
        if cult.strain_id not in allowed_strains:
            raise PermissionError(
                f"Culture '{cult.strain_id}' is NOT in registry/gras_allowlist.toml!"
            )
        scfg = allowed_strains[cult.strain_id]
        if not scfg.get("hdca_absent", False) or not scfg.get("tyrdc_absent", False):
            raise PermissionError(
                f"Culture '{cult.strain_id}' fails biogenic-amine (hdcA/tyrDC) absence requirement!"
            )
        if scfg.get("safety_tier") == "FILAMENTOUS_FUNGI_STRAIN_CURATED" and not scfg.get(
            "mycotoxin_curated_domesticated", False
        ):
            raise PermissionError(
                f"Culture '{cult.strain_id}' fails mycotoxin-curated "
                "domesticated strain requirement!"
            )

    solute_cfg = load_solutes_registry()
    odorant_specs = load_odorant_specs()

    # 2. Load compiled GEMs and initialize persistent HiGHS solvers
    grid = make_stretched_grid(
        half_thickness_mm=recipe.geometry.half_thickness_mm,
        n_shells=recipe.geometry.n_shells,
        surface_dz_mm=recipe.geometry.surface_dz_mm,
        shape=recipe.geometry.shape,
        diameter_mm=recipe.geometry.diameter_mm,
        height_mm=recipe.geometry.height_mm,
        length_mm=recipe.geometry.length_mm,
        width_mm=recipe.geometry.width_mm,
        base_mm=recipe.geometry.base_mm,
        top_mm=recipe.geometry.top_mm,
    )
    nz = grid.n_shells
    ns = len(recipe.cultures)
    nm = len(SOLUTE_ORDER)

    strain_ids = [c.strain_id for c in recipe.cultures]
    overrides = recipe.kinetics_overrides or {}
    kinetics_map: dict[str, StrainKinetics] | None = None
    kinetics_list: list[StrainKinetics] = []
    for sid in strain_ids:
        if sid in overrides:
            kinetics_list.append(overrides[sid])
        else:
            if kinetics_map is None:
                kinetics_map = load_strain_kinetics()
            kinetics_list.append(kinetics_map[sid])

    # One persistent warm-started HiGHS solver per (species, shell) for active shells
    # (gives tightest simplex basis continuity since each shell has its own local regime)
    gems = []
    for sid in strain_ids:
        compile_strain(sid, force=False)
        gems.append(load_compiled_gem(sid))

    solvers: dict[tuple[int, int], PersistentHighsSolver] = {}

    # 3. Initialize state arrays
    biomass = np.zeros((nz, ns), dtype=np.float64)
    for s_idx, cult in enumerate(recipe.cultures):
        if cult.zone == "paste":
            biomass[:, s_idx] = cult.inoculum_gdw_l
        elif cult.zone == "surface":
            # Inoculate fine surface rind shells (z < ~1.0 mm, at least shell 0..1)
            rind_mask = grid.z_mm <= 1.0
            rind_mask[0] = True
            if nz > 1:
                rind_mask[1] = True
            biomass[rind_mask, s_idx] = cult.inoculum_gdw_l
        elif cult.zone == "veins":
            # Blue-cheese needle-pierced internal channels spanning shells 1..nz-2
            if nz > 2:
                biomass[1:-1, s_idx] = cult.inoculum_gdw_l
            else:
                biomass[:, s_idx] = cult.inoculum_gdw_l
        else:
            raise ValueError(f"Unknown culture zone: {cult.zone}")

    solutes = np.zeros((nz, nm), dtype=np.float64)
    for m_idx, m_key in enumerate(SOLUTE_ORDER):
        solutes[:, m_idx] = float(solute_cfg[m_key]["default_init_mM"])
    solutes[:, SOLUTE_INDEX["lactose"]] = recipe.init_lactose_mM
    solutes[:, SOLUTE_INDEX["citrate"]] = recipe.init_citrate_mM
    solutes[:, SOLUTE_INDEX["nacl"]] = recipe.init_nacl_mM

    buf_params = (
        buffer_params
        if buffer_params is not None
        else scaled_buffer_params(recipe.buffer_capacity_scale)
    )
    moisture = np.full(nz, recipe.init_moisture, dtype=np.float64)
    first_temp, _, _ = eval_stage_conditions(recipe.stages[0], 0.0)
    ph = solve_ph_profile(
        lactate_mM=solutes[:, SOLUTE_INDEX["lactate"]],
        nh4_mM=solutes[:, SOLUTE_INDEX["nh4"]],
        acetate_mM=solutes[:, SOLUTE_INDEX["acetate"]],
        propionate_mM=solutes[:, SOLUTE_INDEX["propionate"]],
        citrate_mM=solutes[:, SOLUTE_INDEX["citrate"]],
        temp_c=first_temp,
        buf=buf_params,
    )
    aw = aw_from_moisture_and_nacl(moisture, solutes[:, SOLUTE_INDEX["nacl"]])
    layer_b = init_layer_b_state(
        nz, ns, odorant_specs, fat_fraction=recipe.fat_fraction
    )
    voc_id_to_idx = {vid: idx for idx, vid in enumerate(layer_b.voc_ids)}
    is_fungal_species = np.array(
        [g.meta["kingdom"] in ("fungi_yeast", "fungi_filamentous") for g in gems],
        dtype=bool,
    )
    prot_rates_arr = np.array([k.proteolysis_rate for k in kinetics_list], dtype=np.float64)

    # Recording buffers
    rec_t: list[float] = [0.0]
    rec_bio: list[np.ndarray] = [biomass.copy()]
    rec_sol: list[np.ndarray] = [solutes.copy()]
    rec_ph: list[np.ndarray] = [ph.copy()]
    rec_aw: list[np.ndarray] = [aw.copy()]
    rec_moist: list[np.ndarray] = [moisture.copy()]
    rec_faa: list[np.ndarray] = [layer_b.faa_pool.copy()]
    rec_nh3: list[float] = [
        compute_nh3_headspace_ppmv(
            float(solutes[0, SOLUTE_INDEX["nh4"]]),
            float(ph[0]),
            max(first_temp, 20.0),
            odorant_specs,
        )
    ]

    t_cur = 0.0
    total_steps = 0
    pruned_lp_skips = 0
    infeasible_lps = 0
    min_mass_seen = float(min(biomass.min(), solutes.min()))
    ph_at_24h_core: float | None = None
    ph_at_24h_surface: float | None = None
    ph_at_24h_max: float | None = None
    path_log10_lm = np.zeros(nz, dtype=np.float64)
    path_log10_sa = np.zeros(nz, dtype=np.float64)

    # 4. Stage-by-stage adaptive time integration
    total_scheduled_hours = float(sum(st.duration_h for st in recipe.stages))
    truncated = False
    for stage in recipe.stages:
        if total_steps >= max_steps:
            truncated = True
            break
        stage_start = t_cur
        stage_end = stage_start + stage.duration_h
        breakpoints = stage_curve_breakpoints(stage)
        dt_h = min(0.25, stage.max_dt_h, stage.duration_h)

        while t_cur < stage_end - 1e-9:
            if total_steps >= max_steps:
                truncated = True
                break
            tau_cur = t_cur - stage_start
            step_dt_h = min(dt_h, stage_end - t_cur)
            for bp in breakpoints:
                if tau_cur + 1e-9 < bp < tau_cur + step_dt_h:
                    step_dt_h = bp - tau_cur
                    break
            tau_mid = tau_cur + 0.5 * step_dt_h
            temp_c, rh_percent, brine_nacl_mM = eval_stage_conditions(stage, tau_mid)
            dt_s = step_dt_h * 3600.0

            # Environmental cardinal activity matrix gamma_env[z, s]
            gamma_env = np.zeros((nz, ns), dtype=np.float64)
            for z in range(nz):
                for s in range(ns):
                    if biomass[z, s] > ACTIVE_BIOMASS_EPS:
                        gamma_env[z, s] = environmental_activity(
                            kinetics_list[s], temp_c, float(ph[z]), float(aw[z])
                        )

            mu_mat = np.zeros((nz, ns), dtype=np.float64)
            # Separate production P and uptake demand U [mM/h] for semi-implicit update
            sol_prod = np.zeros((nz, nm), dtype=np.float64)
            sol_upt = np.zeros((nz, nm), dtype=np.float64)
            layer_a_voc_prod = np.zeros((nz, len(layer_b.voc_ids)), dtype=np.float64)

            o2_c_eq = float(solute_cfg["o2"]["c_eq_air_mM"])
            o2_k_mt_m_s = float(solute_cfg["o2"]["k_mass_transfer_m_s"])
            k_vein_h = (
                0.85  # [h^-1] needle-pierced internal channel O2 replenishment for Blue cheese
            )

            for z in range(nz):
                # Physical crowding factor approaching total biofilm ceiling
                shell_bio_tot = float(biomass[z, :].sum())
                crowd_tot = max(0.0, 1.0 - shell_bio_tot / MAX_SHELL_BIOMASS_GDW_L)

                # Precompute per-solute Monod kinetic demands across active species in shell z
                kin_v = np.zeros((ns, nm), dtype=np.float64)
                for s in range(ns):
                    x_zs = float(biomass[z, s])
                    g_zs = float(gamma_env[z, s])
                    if x_zs <= ACTIVE_BIOMASS_EPS or g_zs <= 1e-4:
                        continue
                    gem = gems[s]
                    kin = kinetics_list[s]
                    for sol_key in gem.dynamic_exchanges:
                        m_idx = SOLUTE_INDEX[sol_key]
                        c_zm = float(solutes[z, m_idx])
                        # For fast-replenished boundary O2, evaluate Monod on effective O2
                        c_eff = c_zm
                        if sol_key == "o2" and (z == 0 or stage.o2_vein_penetration):
                            c_eff = max(c_zm, 0.5 * o2_c_eq)
                        v_max = kin.v_max.get(sol_key, 0.0)
                        ks = kin.ks.get(sol_key, 1.0)
                        if v_max > 0.0 and c_eff > 0.0:
                            kin_v[s, m_idx] = g_zs * v_max * (c_eff / (ks + c_eff))

                # Demand-weighted fair-share scaling per solute [mM/h]
                tot_demand = biomass[z, :] @ kin_v  # shape (Nm,) [mM/h]
                avail_rate = solutes[z, :] / step_dt_h  # shape (Nm,) [mM/h]
                # Add continuous external gas supply rate for O2 in aerated surface/vein shells
                o2_idx = SOLUTE_INDEX["o2"]
                if z == 0:
                    avail_rate[o2_idx] += (o2_k_mt_m_s * 3600.0 / float(grid.dz_m[0])) * o2_c_eq
                elif z == 1:
                    # Short-range surface O2 penetration into sub-surface 0.5 mm biofilm
                    d_o2 = diffusivity_at_temp(float(solute_cfg["o2"]["d_eff_20c_m2_s"]), temp_c)
                    dist_01 = 0.5 * float(grid.dz_m[0] + grid.dz_m[1])
                    avail_rate[o2_idx] += (d_o2 * 3600.0 / (dist_01 * float(grid.dz_m[1]))) * float(
                        solutes[0, o2_idx]
                    )
                if stage.o2_vein_penetration:
                    avail_rate[o2_idx] += k_vein_h * o2_c_eq

                fair_scale = np.where(
                    tot_demand > avail_rate,
                    avail_rate / np.maximum(tot_demand, 1e-12),
                    1.0,
                )

                for s in range(ns):
                    x_zs = float(biomass[z, s])
                    g_zs = float(gamma_env[z, s])

                    if x_zs <= ACTIVE_BIOMASS_EPS or g_zs <= 1e-4:
                        pruned_lp_skips += 1
                        continue

                    gem = gems[s]
                    role = gem.meta["role"]

                    # Build Monod + demand-weighted fair-share uptake caps
                    uptake_caps: dict[str, float] = {}
                    for sol_key in gem.dynamic_exchanges:
                        m_idx = SOLUTE_INDEX[sol_key]
                        uptake_caps[sol_key] = float(kin_v[s, m_idx] * fair_scale[m_idx])

                    # Couple background amino-acid uptake to primary energy substrate and finite
                    # casein nitrogen pool so LAB/Swiss enter stationary phase on substrate
                    # depletion and smear cultures cannot pump unbounded NH4+ into the core.
                    c_lcts = float(solutes[z, SOLUTE_INDEX["lactose"]])
                    c_lac = float(solutes[z, SOLUTE_INDEX["lactate"]])
                    c_ppa = float(solutes[z, SOLUTE_INDEX["propionate"]])
                    c_nh4 = float(solutes[z, SOLUTE_INDEX["nh4"]])
                    casein_frac = float(layer_b.casein_n_mM[z]) / INIT_CASEIN_N_MM
                    if role in ("mesophilic_starter", "thermophilic_starter"):
                        aa_scale = (c_lcts / (0.5 + c_lcts)) * casein_frac
                    elif role == "nslab_adjunct":
                        aa_scale = (0.04 + 0.96 * (c_lcts / (0.5 + c_lcts))) * casein_frac
                    elif role == "swiss_eye_adjunct":
                        # Propionic product inhibition keeps Emmental propionate ~75-110 mM
                        ppa_inhib = 1.0 / (1.0 + (c_ppa / 100.0) ** 2)
                        aa_scale = (c_lac / (2.0 + c_lac)) * ppa_inhib * casein_frac
                        if "lactate" in uptake_caps:
                            uptake_caps["lactate"] *= ppa_inhib
                    elif "smear" in role or "rind" in role:
                        # Proteolytic peptide supply bounded by finite casein N & NH4 feedback
                        nh4_feedback = 1.0 / (1.0 + (c_nh4 / 75.0) ** 2)
                        aa_scale = (
                            (0.25 + 0.75 * float(layer_b.faa_pool[z])) * nh4_feedback * casein_frac
                        )
                    else:
                        aa_scale = casein_frac

                    # Skip LP entirely if starter has no carbon and no background AA flux
                    if role in ("mesophilic_starter", "thermophilic_starter") and c_lcts < 1e-4:
                        pruned_lp_skips += 1
                        continue

                    # Retrieve or lazily instantiate persistent HiGHS solver for (z, s)
                    key = (z, s)
                    solver = solvers.get(key)
                    if solver is None:
                        solver = PersistentHighsSolver(
                            gem, warm_start=warm_start, cold_presolve=cold_presolve
                        )
                        solvers[key] = solver

                    # Weak-acid uncoupling maintenance (H+-ATPase proton extrusion against
                    # undissociated lactic acid [HLac] in aerobic rind yeasts & molds),
                    # scaled by local environmental activity gamma_env.
                    atpm_demand: float | None = None
                    if gem.atpm_lb > 0.0:
                        if is_fungal_species[s]:
                            hlac_mM = (
                                c_lac / (1.0 + 10.0 ** (float(ph[z]) - 3.86))
                                if c_lac > 0.0
                                else 0.0
                            )
                            # Surface yeasts/molds face concentrated rind lactic-acid influx;
                            # internal vein molds experience gentler bulk proton stress
                            hlac_coeff = 0.20 if not stage.o2_vein_penetration else 0.15
                            atpm_demand = (
                                gem.atpm_lb * (0.25 + 0.75 * g_zs) * (1.0 + hlac_coeff * hlac_mM)
                            )
                        else:
                            atpm_demand = gem.atpm_lb * (0.25 + 0.75 * g_zs)

                    res = solver.solve(
                        uptake_caps=uptake_caps,
                        gamma_env=g_zs,
                        aa_scale=aa_scale,
                        atpm_demand=atpm_demand,
                    )
                    if not res.feasible:
                        infeasible_lps += 1

                    # Per-species niche + total biofilm crowding limits net biomass synthesis
                    crowd_s = max(0.0, 1.0 - x_zs / MAX_SPECIES_BIOMASS_GDW_L)
                    mu_mat[z, s] = res.mu * min(crowd_tot, crowd_s)

                    # Accumulate macro-solute fluxes (v > 0 export/production; v < 0 uptake)
                    for sol_key, flux in res.fluxes.items():
                        m_idx = SOLUTE_INDEX[sol_key]
                        rate_mM_h = flux * x_zs
                        if rate_mM_h > 0.0:
                            sol_prod[z, m_idx] += rate_mM_h
                        elif rate_mM_h < 0.0:
                            sol_upt[z, m_idx] += -rate_mM_h

                    # Wire Layer A volatile exchange exports (e.g. EX_ch4s_e, EX_h2s_e) -> Layer B
                    for voc_id, v_flux in res.voc_fluxes.items():
                        if v_flux > 0.0 and voc_id in voc_id_to_idx:
                            v_idx = voc_id_to_idx[voc_id]
                            mw = odorant_specs[voc_id].mw_g_mol
                            # Attenuate H2S gas retention for curd free-cysteine / metal binding
                            if voc_id == "hydrogen_sulfide" and role in (
                                "mesophilic_starter",
                                "thermophilic_starter",
                                "nslab_adjunct",
                            ):
                                h2s_scale = 2e-6
                            elif voc_id == "hydrogen_sulfide":
                                h2s_scale = 0.002
                            else:
                                h2s_scale = 1.0
                            layer_a_voc_prod[z, v_idx] += (
                                v_flux * x_zs * mw * 1000.0 / 1.05 * h2s_scale
                            )

            # 4a. Mass-conserving proteolytic casein-N deamination into NH4+:
            # Fungal/yeast GEMs (Lu2021, Penicillium) use NH4 as their sole nitrogen exchange;
            # casein proteolysis releases finite peptide-N -> NH4 strictly bounded by casein_n_mM.
            nh4_idx = SOLUTE_INDEX["nh4"]
            q10_prot = enzyme_thermal_activity(temp_c)
            active_fungal = np.where(is_fungal_species[None, :], biomass * gamma_env, 0.0)
            # First account for bacterial NH4 production drawn from casein AAs
            bact_nh4_drawn = np.minimum(layer_b.casein_n_mM, step_dt_h * sol_prod[:, nh4_idx])
            layer_b.casein_n_mM = np.maximum(0.0, layer_b.casein_n_mM - bact_nh4_drawn)
            # Then release fungal/yeast proteolytic NH4 strictly from remaining casein_n_mM
            # Cap fungal ammonification smoothly as NH4 builds (prevents runaway alkalinization)
            nh4_fungal_cap = 1.0 / (1.0 + (solutes[:, nh4_idx] / 85.0) ** 2)
            k_deam_h = (
                ((active_fungal * layer_b.enz_integrity) @ prot_rates_arr)
                * FUNGAL_DEAM_COEFF
                * q10_prot
                * nh4_fungal_cap
            )
            fungal_nh4_released = layer_b.casein_n_mM * (1.0 - np.exp(-k_deam_h * step_dt_h))
            layer_b.casein_n_mM = np.maximum(0.0, layer_b.casein_n_mM - fungal_nh4_released)
            sol_prod[:, nh4_idx] += fungal_nh4_released / max(step_dt_h, 1e-12)
            # Slow mass-conservative diffusion of soluble hydrolyzed peptides toward the rind
            layer_b.casein_n_mM = crank_nicolson_step(
                layer_b.casein_n_mM,
                grid=grid,
                d_eff_m2_s=diffusivity_at_temp(1.2e-10, temp_c),
                dt_s=dt_s,
            )

            # 4b. Semi-implicit non-negative biomass update with Bigelow D/z thermal death:
            decay = np.array([k.decay_rate_h for k in kinetics_list], dtype=np.float64)[None, :]
            k_death_thermal = np.array(
                [thermal_death_rate_per_h(k, temp_c) for k in kinetics_list], dtype=np.float64
            )
            biomass = biomass * np.exp((mu_mat - decay - k_death_thermal[None, :]) * step_dt_h)
            biomass = np.maximum(biomass, 0.0)

            # 4c. Exact mass-conservative reaction update for all non-O2 solutes:
            # Fair-share scaling already guarantees dt_h * sol_upt <= solutes for every
            # interior solute, so C_new = max(0, C + dt*(P - U)) conserves carbon & nitrogen
            # to machine precision (unlike uncoupled semi-implicit division).
            o2_idx = SOLUTE_INDEX["o2"]
            for m_idx in range(nm):
                if m_idx == o2_idx:
                    continue
                solutes[:, m_idx] = np.maximum(
                    0.0,
                    solutes[:, m_idx] + step_dt_h * (sol_prod[:, m_idx] - sol_upt[:, m_idx]),
                )

            # 4d. Moisture desorption/equilibration coupled to cave :rh + conserved-mole solute
            # rescaling before moisture-weighted Crank-Nicolson diffusion
            w_prev = moisture.copy()
            if brine_nacl_mM is not None:
                w_eq = equilibrium_surface_moisture(rh_percent, nacl_mM=brine_nacl_mM)
                moisture_surf_k = 0.0
            else:
                nacl_surf_mmol_kg = float(w_prev[0] * solutes[0, SOLUTE_INDEX["nacl"]])
                w_eq = equilibrium_surface_moisture(
                    rh_percent,
                    base_moisture=recipe.init_moisture,
                    nacl_mmol_per_kg=nacl_surf_mmol_kg,
                )
                moisture_surf_k = MOISTURE_SURFACE_K_M_S
            moisture = crank_nicolson_step(
                moisture,
                grid=grid,
                d_eff_m2_s=diffusivity_at_temp(3.5e-11, temp_c),
                dt_s=dt_s,
                surface_k_m_s=moisture_surf_k,
                surface_c_eq=w_eq,
            )
            moisture = np.maximum(moisture, 0.08)

            # Conserve non-volatile solute moles across local moisture change (exclude O2, CO2)
            scale_w = w_prev / moisture
            for m_idx in NON_GAS_SOLUTE_INDICES:
                solutes[:, m_idx] *= scale_w

            # 4e. Conservative 1D Crank-Nicolson diffusion & surface boundary conditions
            # For O2, couple biological consumption + Robin gas transfer + optional pierced-vein
            # aeration implicitly in a single M-matrix solve so 0 <= O2 <= c_eq_air strictly.
            for m_idx, m_key in enumerate(SOLUTE_ORDER):
                scfg = solute_cfg[m_key]
                d_eff = diffusivity_at_temp(float(scfg["d_eff_20c_m2_s"]), temp_c)
                bc_type = scfg["surface_bc"]

                surf_k = 0.0
                surf_ceq = 0.0
                lin_sink_s: np.ndarray | None = None
                src_rate_s: np.ndarray | None = None
                por: np.ndarray | None = moisture if m_key not in ("o2", "co2") else None

                if bc_type == "robin_gas":
                    surf_k = float(scfg["k_mass_transfer_m_s"])
                    surf_ceq = float(scfg["c_eq_air_mM"])
                elif bc_type == "robin_nh3":
                    # Only neutral pH-speciated NH3 volatilizes from the rind into cave air
                    # Gas-film resistance (K_aw * k_air) limits aqueous NH3 transfer rate
                    pka_t = ammonia_pka(temp_c)
                    f_nh3_surf = 1.0 / (1.0 + 10.0 ** (pka_t - float(ph[0])))
                    surf_k = 0.025 * float(scfg["k_mass_transfer_m_s"]) * f_nh3_surf
                    surf_ceq = 0.0
                elif bc_type == "brine_or_neumann" and brine_nacl_mM is not None:
                    surf_k = 3.5e-6
                    surf_ceq = float(brine_nacl_mM)

                if m_idx == o2_idx:
                    # Implicit biological O2 consumption sink [1/s] + optional vein aeration
                    c_ref = np.maximum(solutes[:, o2_idx], 0.05 * o2_c_eq)
                    lin_sink_s = (sol_upt[:, o2_idx] / c_ref) / 3600.0
                    if stage.o2_vein_penetration:
                        k_vein_s = k_vein_h / 3600.0
                        lin_sink_s = lin_sink_s + k_vein_s
                        src_rate_s = np.full(nz, k_vein_s * o2_c_eq, dtype=np.float64)

                solutes[:, m_idx] = crank_nicolson_step(
                    solutes[:, m_idx],
                    grid=grid,
                    d_eff_m2_s=d_eff,
                    dt_s=dt_s,
                    surface_k_m_s=surf_k,
                    surface_c_eq=surf_ceq,
                    linear_sink_s=lin_sink_s,
                    source_rate_s=src_rate_s,
                    porosity=por,
                )
                if m_idx == o2_idx:
                    solutes[:, o2_idx] = np.minimum(solutes[:, o2_idx], o2_c_eq)

            # 4f. Update charge-balance pH and water activity a_w
            ph_prev = ph
            ph = solve_ph_profile(
                lactate_mM=solutes[:, SOLUTE_INDEX["lactate"]],
                nh4_mM=solutes[:, SOLUTE_INDEX["nh4"]],
                acetate_mM=solutes[:, SOLUTE_INDEX["acetate"]],
                propionate_mM=solutes[:, SOLUTE_INDEX["propionate"]],
                citrate_mM=solutes[:, SOLUTE_INDEX["citrate"]],
                temp_c=temp_c,
                buf=buf_params,
            )
            aw = aw_from_moisture_and_nacl(moisture, solutes[:, SOLUTE_INDEX["nacl"]])

            # 4g. Advance Layer B secondary aroma kinetics + citrate depletion + VOC diffusion
            d_cit_mM = step_layer_b(
                state=layer_b,
                biomass=biomass,
                mu_mat=mu_mat,
                gamma_env=gamma_env,
                citrate_mM=solutes[:, SOLUTE_INDEX["citrate"]],
                o2_mM=solutes[:, SOLUTE_INDEX["o2"]],
                kinetics_list=kinetics_list,
                odorant_specs=odorant_specs,
                dt_h=step_dt_h,
                temp_c=temp_c,
                fat_fraction=recipe.fat_fraction,
                moisture_frac=moisture,
                k_death_thermal=k_death_thermal,
                layer_a_voc_prod=layer_a_voc_prod,
            )
            solutes[:, SOLUTE_INDEX["citrate"]] = np.maximum(
                0.0, solutes[:, SOLUTE_INDEX["citrate"]] - d_cit_mM
            )
            active_voc_cols = np.any(layer_b.voc_ug_kg > 0.0, axis=0)
            if np.any(active_voc_cols):
                d_voc = diffusivity_at_temp(2.0e-10, temp_c)
                layer_b.voc_ug_kg[:, active_voc_cols] = crank_nicolson_step(
                    layer_b.voc_ug_kg[:, active_voc_cols],
                    grid=grid,
                    d_eff_m2_s=d_voc,
                    dt_s=dt_s,
                )

            # Post-24h predictive-microbiology pathogen hurdle integration (L. mono & S. aureus)
            if t_cur + 0.5 * step_dt_h > 24.0:
                lac_idx = SOLUTE_INDEX["lactate"]
                ac_idx = SOLUTE_INDEX["acetate"]
                ppa_idx = SOLUTE_INDEX["propionate"]
                nacl_idx = SOLUTE_INDEX["nacl"]
                inv_ln10 = 1.0 / math.log(10.0)
                for z in range(nz):
                    x_tot_z = float(np.sum(biomass[z, :]))
                    mu_lm = _pathogen_mu_shell(
                        temp_c=temp_c,
                        ph_z=float(ph[z]),
                        aw_z=float(aw[z]),
                        nacl_z_mM=float(solutes[z, nacl_idx]),
                        lac_z=float(solutes[z, lac_idx]),
                        ac_z=float(solutes[z, ac_idx]),
                        prop_z=float(solutes[z, ppa_idx]),
                        x_tot_z=x_tot_z,
                        t_min=-1.5,
                        t_opt=37.0,
                        t_max=45.5,
                        ph_min=4.39,
                        ph_opt=7.0,
                        ph_max=9.4,
                        aw_min=0.920,
                        aw_opt=0.997,
                        mu_max=1.15,
                        mic_hlac=5.2,
                        mic_hac=10.0,
                        mic_hprop=4.5,
                        sm_max_pct=10.5,
                    )
                    mu_sa = _pathogen_mu_shell(
                        temp_c=temp_c,
                        ph_z=float(ph[z]),
                        aw_z=float(aw[z]),
                        nacl_z_mM=float(solutes[z, nacl_idx]),
                        lac_z=float(solutes[z, lac_idx]),
                        ac_z=float(solutes[z, ac_idx]),
                        prop_z=float(solutes[z, ppa_idx]),
                        x_tot_z=x_tot_z,
                        t_min=7.0,
                        t_opt=39.5,
                        t_max=48.0,
                        ph_min=4.20,
                        ph_opt=7.0,
                        ph_max=9.3,
                        aw_min=0.860,
                        aw_opt=0.996,
                        mu_max=1.25,
                        mic_hlac=6.5,
                        mic_hac=12.0,
                        mic_hprop=None,
                        sm_max_pct=15.0,
                    )
                    path_log10_lm[z] += mu_lm * step_dt_h * inv_ln10
                    path_log10_sa[z] += mu_sa * step_dt_h * inv_ln10

            t_cur += step_dt_h
            total_steps += 1
            min_mass_seen = min(min_mass_seen, float(biomass.min()), float(solutes.min()))

            nh3_eval_temp_c = max(temp_c, 20.0)
            nh3_ppm = compute_nh3_headspace_ppmv(
                float(solutes[0, SOLUTE_INDEX["nh4"]]),
                float(ph[0]),
                nh3_eval_temp_c,
                odorant_specs,
            )

            # Record 24h pH milestone across core, surface, and max(all shells)
            if ph_at_24h_max is None and t_cur >= 24.0 - 1e-6:
                ph_at_24h_core = float(ph[-1])
                ph_at_24h_surface = float(ph[0])
                ph_at_24h_max = float(np.max(ph))

            rec_t.append(t_cur)
            rec_bio.append(biomass.copy())
            rec_sol.append(solutes.copy())
            rec_ph.append(ph.copy())
            rec_aw.append(aw.copy())
            rec_moist.append(moisture.copy())
            rec_faa.append(layer_b.faa_pool.copy())
            rec_nh3.append(nh3_ppm)

            # 4g. Adaptive dt controller (tight on rapid pH/growth changes, expands smoothly)
            max_dph = float(np.max(np.abs(ph - ph_prev)))
            max_mu_dt = float(np.max(mu_mat)) * step_dt_h
            if max_dph > 0.08 or max_mu_dt > 0.25:
                dt_h = max(0.15, step_dt_h * 0.65)
            elif max_dph < 0.025 and max_mu_dt < 0.08:
                dt_h = min(stage.max_dt_h, dt_h * 1.25)

        if truncated:
            break

    # 5. Aggregate final bulk VOC profile & evaluate guards
    vol_w = grid.volume_weights
    bulk_vocs = merge_layer_a_into_bulk_vocs(
        state=layer_b,
        volume_weights=vol_w,
        moisture_frac=moisture,
        propionate_mM=solutes[:, SOLUTE_INDEX["propionate"]],
        acetate_mM=solutes[:, SOLUTE_INDEX["acetate"]],
        nh4_mM=solutes[:, SOLUTE_INDEX["nh4"]],
    )

    t_arr = np.asarray(rec_t, dtype=np.float64)
    bio_arr = np.asarray(rec_bio, dtype=np.float64)
    sol_arr = np.asarray(rec_sol, dtype=np.float64)
    ph_arr = np.asarray(rec_ph, dtype=np.float64)
    aw_arr = np.asarray(rec_aw, dtype=np.float64)
    moist_arr = np.asarray(rec_moist, dtype=np.float64)
    faa_arr = np.asarray(rec_faa, dtype=np.float64)
    nh3_arr = np.asarray(rec_nh3, dtype=np.float64)

    max_nh3_ppmv = float(np.max(nh3_arr))
    min_aw_seen = float(np.min(aw_arr))
    max_aw_seen = float(np.max(aw_arr))
    ph_24_core = ph_at_24h_core if ph_at_24h_core is not None else float(ph_arr[-1, -1])
    ph_24_surface = ph_at_24h_surface if ph_at_24h_surface is not None else float(ph_arr[-1, 0])
    ph_24_max = ph_at_24h_max if ph_at_24h_max is not None else float(np.max(ph_arr[-1]))

    final_bulk_nacl_mM = float(np.dot(vol_w, sol_arr[-1, :, SOLUTE_INDEX["nacl"]]))
    final_bulk_sm_pct = final_bulk_nacl_mM * 58.44e-3 / 10.0
    final_bulk_aw = float(np.dot(vol_w, aw_arr[-1]))
    final_bulk_ph = float(np.dot(vol_w, ph_arr[-1]))

    sm_hurdle_ok = True
    if t_cur > 72.0:
        sm_hurdle_ok = (final_bulk_sm_pct >= 1.50) or (
            final_bulk_aw <= 0.950 and final_bulk_ph <= 5.55 and final_bulk_sm_pct >= 1.20
        )
    schedule_completed = bool(t_cur >= total_scheduled_hours - 1e-6)
    max_lm = float(np.max(path_log10_lm))
    max_sa = float(np.max(path_log10_sa))
    max_log10_growth = max(max_lm, max_sa)
    worst_shell = int(np.argmax(path_log10_lm) if max_lm >= max_sa else np.argmax(path_log10_sa))

    guards = {
        "allowlist_verified": {
            "passed": True,
            "strains": strain_ids,
            "safety_tiers": {s: allowed_strains[s]["safety_tier"] for s in strain_ids},
        },
        "simulation_completed": {
            "passed": schedule_completed,
            "simulated_hours": round(t_cur, 4),
            "scheduled_hours": round(total_scheduled_hours, 4),
            "max_steps": int(max_steps),
        },
        "no_negative_mass": {
            "passed": bool(
                min_mass_seen >= 0.0 and float(bio_arr.min()) >= 0.0 and float(sol_arr.min()) >= 0.0
            ),
            "min_value": float(min_mass_seen),
        },
        "ph_at_24h": {
            "passed": bool(ph_24_max <= recipe.guards.ph_at_24h_max),
            "value": round(ph_24_max, 4),
            "core": round(ph_24_core, 4),
            "surface": round(ph_24_surface, 4),
            "limit_max": recipe.guards.ph_at_24h_max,
        },
        "max_headspace_nh3_ppm": {
            "passed": bool(max_nh3_ppmv <= recipe.guards.max_headspace_nh3_ppmv),
            "value": round(max_nh3_ppmv, 4),
            "limit_max": recipe.guards.max_headspace_nh3_ppmv,
        },
        "aw_bounds": {
            "passed": bool(
                min_aw_seen >= recipe.guards.min_aw and max_aw_seen <= recipe.guards.max_aw
            ),
            "min_aw": round(min_aw_seen, 4),
            "max_aw": round(max_aw_seen, 4),
            "bounds": [recipe.guards.min_aw, recipe.guards.max_aw],
        },
        "pathogen_hurdle": {
            "passed": bool(max_log10_growth <= 0.50 and sm_hurdle_ok),
            "max_log10_growth": round(max_log10_growth, 4),
            "worst_shell": worst_shell,
            "final_bulk_sm_pct": round(final_bulk_sm_pct, 4),
            "sm_hurdle_passed": bool(sm_hurdle_ok),
            "limit_max_log10": 0.50,
        },
    }
    guards["all_passed"] = all(
        v["passed"] for k, v in guards.items() if isinstance(v, dict) and "passed" in v
    )

    wall_s = time.perf_counter() - t_wall_start
    total_lp_calls = sum(s.lp_calls for s in solvers.values())
    total_lp_time_s = sum(s.total_solve_time_s for s in solvers.values())

    stats = {
        "warm_start": warm_start,
        "wall_time_s": round(wall_s, 4),
        "total_steps": total_steps,
        "simulated_hours": round(t_cur, 2),
        "schedule_completed": schedule_completed,
        "total_lp_calls": total_lp_calls,
        "pruned_lp_skips": pruned_lp_skips,
        "infeasible_lps": infeasible_lps,
        "total_lp_time_s": round(total_lp_time_s, 4),
        "ms_per_lp": round((total_lp_time_s * 1000.0) / max(total_lp_calls, 1), 4),
        "n_solver_instances": len(solvers),
    }

    return SimulationOutput(
        recipe=recipe,
        grid=grid,
        strain_ids=strain_ids,
        solute_ids=list(SOLUTE_ORDER),
        t_h=t_arr,
        biomass=bio_arr,
        solutes=sol_arr,
        ph=ph_arr,
        aw=aw_arr,
        moisture=moist_arr,
        nh3_headspace_ppmv=nh3_arr,
        bulk_vocs_ug_kg=bulk_vocs,
        voc_final_ug_kg=layer_b.voc_ug_kg.copy(),
        voc_ids=list(layer_b.voc_ids),
        final_bulk_ph=float(np.dot(vol_w, ph_arr[-1])),
        final_surface_ph=float(ph_arr[-1, 0]),
        final_core_ph=float(ph_arr[-1, -1]),
        guards=guards,
        stats=stats,
        faa_pool=faa_arr,
    )


def run_simulation_from_manifest(
    manifest: dict | Path | str,
    warm_start: bool = True,
    max_steps: int = 20000,
    cold_presolve: str = "on",
) -> SimulationOutput:
    """Verify canonical `run_sha256` and allowlist metadata, then execute simulation."""
    if isinstance(manifest, (str, Path)):
        manifest_dict = json.loads(Path(manifest).read_text(encoding="utf-8"))
    else:
        manifest_dict = manifest

    if "scientific_payload" not in manifest_dict or "run_sha256" not in manifest_dict:
        raise ValueError("Manifest must contain 'scientific_payload' and 'run_sha256'.")

    payload = manifest_dict["scientific_payload"]
    canonical_bytes = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    expected_sha256 = hashlib.sha256(canonical_bytes).hexdigest()
    actual_sha256 = manifest_dict["run_sha256"]
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"Manifest run_sha256 mismatch: expected {expected_sha256}, got {actual_sha256}"
        )

    allowlist = load_allowlist()
    allowed_strains = allowlist["strains"]
    for item in payload.get("consortium", []):
        sid = str(item["strain_id"])
        if sid not in allowed_strains:
            raise PermissionError(f"Culture '{sid}' is NOT in registry/gras_allowlist.toml!")
        scfg = allowed_strains[sid]
        if item.get("sbml_sha256") != scfg["sha256"]:
            raise ValueError(
                f"Manifest SBML SHA-256 mismatch for '{sid}': "
                f"manifest={item.get('sbml_sha256')}, allowlist={scfg['sha256']}"
            )
        if item.get("safety_tier") != scfg["safety_tier"]:
            raise ValueError(
                f"Manifest safety_tier mismatch for '{sid}': "
                f"manifest={item.get('safety_tier')}, allowlist={scfg['safety_tier']}"
            )

    recipe = recipe_from_manifest(manifest_dict)
    return run_simulation(
        recipe,
        warm_start=warm_start,
        max_steps=max_steps,
        cold_presolve=cold_presolve,
    )
