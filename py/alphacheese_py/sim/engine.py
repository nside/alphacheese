"""1D spatial dFBA + Layer B aroma + physicochemical ripening simulation engine (Spike 0)."""

from __future__ import annotations

import hashlib
import json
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
)
from alphacheese_py.sim.lp_solver import PersistentHighsSolver, load_compiled_gem
from alphacheese_py.sim.partitioning import (
    ammonia_pka,
    compute_nh3_headspace_ppmv,
    load_odorant_specs,
)
from alphacheese_py.sim.ph_buffer import (
    aw_from_moisture_and_nacl,
    equilibrium_surface_moisture,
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

# Active-slice pruning biomass threshold [gDW/L]
ACTIVE_BIOMASS_EPS = 1e-5
# Biomass carrying capacities [gDW/L]: per-species niche limit + total biofilm ceiling
MAX_SPECIES_BIOMASS_GDW_L = 6.5
MAX_SHELL_BIOMASS_GDW_L = 14.0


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


def run_simulation(
    recipe: RecipeSpec,
    warm_start: bool = True,
    max_steps: int = 20000,
    cold_presolve: str = "on",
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
            biomass[:, s_idx] = cult.inoculum_gdw_l
        else:
            raise ValueError(f"Unknown culture zone: {cult.zone}")

    solutes = np.zeros((nz, nm), dtype=np.float64)
    for m_idx, m_key in enumerate(SOLUTE_ORDER):
        solutes[:, m_idx] = float(solute_cfg[m_key]["default_init_mM"])
    solutes[:, SOLUTE_INDEX["lactose"]] = recipe.init_lactose_mM
    solutes[:, SOLUTE_INDEX["citrate"]] = recipe.init_citrate_mM
    solutes[:, SOLUTE_INDEX["nacl"]] = recipe.init_nacl_mM

    moisture = np.full(nz, recipe.init_moisture, dtype=np.float64)
    first_temp, _, _ = eval_stage_conditions(recipe.stages[0], 0.0)
    ph = solve_ph_profile(
        lactate_mM=solutes[:, SOLUTE_INDEX["lactate"]],
        nh4_mM=solutes[:, SOLUTE_INDEX["nh4"]],
        acetate_mM=solutes[:, SOLUTE_INDEX["acetate"]],
        propionate_mM=solutes[:, SOLUTE_INDEX["propionate"]],
        citrate_mM=solutes[:, SOLUTE_INDEX["citrate"]],
        temp_c=first_temp,
    )
    aw = aw_from_moisture_and_nacl(moisture, solutes[:, SOLUTE_INDEX["nacl"]])
    layer_b = init_layer_b_state(nz, ns, odorant_specs)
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
    rec_nh3: list[float] = [
        compute_nh3_headspace_ppmv(
            float(solutes[0, SOLUTE_INDEX["nh4"]]),
            float(ph[0]),
            first_temp,
            odorant_specs,
        )
    ]

    t_cur = 0.0
    total_steps = 0
    pruned_lp_skips = 0
    infeasible_lps = 0
    min_mass_seen = float(min(biomass.min(), solutes.min()))
    ph_at_24h: float | None = None

    # 4. Stage-by-stage adaptive time integration
    for stage in recipe.stages:
        stage_start = t_cur
        stage_end = stage_start + stage.duration_h
        breakpoints = stage_curve_breakpoints(stage)
        dt_h = min(0.25, stage.max_dt_h, stage.duration_h)

        while t_cur < stage_end - 1e-9:
            if total_steps >= max_steps:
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
                        # Propionic product inhibition keeps Emmental propionate ~35-50 mM
                        ppa_inhib = 1.0 / (1.0 + (c_ppa / 42.0) ** 2)
                        aa_scale = (c_lac / (2.0 + c_lac)) * ppa_inhib * casein_frac
                        if "lactate" in uptake_caps:
                            uptake_caps["lactate"] *= ppa_inhib
                    elif "smear" in role or "rind" in role:
                        # Proteolytic peptide supply bounded by finite casein N & NH4 feedback
                        nh4_feedback = 1.0 / (1.0 + (c_nh4 / 22.0) ** 2)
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
                    if gem.atpm_lb > 0.0 and is_fungal_species[s]:
                        hlac_mM = (
                            c_lac / (1.0 + 10.0 ** (float(ph[z]) - 3.86)) if c_lac > 0.0 else 0.0
                        )
                        # Surface yeasts/molds face concentrated rind lactic-acid influx;
                        # internal vein molds experience gentler bulk proton stress
                        hlac_coeff = 0.52 if not stage.o2_vein_penetration else 0.35
                        atpm_demand = (
                            gem.atpm_lb * (0.25 + 0.75 * g_zs) * (1.0 + hlac_coeff * hlac_mM)
                        )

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

            # 4a. Mass-conserving proteolytic casein-N deamination into NH4+:
            # Fungal/yeast GEMs (Lu2021, Penicillium) use NH4 as their sole nitrogen exchange;
            # casein proteolysis releases finite peptide-N -> NH4 strictly bounded by casein_n_mM.
            nh4_idx = SOLUTE_INDEX["nh4"]
            q10_prot = 1.6 ** ((temp_c - 13.0) / 10.0)
            active_fungal = np.where(is_fungal_species[None, :], biomass * gamma_env, 0.0)
            # First account for bacterial NH4 production drawn from casein AAs
            bact_nh4_drawn = np.minimum(layer_b.casein_n_mM, step_dt_h * sol_prod[:, nh4_idx])
            layer_b.casein_n_mM = np.maximum(0.0, layer_b.casein_n_mM - bact_nh4_drawn)
            # Then release fungal/yeast proteolytic NH4 strictly from remaining casein_n_mM
            # Cap fungal ammonification smoothly as NH4 builds (prevents runaway alkalinization)
            nh4_fungal_cap = 1.0 / (1.0 + (solutes[:, nh4_idx] / 14.0) ** 2)
            k_deam_h = (active_fungal @ prot_rates_arr) * 0.005 * q10_prot * nh4_fungal_cap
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

            # 4b. Semi-implicit non-negative biomass update: X_new = X * exp((mu - k_decay) * dt)
            decay = np.array([k.decay_rate_h for k in kinetics_list], dtype=np.float64)[None, :]
            biomass = biomass * np.exp((mu_mat - decay) * step_dt_h)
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

            # 4d. Conservative 1D Crank-Nicolson diffusion & surface boundary conditions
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

                if bc_type == "robin_gas":
                    surf_k = float(scfg["k_mass_transfer_m_s"])
                    surf_ceq = float(scfg["c_eq_air_mM"])
                elif bc_type == "robin_nh3":
                    # Only neutral pH-speciated NH3 volatilizes from the rind into cave air
                    pka_t = ammonia_pka(temp_c)
                    f_nh3_surf = 1.0 / (1.0 + 10.0 ** (pka_t - float(ph[0])))
                    surf_k = float(scfg["k_mass_transfer_m_s"]) * f_nh3_surf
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
                )
                if m_idx == o2_idx:
                    solutes[:, o2_idx] = np.minimum(solutes[:, o2_idx], o2_c_eq)

            # 4e. Moisture desorption/equilibration coupled to cave :rh + slow moisture diffusion
            w_eq = equilibrium_surface_moisture(
                rh_percent, base_moisture=recipe.init_moisture
            )
            moisture = crank_nicolson_step(
                moisture,
                grid=grid,
                d_eff_m2_s=diffusivity_at_temp(3.5e-11, temp_c),
                dt_s=dt_s,
                surface_k_m_s=1.2e-7,
                surface_c_eq=w_eq,
            )
            moisture = np.clip(moisture, 0.20, 0.70)

            # 4f. Update charge-balance pH and water activity a_w
            ph_prev = ph
            ph = solve_ph_profile(
                lactate_mM=solutes[:, SOLUTE_INDEX["lactate"]],
                nh4_mM=solutes[:, SOLUTE_INDEX["nh4"]],
                acetate_mM=solutes[:, SOLUTE_INDEX["acetate"]],
                propionate_mM=solutes[:, SOLUTE_INDEX["propionate"]],
                citrate_mM=solutes[:, SOLUTE_INDEX["citrate"]],
                temp_c=temp_c,
            )
            aw = aw_from_moisture_and_nacl(moisture, solutes[:, SOLUTE_INDEX["nacl"]])

            # 4g. Advance Layer B secondary aroma kinetics + batched inward VOC diffusion
            step_layer_b(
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

            t_cur += step_dt_h
            total_steps += 1
            min_mass_seen = min(min_mass_seen, float(biomass.min()), float(solutes.min()))

            nh3_ppm = compute_nh3_headspace_ppmv(
                float(solutes[0, SOLUTE_INDEX["nh4"]]),
                float(ph[0]),
                temp_c,
                odorant_specs,
            )

            # Record 24h core pH milestone
            if ph_at_24h is None and t_cur >= 24.0 - 1e-6:
                ph_at_24h = float(ph[-1])

            rec_t.append(t_cur)
            rec_bio.append(biomass.copy())
            rec_sol.append(solutes.copy())
            rec_ph.append(ph.copy())
            rec_aw.append(aw.copy())
            rec_moist.append(moisture.copy())
            rec_nh3.append(nh3_ppm)

            # 4g. Adaptive dt controller (tight on rapid pH/growth changes, expands smoothly)
            max_dph = float(np.max(np.abs(ph - ph_prev)))
            max_mu_dt = float(np.max(mu_mat)) * step_dt_h
            if max_dph > 0.08 or max_mu_dt > 0.25:
                dt_h = max(0.15, step_dt_h * 0.65)
            elif max_dph < 0.025 and max_mu_dt < 0.08:
                dt_h = min(stage.max_dt_h, dt_h * 1.25)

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
    nh3_arr = np.asarray(rec_nh3, dtype=np.float64)

    max_nh3_ppmv = float(np.max(nh3_arr))
    min_aw_seen = float(np.min(aw_arr))
    max_aw_seen = float(np.max(aw_arr))
    ph_24_val = ph_at_24h if ph_at_24h is not None else float(ph_arr[-1, -1])

    guards = {
        "allowlist_verified": {
            "passed": True,
            "strains": strain_ids,
            "safety_tiers": {s: allowed_strains[s]["safety_tier"] for s in strain_ids},
        },
        "no_negative_mass": {
            "passed": bool(
                min_mass_seen >= 0.0 and float(bio_arr.min()) >= 0.0 and float(sol_arr.min()) >= 0.0
            ),
            "min_value": float(min_mass_seen),
        },
        "ph_at_24h": {
            "passed": bool(ph_24_val <= recipe.guards.ph_at_24h_max),
            "value": round(ph_24_val, 4),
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
