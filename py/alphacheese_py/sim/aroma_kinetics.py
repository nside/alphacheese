"""Layer B secondary aroma kinetics coupled to Layer A spatial dFBA state."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from alphacheese_py.sim.kinetics import StrainKinetics
from alphacheese_py.sim.partitioning import OdorantSpec

# Category-specific first-order headspace volatilization / chemical turnover rate [h^-1]
# Ensures volatile profiles saturate at realistic ripening plateaus rather than diverging linearly.
VOC_TURNOVER_H: dict[str, float] = {
    "diketone": 0.0022,
    "hydroxyketone": 0.0015,
    "volatile_acid": 0.0068,
    "sulfur": 0.0045,  # highly volatile methanethiol/DMS/DMDS/DMTS turn over faster
    "sulfur_aldehyde": 0.0018,
    "strecker_aldehyde": 0.0025,
    "alcohol": 0.0012,
    "methyl_ketone": 0.0018,
    "secondary_alcohol": 0.0015,
    "mushroom_alcohol": 0.0020,
    "lactone": 0.0010,
    "ester": 0.0030,
    "nitrogen_aromatic": 0.0008,
    "inorganic_defect": 0.0030,
}

# Precursor pool dependency per VOC category
PRECURSOR_POOL_FOR_CATEGORY: dict[str, str] = {
    "diketone": "citrate",
    "hydroxyketone": "citrate",
    "volatile_acid": "faa",
    "sulfur": "faa",
    "sulfur_aldehyde": "faa",
    "strecker_aldehyde": "faa",
    "alcohol": "faa",
    "methyl_ketone": "ffa_o2",
    "secondary_alcohol": "ffa_o2",
    "mushroom_alcohol": "ffa_o2",
    "lactone": "ffa",
    "ester": "ffa",
    "nitrogen_aromatic": "faa",
    "inorganic_defect": "faa",
}

# Explicit compound-level precursor pool overrides (separates milkfat FFAs from BCAA acids)
PRECURSOR_POOL_FOR_VOC: dict[str, str] = {
    "butyric_acid": "ffa",
    "hexanoic_acid": "ffa",
    "octanoic_acid": "ffa",
    "isovaleric_acid": "faa",
    "isobutyric_acid": "faa",
    "2_methylbutyric_acid": "faa",
    "acetic_acid": "faa",
    "propionic_acid": "faa",
    "1_octen_3_ol": "ffa_o2",
    "2_heptanone": "ffa_o2",
    "2_nonanone": "ffa_o2",
    "2_pentanone": "ffa_o2",
    "2_undecanone": "ffa_o2",
    "2_heptanol": "ffa_o2",
    "2_nonanol": "ffa_o2",
    "delta_decalactone": "ffa",
    "delta_dodecalactone": "ffa",
    "ethyl_butyrate": "ffa",
    "ethyl_hexanoate": "ffa",
}

REF_FAT_FRACTION = 0.30
INIT_CASEIN_N_MM = 500.0  # hydrolyzable casein peptide-N reservoir in pressed cheese curd


def enzyme_thermal_activity(temp_c: float) -> float:
    """Reversible temperature scaling peaking ~38-40 C and falling to 0 above 60 C."""
    if temp_c >= 60.0:
        return 0.0
    q10_part = 1.6 ** ((min(temp_c, 40.0) - 13.0) / 10.0)
    if temp_c <= 42.0:
        return float(q10_part)
    return float(q10_part * ((60.0 - temp_c) / 18.0))


def enzyme_denaturation_rate_per_h(temp_c: float) -> float:
    """Irreversible thermal denaturation rate [h^-1] of curd/lysed enzymes above 45 C."""
    base = 0.0005
    if temp_c <= 45.0:
        return base
    ramp = min(1.0, (temp_c - 45.0) / 3.0)
    return float(base + 0.5 * (10.0 ** ((temp_c - 55.0) / 6.5)) * ramp)


@dataclass
class LayerBState:
    """Spatial Layer B precursor pools, lysed enzyme pools, and VOCs across Nz shells."""

    faa_pool: np.ndarray  # Free amino acid maturity index in [0, 1], shape (Nz,)
    ffa_pool: np.ndarray  # Free fatty acid maturity index in [0, fat_scale], shape (Nz,)
    casein_n_mM: np.ndarray  # Finite hydrolyzable casein peptide-N reservoir [mM], shape (Nz,)
    lysed_bio: np.ndarray  # Autolyzed grown-cell enzyme-equivalent biomass [gDW/L], shape (Nz, Ns)
    enz_integrity: np.ndarray  # Irreversible thermal enzyme integrity in [0, 1], shape (Nz, Ns)
    has_grown: np.ndarray  # Tracks whether species actually proliferated in shell, shape (Nz, Ns)
    voc_ug_kg: np.ndarray  # Local VOC concentrations [ug/kg], shape (Nz, N_voc)
    voc_ids: list[str]


def init_layer_b_state(
    n_shells: int,
    n_species: int,
    odorant_specs: dict[str, OdorantSpec],
    fat_fraction: float = REF_FAT_FRACTION,
) -> LayerBState:
    voc_ids = list(odorant_specs.keys())
    fat_scale = max(0.0, float(fat_fraction)) / REF_FAT_FRACTION
    return LayerBState(
        faa_pool=np.full(n_shells, 0.08, dtype=np.float64),  # small initial free AA in milk
        ffa_pool=np.full(n_shells, 0.06 * fat_scale, dtype=np.float64),
        casein_n_mM=np.full(n_shells, INIT_CASEIN_N_MM, dtype=np.float64),
        lysed_bio=np.zeros((n_shells, n_species), dtype=np.float64),
        enz_integrity=np.ones((n_shells, n_species), dtype=np.float64),
        has_grown=np.zeros((n_shells, n_species), dtype=bool),
        voc_ug_kg=np.zeros((n_shells, len(voc_ids)), dtype=np.float64),
        voc_ids=voc_ids,
    )


def step_layer_b(
    state: LayerBState,
    biomass: np.ndarray,  # shape (Nz, Ns) [gDW/L]
    mu_mat: np.ndarray,  # shape (Nz, Ns) [h^-1]
    gamma_env: np.ndarray,  # shape (Nz, Ns) in [0, 1]
    citrate_mM: np.ndarray,  # shape (Nz,)
    o2_mM: np.ndarray,  # shape (Nz,)
    kinetics_list: list[StrainKinetics],
    odorant_specs: dict[str, OdorantSpec],
    dt_h: float,
    temp_c: float,
    fat_fraction: float = REF_FAT_FRACTION,
    moisture_frac: np.ndarray | None = None,
    k_death_thermal: np.ndarray | None = None,
    layer_a_voc_prod: np.ndarray | None = None,
) -> np.ndarray:
    """Advance Layer B casein/milkfat hydrolysis and secondary VOC formation in-place.

    Uses active growing biomass + autolyzed enzymes from previously grown cells only
    (dormant pH-suppressed inocula with gamma=0 that never grew contribute 0 VOCs),
    modulated by irreversible thermal enzyme integrity and stoichiometric fat scaling.

    Returns citrate consumed [mM] per shell (`d_cit_mM`, shape `(Nz,)`) from diketone/
    acetoin synthesis.
    """
    n_shells = biomass.shape[0]
    q10_enz = enzyme_thermal_activity(temp_c)
    k_denat = enzyme_denaturation_rate_per_h(temp_c)

    # Irreversible thermal denaturation above 45 C + autolytic enzyme decay
    if k_denat > 0.0005:
        state.enz_integrity *= np.exp(-(k_denat - 0.0005) * dt_h)

    # Track grown cells and autolytic intracellular enzyme release (excluding thermal kill)
    state.has_grown |= mu_mat > 1e-4
    decay = np.array([k.decay_rate_h for k in kinetics_list], dtype=np.float64)[None, :]
    if k_death_thermal is not None:
        thermal = np.asarray(k_death_thermal, dtype=np.float64)[None, :]
        autolysis_mask = np.exp(-thermal * dt_h)
    else:
        autolysis_mask = 1.0
    grown_decay = np.where(
        state.has_grown,
        biomass * (1.0 - np.exp(-decay * dt_h)) * autolysis_mask,
        0.0,
    )
    state.lysed_bio = state.lysed_bio * np.exp(-k_denat * dt_h) + grown_decay

    # Effective catalytic biomass: active cells + autolytic enzymes from grown cells,
    # scaled by irreversible thermal enzyme integrity
    eff_bio = (biomass * gamma_env + 0.55 * state.lysed_bio) * state.enz_integrity  # (Nz, Ns)
    # Substrate-interface saturation for secondary VOC enzymes at high mycelium/biofilm density
    eff_bio_voc = eff_bio / (1.0 + eff_bio / 0.25)

    # 1. Advance casein proteolysis (faa_pool) and milkfat lipolysis (ffa_pool)
    prot_rates = np.array([k.proteolysis_rate for k in kinetics_list], dtype=np.float64)
    lip_rates = np.array([k.lipolysis_rate for k in kinetics_list], dtype=np.float64)

    # Scale rates so ripening builds FAA/FFA pools over weeks (characteristic ~10-40 d)
    k_prot = (eff_bio @ prot_rates) * 0.0045 * q10_enz  # shape (Nz,) [h^-1]
    k_lip = (eff_bio @ lip_rates) * 0.0045 * q10_enz  # shape (Nz,) [h^-1]

    state.faa_pool = 1.0 - (1.0 - state.faa_pool) * np.exp(-k_prot * dt_h)
    ffa_cap = max(0.0, float(fat_fraction)) / REF_FAT_FRACTION
    if ffa_cap <= 0.0:
        state.ffa_pool[:] = 0.0
    else:
        state.ffa_pool = np.clip(
            ffa_cap - (ffa_cap - state.ffa_pool) * np.exp(-k_lip * dt_h),
            0.0,
            ffa_cap,
        )

    # Precursor availability factors in [0, 1]
    f_cit = citrate_mM / (2.0 + citrate_mM)
    f_o2 = 0.15 + 0.85 * (o2_mM / (0.015 + o2_mM))
    f_faa = state.faa_pool / (0.18 + state.faa_pool)
    f_ffa = state.ffa_pool / (0.18 + state.ffa_pool)
    f_both = 0.5 * (f_faa + f_ffa)

    d_diac_ug_kg = np.zeros(n_shells, dtype=np.float64)
    d_acet_ug_kg = np.zeros(n_shells, dtype=np.float64)

    # 2. Accumulate VOC production across species and apply semi-implicit turnover
    for v_idx, vid in enumerate(state.voc_ids):
        spec = odorant_specs[vid]
        if vid == "ammonia":
            # Ammonia is coupled directly from Layer A aqueous TAN
            continue

        rates_s = np.array(
            [k.voc_rates_ug_gdw_h.get(vid, 0.0) for k in kinetics_list],
            dtype=np.float64,
        )
        extra_prod = layer_a_voc_prod[:, v_idx] if layer_a_voc_prod is not None else None
        has_extra = extra_prod is not None and bool(np.any(extra_prod > 0.0))
        if not np.any(rates_s > 0.0) and not has_extra:
            continue

        dep = PRECURSOR_POOL_FOR_VOC.get(
            vid, PRECURSOR_POOL_FOR_CATEGORY.get(spec.category, "faa")
        )
        if dep == "citrate":
            f_sub = f_cit
        elif dep == "ffa_o2":
            f_sub = f_ffa * f_o2
        elif dep == "ffa":
            f_sub = f_ffa
        elif dep == "ffa_or_faa":
            f_sub = f_both
        else:
            f_sub = f_faa

        # Production rate [ug/(kg * h)] per shell
        prod = (eff_bio_voc @ rates_s) * f_sub * q10_enz
        if has_extra and extra_prod is not None:
            prod = prod + np.maximum(extra_prod, 0.0)

        if vid == "diacetyl":
            d_diac_ug_kg = prod * dt_h
        elif vid == "acetoin":
            d_acet_ug_kg = prod * dt_h

        k_loss = VOC_TURNOVER_H.get(spec.category, 0.001) * q10_enz

        # Semi-implicit analytical update: C_new = (C + dt*prod) / (1 + dt*k_loss)
        state.voc_ug_kg[:, v_idx] = (state.voc_ug_kg[:, v_idx] + dt_h * prod) / (
            1.0 + dt_h * k_loss
        )
        np.maximum(state.voc_ug_kg[:, v_idx], 0.0, out=state.voc_ug_kg[:, v_idx])

    # Stoichiometric citrate depletion proportional to diacetyl + acetoin synthesis
    w_eff = (
        np.maximum(np.asarray(moisture_frac, dtype=np.float64), 0.05)
        if moisture_frac is not None
        else np.full(n_shells, 0.45, dtype=np.float64)
    )
    d_cit_mM = ((d_diac_ug_kg / 86.09 + d_acet_ug_kg / 88.11) / (w_eff * 1000.0)) * 3.0
    return np.minimum(np.maximum(citrate_mM, 0.0), np.maximum(d_cit_mM, 0.0))


def merge_layer_a_into_bulk_vocs(
    state: LayerBState,
    volume_weights: np.ndarray,
    moisture_frac: np.ndarray,
    propionate_mM: np.ndarray,
    acetate_mM: np.ndarray,
    nh4_mM: np.ndarray,
) -> dict[str, float]:
    """Compute volume-averaged bulk cheese VOC concentrations [ug/kg] merging Layer A + Layer B.

    For compounds explicitly tracked in Layer A aqueous phase (`propionate`, `acetate`, `nh4`),
    converts aqueous mM -> ug/kg cheese using local moisture fraction and MW, and adds/merges
    with Layer B kinetic contributions.
    """
    bulk: dict[str, float] = {}
    for v_idx, vid in enumerate(state.voc_ids):
        bulk[vid] = float(np.dot(volume_weights, state.voc_ug_kg[:, v_idx]))

    # Convert aqueous mM -> ug / kg cheese:
    #   mmol / L_aq * (g/mol = mg/mmol) * 1000 ug/mg * moisture_frac [L_aq / kg_cheese]
    #   = conc_mM * MW * 1000 * moisture_frac  [ug / kg cheese]
    ppa_ug_kg = float(np.dot(volume_weights, propionate_mM * 74.079 * 1000.0 * moisture_frac))
    ac_ug_kg = float(np.dot(volume_weights, acetate_mM * 60.052 * 1000.0 * moisture_frac))
    nh3_ug_kg = float(np.dot(volume_weights, nh4_mM * 17.031 * 1000.0 * moisture_frac))

    bulk["propionic_acid"] = max(bulk.get("propionic_acid", 0.0), ppa_ug_kg)
    bulk["acetic_acid"] = max(bulk.get("acetic_acid", 0.0), ac_ug_kg)
    bulk["ammonia"] = nh3_ug_kg
    return bulk
