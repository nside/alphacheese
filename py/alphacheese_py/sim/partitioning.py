"""Two-phase water/fat partitioning, pH speciation, Henry's law Kaw(T), and OAV computation."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

from alphacheese_py.paths import registry_dir

R_GAS_L_ATM = 0.082057366  # L * atm / (mol * K)
CHEESE_DENSITY_KG_L = 1.05
FAT_PARTITION_ALPHA = (
    0.40  # empirical milkfat-emulsion/water vs octanol/water damping (calibrated to PMC11100000)
)


@dataclass(frozen=True)
class OdorantSpec:
    id: str
    name: str
    cas: str
    canonical_smiles: str
    category: str
    mw_g_mol: float
    logp: float
    pka: float | None
    kaw_298: float
    dh_r_k: float
    audited_odt_water_mg_l: float
    audited_odt_air_ppmv: float
    in_openpom: bool
    openpom_smells: str


def load_odorant_specs(csv_path: Path | None = None) -> dict[str, OdorantSpec]:
    """Load audited cheese odorant physicochemical parameters from registry/cheese_odorants.csv."""
    path = csv_path or (registry_dir() / "cheese_odorants.csv")
    specs: dict[str, OdorantSpec] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pka_raw = row["pka"].strip()
            spec = OdorantSpec(
                id=row["id"].strip(),
                name=row["name"].strip(),
                cas=row["cas"].strip(),
                canonical_smiles=row["canonical_smiles"].strip(),
                category=row["category"].strip(),
                mw_g_mol=float(row["mw_g_mol"]),
                logp=float(row["logp_rdkit"]),
                pka=float(pka_raw) if pka_raw else None,
                kaw_298=float(row["kaw_298"]),
                dh_r_k=float(row["dh_r_k"]),
                audited_odt_water_mg_l=float(row["audited_odt_water_mg_l"]),
                audited_odt_air_ppmv=float(row["audited_odt_air_ppmv"]),
                in_openpom=row["in_openpom"].strip().lower() == "true",
                openpom_smells=row["openpom_smells"].strip(),
            )
            specs[spec.id] = spec
    return specs


def ideal_molar_volume_l_mol(temp_c: float) -> float:
    """Ideal gas molar volume V_m(T) [L/mol] at 1 atm."""
    temp_k = temp_c + 273.15
    return R_GAS_L_ATM * temp_k


def ammonia_pka(temp_c: float) -> float:
    """Temperature-dependent pKa of NH4+/NH3 (Emerson et al. 1975)."""
    temp_k = temp_c + 273.15
    return 0.09018 + 2729.92 / temp_k


def neutral_fraction(spec: OdorantSpec, ph: float, temp_c: float) -> float:
    """Return fraction of solute in neutral volatile form at local (pH, T)."""
    if spec.id == "ammonia":
        pka_t = ammonia_pka(temp_c)
        return 1.0 / (1.0 + 10.0 ** (pka_t - ph))
    if spec.pka is not None and spec.category in ("volatile_acid", "inorganic_defect"):
        return 1.0 / (1.0 + 10.0 ** (ph - spec.pka))
    return 1.0


def henry_kaw(spec: OdorantSpec, temp_c: float) -> float:
    """Dimensionless air-water partition coefficient K_aw(T) = C_air / C_aq."""
    temp_k = temp_c + 273.15
    return spec.kaw_298 * math.exp(spec.dh_r_k * (1.0 / temp_k - 1.0 / 298.15))


@dataclass(frozen=True)
class HeadspaceResult:
    odorant_id: str
    conc_ug_kg: float
    neutral_frac: float
    c_aq_neut_mol_l: float
    kaw_t: float
    headspace_ppmv: float
    oav: float


def compute_headspace_oav(
    spec: OdorantSpec,
    conc_ug_kg: float,
    ph: float,
    temp_c: float = 20.0,
    water_fraction: float = 0.44,
    fat_fraction: float = 0.30,
) -> HeadspaceResult:
    """Compute 2-phase water/fat partitioned headspace ppm_v and OAV for a single VOC."""
    if conc_ug_kg <= 0.0:
        return HeadspaceResult(
            spec.id, 0.0, neutral_fraction(spec, ph, temp_c), 0.0, henry_kaw(spec, temp_c), 0.0, 0.0
        )

    f_neut = neutral_fraction(spec, ph, temp_c)
    c_tot_mol_l = (conc_ug_kg * 1e-6 * CHEESE_DENSITY_KG_L) / spec.mw_g_mol

    # Effective milkfat-water partition coefficient for neutral species
    k_fw = 10.0 ** (FAT_PARTITION_ALPHA * max(spec.logp, -1.0))
    denom = max(water_fraction, 0.05) + max(fat_fraction, 0.0) * f_neut * k_fw
    c_aq_neut = (f_neut * c_tot_mol_l) / denom

    kaw_t = henry_kaw(spec, temp_c)
    vm = ideal_molar_volume_l_mol(temp_c)
    y_ppmv = kaw_t * c_aq_neut * vm * 1e6
    oav = y_ppmv / spec.audited_odt_air_ppmv if spec.audited_odt_air_ppmv > 0.0 else 0.0

    return HeadspaceResult(
        odorant_id=spec.id,
        conc_ug_kg=float(conc_ug_kg),
        neutral_frac=float(f_neut),
        c_aq_neut_mol_l=float(c_aq_neut),
        kaw_t=float(kaw_t),
        headspace_ppmv=float(y_ppmv),
        oav=float(oav),
    )


def compute_nh3_headspace_ppmv(
    tan_mM: float,
    ph: float,
    temp_c: float,
    specs: dict[str, OdorantSpec] | None = None,
) -> float:
    """Compute pH-speciated NH3 headspace concentration [ppm_v] from aqueous TAN [mM]."""
    if tan_mM <= 0.0:
        return 0.0
    if specs is not None and "ammonia" in specs:
        nh3_spec = specs["ammonia"]
        kaw_t = henry_kaw(nh3_spec, temp_c)
    else:
        temp_k = temp_c + 273.15
        kaw_t = 6.8e-4 * math.exp(-4500.0 * (1.0 / temp_k - 1.0 / 298.15))

    pka_t = ammonia_pka(temp_c)
    f_nh3 = 1.0 / (1.0 + 10.0 ** (pka_t - ph))
    c_nh3_mol_l = (tan_mM * 1e-3) * f_nh3
    vm = ideal_molar_volume_l_mol(temp_c)
    return float(kaw_t * c_nh3_mol_l * vm * 1e6)


def compute_profile_headspace(
    concentrations_ug_kg: dict[str, float],
    ph: float,
    temp_c: float = 20.0,
    water_fraction: float = 0.44,
    fat_fraction: float = 0.30,
    specs: dict[str, OdorantSpec] | None = None,
) -> dict[str, HeadspaceResult]:
    """Compute headspace ppm_v and OAV across all registered odorants."""
    all_specs = specs if specs is not None else load_odorant_specs()
    out: dict[str, HeadspaceResult] = {}
    for oid, spec in all_specs.items():
        conc = float(concentrations_ug_kg.get(oid, 0.0))
        out[oid] = compute_headspace_oav(
            spec=spec,
            conc_ug_kg=conc,
            ph=ph,
            temp_c=temp_c,
            water_fraction=water_fraction,
            fat_fraction=fat_fraction,
        )
    return out
