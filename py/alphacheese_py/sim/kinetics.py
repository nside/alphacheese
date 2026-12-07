"""Species cardinal (T, pH, a_w) inhibition and fair-share Monod uptake kinetics."""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path

from alphacheese_py.paths import registry_dir


@dataclass(frozen=True)
class StrainKinetics:
    strain_id: str
    t_min: float
    t_opt: float
    t_max: float
    ph_min: float
    ph_opt: float
    ph_max: float
    aw_min: float
    aw_opt: float
    v_max: dict[str, float]
    ks: dict[str, float]
    decay_rate_h: float
    proteolysis_rate: float
    lipolysis_rate: float
    voc_rates_ug_gdw_h: dict[str, float]


def load_strain_kinetics(path: Path | None = None) -> dict[str, StrainKinetics]:
    p = path or (registry_dir() / "strain_kinetics.toml")
    with p.open("rb") as f:
        raw = tomllib.load(f)

    out: dict[str, StrainKinetics] = {}
    for sid, cfg in raw["strains"].items():
        out[sid] = StrainKinetics(
            strain_id=sid,
            t_min=float(cfg["t_min"]),
            t_opt=float(cfg["t_opt"]),
            t_max=float(cfg["t_max"]),
            ph_min=float(cfg["ph_min"]),
            ph_opt=float(cfg["ph_opt"]),
            ph_max=float(cfg["ph_max"]),
            aw_min=float(cfg["aw_min"]),
            aw_opt=float(cfg["aw_opt"]),
            v_max={
                "lactose": float(cfg["v_max_lactose"]),
                "lactate": float(cfg["v_max_lactate"]),
                "o2": float(cfg["v_max_o2"]),
                "nh4": float(cfg["v_max_nh4"]),
                "citrate": float(cfg["v_max_citrate"]),
            },
            ks={
                "lactose": float(cfg["ks_lactose"]),
                "lactate": float(cfg["ks_lactate"]),
                "o2": float(cfg["ks_o2"]),
                "nh4": float(cfg["ks_nh4"]),
                "citrate": float(cfg["ks_citrate"]),
            },
            decay_rate_h=float(cfg["decay_rate_h"]),
            proteolysis_rate=float(cfg["proteolysis_rate"]),
            lipolysis_rate=float(cfg["lipolysis_rate"]),
            voc_rates_ug_gdw_h={k: float(v) for k, v in cfg.get("voc_rates_ug_gdw_h", {}).items()},
        )
    return out


def rosso_cardinal(x: float, x_min: float, x_opt: float, x_max: float) -> float:
    """Rosso (1995) cardinal environmental activity factor in [0, 1]."""
    if x <= x_min or x >= x_max:
        return 0.0
    num = (x - x_max) * ((x - x_min) ** 2)
    den = (x_opt - x_min) * (
        (x_opt - x_min) * (x - x_opt) - (x_opt - x_max) * (x_opt + x_min - 2.0 * x)
    )
    if den == 0.0:
        return 0.0
    return float(max(0.0, min(1.0, num / den)))


def rosso_aw(aw: float, aw_min: float, aw_opt: float, aw_max: float = 1.0001) -> float:
    """Rosso cardinal activity factor for water activity a_w."""
    if aw <= aw_min:
        return 0.0
    if aw >= aw_opt:
        return 1.0
    return rosso_cardinal(aw, aw_min, aw_opt, aw_max)


def environmental_activity(kin: StrainKinetics, temp_c: float, ph: float, aw: float) -> float:
    """Combined multiplicative cardinal inhibition gamma(T) * gamma(pH) * gamma(a_w)."""
    g_t = rosso_cardinal(temp_c, kin.t_min, kin.t_opt, kin.t_max)
    if g_t <= 0.0:
        return 0.0
    g_ph = rosso_cardinal(ph, kin.ph_min, kin.ph_opt, kin.ph_max)
    if g_ph <= 0.0:
        return 0.0
    g_aw = rosso_aw(aw, kin.aw_min, kin.aw_opt)
    return g_t * g_ph * g_aw


def monod_uptake_cap(
    v_max: float,
    ks: float,
    conc_mM: float,
    gamma_env: float,
    fair_share_cap: float,
) -> float:
    """Compute positive uptake cap [mmol/(gDW*h)] combining Monod, gamma, and fair-share."""
    if v_max <= 0.0 or conc_mM <= 0.0 or gamma_env <= 0.0 or fair_share_cap <= 0.0:
        return 0.0
    v_kin = gamma_env * v_max * (conc_mM / (ks + conc_mM))
    return float(min(v_kin, fair_share_cap))


def thermal_death_rate_per_h(kin: StrainKinetics, temp_c: float) -> float:
    """Bigelow D/z-value thermal death rate [h^-1] above species t_max."""
    if temp_c <= kin.t_max:
        return 0.0
    t_ref = kin.t_max + 18.0
    d_ref_h = 0.25
    z_c = 6.0
    d_t = d_ref_h * (10.0 ** ((t_ref - temp_c) / z_c))
    k_death = math.log(10.0) / max(d_t, 1e-9)
    ramp = min(1.0, max(0.0, (temp_c - kin.t_max) / 2.0))
    return float(k_death * ramp)
