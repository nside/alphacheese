"""Charge-balance + 3-site casein/CCP/phosphate buffer pH solver for milk and cheese curd."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from alphacheese_py.sim.partitioning import ammonia_pka


@dataclass(frozen=True)
class CaseinBufferParams:
    """Three-site pressed-curd casein + colloidal calcium phosphate + inorganic phosphate buffer.

    Calibrated to bovine pressed-curd titration curves (~2.75x milk protein/CCP density):
      - Fresh curd/milk (lactate=1.5 mM, citrate=9.0 mM, nh4=1.5 mM) -> pH 6.65-6.66
      - 330-355 mM L-lactate (24h homolactic acidification) -> pH 5.10-5.18
      - Rind yeast lactate depletion + NH4 accumulation (lactate=15, nh4=25 mM) -> pH ~6.80
      - Swiss propionic conversion (lac=110, ppa=120, ac=60 mM) -> pH ~5.44
    """

    c_buf1_mM: float = 455.0  # CCP / casein carboxyl-His buffer peak near pH 5.15
    pka_buf1: float = 5.15
    c_buf2_mM: float = 138.0  # casein seryl-phosphate buffer near pH 6.55
    pka_buf2: float = 6.55
    c_buf3_mM: float = 220.0  # secondary phosphate / basic residue alkaline buffer near pH 7.55
    pka_buf3: float = 7.55
    q_fixed_mM: float = 568.05  # fixed mineral cations (Ca2+, Mg2+, K+, Na+ minus Cl-)


DEFAULT_BUFFER = CaseinBufferParams()
K_MATRIX_AW: float = 0.016


def scaled_buffer_params(
    scale: float,
    base: CaseinBufferParams = DEFAULT_BUFFER,
) -> CaseinBufferParams:
    """Scale 3-site casein/CCP buffer capacity while keeping fresh-curd initial pH invariant."""
    s = float(scale)
    if s <= 0.0:
        raise ValueError(f"buffer_capacity_scale must be > 0, got {scale}")
    if abs(s - 1.0) <= 1e-12:
        return base
    # Anchor fresh milk/curd charge balance at reference pH (~6.655)
    ph_ref = solve_ph_scalar(
        lactate_mM=1.5,
        nh4_mM=1.5,
        acetate_mM=0.2,
        propionate_mM=0.0,
        citrate_mM=9.0,
        temp_c=20.0,
        buf=base,
    )
    q_buf_ref = (
        -base.c_buf1_mM / (1.0 + 10.0 ** (base.pka_buf1 - ph_ref))
        - base.c_buf2_mM / (1.0 + 10.0 ** (base.pka_buf2 - ph_ref))
        - base.c_buf3_mM / (1.0 + 10.0 ** (base.pka_buf3 - ph_ref))
    )
    return CaseinBufferParams(
        c_buf1_mM=base.c_buf1_mM * s,
        pka_buf1=base.pka_buf1,
        c_buf2_mM=base.c_buf2_mM * s,
        pka_buf2=base.pka_buf2,
        c_buf3_mM=base.c_buf3_mM * s,
        pka_buf3=base.pka_buf3,
        q_fixed_mM=base.q_fixed_mM + (1.0 - s) * q_buf_ref,
    )


def solve_ph_scalar(
    lactate_mM: float,
    nh4_mM: float,
    acetate_mM: float = 0.2,
    propionate_mM: float = 0.0,
    citrate_mM: float = 9.0,
    temp_c: float = 20.0,
    buf: CaseinBufferParams = DEFAULT_BUFFER,
) -> float:
    """Solve local aqueous pH via electroneutrality root finding in [3.0, 9.5]."""
    pka_nh4 = ammonia_pka(temp_c)

    def net_charge_mM(ph: float) -> float:
        h_mM = 1000.0 * (10.0 ** (-ph))
        oh_mM = 1000.0 * (10.0 ** (ph - 14.0))

        # Positively charged NH4+
        q_nh4 = nh4_mM / (1.0 + 10.0 ** (ph - pka_nh4))

        # Negatively charged organic acid anions
        q_lac = -lactate_mM / (1.0 + 10.0 ** (3.86 - ph))
        q_ac = -acetate_mM / (1.0 + 10.0 ** (4.76 - ph))
        q_prop = -propionate_mM / (1.0 + 10.0 ** (4.87 - ph))

        # Citrate triprotic (pKa 3.13, 4.76, 6.40)
        k1 = 10.0 ** (ph - 3.13)
        k2 = 10.0 ** (2.0 * ph - 7.89)
        k3 = 10.0 ** (3.0 * ph - 14.29)
        z_cit = (k1 + 2.0 * k2 + 3.0 * k3) / (1.0 + k1 + k2 + k3)
        q_cit = -citrate_mM * z_cit

        # Effective anionic charge of 3-site casein/CCP/phosphate buffer
        q_b1 = -buf.c_buf1_mM / (1.0 + 10.0 ** (buf.pka_buf1 - ph))
        q_b2 = -buf.c_buf2_mM / (1.0 + 10.0 ** (buf.pka_buf2 - ph))
        q_b3 = -buf.c_buf3_mM / (1.0 + 10.0 ** (buf.pka_buf3 - ph))

        return (
            h_mM
            - oh_mM
            + buf.q_fixed_mM
            + q_nh4
            + q_lac
            + q_ac
            + q_prop
            + q_cit
            + q_b1
            + q_b2
            + q_b3
        )

    f_lo = net_charge_mM(3.0)
    f_hi = net_charge_mM(9.5)
    if f_lo <= 0.0:
        return 3.0
    if f_hi >= 0.0:
        return 9.5
    return float(brentq(net_charge_mM, 3.0, 9.5, xtol=1e-4, maxiter=50))


def solve_ph_profile(
    lactate_mM: np.ndarray,
    nh4_mM: np.ndarray,
    acetate_mM: np.ndarray,
    propionate_mM: np.ndarray,
    citrate_mM: np.ndarray,
    temp_c: float = 20.0,
    buf: CaseinBufferParams = DEFAULT_BUFFER,
) -> np.ndarray:
    """Solve pH across all 1D spatial shells."""
    n = lactate_mM.shape[0]
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        out[i] = solve_ph_scalar(
            lactate_mM=float(lactate_mM[i]),
            nh4_mM=float(nh4_mM[i]),
            acetate_mM=float(acetate_mM[i]),
            propionate_mM=float(propionate_mM[i]),
            citrate_mM=float(citrate_mM[i]),
            temp_c=temp_c,
            buf=buf,
        )
    return out


def aw_from_moisture_and_nacl(moisture_frac: np.ndarray, nacl_mM: np.ndarray) -> np.ndarray:
    """Compute local water activity a_w from moisture mass fraction and NaCl [mM aqueous]."""
    w = np.clip(moisture_frac, 0.12, 0.92)
    aw_matrix = 1.0 - K_MATRIX_AW * ((1.0 - w) / w)
    salt_pct_aq = (np.maximum(nacl_mM, 0.0) * 58.44e-3) / 10.0
    aw_salt_drop = 0.00585 * salt_pct_aq
    return np.clip(aw_matrix - aw_salt_drop, 0.72, 0.998)


def equilibrium_surface_moisture(
    rh_percent: float,
    base_moisture: float = 0.50,
    nacl_mM: float = 20.0,
    nacl_mmol_per_kg: float | None = None,
) -> float:
    """Thermodynamically coupled surface moisture equilibrium solving a_w(w_eq, NaCl) = RH/100."""
    _ = base_moisture  # kept for backward-compatible signature
    aw_star = min(max(float(rh_percent) / 100.0, 0.72), 0.998)
    if nacl_mmol_per_kg is not None:
        aw_salt_coeff = 0.00585 * 58.44e-4 * max(0.0, float(nacl_mmol_per_kg))
        denom = max(1.0 + K_MATRIX_AW - aw_star, 1e-4)
        w_eq = (K_MATRIX_AW + aw_salt_coeff) / denom
    else:
        salt_pct_aq = (max(0.0, float(nacl_mM)) * 58.44e-3) / 10.0
        aw_salt_drop = 0.00585 * salt_pct_aq
        denom = max(1.0 + K_MATRIX_AW - aw_star - aw_salt_drop, 1e-4)
        w_eq = K_MATRIX_AW / denom
    return float(min(max(w_eq, 0.12), 0.90))
