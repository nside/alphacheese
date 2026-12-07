"""Charge-balance + 3-site casein/CCP/phosphate buffer pH solver for milk and cheese curd."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from alphacheese_py.sim.partitioning import ammonia_pka


@dataclass(frozen=True)
class CaseinBufferParams:
    """Three-site milk/curd casein + colloidal calcium phosphate + inorganic phosphate buffer.

    Calibrated to bovine milk/curd titration curves (Lucey & Fox 1993; Salaun et al. 2005):
      - Fresh milk (lactate=1.5 mM, citrate=9.0 mM, nh4=1.5 mM) -> pH 6.65
      - 120-140 mM L-lactate (24h homolactic acidification) -> pH 5.06-5.21
      - Rind yeast lactate depletion (lactate ~25 mM, nh4 ~5 mM) -> pH 6.48
      - Rind smear NH4 accumulation (lactate ~5 mM, nh4 25-45 mM) -> pH 7.28-7.61
      - Swiss propionic conversion (lac=40, ppa=45, ac=20 mM) -> pH 5.59
    """

    c_buf1_mM: float = 165.0  # CCP / casein carboxyl-His buffer peak near pH 5.15
    pka_buf1: float = 5.15
    c_buf2_mM: float = 50.0  # casein seryl-phosphate buffer near pH 6.55
    pka_buf2: float = 6.55
    c_buf3_mM: float = 80.0  # secondary phosphate / basic residue alkaline buffer near pH 7.55
    pka_buf3: float = 7.55
    q_fixed_mM: float = 220.65  # fixed mineral cations (Ca2+, Mg2+, K+, Na+ minus Cl-)


DEFAULT_BUFFER = CaseinBufferParams()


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
    w = np.clip(moisture_frac, 0.15, 0.92)
    aw_matrix = 1.0 - 0.014 * ((1.0 - w) / w)
    salt_pct_aq = (nacl_mM * 58.44e-3) / 10.0
    aw_salt_drop = 0.00585 * salt_pct_aq
    return np.clip(aw_matrix - aw_salt_drop, 0.72, 0.998)


def equilibrium_surface_moisture(rh_percent: float, base_moisture: float = 0.50) -> float:
    """Empirical cheese rind moisture sorption equilibrium with cave relative humidity [:rh]."""
    rh = max(50.0, min(99.5, float(rh_percent))) / 100.0
    target = base_moisture * math.pow(rh / 0.94, 1.35)
    return float(min(max(target, 0.22), 0.62))
