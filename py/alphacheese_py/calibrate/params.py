"""Parameter specifications, smooth transforms, and kinetics overrides for Bayesian calibration."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from alphacheese_py.sim.kinetics import StrainKinetics, load_strain_kinetics


@dataclass(frozen=True)
class ParameterSpec:
    """Bounded prior specification for a single calibratable physical/kinetic parameter."""

    name: str
    description: str
    unit: str
    default: float
    low: float
    high: float
    prior_u_std: float = 0.55  # prior std in unconstrained logit space

    def __post_init__(self) -> None:
        if not (self.low < self.default < self.high):
            raise ValueError(
                f"Parameter '{self.name}': default={self.default} must lie strictly inside "
                f"({self.low}, {self.high})"
            )
        if self.prior_u_std <= 0.0:
            raise ValueError(f"Parameter '{self.name}': prior_u_std must be > 0")

    def to_u(self, value: float) -> float:
        """Map bounded physical value in (low, high) -> unconstrained real u via logit."""
        eps = 1e-6
        frac = (float(value) - self.low) / (self.high - self.low)
        frac = min(max(frac, eps), 1.0 - eps)
        return float(math.log(frac / (1.0 - frac)))

    def from_u(self, u: float) -> float:
        """Map unconstrained real u -> bounded physical value in (low, high) via sigmoid."""
        u_clamped = min(max(float(u), -12.0), 12.0)
        sig = 1.0 / (1.0 + math.exp(-u_clamped))
        return float(self.low + sig * (self.high - self.low))

    @property
    def prior_u_mean(self) -> float:
        return self.to_u(self.default)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "unit": self.unit,
            "default": self.default,
            "low": self.low,
            "high": self.high,
            "prior_u_mean": round(self.prior_u_mean, 6),
            "prior_u_std": self.prior_u_std,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ParameterSpec:
        return cls(
            name=str(raw["name"]),
            description=str(raw["description"]),
            unit=str(raw["unit"]),
            default=float(raw["default"]),
            low=float(raw["low"]),
            high=float(raw["high"]),
            prior_u_std=float(raw["prior_u_std"]),
        )


# Identifiable 10-parameter M4a calibration vector directly constrained by mi_cheese + TANGO
DEFAULT_CALIBRATION_SPECS: tuple[ParameterSpec, ...] = (
    ParameterSpec(
        name="ll_v_max_lactose",
        description="L. lactis maximum lactose uptake rate",
        unit="mmol/(gDW*h)",
        default=9.0,
        low=1.5,
        high=24.0,
        prior_u_std=0.65,
    ),
    ParameterSpec(
        name="ll_ph_min",
        description="L. lactis lower pH cardinal tolerance",
        unit="pH",
        default=4.55,
        low=4.05,
        high=5.10,
        prior_u_std=0.55,
    ),
    ParameterSpec(
        name="ll_decay_rate_h",
        description="L. lactis autolysis / stationary death rate",
        unit="h^-1",
        default=0.0008,
        low=0.00005,
        high=0.0045,
        prior_u_std=0.75,
    ),
    ParameterSpec(
        name="st_v_max_lactose",
        description="S. thermophilus maximum lactose uptake rate",
        unit="mmol/(gDW*h)",
        default=8.0,
        low=1.5,
        high=22.0,
        prior_u_std=0.65,
    ),
    ParameterSpec(
        name="st_decay_rate_h",
        description="S. thermophilus autolysis / stationary death rate",
        unit="h^-1",
        default=0.0010,
        low=0.00005,
        high=0.0045,
        prior_u_std=0.75,
    ),
    ParameterSpec(
        name="lp_v_max_lactose",
        description="L. plantarum maximum lactose uptake rate",
        unit="mmol/(gDW*h)",
        default=6.0,
        low=0.5,
        high=18.0,
        prior_u_std=0.70,
    ),
    ParameterSpec(
        name="lp_ph_min",
        description="L. plantarum lower pH cardinal tolerance",
        unit="pH",
        default=4.35,
        low=3.60,
        high=5.75,
        prior_u_std=0.70,
    ),
    ParameterSpec(
        name="pf_v_max_lactate",
        description="P. freudenreichii Wood-Werkman L-lactate uptake rate",
        unit="mmol/(gDW*h)",
        default=5.5,
        low=0.5,
        high=18.0,
        prior_u_std=0.70,
    ),
    ParameterSpec(
        name="proteolysis_scale",
        description="Global Layer B casein proteolysis rate multiplier",
        unit="dimensionless",
        default=1.0,
        low=0.10,
        high=5.0,
        prior_u_std=0.65,
    ),
    ParameterSpec(
        name="buffer_capacity_scale",
        description="Pressed-curd 3-site casein/CCP buffer capacity multiplier",
        unit="dimensionless",
        default=1.0,
        low=0.55,
        high=1.80,
        prior_u_std=0.45,
    ),
)


def u_vector_to_params(
    u: np.ndarray,
    specs: tuple[ParameterSpec, ...] = DEFAULT_CALIBRATION_SPECS,
) -> dict[str, float]:
    if len(u) != len(specs):
        raise ValueError(f"Expected u length {len(specs)}, got {len(u)}")
    return {sp.name: sp.from_u(float(u[i])) for i, sp in enumerate(specs)}


def params_to_u_vector(
    params: dict[str, float],
    specs: tuple[ParameterSpec, ...] = DEFAULT_CALIBRATION_SPECS,
) -> np.ndarray:
    return np.array(
        [sp.to_u(float(params.get(sp.name, sp.default))) for sp in specs],
        dtype=np.float64,
    )


def default_params_dict(
    specs: tuple[ParameterSpec, ...] = DEFAULT_CALIBRATION_SPECS,
) -> dict[str, float]:
    return {sp.name: sp.default for sp in specs}


def apply_params_to_kinetics(
    params: dict[str, float],
    base_kinetics: dict[str, StrainKinetics] | None = None,
) -> tuple[dict[str, StrainKinetics], float]:
    """Return `(kinetics_overrides, buffer_capacity_scale)` for a parameter sample."""
    base = base_kinetics if base_kinetics is not None else load_strain_kinetics()
    prot_scale = float(params.get("proteolysis_scale", 1.0))
    buf_scale = float(params.get("buffer_capacity_scale", 1.0))

    overrides: dict[str, StrainKinetics] = {}
    for sid, kin in base.items():
        v_max = dict(kin.v_max)
        ph_min = kin.ph_min
        decay = kin.decay_rate_h
        prot = kin.proteolysis_rate * prot_scale

        if sid in ("lactococcus_lactis_inf517", "lactococcus_lactis_chcc10675"):
            if "ll_v_max_lactose" in params:
                v_max["lactose"] = float(params["ll_v_max_lactose"])
            if "ll_ph_min" in params:
                ph_min = float(params["ll_ph_min"])
            if "ll_decay_rate_h" in params:
                decay = float(params["ll_decay_rate_h"])
        elif sid == "streptococcus_thermophilus_chcc4895":
            if "st_v_max_lactose" in params:
                v_max["lactose"] = float(params["st_v_max_lactose"])
            if "st_decay_rate_h" in params:
                decay = float(params["st_decay_rate_h"])
        elif sid == "lactiplantibacillus_plantarum_tango":
            if "lp_v_max_lactose" in params:
                v_max["lactose"] = float(params["lp_v_max_lactose"])
            if "lp_ph_min" in params:
                ph_min = float(params["lp_ph_min"])
        elif sid == "propionibacterium_freudenreichii_tango":
            if "pf_v_max_lactate" in params:
                v_max["lactate"] = float(params["pf_v_max_lactate"])

        overrides[sid] = replace(
            kin,
            ph_min=ph_min,
            v_max=v_max,
            decay_rate_h=decay,
            proteolysis_rate=prot,
        )

    return overrides, buf_scale
