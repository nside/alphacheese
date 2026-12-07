"""Dimensional SI unit checker and deterministic canonical normalizer for `curdl`."""

from __future__ import annotations

import math

from alphacheese_py.curdl.ast import ExprNode, NumberNode, QuantityNode
from alphacheese_py.curdl.errors import CurdlUnitError, SourceSpan

NACL_MOLAR_MASS_G_MOL = 58.44

_LENGTH_FACTORS_TO_MM: dict[str, float] = {
    "m": 1000.0,
    "cm": 10.0,
    "mm": 1.0,
    "um": 1e-3,
}

_TIME_FACTORS_TO_H: dict[str, float] = {
    "s": 1.0 / 3600.0,
    "min": 1.0 / 60.0,
    "h": 1.0,
    "hr": 1.0,
    "d": 24.0,
}

_CONC_FACTORS_TO_MM: dict[str, float] = {
    "mM": 1.0,
    "mmol/L": 1.0,
    "M": 1000.0,
    "mol/L": 1000.0,
    "uM": 1e-3,
}

_BIOMASS_FACTORS_TO_GDW_L: dict[str, float] = {
    "g-dw/L": 1.0,
    "g/L": 1.0,
    "mg-dw/L": 1e-3,
    "mg/L": 1e-3,
}

_GAS_PPM_FACTORS_TO_PPMV: dict[str, float] = {
    "ppm": 1.0,
    "ppmv": 1.0,
    "ppb": 1e-3,
    "ppbv": 1e-3,
}

_RATE_FACTORS_TO_PER_H: dict[str, float] = {
    "h^-1": 1.0,
    "/h": 1.0,
    "d^-1": 1.0 / 24.0,
    "/d": 1.0 / 24.0,
    "s^-1": 3600.0,
    "/s": 3600.0,
}

_UPTAKE_FLUX_FACTORS: dict[str, float] = {
    "mmol/g-dw/h": 1.0,
    "mmol/gDW/h": 1.0,
    "umol/g-dw/h": 1e-3,
    "umol/gDW/h": 1e-3,
}

_VOC_RATE_FACTORS: dict[str, float] = {
    "ug/g-dw/h": 1.0,
    "ug/gDW/h": 1.0,
    "mg/g-dw/h": 1000.0,
    "mg/gDW/h": 1000.0,
}


def canonical_float(x: float, span: SourceSpan | None = None) -> float:
    """Normalize finite floats deterministically (`-0.0 -> 0.0`, 12 significant digits)."""
    if math.isnan(x) or math.isinf(x):
        raise CurdlUnitError(f"Non-finite float not allowed: {x}", span)
    if x == 0.0:
        return 0.0
    return float(f"{x:.12g}")


def to_celsius(temp_k: float, span: SourceSpan | None = None) -> float:
    """Convert Kelvin to canonical Celsius avoiding IEEE-754 `-273.15` drift."""
    return canonical_float(round(temp_k - 273.15, 9), span=span)


def _require_quantity(node: ExprNode, dimension: str) -> QuantityNode:
    if isinstance(node, QuantityNode):
        if math.isnan(node.value) or math.isinf(node.value):
            raise CurdlUnitError(f"Non-finite quantity in {dimension}: {node.raw}", node.span)
        return node
    if isinstance(node, NumberNode):
        raise CurdlUnitError(
            f"Expected {dimension} quantity with unit, got bare number {node.raw}",
            node.span,
        )
    raise CurdlUnitError(f"Expected {dimension} quantity, got {type(node).__name__}", node.span)


def normalize_length_mm(node: ExprNode) -> float:
    q = _require_quantity(node, "length")
    factor = _LENGTH_FACTORS_TO_MM.get(q.unit)
    if factor is None:
        raise CurdlUnitError(
            f"Invalid length unit {q.unit!r} (expected one of {sorted(_LENGTH_FACTORS_TO_MM)})",
            q.span,
        )
    return canonical_float(q.value * factor, q.span)


def normalize_time_h(node: ExprNode) -> float:
    q = _require_quantity(node, "time")
    factor = _TIME_FACTORS_TO_H.get(q.unit)
    if factor is None:
        raise CurdlUnitError(
            f"Invalid time unit {q.unit!r} (expected one of {sorted(_TIME_FACTORS_TO_H)})",
            q.span,
        )
    return canonical_float(q.value * factor, q.span)


def normalize_temperature_k(node: ExprNode) -> float:
    q = _require_quantity(node, "temperature")
    if q.unit == "C":
        k = q.value + 273.15
    elif q.unit == "K":
        k = q.value
    else:
        raise CurdlUnitError(
            f"Invalid temperature unit {q.unit!r} (expected 'C' or 'K')",
            q.span,
        )
    if math.isnan(k) or math.isinf(k) or k < 0.0:
        raise CurdlUnitError(
            f"Temperature below absolute zero (0 K): {q.raw}",
            q.span,
        )
    return canonical_float(k, q.span)


def normalize_temperature_c(node: ExprNode) -> float:
    return to_celsius(normalize_temperature_k(node), span=node.span)


def normalize_fraction(node: ExprNode) -> float:
    if isinstance(node, QuantityNode):
        if node.unit != "%":
            raise CurdlUnitError(
                f"Invalid fraction unit {node.unit!r} (expected '%' or dimensionless ratio)",
                node.span,
            )
        val = node.value * 0.01
    elif isinstance(node, NumberNode):
        val = node.value
    else:
        raise CurdlUnitError(
            f"Expected fraction ratio or '%', got {type(node).__name__}",
            node.span,
        )
    if math.isnan(val) or math.isinf(val) or not (0.0 <= val <= 1.0):
        raise CurdlUnitError(
            f"Fraction must be in [0, 1], got {val}",
            node.span,
        )
    return canonical_float(val, node.span)


def normalize_humidity_pct(node: ExprNode) -> float:
    q = _require_quantity(node, "humidity_pct")
    if q.unit != "%":
        raise CurdlUnitError(
            f"Relative humidity requires '%' unit, got {q.unit!r}",
            q.span,
        )
    if not (0.0 < q.value <= 100.0):
        raise CurdlUnitError(
            f"Relative humidity must be in (0%, 100%], got {q.raw}",
            q.span,
        )
    return canonical_float(q.value, q.span)


def normalize_concentration_mM(node: ExprNode) -> float:
    q = _require_quantity(node, "concentration")
    factor = _CONC_FACTORS_TO_MM.get(q.unit)
    if factor is None:
        raise CurdlUnitError(
            f"Invalid concentration unit {q.unit!r} "
            f"(expected one of {sorted(_CONC_FACTORS_TO_MM)})",
            q.span,
        )
    return canonical_float(q.value * factor, q.span)


def normalize_nacl_mM(node: ExprNode) -> float:
    q = _require_quantity(node, "nacl_conc")
    if q.unit == "%":
        if q.value < 0.0 or q.value > 100.0:
            raise CurdlUnitError(
                f"NaCl percentage must be in [0%, 100%], got {q.raw}",
                q.span,
            )
        return canonical_float(q.value * 10000.0 / NACL_MOLAR_MASS_G_MOL, q.span)
    factor = _CONC_FACTORS_TO_MM.get(q.unit)
    if factor is None:
        raise CurdlUnitError(
            f"Invalid NaCl concentration unit {q.unit!r} "
            f"(expected '%' or one of {sorted(_CONC_FACTORS_TO_MM)})",
            q.span,
        )
    return canonical_float(q.value * factor, q.span)


def normalize_biomass_gdw_l(node: ExprNode) -> float:
    q = _require_quantity(node, "biomass_conc")
    factor = _BIOMASS_FACTORS_TO_GDW_L.get(q.unit)
    if factor is None:
        raise CurdlUnitError(
            f"Invalid biomass unit {q.unit!r} "
            f"(expected one of {sorted(_BIOMASS_FACTORS_TO_GDW_L)})",
            q.span,
        )
    return canonical_float(q.value * factor, q.span)


def normalize_gas_ppmv(node: ExprNode) -> float:
    q = _require_quantity(node, "gas_ppm")
    factor = _GAS_PPM_FACTORS_TO_PPMV.get(q.unit)
    if factor is None:
        raise CurdlUnitError(
            f"Invalid gas concentration unit {q.unit!r} "
            f"(expected one of {sorted(_GAS_PPM_FACTORS_TO_PPMV)})",
            q.span,
        )
    return canonical_float(q.value * factor, q.span)


def normalize_rate_per_h(node: ExprNode) -> float:
    q = _require_quantity(node, "rate_per_time")
    factor = _RATE_FACTORS_TO_PER_H.get(q.unit)
    if factor is None:
        raise CurdlUnitError(
            f"Invalid rate unit {q.unit!r} (expected one of {sorted(_RATE_FACTORS_TO_PER_H)})",
            q.span,
        )
    return canonical_float(q.value * factor, q.span)


def normalize_uptake_flux(node: ExprNode) -> float:
    q = _require_quantity(node, "uptake_flux")
    factor = _UPTAKE_FLUX_FACTORS.get(q.unit)
    if factor is None:
        raise CurdlUnitError(
            f"Invalid uptake flux unit {q.unit!r} "
            f"(expected one of {sorted(_UPTAKE_FLUX_FACTORS)})",
            q.span,
        )
    return canonical_float(q.value * factor, q.span)


def normalize_voc_rate(node: ExprNode) -> float:
    q = _require_quantity(node, "voc_rate")
    factor = _VOC_RATE_FACTORS.get(q.unit)
    if factor is None:
        raise CurdlUnitError(
            f"Invalid VOC rate unit {q.unit!r} (expected one of {sorted(_VOC_RATE_FACTORS)})",
            q.span,
        )
    return canonical_float(q.value * factor, q.span)


def infer_curve_dimension(node: ExprNode) -> str:
    """Infer whether a scalar quantity belongs to `temperature` or `humidity_pct` or `nacl_conc`."""
    q = _require_quantity(node, "curve value")
    if q.unit in ("C", "K"):
        return "temperature"
    if q.unit == "%":
        return "percent_ambiguous"
    if q.unit in _CONC_FACTORS_TO_MM:
        return "nacl_conc"
    raise CurdlUnitError(
        f"Unit {q.unit!r} is not supported in time curves (expected C/K, %, or concentration)",
        q.span,
    )
