"""Pure, total declarative evaluator and static cycle checker for `curdl`."""

from __future__ import annotations

import csv
import itertools
from dataclasses import dataclass, replace
from pathlib import Path

from alphacheese_py import paths
from alphacheese_py.curdl.ast import (
    BoolNode,
    ExprNode,
    KeywordNode,
    ListNode,
    NumberNode,
    QuantityNode,
    StringNode,
    SymbolNode,
    VecNode,
)
from alphacheese_py.curdl.errors import (
    CurdlCycleError,
    CurdlEvalError,
    CurdlSecurityError,
    CurdlUnitError,
    CurdlValidationError,
    SourceSpan,
)
from alphacheese_py.curdl.parser import parse
from alphacheese_py.curdl.security import (
    canonical_cultures_stdlib_path,
    validate_culture_security,
    validate_guards,
    validate_recipe_security,
)
from alphacheese_py.curdl.units import (
    canonical_float,
    normalize_biomass_gdw_l,
    normalize_concentration_mM,
    normalize_fraction,
    normalize_gas_ppmv,
    normalize_humidity_pct,
    normalize_length_mm,
    normalize_nacl_mM,
    normalize_rate_per_h,
    normalize_temperature_c,
    normalize_time_h,
    normalize_uptake_flux,
    normalize_voc_rate,
)
from alphacheese_py.ingest.downloader import load_allowlist
from alphacheese_py.sim.grid import compute_max_depth_mm

_SOLUTE_KINETIC_KEYS = ("lactose", "lactate", "o2", "nh4", "citrate")

_SAFETY_TIER_MAP = {
    "qps-recommended": "QPS_RECOMMENDED",
    "traditional-dairy": "TRADITIONAL_DAIRY",
    "filamentous-fungi-strain-curated": "FILAMENTOUS_FUNGI_STRAIN_CURATED",
    "QPS_RECOMMENDED": "QPS_RECOMMENDED",
    "TRADITIONAL_DAIRY": "TRADITIONAL_DAIRY",
    "FILAMENTOUS_FUNGI_STRAIN_CURATED": "FILAMENTOUS_FUNGI_STRAIN_CURATED",
}

_HEAD_OPS = frozenset(
    {
        "use",
        "def",
        "culture",
        "recipe",
        "geometry",
        "substrate",
        "consortium",
        "schedule",
        "stage",
        "strain",
        "guards",
        "sweep",
        "ramp",
        "pulse",
        "every",
        "brine",
    }
)


@dataclass(frozen=True)
class CultureDef:
    name: str
    strain_id: str
    species: str
    strain: str
    role: str
    kingdom: str
    safety_tier: str
    efsa_qps: bool
    fda_21cfr133: bool
    hdca_absent: bool
    tyrdc_absent: bool
    mycotoxin_curated: bool
    sbml_sha256: str
    t_min: float
    t_opt: float
    t_max: float
    ph_min: float
    ph_opt: float
    ph_max: float
    aw_min: float
    aw_opt: float
    decay_rate_h: float
    proteolysis_rate: float
    lipolysis_rate: float
    v_max: dict[str, float]
    ks: dict[str, float]
    voc_rates_ug_gdw_h: dict[str, float]
    origin_file: Path | None = None


@dataclass(frozen=True)
class GeometryDef:
    model: str
    half_thickness_mm: float
    n_shells: int
    surface_dz_mm: float
    diameter_mm: float | None = None
    height_mm: float | None = None
    length_mm: float | None = None
    width_mm: float | None = None
    base_mm: float | None = None
    top_mm: float = 0.0


@dataclass(frozen=True)
class SubstrateDef:
    init_lactose_mM: float
    init_citrate_mM: float
    init_nacl_mM: float
    init_moisture: float
    fat_fraction: float


@dataclass(frozen=True)
class StrainInoculum:
    culture: CultureDef
    zone: str  # "paste" | "surface" | "veins"
    inoculum_gdw_l: float


@dataclass(frozen=True)
class ConsortiumDef:
    strains: tuple[StrainInoculum, ...]


@dataclass(frozen=True)
class TimeCurve:
    """Deferred or resolved time curve (`ramp`, `pulse`, `every`)."""

    kind: str  # "ramp" | "pulse" | "every"
    dimension: str  # "temperature" | "humidity_pct" | "nacl_conc" | "wash" | "percent_ambiguous"
    data: dict
    raw_nodes: tuple[ExprNode, ...] = ()
    at_h: float | None = None
    for_h: float | None = None


@dataclass(frozen=True)
class StageDef:
    name: str
    duration_h: float
    temp_c: dict
    rh_percent: dict
    brine: dict
    o2_vein_penetration: bool
    max_dt_h: float


@dataclass(frozen=True)
class ScheduleDef:
    stages: tuple[StageDef, ...]


@dataclass(frozen=True)
class GuardsDef:
    ph_at_24h_max: float
    max_headspace_nh3_ppmv: float
    min_aw: float
    max_aw: float
    require_no_negative_mass: bool = True
    require_allowlist: bool = True


@dataclass(frozen=True)
class RecipeDef:
    id: str
    version: str
    seed: int
    expected_family: str | None
    display_name: str
    geometry: GeometryDef
    substrate: SubstrateDef
    consortium: ConsortiumDef
    schedule: ScheduleDef
    guards: GuardsDef


@dataclass(frozen=True)
class SweepAxis:
    selector: str  # without leading ':'
    values: tuple[object, ...]  # canonical JSON-serializable values
    raw_nodes: tuple[ExprNode, ...]


@dataclass(frozen=True)
class SweepPoint:
    index: int
    recipe: RecipeDef
    axes: dict[str, object]  # {":selector": canonical_value}


@dataclass(frozen=True)
class SweepDef:
    id: str
    base_recipe: RecipeDef
    axes: tuple[SweepAxis, ...]
    points: tuple[SweepPoint, ...]


@dataclass(frozen=True)
class ModuleResult:
    file: Path | None
    exports: dict[str, object]
    env: dict[str, object]
    recipes: dict[str, RecipeDef]
    sweeps: dict[str, SweepDef]
    cultures: dict[str, CultureDef]


def _load_odorant_ids() -> set[str]:
    csv_path = paths.registry_dir() / "cheese_odorants.csv"
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return {row["id"] for row in reader if row.get("id")}


def _split_kwargs(
    args: tuple[ExprNode, ...],
    allowed_kws: set[str],
    form_name: str,
    form_span: SourceSpan,
    allow_positionals: bool = False,
) -> tuple[list[ExprNode], dict[str, tuple[ExprNode, SourceSpan]]]:
    """Split positional args before keyword pairs and validate keyword names/arity."""
    pos: list[ExprNode] = []
    kw_map: dict[str, tuple[ExprNode, SourceSpan]] = {}
    i = 0
    while i < len(args) and not isinstance(args[i], KeywordNode):
        if not allow_positionals:
            raise CurdlEvalError(
                f"Unexpected positional argument in '{form_name}'",
                args[i].span,
            )
        pos.append(args[i])
        i += 1
    while i < len(args):
        kw_node = args[i]
        if not isinstance(kw_node, KeywordNode):
            raise CurdlEvalError(
                f"Expected keyword argument in '{form_name}', got {type(kw_node).__name__}",
                kw_node.span,
            )
        if kw_node.name not in allowed_kws:
            raise CurdlEvalError(
                f"Unknown keyword ':{kw_node.name}' in '{form_name}'",
                kw_node.span,
            )
        if kw_node.name in kw_map:
            raise CurdlValidationError(
                f"Duplicate keyword ':{kw_node.name}' in '{form_name}'",
                kw_node.span,
            )
        if i + 1 >= len(args):
            raise CurdlEvalError(
                f"Missing value after keyword ':{kw_node.name}' in '{form_name}'",
                kw_node.span,
            )
        kw_map[kw_node.name] = (args[i + 1], kw_node.span)
        i += 2
    return pos, kw_map


def _require_kw(
    kw_map: dict[str, tuple[ExprNode, SourceSpan]],
    key: str,
    form_name: str,
    form_span: SourceSpan,
) -> ExprNode:
    if key not in kw_map:
        raise CurdlValidationError(
            f"Missing required keyword ':{key}' in '{form_name}'",
            form_span,
        )
    return kw_map[key][0]


def _resolve_value(node: ExprNode, env: dict[str, object]) -> object:
    if isinstance(node, SymbolNode):
        if node.name not in env:
            raise CurdlEvalError(f"Unbound symbol '{node.name}'", node.span)
        return env[node.name]
    return node


def _as_bool(val: object, fallback_span: SourceSpan) -> bool:
    if isinstance(val, BoolNode):
        return val.value
    if isinstance(val, bool):
        return val
    span = getattr(val, "span", fallback_span)
    raise CurdlValidationError(f"Expected boolean, got {type(val).__name__}", span)


def _as_str(val: object, fallback_span: SourceSpan) -> str:
    if isinstance(val, StringNode):
        return val.value
    if isinstance(val, str):
        return val
    span = getattr(val, "span", fallback_span)
    raise CurdlValidationError(f"Expected string, got {type(val).__name__}", span)


def _as_kw_or_str(val: object, fallback_span: SourceSpan, normalize_dash: bool = True) -> str:
    if isinstance(val, KeywordNode):
        return val.name.replace("-", "_") if normalize_dash else val.name
    if isinstance(val, StringNode):
        return val.value
    if isinstance(val, str):
        return val
    span = getattr(val, "span", fallback_span)
    raise CurdlValidationError(f"Expected keyword or string, got {type(val).__name__}", span)


def _as_number(val: object, fallback_span: SourceSpan) -> float:
    if isinstance(val, NumberNode):
        return canonical_float(val.value, val.span)
    if isinstance(val, QuantityNode):
        raise CurdlUnitError(
            f"Expected dimensionless number, got quantity {val.raw}",
            val.span,
        )
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return canonical_float(float(val), fallback_span)
    span = getattr(val, "span", fallback_span)
    raise CurdlValidationError(f"Expected number, got {type(val).__name__}", span)


def _as_int(val: object, fallback_span: SourceSpan) -> int:
    if isinstance(val, NumberNode):
        if not val.is_int:
            raise CurdlValidationError(f"Expected integer, got {val.raw}", val.span)
        return int(val.value)
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    span = getattr(val, "span", fallback_span)
    raise CurdlValidationError(f"Expected integer, got {type(val).__name__}", span)


def _to_expr_node(val: object, span: SourceSpan) -> ExprNode:
    if isinstance(
        val,
        (
            SymbolNode,
            KeywordNode,
            StringNode,
            BoolNode,
            NumberNode,
            QuantityNode,
            ListNode,
            VecNode,
        ),
    ):
        return val
    raise CurdlValidationError(f"Expected scalar/quantity, got {type(val).__name__}", span)


def _extract_free_refs(node: ExprNode, refs: set[str], top_level: bool = False) -> None:
    """Extract free SymbolNode references, excluding binding and structural tag positions."""
    if isinstance(node, SymbolNode):
        refs.add(node.name)
        return
    if isinstance(node, VecNode):
        for item in node.items:
            _extract_free_refs(item, refs, top_level=False)
        return
    if not isinstance(node, ListNode) or not node.items:
        return

    head = node.items[0]
    if isinstance(head, SymbolNode) and head.name in _HEAD_OPS:
        op = head.name
        rest = node.items[1:]
        if op == "def":
            # (def <name> <expr>)
            for item in rest[1:]:
                _extract_free_refs(item, refs, top_level=False)
            return
        if op == "culture":
            # (culture <id> ...)
            i = 1
            while i < len(rest):
                item = rest[i]
                if isinstance(item, KeywordNode) and item.name in ("v-max", "ks", "voc-rates"):
                    if i + 1 < len(rest) and isinstance(rest[i + 1], ListNode):
                        for entry in rest[i + 1].items:
                            if isinstance(entry, ListNode) and len(entry.items) >= 2:
                                # Exclude entry key symbol at entry.items[0], recurse on value
                                for sub in entry.items[1:]:
                                    _extract_free_refs(sub, refs, top_level=False)
                            else:
                                _extract_free_refs(entry, refs, top_level=False)
                        i += 2
                        continue
                _extract_free_refs(item, refs, top_level=False)
                i += 1
            return
        if op in ("substrate", "guards"):
            # (substrate [<name_sym>] ...) / (guards [<name_sym>] ...)
            start_idx = 1 if (top_level and rest and isinstance(rest[0], SymbolNode)) else 0
            for item in rest[start_idx:]:
                _extract_free_refs(item, refs, top_level=False)
            return
        if op in ("recipe", "sweep", "geometry", "stage"):
            # Exclude first positional symbol (<id>, <model_sym>, <name_sym>)
            start_idx = 1 if (rest and isinstance(rest[0], SymbolNode)) else 0
            for item in rest[start_idx:]:
                _extract_free_refs(item, refs, top_level=False)
            return
        # consortium, schedule, strain, ramp, pulse, every, brine, use: exclude head op only
        for item in rest:
            _extract_free_refs(item, refs, top_level=False)
        return

    for item in node.items:
        _extract_free_refs(item, refs, top_level=False)


def _top_level_def_name(node: ListNode) -> str | None:
    """Return the bound top-level name for defining forms, or None."""
    if not node.items or not isinstance(node.items[0], SymbolNode):
        return None
    op = node.items[0].name
    if op in ("def", "culture", "recipe", "sweep"):
        if len(node.items) < 2 or not isinstance(node.items[1], SymbolNode):
            raise CurdlEvalError(f"Expected identifier symbol after '{op}'", node.span)
        return node.items[1].name
    if op in ("substrate", "guards"):
        if len(node.items) >= 2 and isinstance(node.items[1], SymbolNode):
            return node.items[1].name
    return None


def _eval_culture(
    form: ListNode,
    env: dict[str, object],
    origin_file: Path | None,
    allowlist: dict,
    odorant_ids: set[str],
) -> CultureDef:
    trusted_origin = canonical_cultures_stdlib_path()
    if origin_file is None or origin_file.resolve() != trusted_origin:
        raise CurdlSecurityError(
            f"(culture ...) is only allowed in canonical {trusted_origin}",
            form.span,
        )
    if len(form.items) < 2 or not isinstance(form.items[1], SymbolNode):
        raise CurdlEvalError("Expected culture identifier symbol", form.span)
    name = form.items[1].name
    allowed_kws = {
        "strain-id",
        "species",
        "strain",
        "role",
        "kingdom",
        "safety-tier",
        "efsa-qps",
        "fda-21cfr133",
        "hdca-absent",
        "tyrdc-absent",
        "mycotoxin-curated",
        "sbml-sha256",
        "t-min",
        "t-opt",
        "t-max",
        "ph-min",
        "ph-opt",
        "ph-max",
        "aw-min",
        "aw-opt",
        "decay-rate",
        "proteolysis-rate",
        "lipolysis-rate",
        "v-max",
        "ks",
        "voc-rates",
    }
    _, kw_map = _split_kwargs(form.items[2:], allowed_kws, "culture", form.span)

    def _val(key: str) -> object:
        return _resolve_value(_require_kw(kw_map, key, "culture", form.span), env)

    strain_id = _as_str(_val("strain-id"), form.span)
    species = _as_str(_val("species"), form.span)
    strain_name = _as_str(_val("strain"), form.span)
    role = _as_kw_or_str(_val("role"), form.span, normalize_dash=True)
    kingdom = _as_kw_or_str(_val("kingdom"), form.span, normalize_dash=True)

    tier_node = _require_kw(kw_map, "safety-tier", "culture", form.span)
    tier_raw = _as_kw_or_str(_resolve_value(tier_node, env), tier_node.span, normalize_dash=False)
    safety_tier = _SAFETY_TIER_MAP.get(tier_raw)
    if safety_tier is None:
        raise CurdlSecurityError(f"Invalid safety-tier {tier_raw!r}", tier_node.span)

    efsa_qps = _as_bool(_val("efsa-qps"), form.span)
    fda_21cfr133 = _as_bool(_val("fda-21cfr133"), form.span)
    hdca_absent = _as_bool(_val("hdca-absent"), form.span)
    tyrdc_absent = _as_bool(_val("tyrdc-absent"), form.span)
    mycotoxin_curated = (
        _as_bool(
            _resolve_value(kw_map["mycotoxin-curated"][0], env),
            kw_map["mycotoxin-curated"][1],
        )
        if "mycotoxin-curated" in kw_map
        else False
    )
    sbml_sha256 = _as_str(_val("sbml-sha256"), form.span)

    t_min = normalize_temperature_c(_to_expr_node(_val("t-min"), form.span))
    t_opt = normalize_temperature_c(_to_expr_node(_val("t-opt"), form.span))
    t_max = normalize_temperature_c(_to_expr_node(_val("t-max"), form.span))
    if not (t_min < t_opt < t_max):
        raise CurdlValidationError(
            f"Temperature cardinals must satisfy t_min < t_opt < t_max, "
            f"got {t_min}, {t_opt}, {t_max}",
            form.span,
        )

    ph_min = _as_number(_val("ph-min"), form.span)
    ph_opt = _as_number(_val("ph-opt"), form.span)
    ph_max = _as_number(_val("ph-max"), form.span)
    if not (0.0 <= ph_min < ph_opt < ph_max <= 14.0):
        raise CurdlValidationError(
            f"pH cardinals must satisfy 0 <= ph_min < ph_opt < ph_max <= 14, "
            f"got {ph_min}, {ph_opt}, {ph_max}",
            form.span,
        )

    aw_min = _as_number(_val("aw-min"), form.span)
    aw_opt = _as_number(_val("aw-opt"), form.span)
    if not (0.0 < aw_min < aw_opt <= 1.0):
        raise CurdlValidationError(
            f"a_w cardinals must satisfy 0 < aw_min < aw_opt <= 1.0, got {aw_min}, {aw_opt}",
            form.span,
        )

    decay_rate_h = normalize_rate_per_h(_to_expr_node(_val("decay-rate"), form.span))
    if decay_rate_h < 0.0:
        raise CurdlValidationError(f"decay-rate must be >= 0, got {decay_rate_h}", form.span)

    proteolysis_rate = _as_number(_val("proteolysis-rate"), form.span)
    lipolysis_rate = _as_number(_val("lipolysis-rate"), form.span)
    if proteolysis_rate < 0.0 or lipolysis_rate < 0.0:
        raise CurdlValidationError("proteolysis-rate and lipolysis-rate must be >= 0", form.span)

    # :v-max
    vmax_node = _require_kw(kw_map, "v-max", "culture", form.span)
    if not isinstance(vmax_node, ListNode):
        raise CurdlValidationError(":v-max must be a list of (solute flux) pairs", vmax_node.span)
    v_max: dict[str, float] = {}
    for entry in vmax_node.items:
        if not isinstance(entry, ListNode) or len(entry.items) != 2:
            raise CurdlValidationError(
                "Each :v-max entry must be (solute flux)",
                entry.span,
            )
        k_node, v_node = entry.items
        if not isinstance(k_node, SymbolNode) or k_node.name not in _SOLUTE_KINETIC_KEYS:
            raise CurdlValidationError(
                f"Invalid :v-max solute key (expected one of {_SOLUTE_KINETIC_KEYS})",
                k_node.span,
            )
        if k_node.name in v_max:
            raise CurdlValidationError(f"Duplicate :v-max key '{k_node.name}'", k_node.span)
        flux = normalize_uptake_flux(_to_expr_node(_resolve_value(v_node, env), v_node.span))
        if flux < 0.0:
            raise CurdlValidationError(f":v-max for '{k_node.name}' must be >= 0", v_node.span)
        v_max[k_node.name] = flux
    if set(v_max.keys()) != set(_SOLUTE_KINETIC_KEYS):
        missing = sorted(set(_SOLUTE_KINETIC_KEYS) - set(v_max.keys()))
        raise CurdlValidationError(f"Missing :v-max solute keys: {missing}", vmax_node.span)

    # :ks
    ks_node = _require_kw(kw_map, "ks", "culture", form.span)
    if not isinstance(ks_node, ListNode):
        raise CurdlValidationError(":ks must be a list of (solute conc) pairs", ks_node.span)
    ks: dict[str, float] = {}
    for entry in ks_node.items:
        if not isinstance(entry, ListNode) or len(entry.items) != 2:
            raise CurdlValidationError("Each :ks entry must be (solute conc)", entry.span)
        k_node, v_node = entry.items
        if not isinstance(k_node, SymbolNode) or k_node.name not in _SOLUTE_KINETIC_KEYS:
            raise CurdlValidationError(
                f"Invalid :ks solute key (expected one of {_SOLUTE_KINETIC_KEYS})",
                k_node.span,
            )
        if k_node.name in ks:
            raise CurdlValidationError(f"Duplicate :ks key '{k_node.name}'", k_node.span)
        conc = normalize_concentration_mM(_to_expr_node(_resolve_value(v_node, env), v_node.span))
        if conc <= 0.0:
            raise CurdlValidationError(f":ks for '{k_node.name}' must be > 0", v_node.span)
        ks[k_node.name] = conc
    if set(ks.keys()) != set(_SOLUTE_KINETIC_KEYS):
        missing = sorted(set(_SOLUTE_KINETIC_KEYS) - set(ks.keys()))
        raise CurdlValidationError(f"Missing :ks solute keys: {missing}", ks_node.span)

    # :voc-rates
    voc_node = _require_kw(kw_map, "voc-rates", "culture", form.span)
    if not isinstance(voc_node, ListNode):
        raise CurdlValidationError(
            ":voc-rates must be a list of (odorant rate) pairs", voc_node.span
        )
    voc_rates: dict[str, float] = {}
    for entry in voc_node.items:
        if not isinstance(entry, ListNode) or len(entry.items) != 2:
            raise CurdlValidationError("Each :voc-rates entry must be (odorant rate)", entry.span)
        k_node, v_node = entry.items
        if isinstance(k_node, KeywordNode):
            oid = k_node.name.replace("-", "_")
        elif isinstance(k_node, StringNode):
            oid = k_node.value
        else:
            raise CurdlValidationError(
                ":voc-rates key must be a :keyword or \"string\"",
                k_node.span,
            )
        if oid not in odorant_ids:
            raise CurdlValidationError(
                f"Unknown odorant ID {oid!r} in :voc-rates (not in cheese_odorants.csv)",
                k_node.span,
            )
        if oid in voc_rates:
            raise CurdlValidationError(f"Duplicate :voc-rates odorant {oid!r}", k_node.span)
        rate = normalize_voc_rate(_to_expr_node(_resolve_value(v_node, env), v_node.span))
        if rate < 0.0:
            raise CurdlValidationError(f":voc-rates for {oid!r} must be >= 0", v_node.span)
        voc_rates[oid] = rate

    culture = CultureDef(
        name=name,
        strain_id=strain_id,
        species=species,
        strain=strain_name,
        role=role,
        kingdom=kingdom,
        safety_tier=safety_tier,
        efsa_qps=efsa_qps,
        fda_21cfr133=fda_21cfr133,
        hdca_absent=hdca_absent,
        tyrdc_absent=tyrdc_absent,
        mycotoxin_curated=mycotoxin_curated,
        sbml_sha256=sbml_sha256,
        t_min=t_min,
        t_opt=t_opt,
        t_max=t_max,
        ph_min=ph_min,
        ph_opt=ph_opt,
        ph_max=ph_max,
        aw_min=aw_min,
        aw_opt=aw_opt,
        decay_rate_h=decay_rate_h,
        proteolysis_rate=proteolysis_rate,
        lipolysis_rate=lipolysis_rate,
        v_max=v_max,
        ks=ks,
        voc_rates_ug_gdw_h=voc_rates,
        origin_file=origin_file.resolve() if origin_file else None,
    )
    validate_culture_security(culture, allowlist=allowlist, span=form.span)
    return culture


_GEOMETRY_MODELS: dict[str, tuple[str, set[str]]] = {
    "plug-1d": ("plug_1d", {"half-thickness", "shells", "surface-dz"}),
    "wheel": ("wheel", {"diameter", "height", "shells", "surface-dz"}),
    "log": ("log", {"diameter", "length", "shells", "surface-dz"}),
    "sphere": ("sphere", {"diameter", "shells", "surface-dz"}),
    "brick": ("brick", {"length", "width", "height", "shells", "surface-dz"}),
    "pyramid": ("pyramid", {"base", "top", "height", "shells", "surface-dz"}),
}


def _eval_geometry(form: ListNode, env: dict[str, object]) -> GeometryDef:
    if len(form.items) < 2 or not isinstance(form.items[1], SymbolNode):
        raise CurdlEvalError(
            "geometry requires shape symbol (plug-1d, wheel, log, sphere, brick, pyramid)",
            form.span,
        )
    model_sym = form.items[1]
    if model_sym.name not in _GEOMETRY_MODELS:
        allowed_names = ", ".join(sorted(_GEOMETRY_MODELS))
        raise CurdlValidationError(
            f"Unsupported geometry model {model_sym.name!r} (expected one of: {allowed_names})",
            model_sym.span,
        )
    canonical_model, allowed_kws = _GEOMETRY_MODELS[model_sym.name]
    _, kw_map = _split_kwargs(
        form.items[2:],
        allowed_kws,
        f"geometry {model_sym.name}",
        form.span,
        allow_positionals=False,
    )

    if "shells" in kw_map:
        sh_raw, _ = kw_map["shells"]
        sh_val = _resolve_value(sh_raw, env)
        n_shells = _as_int(sh_val, sh_raw.span)
    else:
        n_shells = 10

    if "surface-dz" in kw_map:
        dz_raw, _ = kw_map["surface-dz"]
        dz_node = _to_expr_node(_resolve_value(dz_raw, env), dz_raw.span)
        surface_dz_mm = normalize_length_mm(dz_node)
        dz_span = dz_node.span
    else:
        surface_dz_mm = 0.25
        dz_span = form.span

    def _req_len(key: str) -> tuple[float, SourceSpan]:
        raw = _require_kw(kw_map, key, f"geometry {model_sym.name}", form.span)
        node = _to_expr_node(_resolve_value(raw, env), raw.span)
        val = normalize_length_mm(node)
        if val <= 0.0:
            raise CurdlValidationError(f":{key} must be > 0mm, got {val}", node.span)
        return val, node.span

    diameter_mm: float | None = None
    height_mm: float | None = None
    length_mm: float | None = None
    width_mm: float | None = None
    base_mm: float | None = None
    top_mm: float = 0.0
    half_thickness_mm: float

    if canonical_model == "plug_1d":
        half_thickness_mm, _ = _req_len("half-thickness")
    elif canonical_model == "wheel":
        diameter_mm, _ = _req_len("diameter")
        height_mm, _ = _req_len("height")
        half_thickness_mm = compute_max_depth_mm(
            "wheel", diameter_mm=diameter_mm, height_mm=height_mm
        )
    elif canonical_model == "log":
        diameter_mm, _ = _req_len("diameter")
        length_mm, _ = _req_len("length")
        half_thickness_mm = compute_max_depth_mm(
            "log", diameter_mm=diameter_mm, length_mm=length_mm
        )
    elif canonical_model == "sphere":
        diameter_mm, _ = _req_len("diameter")
        half_thickness_mm = compute_max_depth_mm("sphere", diameter_mm=diameter_mm)
    elif canonical_model == "brick":
        length_mm, _ = _req_len("length")
        width_mm, _ = _req_len("width")
        height_mm, _ = _req_len("height")
        half_thickness_mm = compute_max_depth_mm(
            "brick", length_mm=length_mm, width_mm=width_mm, height_mm=height_mm
        )
    elif canonical_model == "pyramid":
        base_mm, _ = _req_len("base")
        height_mm, _ = _req_len("height")
        if "top" in kw_map:
            top_raw, _ = kw_map["top"]
            top_node = _to_expr_node(_resolve_value(top_raw, env), top_raw.span)
            top_mm = normalize_length_mm(top_node)
            if top_mm < 0.0 or top_mm > base_mm:
                raise CurdlValidationError(
                    f":top must satisfy 0mm <= top <= base ({base_mm}mm), got {top_mm}mm",
                    top_node.span,
                )
        half_thickness_mm = compute_max_depth_mm(
            "pyramid", base_mm=base_mm, top_mm=top_mm, height_mm=height_mm
        )
    else:  # pragma: no cover
        raise CurdlValidationError(
            f"Unsupported geometry model {canonical_model!r}", model_sym.span
        )

    if n_shells < 2:
        raise CurdlValidationError(f"shells must be >= 2, got {n_shells}", form.span)
    if surface_dz_mm <= 0.0 or surface_dz_mm >= half_thickness_mm:
        raise CurdlValidationError(
            f"surface-dz must satisfy 0 < surface-dz < max-depth ({half_thickness_mm}mm), "
            f"got {surface_dz_mm}mm",
            dz_span,
        )
    return GeometryDef(
        model=canonical_model,
        half_thickness_mm=half_thickness_mm,
        n_shells=n_shells,
        surface_dz_mm=surface_dz_mm,
        diameter_mm=diameter_mm,
        height_mm=height_mm,
        length_mm=length_mm,
        width_mm=width_mm,
        base_mm=base_mm,
        top_mm=top_mm,
    )


def _validate_substrate_values(
    lactose: float,
    citrate: float,
    nacl: float,
    moisture: float,
    fat: float,
    span: SourceSpan,
) -> SubstrateDef:
    if lactose < 0.0:
        raise CurdlValidationError(f"substrate :lactose must be >= 0, got {lactose}", span)
    if citrate < 0.0:
        raise CurdlValidationError(f"substrate :citrate must be >= 0, got {citrate}", span)
    if nacl < 0.0:
        raise CurdlValidationError(f"substrate :nacl must be >= 0, got {nacl}", span)
    if not (0.15 <= moisture <= 0.90):
        raise CurdlValidationError(
            f"substrate :moisture must be in [0.15, 0.90], got {moisture}", span
        )
    if not (0.0 <= fat < 0.85):
        raise CurdlValidationError(f"substrate :fat must be in [0.0, 0.85), got {fat}", span)
    if moisture + fat > 1.0:
        raise CurdlValidationError(
            f"substrate :moisture + :fat must be <= 1.0, got {moisture + fat}",
            span,
        )
    return SubstrateDef(
        init_lactose_mM=lactose,
        init_citrate_mM=citrate,
        init_nacl_mM=nacl,
        init_moisture=moisture,
        fat_fraction=fat,
    )


def _eval_substrate(
    form: ListNode,
    env: dict[str, object],
    top_level: bool = False,
) -> tuple[str | None, SubstrateDef]:
    pos, kw_map = _split_kwargs(
        form.items[1:],
        {"lactose", "citrate", "moisture", "fat", "nacl"},
        "substrate",
        form.span,
        allow_positionals=True,
    )
    name: str | None = None
    if pos:
        if not top_level or len(pos) != 1 or not isinstance(pos[0], SymbolNode):
            raise CurdlEvalError(
                "Named substrate must be a top-level form `(substrate <name> ...)`",
                pos[0].span,
            )
        name = pos[0].name

    def _req_node(key: str) -> ExprNode:
        expr, kspan = kw_map[key][0], kw_map[key][1]
        return _to_expr_node(_resolve_value(expr, env), kspan)

    for req in ("lactose", "citrate", "moisture", "fat"):
        _require_kw(kw_map, req, "substrate", form.span)

    lactose = normalize_concentration_mM(_req_node("lactose"))
    citrate = normalize_concentration_mM(_req_node("citrate"))
    moisture = normalize_fraction(_req_node("moisture"))
    fat = normalize_fraction(_req_node("fat"))
    if "nacl" in kw_map:
        nacl = normalize_nacl_mM(
            _to_expr_node(_resolve_value(kw_map["nacl"][0], env), kw_map["nacl"][1])
        )
    else:
        nacl = 20.0

    return name, _validate_substrate_values(lactose, citrate, nacl, moisture, fat, form.span)


def _eval_consortium(form: ListNode, env: dict[str, object]) -> ConsortiumDef:
    if len(form.items) < 2:
        raise CurdlValidationError("consortium must contain at least one (strain ...)", form.span)
    strains: list[StrainInoculum] = []
    seen_ids: set[str] = set()
    for item in form.items[1:]:
        if not isinstance(item, ListNode) or not item.items:
            raise CurdlEvalError("Expected (strain ...) inside consortium", item.span)
        head = item.items[0]
        if not isinstance(head, SymbolNode) or head.name != "strain":
            raise CurdlEvalError("Expected (strain ...) inside consortium", item.span)
        pos, kw_map = _split_kwargs(
            item.items[1:],
            {"at", "init"},
            "strain",
            item.span,
            allow_positionals=True,
        )
        if len(pos) != 1 or not isinstance(pos[0], SymbolNode):
            raise CurdlEvalError("strain requires a culture symbol", item.span)
        cult_val = _resolve_value(pos[0], env)
        if not isinstance(cult_val, CultureDef):
            raise CurdlValidationError(
                f"Symbol '{pos[0].name}' does not resolve to a CultureDef",
                pos[0].span,
            )
        if cult_val.strain_id in seen_ids:
            raise CurdlValidationError(
                f"Duplicate strain '{cult_val.strain_id}' in consortium",
                pos[0].span,
            )
        seen_ids.add(cult_val.strain_id)

        at_node = _require_kw(kw_map, "at", "strain", item.span)
        if not isinstance(at_node, KeywordNode) or at_node.name not in (
            "paste",
            "surface",
            "veins",
        ):
            raise CurdlValidationError(
                ":at must be one of :paste, :surface, or :veins",
                at_node.span,
            )
        init_node = _to_expr_node(
            _resolve_value(_require_kw(kw_map, "init", "strain", item.span), env),
            item.span,
        )
        inoc = normalize_biomass_gdw_l(init_node)
        if inoc < 0.0:
            raise CurdlValidationError(f":init must be >= 0 g-dw/L, got {inoc}", init_node.span)
        strains.append(StrainInoculum(culture=cult_val, zone=at_node.name, inoculum_gdw_l=inoc))

    return ConsortiumDef(strains=tuple(strains))


def _eval_brine_clause(node: ExprNode, env: dict[str, object]) -> float:
    if not isinstance(node, ListNode) or len(node.items) != 2:
        raise CurdlEvalError("Expected (brine <nacl_conc>)", node.span)
    head = node.items[0]
    if not isinstance(head, SymbolNode) or head.name != "brine":
        raise CurdlEvalError("Expected (brine <nacl_conc>)", node.span)
    val_node = _to_expr_node(_resolve_value(node.items[1], env), node.items[1].span)
    nacl_mM = normalize_nacl_mM(val_node)
    if nacl_mM < 0.0:
        raise CurdlValidationError(f"Brine NaCl must be >= 0, got {nacl_mM}", val_node.span)
    return nacl_mM


def _eval_ramp(form: ListNode, env: dict[str, object]) -> TimeCurve:
    pos, kw_map = _split_kwargs(
        form.items[1:],
        {"over"},
        "ramp",
        form.span,
        allow_positionals=True,
    )
    if len(pos) != 2:
        raise CurdlEvalError(
            "ramp requires exactly 2 positional values: (ramp start end :over dur)", form.span
        )
    start_node = _to_expr_node(_resolve_value(pos[0], env), pos[0].span)
    end_node = _to_expr_node(_resolve_value(pos[1], env), pos[1].span)
    over_node = _to_expr_node(
        _resolve_value(_require_kw(kw_map, "over", "ramp", form.span), env), form.span
    )
    over_h = normalize_time_h(over_node)
    if over_h <= 0.0:
        raise CurdlValidationError(f"ramp :over must be > 0h, got {over_h}", over_node.span)

    if not isinstance(start_node, QuantityNode) or not isinstance(end_node, QuantityNode):
        raise CurdlUnitError(
            "ramp start and end must have matching temperature or % units", form.span
        )

    if start_node.unit in ("C", "K") and end_node.unit in ("C", "K"):
        return TimeCurve(
            kind="ramp",
            dimension="temperature",
            data={
                "kind": "ramp",
                "start": normalize_temperature_c(start_node),
                "end": normalize_temperature_c(end_node),
                "over_h": over_h,
            },
        )
    if start_node.unit == "%" and end_node.unit == "%":
        return TimeCurve(
            kind="ramp",
            dimension="humidity_pct",
            data={
                "kind": "ramp",
                "start": normalize_humidity_pct(start_node),
                "end": normalize_humidity_pct(end_node),
                "over_h": over_h,
            },
        )
    raise CurdlUnitError(
        f"Mismatched or unsupported ramp units {start_node.unit!r} and {end_node.unit!r}",
        form.span,
    )


def _eval_pulse(form: ListNode, env: dict[str, object]) -> TimeCurve:
    pos, kw_map = _split_kwargs(
        form.items[1:],
        {"at", "for"},
        "pulse",
        form.span,
        allow_positionals=True,
    )
    at_node = _to_expr_node(
        _resolve_value(_require_kw(kw_map, "at", "pulse", form.span), env), form.span
    )
    for_node = _to_expr_node(
        _resolve_value(_require_kw(kw_map, "for", "pulse", form.span), env), form.span
    )
    at_h = normalize_time_h(at_node)
    for_h = normalize_time_h(for_node)
    if at_h < 0.0:
        raise CurdlValidationError(f"pulse :at must be >= 0h, got {at_h}", at_node.span)
    if for_h <= 0.0:
        raise CurdlValidationError(f"pulse :for must be > 0h, got {for_h}", for_node.span)

    if len(pos) == 1:
        nacl_mM = _eval_brine_clause(pos[0], env)
        return TimeCurve(
            kind="pulse",
            dimension="wash",
            data={
                "kind": "pulse",
                "base_nacl_mM": 0.0,
                "peak_nacl_mM": nacl_mM,
                "at_h": at_h,
                "for_h": for_h,
            },
        )
    if len(pos) != 2:
        raise CurdlEvalError(
            "pulse requires (pulse base peak :at t :for dur) or (pulse (brine c) :at t :for dur)",
            form.span,
        )

    base_node = _to_expr_node(_resolve_value(pos[0], env), pos[0].span)
    peak_node = _to_expr_node(_resolve_value(pos[1], env), pos[1].span)
    if not isinstance(base_node, QuantityNode) or not isinstance(peak_node, QuantityNode):
        raise CurdlUnitError("pulse values must carry explicit units", form.span)

    if base_node.unit in ("C", "K") and peak_node.unit in ("C", "K"):
        return TimeCurve(
            kind="pulse",
            dimension="temperature",
            data={
                "kind": "pulse",
                "base": normalize_temperature_c(base_node),
                "peak": normalize_temperature_c(peak_node),
                "at_h": at_h,
                "for_h": for_h,
            },
        )
    if base_node.unit == "%" and peak_node.unit == "%":
        return TimeCurve(
            kind="pulse",
            dimension="percent_ambiguous",
            data={},
            raw_nodes=(base_node, peak_node),
            at_h=at_h,
            for_h=for_h,
        )
    if base_node.unit in ("mM", "mmol/L", "M", "mol/L", "uM", "%") and peak_node.unit in (
        "mM",
        "mmol/L",
        "M",
        "mol/L",
        "uM",
        "%",
    ):
        b_mM = normalize_nacl_mM(base_node)
        p_mM = normalize_nacl_mM(peak_node)
        if b_mM < 0.0 or p_mM < 0.0:
            raise CurdlValidationError("pulse NaCl concentrations must be >= 0", form.span)
        return TimeCurve(
            kind="pulse",
            dimension="nacl_conc",
            data={
                "kind": "pulse",
                "base_nacl_mM": b_mM,
                "peak_nacl_mM": p_mM,
                "at_h": at_h,
                "for_h": for_h,
            },
        )
    raise CurdlUnitError(
        f"Mismatched or unsupported pulse units {base_node.unit!r} and {peak_node.unit!r}",
        form.span,
    )


def _eval_every(form: ListNode, env: dict[str, object]) -> TimeCurve:
    pos, kw_map = _split_kwargs(
        form.items[1:],
        {"for"},
        "every",
        form.span,
        allow_positionals=True,
    )
    if len(pos) != 2:
        raise CurdlEvalError(
            "every requires (every <period> (brine <nacl_conc>) [:for <dur>])",
            form.span,
        )
    period_node = _to_expr_node(_resolve_value(pos[0], env), pos[0].span)
    period_h = normalize_time_h(period_node)
    if period_h <= 0.0:
        raise CurdlValidationError(f"every period must be > 0h, got {period_h}", period_node.span)
    nacl_mM = _eval_brine_clause(pos[1], env)

    if "for" in kw_map:
        for_node = _to_expr_node(_resolve_value(kw_map["for"][0], env), kw_map["for"][1])
        for_h = normalize_time_h(for_node)
    else:
        for_h = 2.0
    if not (0.0 < for_h <= period_h):
        raise CurdlValidationError(
            f"every :for duration must satisfy 0 < for <= period ({period_h}h), got {for_h}h",
            form.span,
        )
    return TimeCurve(
        kind="every",
        dimension="wash",
        data={
            "kind": "every",
            "period_h": period_h,
            "for_h": for_h,
            "nacl_mM": nacl_mM,
        },
    )


def _resolve_temp_field(val: object, span: SourceSpan) -> dict:
    if isinstance(val, TimeCurve):
        if val.dimension != "temperature":
            raise CurdlUnitError(
                f"Expected temperature curve for :temp, got {val.dimension}",
                span,
            )
        return dict(val.data)
    node = _to_expr_node(val, span)
    return {"kind": "const", "value": normalize_temperature_c(node)}


def _resolve_rh_field(val: object, span: SourceSpan) -> dict:
    if isinstance(val, TimeCurve):
        if val.dimension == "humidity_pct":
            return dict(val.data)
        if val.dimension == "percent_ambiguous":
            base_node, peak_node = val.raw_nodes
            return {
                "kind": "pulse",
                "base": normalize_humidity_pct(base_node),
                "peak": normalize_humidity_pct(peak_node),
                "at_h": val.at_h,
                "for_h": val.for_h,
            }
        raise CurdlUnitError(f"Expected humidity_pct curve for :rh, got {val.dimension}", span)
    node = _to_expr_node(val, span)
    return {"kind": "const", "value": normalize_humidity_pct(node)}


def _resolve_brine_field(val: object, span: SourceSpan) -> dict:
    if isinstance(val, SymbolNode) and val.name == "none":
        return {"kind": "none"}
    if isinstance(val, TimeCurve):
        if val.kind == "pulse" and val.dimension == "nacl_conc":
            return dict(val.data)
        if val.kind == "pulse" and val.dimension == "percent_ambiguous":
            base_node, peak_node = val.raw_nodes
            b_mM = normalize_nacl_mM(base_node)
            p_mM = normalize_nacl_mM(peak_node)
            if b_mM < 0.0 or p_mM < 0.0:
                raise CurdlValidationError("brine NaCl must be >= 0", span)
            return {
                "kind": "pulse",
                "base_nacl_mM": b_mM,
                "peak_nacl_mM": p_mM,
                "at_h": val.at_h,
                "for_h": val.for_h,
            }
        raise CurdlUnitError(
            f"Unsupported curve for :brine ({val.kind} {val.dimension})",
            span,
        )
    node = _to_expr_node(val, span)
    nacl_mM = normalize_nacl_mM(node)
    if nacl_mM < 0.0:
        raise CurdlValidationError(f":brine NaCl must be >= 0, got {nacl_mM}", node.span)
    return {"kind": "const", "nacl_mM": nacl_mM}


def _resolve_wash_field(val: object, span: SourceSpan) -> dict:
    if isinstance(val, SymbolNode) and val.name == "none":
        return {"kind": "none"}
    if isinstance(val, TimeCurve) and val.dimension == "wash":
        return dict(val.data)
    raise CurdlValidationError(
        ":wash requires `(every ...)` or `(pulse (brine ...))` or `none`",
        span,
    )


def _eval_stage_attr_value(expr: ExprNode, env: dict[str, object]) -> object:
    if isinstance(expr, SymbolNode) and expr.name == "none" and "none" not in env:
        return expr
    return _eval_expr(expr, env)


def _eval_schedule(form: ListNode, env: dict[str, object]) -> ScheduleDef:
    if len(form.items) < 2:
        raise CurdlValidationError("schedule must contain at least one (stage ...)", form.span)
    stages: list[StageDef] = []
    seen_names: set[str] = set()
    allowed_kws = {"for", "temp", "rh", "brine", "wash", "o2-veins", "max-dt"}

    for item in form.items[1:]:
        if not isinstance(item, ListNode) or not item.items:
            raise CurdlEvalError("Expected (stage ...) inside schedule", item.span)
        head = item.items[0]
        if not isinstance(head, SymbolNode) or head.name != "stage":
            raise CurdlEvalError("Expected (stage ...) inside schedule", item.span)
        pos, kw_map = _split_kwargs(
            item.items[1:],
            allowed_kws,
            "stage",
            item.span,
            allow_positionals=True,
        )
        if len(pos) != 1 or not isinstance(pos[0], SymbolNode):
            raise CurdlEvalError("stage requires a name symbol", item.span)
        st_name = pos[0].name
        if st_name in seen_names:
            raise CurdlValidationError(f"Duplicate stage name '{st_name}'", pos[0].span)
        seen_names.add(st_name)

        if "brine" in kw_map and "wash" in kw_map:
            raise CurdlValidationError(
                f"Stage '{st_name}' cannot specify both :brine and :wash",
                kw_map["wash"][1],
            )

        for_node = _to_expr_node(
            _resolve_value(_require_kw(kw_map, "for", "stage", item.span), env),
            item.span,
        )
        duration_h = normalize_time_h(for_node)
        if duration_h <= 0.0:
            raise CurdlValidationError(
                f"Stage '{st_name}' :for must be > 0h, got {duration_h}", for_node.span
            )

        temp_expr = _require_kw(kw_map, "temp", "stage", item.span)
        temp_c = _resolve_temp_field(_eval_stage_attr_value(temp_expr, env), temp_expr.span)

        rh_expr = _require_kw(kw_map, "rh", "stage", item.span)
        rh_percent = _resolve_rh_field(_eval_stage_attr_value(rh_expr, env), rh_expr.span)

        if "brine" in kw_map:
            b_expr, _ = kw_map["brine"]
            brine = _resolve_brine_field(_eval_stage_attr_value(b_expr, env), b_expr.span)
        elif "wash" in kw_map:
            w_expr, _ = kw_map["wash"]
            brine = _resolve_wash_field(_eval_stage_attr_value(w_expr, env), w_expr.span)
        else:
            brine = {"kind": "none"}

        if "o2-veins" in kw_map:
            o2_veins = _as_bool(
                _resolve_value(kw_map["o2-veins"][0], env), kw_map["o2-veins"][1]
            )
        else:
            o2_veins = False

        if "max-dt" in kw_map:
            dt_node = _to_expr_node(
                _resolve_value(kw_map["max-dt"][0], env), kw_map["max-dt"][1]
            )
            max_dt_h = normalize_time_h(dt_node)
            if max_dt_h <= 0.0:
                raise CurdlValidationError(f":max-dt must be > 0h, got {max_dt_h}", dt_node.span)
        else:
            if duration_h <= 24.0:
                max_dt_h = 0.5
            elif brine["kind"] == "const":
                max_dt_h = 1.0
            else:
                max_dt_h = 5.0

        stages.append(
            StageDef(
                name=st_name,
                duration_h=duration_h,
                temp_c=temp_c,
                rh_percent=rh_percent,
                brine=brine,
                o2_vein_penetration=o2_veins,
                max_dt_h=max_dt_h,
            )
        )

    return ScheduleDef(stages=tuple(stages))


def _eval_guards(
    form: ListNode,
    env: dict[str, object],
    top_level: bool = False,
) -> tuple[str | None, GuardsDef]:
    pos, kw_map = _split_kwargs(
        form.items[1:],
        {
            "ph-at-24h-max",
            "max-headspace-nh3",
            "min-aw",
            "max-aw",
            "require-no-negative-mass",
            "require-allowlist",
        },
        "guards",
        form.span,
        allow_positionals=True,
    )
    name: str | None = None
    if pos:
        if not top_level or len(pos) != 1 or not isinstance(pos[0], SymbolNode):
            raise CurdlEvalError(
                "Named guards must be a top-level form `(guards <name> ...)`",
                pos[0].span,
            )
        name = pos[0].name

    ph_max = _as_number(
        _resolve_value(_require_kw(kw_map, "ph-at-24h-max", "guards", form.span), env),
        form.span,
    )
    nh3_node = _to_expr_node(
        _resolve_value(_require_kw(kw_map, "max-headspace-nh3", "guards", form.span), env),
        form.span,
    )
    nh3_max = normalize_gas_ppmv(nh3_node)
    min_aw = _as_number(
        _resolve_value(_require_kw(kw_map, "min-aw", "guards", form.span), env),
        form.span,
    )
    max_aw = _as_number(
        _resolve_value(_require_kw(kw_map, "max-aw", "guards", form.span), env),
        form.span,
    )
    req_nonneg = (
        _as_bool(
            _resolve_value(kw_map["require-no-negative-mass"][0], env),
            kw_map["require-no-negative-mass"][1],
        )
        if "require-no-negative-mass" in kw_map
        else True
    )
    req_allow = (
        _as_bool(
            _resolve_value(kw_map["require-allowlist"][0], env),
            kw_map["require-allowlist"][1],
        )
        if "require-allowlist" in kw_map
        else True
    )

    g = GuardsDef(
        ph_at_24h_max=ph_max,
        max_headspace_nh3_ppmv=nh3_max,
        min_aw=min_aw,
        max_aw=max_aw,
        require_no_negative_mass=req_nonneg,
        require_allowlist=req_allow,
    )
    validate_guards(g, span=form.span)
    return name, g


def _eval_recipe(form: ListNode, env: dict[str, object], allowlist: dict) -> RecipeDef:
    if len(form.items) < 2 or not isinstance(form.items[1], SymbolNode):
        raise CurdlEvalError("recipe requires an identifier symbol", form.span)
    rec_id = form.items[1].name
    allowed_kws = {"version", "seed", "expected-family", "display-name"}

    kw_vals: dict[str, tuple[ExprNode, SourceSpan]] = {}
    comp_nodes: list[ExprNode] = []
    args = form.items[2:]
    i = 0
    while i < len(args):
        item = args[i]
        if isinstance(item, KeywordNode):
            if item.name not in allowed_kws:
                raise CurdlEvalError(f"Unknown keyword ':{item.name}' in recipe", item.span)
            if item.name in kw_vals:
                raise CurdlValidationError(f"Duplicate keyword ':{item.name}' in recipe", item.span)
            if i + 1 >= len(args):
                raise CurdlEvalError(f"Missing value after ':{item.name}' in recipe", item.span)
            kw_vals[item.name] = (args[i + 1], item.span)
            i += 2
        else:
            comp_nodes.append(item)
            i += 1

    version = (
        _as_str(_resolve_value(kw_vals["version"][0], env), kw_vals["version"][1])
        if "version" in kw_vals
        else "0.1"
    )
    seed = (
        _as_int(_resolve_value(kw_vals["seed"][0], env), kw_vals["seed"][1])
        if "seed" in kw_vals
        else 42
    )
    expected_family = (
        _as_kw_or_str(
            kw_vals["expected-family"][0]
            if isinstance(kw_vals["expected-family"][0], (KeywordNode, StringNode))
            else (
                kw_vals["expected-family"][0].name.replace("-", "_")
                if isinstance(kw_vals["expected-family"][0], SymbolNode)
                and kw_vals["expected-family"][0].name not in env
                else _resolve_value(kw_vals["expected-family"][0], env)
            ),
            kw_vals["expected-family"][1],
        )
        if "expected-family" in kw_vals
        else None
    )
    display_name = (
        _as_str(_resolve_value(kw_vals["display-name"][0], env), kw_vals["display-name"][1])
        if "display-name" in kw_vals
        else rec_id
    )

    geom: GeometryDef | None = None
    subs: SubstrateDef | None = None
    cons: ConsortiumDef | None = None
    sched: ScheduleDef | None = None
    grds: GuardsDef | None = None

    for cn in comp_nodes:
        val = _eval_expr(cn, env)
        if isinstance(val, GeometryDef):
            if geom is not None:
                raise CurdlValidationError("Duplicate geometry component in recipe", cn.span)
            geom = val
        elif isinstance(val, SubstrateDef):
            if subs is not None:
                raise CurdlValidationError("Duplicate substrate component in recipe", cn.span)
            subs = val
        elif isinstance(val, ConsortiumDef):
            if cons is not None:
                raise CurdlValidationError("Duplicate consortium component in recipe", cn.span)
            cons = val
        elif isinstance(val, ScheduleDef):
            if sched is not None:
                raise CurdlValidationError("Duplicate schedule component in recipe", cn.span)
            sched = val
        elif isinstance(val, GuardsDef):
            if grds is not None:
                raise CurdlValidationError("Duplicate guards component in recipe", cn.span)
            grds = val
        else:
            raise CurdlValidationError(
                f"Invalid component in recipe '{rec_id}': {type(val).__name__}",
                cn.span,
            )

    missing = []
    if geom is None:
        missing.append("geometry")
    if subs is None:
        missing.append("substrate")
    if cons is None:
        missing.append("consortium")
    if sched is None:
        missing.append("schedule")
    if grds is None:
        missing.append("guards")
    if missing:
        raise CurdlValidationError(
            f"Recipe '{rec_id}' missing required component(s): {', '.join(missing)}",
            form.span,
        )

    assert geom is not None and subs is not None and cons is not None
    assert sched is not None and grds is not None
    recipe = RecipeDef(
        id=rec_id,
        version=version,
        seed=seed,
        expected_family=expected_family,
        display_name=display_name,
        geometry=geom,
        substrate=subs,
        consortium=cons,
        schedule=sched,
        guards=grds,
    )
    validate_recipe_security(recipe, allowlist=allowlist, span=form.span)
    return recipe


def _apply_sweep_override(
    recipe: RecipeDef,
    selector: str,
    val_node: ExprNode,
    env: dict[str, object],
    sel_span: SourceSpan,
) -> tuple[RecipeDef, object]:
    """Apply one dotted sweep selector to `recipe`, returning `(new_recipe, canonical_axis_val)`."""
    parts = selector.split(".")
    evaluated = _eval_stage_attr_value(val_node, env)

    if parts[0] == "seed" and len(parts) == 1:
        seed = _as_int(evaluated, val_node.span)
        return replace(recipe, seed=seed), seed

    if parts[0] == "substrate" and len(parts) == 2:
        field = parts[1]
        sub = recipe.substrate
        if field == "lactose":
            v = normalize_concentration_mM(_to_expr_node(evaluated, val_node.span))
            sub = _validate_substrate_values(
                v, sub.init_citrate_mM, sub.init_nacl_mM, sub.init_moisture, sub.fat_fraction,
                val_node.span,
            )
            return replace(recipe, substrate=sub), v
        if field == "citrate":
            v = normalize_concentration_mM(_to_expr_node(evaluated, val_node.span))
            sub = _validate_substrate_values(
                sub.init_lactose_mM, v, sub.init_nacl_mM, sub.init_moisture, sub.fat_fraction,
                val_node.span,
            )
            return replace(recipe, substrate=sub), v
        if field == "nacl":
            v = normalize_nacl_mM(_to_expr_node(evaluated, val_node.span))
            sub = _validate_substrate_values(
                sub.init_lactose_mM, sub.init_citrate_mM, v, sub.init_moisture, sub.fat_fraction,
                val_node.span,
            )
            return replace(recipe, substrate=sub), v
        if field == "moisture":
            v = normalize_fraction(_to_expr_node(evaluated, val_node.span))
            sub = _validate_substrate_values(
                sub.init_lactose_mM, sub.init_citrate_mM, sub.init_nacl_mM, v, sub.fat_fraction,
                val_node.span,
            )
            return replace(recipe, substrate=sub), v
        if field == "fat":
            v = normalize_fraction(_to_expr_node(evaluated, val_node.span))
            sub = _validate_substrate_values(
                sub.init_lactose_mM, sub.init_citrate_mM, sub.init_nacl_mM, sub.init_moisture, v,
                val_node.span,
            )
            return replace(recipe, substrate=sub), v
        raise CurdlEvalError(f"Unknown substrate field ':{selector}'", sel_span)

    if parts[0] == "geometry" and len(parts) == 2:
        field = parts[1]
        geo = recipe.geometry
        if field == "shells":
            v = _as_int(evaluated, val_node.span)
            if v < 2:
                raise CurdlValidationError(f"shells must be >= 2, got {v}", val_node.span)
            return replace(recipe, geometry=replace(geo, n_shells=v)), v
        if field == "surface-dz":
            v = normalize_length_mm(_to_expr_node(evaluated, val_node.span))
            if v <= 0.0 or v >= geo.half_thickness_mm:
                raise CurdlValidationError(
                    f"surface-dz must be in (0, {geo.half_thickness_mm}), got {v}",
                    val_node.span,
                )
            return replace(recipe, geometry=replace(geo, surface_dz_mm=v)), v

        dim_map = {
            "half-thickness": ("half_thickness_mm", {"plug_1d"}),
            "diameter": ("diameter_mm", {"wheel", "log", "sphere"}),
            "height": ("height_mm", {"wheel", "brick", "pyramid"}),
            "length": ("length_mm", {"log", "brick"}),
            "width": ("width_mm", {"brick"}),
            "base": ("base_mm", {"pyramid"}),
            "top": ("top_mm", {"pyramid"}),
        }
        if field in dim_map:
            attr_name, valid_models = dim_map[field]
            if geo.model not in valid_models:
                raise CurdlValidationError(
                    f"geometry field ':{field}' is not valid for shape {geo.model!r}",
                    sel_span,
                )
            v = normalize_length_mm(_to_expr_node(evaluated, val_node.span))
            if field == "top":
                assert geo.base_mm is not None
                if v < 0.0 or v > geo.base_mm:
                    raise CurdlValidationError(
                        f"top must satisfy 0 <= top <= base ({geo.base_mm}mm), got {v}mm",
                        val_node.span,
                    )
            elif v <= 0.0:
                raise CurdlValidationError(f"{field} must be > 0mm, got {v}", val_node.span)

            updated = replace(geo, **{attr_name: v})
            if (
                geo.model == "pyramid"
                and updated.base_mm is not None
                and updated.top_mm > updated.base_mm
            ):
                raise CurdlValidationError(
                    f"pyramid base ({updated.base_mm}mm) must be >= top ({updated.top_mm}mm)",
                    val_node.span,
                )
            new_depth = compute_max_depth_mm(
                updated.model,
                half_thickness_mm=updated.half_thickness_mm,
                diameter_mm=updated.diameter_mm,
                height_mm=updated.height_mm,
                length_mm=updated.length_mm,
                width_mm=updated.width_mm,
                base_mm=updated.base_mm,
                top_mm=updated.top_mm,
            )
            if new_depth <= updated.surface_dz_mm:
                raise CurdlValidationError(
                    f"geometry max-depth ({new_depth}mm) must be > "
                    f"surface-dz ({updated.surface_dz_mm}mm)",
                    val_node.span,
                )
            return replace(recipe, geometry=replace(updated, half_thickness_mm=new_depth)), v

        raise CurdlEvalError(f"Unknown geometry field ':{selector}'", sel_span)

    if parts[0] == "guards" and len(parts) == 2:
        field = parts[1]
        g = recipe.guards
        if field == "ph-at-24h-max":
            v = _as_number(evaluated, val_node.span)
            ng = replace(g, ph_at_24h_max=v)
        elif field == "max-headspace-nh3":
            v = normalize_gas_ppmv(_to_expr_node(evaluated, val_node.span))
            ng = replace(g, max_headspace_nh3_ppmv=v)
        elif field == "min-aw":
            v = _as_number(evaluated, val_node.span)
            ng = replace(g, min_aw=v)
        elif field == "max-aw":
            v = _as_number(evaluated, val_node.span)
            ng = replace(g, max_aw=v)
        else:
            raise CurdlEvalError(f"Unknown guards field ':{selector}'", sel_span)
        validate_guards(ng, span=val_node.span)
        return replace(recipe, guards=ng), v

    if parts[0] == "consortium" and len(parts) == 3:
        strain_key, field = parts[1], parts[2]
        norm_key = strain_key.replace("-", "_")
        idx = None
        for i, item in enumerate(recipe.consortium.strains):
            if item.culture.name == strain_key or item.culture.strain_id == norm_key:
                idx = i
                break
        if idx is None:
            raise CurdlEvalError(
                f"Strain '{strain_key}' not found in base recipe consortium",
                sel_span,
            )
        items = list(recipe.consortium.strains)
        if field == "init":
            v = normalize_biomass_gdw_l(_to_expr_node(evaluated, val_node.span))
            if v < 0.0:
                raise CurdlValidationError(f":init must be >= 0, got {v}", val_node.span)
            items[idx] = replace(items[idx], inoculum_gdw_l=v)
            return replace(recipe, consortium=ConsortiumDef(tuple(items))), v
        if field == "at":
            if not isinstance(evaluated, KeywordNode) or evaluated.name not in (
                "paste",
                "surface",
                "veins",
            ):
                raise CurdlValidationError(
                    ":at must be :paste, :surface, or :veins", val_node.span
                )
            items[idx] = replace(items[idx], zone=evaluated.name)
            return replace(recipe, consortium=ConsortiumDef(tuple(items))), evaluated.name
        raise CurdlEvalError(f"Unknown consortium field ':{selector}'", sel_span)

    if parts[0] == "schedule" and len(parts) == 3:
        stage_name, field = parts[1], parts[2]
        st_idx = None
        for i, st in enumerate(recipe.schedule.stages):
            if st.name == stage_name:
                st_idx = i
                break
        if st_idx is None:
            raise CurdlEvalError(
                f"Stage '{stage_name}' not found in base recipe schedule",
                sel_span,
            )
        stages = list(recipe.schedule.stages)
        st = stages[st_idx]
        if field == "temp":
            td = _resolve_temp_field(evaluated, val_node.span)
            stages[st_idx] = replace(st, temp_c=td)
            axis_v: object = td["value"] if td["kind"] == "const" else td
            return replace(recipe, schedule=ScheduleDef(tuple(stages))), axis_v
        if field == "rh":
            rd = _resolve_rh_field(evaluated, val_node.span)
            stages[st_idx] = replace(st, rh_percent=rd)
            axis_v = rd["value"] if rd["kind"] == "const" else rd
            return replace(recipe, schedule=ScheduleDef(tuple(stages))), axis_v
        if field == "for":
            dur = normalize_time_h(_to_expr_node(evaluated, val_node.span))
            if dur <= 0.0:
                raise CurdlValidationError(f"stage :for must be > 0h, got {dur}", val_node.span)
            stages[st_idx] = replace(st, duration_h=dur)
            return replace(recipe, schedule=ScheduleDef(tuple(stages))), dur
        if field == "brine":
            bd = _resolve_brine_field(evaluated, val_node.span)
            stages[st_idx] = replace(st, brine=bd)
            axis_v = bd["nacl_mM"] if bd["kind"] == "const" else bd
            return replace(recipe, schedule=ScheduleDef(tuple(stages))), axis_v
        if field == "wash":
            wd = _resolve_wash_field(evaluated, val_node.span)
            stages[st_idx] = replace(st, brine=wd)
            return replace(recipe, schedule=ScheduleDef(tuple(stages))), wd
        if field == "o2-veins":
            bv = _as_bool(evaluated, val_node.span)
            stages[st_idx] = replace(st, o2_vein_penetration=bv)
            return replace(recipe, schedule=ScheduleDef(tuple(stages))), bv
        if field == "max-dt":
            dt = normalize_time_h(_to_expr_node(evaluated, val_node.span))
            if dt <= 0.0:
                raise CurdlValidationError(f"stage :max-dt must be > 0h, got {dt}", val_node.span)
            stages[st_idx] = replace(st, max_dt_h=dt)
            return replace(recipe, schedule=ScheduleDef(tuple(stages))), dt
        raise CurdlEvalError(f"Unknown schedule field ':{selector}'", sel_span)

    raise CurdlEvalError(f"Invalid sweep selector ':{selector}'", sel_span)


def _eval_sweep(form: ListNode, env: dict[str, object], allowlist: dict) -> SweepDef:
    if len(form.items) < 2 or not isinstance(form.items[1], SymbolNode):
        raise CurdlEvalError("sweep requires an identifier symbol", form.span)
    sweep_id = form.items[1].name
    _, kw_map = _split_kwargs(form.items[2:], {"base", "axes"}, "sweep", form.span)

    base_node = _require_kw(kw_map, "base", "sweep", form.span)
    base_val = _resolve_value(base_node, env)
    if not isinstance(base_val, RecipeDef):
        raise CurdlEvalError("sweep :base must resolve to a recipe", base_node.span)

    axes_node = _require_kw(kw_map, "axes", "sweep", form.span)
    if not isinstance(axes_node, ListNode) or not axes_node.items:
        raise CurdlValidationError("sweep :axes must be a non-empty list", axes_node.span)

    raw_axes: list[tuple[str, SourceSpan, tuple[ExprNode, ...]]] = []
    seen_selectors: set[str] = set()
    for axis_item in axes_node.items:
        if not isinstance(axis_item, ListNode) or len(axis_item.items) != 2:
            raise CurdlValidationError(
                "Each sweep axis must be (:selector [v1 v2 ...])", axis_item.span
            )
        kw_sel, vec_node = axis_item.items
        if not isinstance(kw_sel, KeywordNode):
            raise CurdlEvalError("Sweep axis selector must be a :keyword", kw_sel.span)
        if kw_sel.name in seen_selectors:
            raise CurdlValidationError(
                f"Duplicate sweep axis selector ':{kw_sel.name}'", kw_sel.span
            )
        seen_selectors.add(kw_sel.name)
        if not isinstance(vec_node, VecNode) or not vec_node.items:
            raise CurdlValidationError(
                f"Sweep axis ':{kw_sel.name}' values must be a non-empty [...] vector",
                vec_node.span,
            )
        raw_axes.append((kw_sel.name, kw_sel.span, vec_node.items))

    # Validate each axis element against base_recipe and collect canonical axis values
    axis_defs: list[SweepAxis] = []
    for sel, sel_span, nodes in raw_axes:
        canon_vals: list[object] = []
        for vn in nodes:
            _, cv = _apply_sweep_override(base_val, sel, vn, env, sel_span)
            canon_vals.append(cv)
        axis_defs.append(SweepAxis(selector=sel, values=tuple(canon_vals), raw_nodes=nodes))

    points: list[SweepPoint] = []
    combos = itertools.product(*[list(enumerate(ax.raw_nodes)) for ax in axis_defs])
    for idx, combo in enumerate(combos):
        rec = base_val
        axes_meta: dict[str, object] = {}
        for ax, (_v_idx, v_node) in zip(axis_defs, combo, strict=True):
            # Look up selector span from raw_axes
            sel_span = next(s for name, s, _ in raw_axes if name == ax.selector)
            rec, cv = _apply_sweep_override(rec, ax.selector, v_node, env, sel_span)
            axes_meta[f":{ax.selector}"] = cv
        point_id = f"{sweep_id}__{idx:04d}"
        rec = replace(rec, id=point_id, display_name=f"{base_val.display_name} [{point_id}]")
        validate_recipe_security(rec, allowlist=allowlist, span=form.span)
        points.append(SweepPoint(index=idx, recipe=rec, axes=axes_meta))

    return SweepDef(
        id=sweep_id,
        base_recipe=base_val,
        axes=tuple(axis_defs),
        points=tuple(points),
    )


def _eval_expr(expr: ExprNode, env: dict[str, object]) -> object:
    if isinstance(expr, SymbolNode):
        if expr.name not in env:
            raise CurdlEvalError(f"Unbound symbol '{expr.name}'", expr.span)
        return env[expr.name]
    if isinstance(expr, (KeywordNode, StringNode, BoolNode, NumberNode, QuantityNode)):
        return expr
    if isinstance(expr, VecNode):
        return tuple(_eval_expr(it, env) for it in expr.items)
    if isinstance(expr, ListNode):
        if not expr.items:
            raise CurdlEvalError("Empty S-expression `()` is not valid", expr.span)
        head = expr.items[0]
        if not isinstance(head, SymbolNode):
            raise CurdlEvalError(
                f"Expected form operator symbol, got {type(head).__name__}", head.span
            )
        op = head.name
        if op == "use":
            raise CurdlEvalError("(use ...) is only allowed at top level", expr.span)
        if op == "geometry":
            return _eval_geometry(expr, env)
        if op == "substrate":
            _, sub = _eval_substrate(expr, env, top_level=False)
            return sub
        if op == "consortium":
            return _eval_consortium(expr, env)
        if op == "schedule":
            return _eval_schedule(expr, env)
        if op == "guards":
            _, g = _eval_guards(expr, env, top_level=False)
            return g
        if op == "ramp":
            return _eval_ramp(expr, env)
        if op == "pulse":
            return _eval_pulse(expr, env)
        if op == "every":
            return _eval_every(expr, env)
        raise CurdlEvalError(f"Unknown or non-expression form '{op}'", head.span)
    raise CurdlEvalError(f"Unsupported AST node {type(expr).__name__}", expr.span)


def _resolve_use_path(path_str: str, current_file: Path | None, span: SourceSpan) -> Path:
    candidates: list[Path] = []
    p = Path(path_str)
    if p.is_absolute():
        candidates.append(p)
    else:
        if current_file is not None:
            candidates.append(current_file.parent / p)
        candidates.append(paths.repo_root() / p)
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    raise CurdlEvalError(f"Module not found for (use {path_str!r})", span)


def _evaluate_ast(
    forms: list[ExprNode],
    current_file: Path | None,
    import_stack: tuple[Path, ...],
    cache: dict[Path, ModuleResult],
    allowlist: dict,
    odorant_ids: set[str],
) -> ModuleResult:
    env: dict[str, object] = {}
    exports: dict[str, object] = {}
    recipes: dict[str, RecipeDef] = {}
    sweeps: dict[str, SweepDef] = {}
    cultures: dict[str, CultureDef] = {}

    imported_from: dict[str, Path] = {}
    imported_files: set[Path] = set()

    local_forms: list[tuple[str, ListNode]] = []
    local_defs_by_name: dict[str, ListNode] = {}

    # Pass 1: Process (use ...) imports and collect top-level definitions
    for form in forms:
        if not isinstance(form, ListNode) or not form.items:
            raise CurdlEvalError(
                "Top-level forms must be non-empty S-expressions `(...)`", form.span
            )
        head = form.items[0]
        if not isinstance(head, SymbolNode):
            raise CurdlEvalError("Top-level form must start with an operator symbol", head.span)
        op = head.name

        if op == "use":
            if len(form.items) != 2 or not isinstance(form.items[1], StringNode):
                raise CurdlEvalError("(use ...) requires exactly one string path", form.span)
            target = _resolve_use_path(form.items[1].value, current_file, form.span)
            if target in import_stack:
                chain = " -> ".join(str(p) for p in (*import_stack, target))
                raise CurdlCycleError(f"Cyclic (use ...) import detected: {chain}", form.span)
            if target not in imported_files:
                mod = cache.get(target)
                if mod is None:
                    src = target.read_text(encoding="utf-8")
                    sub_forms = parse(src, file=str(target))
                    mod = _evaluate_ast(
                        sub_forms,
                        current_file=target,
                        import_stack=(*import_stack, target),
                        cache=cache,
                        allowlist=allowlist,
                        odorant_ids=odorant_ids,
                    )
                    cache[target] = mod
                imported_files.add(target)
                for sym, val in mod.exports.items():
                    if sym in imported_from and imported_from[sym] != target:
                        raise CurdlValidationError(
                            f"Imported symbol collision for '{sym}' between "
                            f"{imported_from[sym]} and {target}",
                            form.span,
                        )
                    if sym in local_defs_by_name:
                        raise CurdlValidationError(
                            f"Imported symbol '{sym}' collides with local definition",
                            form.span,
                        )
                    imported_from[sym] = target
                    env[sym] = val
            continue

        if op not in ("def", "culture", "substrate", "guards", "recipe", "sweep"):
            raise CurdlEvalError(f"Unsupported top-level form '{op}'", head.span)

        name = _top_level_def_name(form)
        if name is not None:
            if name in imported_from:
                raise CurdlValidationError(
                    f"Definition '{name}' collides with symbol imported from {imported_from[name]}",
                    form.span,
                )
            if name in local_defs_by_name:
                raise CurdlValidationError(
                    f"Duplicate top-level definition '{name}'",
                    form.span,
                )
            local_defs_by_name[name] = form
            local_forms.append((name, form))
        else:
            # Top-level unnamed substrate/guards has no effect unless named; still validate arity
            raise CurdlEvalError(f"Top-level '{op}' requires a binding name symbol", form.span)

    # Pass 2: Static cycle / recursion rejection BEFORE evaluating any definition
    deps: dict[str, list[str]] = {}
    for name, form in local_forms:
        refs: set[str] = set()
        _extract_free_refs(form, refs, top_level=True)
        deps[name] = [r for r in refs if r in local_defs_by_name]

    state: dict[str, int] = {}  # 0/absent=unvisited, 1=visiting, 2=done
    eval_order: list[str] = []

    def _dfs(node_name: str, trail: list[str]) -> None:
        st = state.get(node_name, 0)
        if st == 2:
            return
        if st == 1:
            cyc = " -> ".join([*trail, node_name])
            raise CurdlCycleError(
                f"Static cycle/recursion detected in definitions: {cyc}",
                local_defs_by_name[node_name].span,
            )
        state[node_name] = 1
        trail.append(node_name)
        for dep in deps[node_name]:
            _dfs(dep, trail)
        trail.pop()
        state[node_name] = 2
        eval_order.append(node_name)

    for name, _ in local_forms:
        if state.get(name, 0) == 0:
            _dfs(name, [])

    # Pass 3: Evaluate definitions in dependency-safe topological order
    for name in eval_order:
        form = local_defs_by_name[name]
        op = form.items[0].name  # type: ignore[union-attr]
        if op == "def":
            if len(form.items) != 3:
                raise CurdlEvalError("(def <name> <expr>) requires exactly 2 arguments", form.span)
            val = _eval_expr(form.items[2], env)
        elif op == "culture":
            val = _eval_culture(form, env, current_file, allowlist, odorant_ids)
            cultures[name] = val
        elif op == "substrate":
            _, val = _eval_substrate(form, env, top_level=True)
        elif op == "guards":
            _, val = _eval_guards(form, env, top_level=True)
        elif op == "recipe":
            val = _eval_recipe(form, env, allowlist)
            recipes[val.id] = val
        elif op == "sweep":
            val = _eval_sweep(form, env, allowlist)
            sweeps[val.id] = val
        else:  # pragma: no cover - guarded above
            raise CurdlEvalError(f"Unsupported top-level form '{op}'", form.span)

        env[name] = val
        exports[name] = val

    return ModuleResult(
        file=current_file.resolve() if current_file is not None else None,
        exports=exports,
        env=env,
        recipes=recipes,
        sweeps=sweeps,
        cultures=cultures,
    )


def evaluate_source(source: str, file: str | Path = "<input>") -> ModuleResult:
    """Parse and evaluate a `curdl` source string."""
    file_str = str(file)
    current_file = Path(file).resolve() if file_str != "<input>" else None
    forms = parse(source, file=file_str)
    allowlist = load_allowlist()
    odorant_ids = _load_odorant_ids()
    cache: dict[Path, ModuleResult] = {}
    import_stack: tuple[Path, ...] = (current_file,) if current_file is not None else ()
    return _evaluate_ast(
        forms=forms,
        current_file=current_file,
        import_stack=import_stack,
        cache=cache,
        allowlist=allowlist,
        odorant_ids=odorant_ids,
    )


def evaluate_file(path: Path) -> ModuleResult:
    """Read, parse, and evaluate a `.curdl` file."""
    resolved = path.resolve()
    src = resolved.read_text(encoding="utf-8")
    return evaluate_source(src, file=resolved)
