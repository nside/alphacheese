"""Canonical, instrument-traceable observation schema for `curdl observe`."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

OBSERVATION_SCHEMA_VERSION = "0.1"

VALID_SOURCE_TYPES: frozenset[str] = frozenset(
    {
        "open_dataset",
        "pdo_atlas",
        "wet_lab_batch",
        "micro_puck",
        "curd_slurry",
    }
)

VALID_ZONES: frozenset[str] = frozenset(
    {
        "bulk",
        "rind_0_2mm",
        "subrind_2_5mm",
        "core",
        "surface",
        "headspace",
    }
)

# canonical_metric -> (default_unit, min_val, max_val)
CANONICAL_METRICS: dict[str, tuple[str, float, float]] = {
    "ph": ("pH", 2.0, 12.0),
    "aw": ("aw", 0.50, 1.00),
    "moisture_frac": ("frac", 0.05, 0.98),
    "fat_fraction": ("frac", 0.0, 0.85),
    "sm_pct": ("%", 0.0, 25.0),
    "lactate_mg_g": ("mg/g", 0.0, 60.0),
    "lactate_mM": ("mM", 0.0, 1000.0),
    "lactate_g_l": ("g/L", 0.0, 100.0),
    "lactose_mg_g": ("mg/g", 0.0, 100.0),
    "citrate_mg_g": ("mg/g", 0.0, 20.0),
    "acetate_mg_g": ("mg/g", 0.0, 40.0),
    "acetate_g_l": ("g/L", 0.0, 50.0),
    "propionate_mg_g": ("mg/g", 0.0, 40.0),
    "propionate_g_l": ("g/L", 0.0, 50.0),
    "butyric_acid_mg_g": ("mg/g", 0.0, 40.0),
    "succinate_g_l": ("g/L", 0.0, 50.0),
    "primary_proteolysis_pct": ("%", 0.0, 100.0),
    "secondary_proteolysis_pct": ("%", 0.0, 100.0),
    "total_faa_mg_kg": ("mg/kg", 0.0, 150000.0),
    "nh3_headspace_ppmv": ("ppm_v", 0.0, 5000.0),
    "biomass_log10_cfu_g": ("log10(CFU/g)", 0.0, 13.0),
    "histamine_mg_kg": ("mg/kg", 0.0, 10000.0),
    "tyramine_mg_kg": ("mg/kg", 0.0, 10000.0),
    "voc_ug_kg": ("ug/kg", 0.0, 2e7),
    "firmness_n": ("N", 0.0, 1000.0),
    "rind_color_l": ("CIELAB", 0.0, 100.0),
    "rind_color_a": ("CIELAB", -128.0, 128.0),
    "rind_color_b": ("CIELAB", -128.0, 128.0),
    "weight_g": ("g", 0.0, 200000.0),
}


def _clean_float(val: Any, name: str) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite numeric value for '{name}': {val!r}")
    return f


@dataclass(frozen=True)
class MeasurementPoint:
    """Single traceable physical, chemical, or microbial measurement."""

    metric: str
    time_h: float
    zone: str
    value: float
    unit: str
    instrument_sigma: float
    species_id: str | None = None
    analyte_id: str | None = None
    replicates: tuple[float, ...] | None = None
    std: float | None = None
    temp_c: float | None = 20.0
    instrument_id: str | None = None
    method: str | None = None
    cal_verified_utc: str | None = None

    def __post_init__(self) -> None:
        if self.metric not in CANONICAL_METRICS:
            raise ValueError(
                f"Unknown canonical metric '{self.metric}'. "
                f"Allowed: {sorted(CANONICAL_METRICS)}"
            )
        if self.zone not in VALID_ZONES:
            raise ValueError(f"Invalid zone '{self.zone}'. Allowed: {sorted(VALID_ZONES)}")
        t_h = _clean_float(self.time_h, "time_h")
        if t_h < 0.0:
            raise ValueError(f"time_h must be >= 0, got {t_h}")
        val = _clean_float(self.value, "value")
        expected_unit, lo, hi = CANONICAL_METRICS[self.metric]
        if self.unit != expected_unit:
            raise ValueError(
                f"Metric '{self.metric}' requires canonical unit '{expected_unit}', "
                f"got '{self.unit}'"
            )
        if not (lo <= val <= hi):
            raise ValueError(
                f"Metric '{self.metric}' value {val} outside physical bounds [{lo}, {hi}]"
            )
        sig = _clean_float(self.instrument_sigma, "instrument_sigma")
        if sig <= 0.0:
            raise ValueError(f"instrument_sigma must be > 0, got {sig}")
        if self.std is not None:
            sd = _clean_float(self.std, "std")
            if sd < 0.0:
                raise ValueError(f"std must be >= 0, got {sd}")
        if self.replicates is not None:
            if len(self.replicates) == 0:
                raise ValueError("replicates cannot be empty when provided")
            for idx, r in enumerate(self.replicates):
                rf = _clean_float(r, f"replicates[{idx}]")
                if not (lo <= rf <= hi):
                    raise ValueError(
                        f"Metric '{self.metric}' replicate {rf} outside [{lo}, {hi}]"
                    )
        if self.metric == "voc_ug_kg" and not self.analyte_id:
            raise ValueError("Metric 'voc_ug_kg' requires analyte_id")
        if self.metric == "biomass_log10_cfu_g" and not self.species_id:
            raise ValueError("Metric 'biomass_log10_cfu_g' requires species_id")
        if self.temp_c is not None:
            tc = _clean_float(self.temp_c, "temp_c")
            if not (-20.0 <= tc <= 100.0):
                raise ValueError(f"temp_c={tc} outside [-20, 100]")

    @property
    def effective_sigma(self) -> float:
        """Combined instrument + empirical replicate uncertainty."""
        rep_sd = float(self.std) if self.std is not None else 0.0
        return float(math.sqrt(self.instrument_sigma**2 + rep_sd**2))

    @classmethod
    def from_replicates(
        cls,
        *,
        metric: str,
        time_h: float,
        zone: str,
        replicates: list[float] | tuple[float, ...],
        instrument_sigma: float,
        species_id: str | None = None,
        analyte_id: str | None = None,
        temp_c: float | None = 20.0,
        instrument_id: str | None = None,
        method: str | None = None,
        cal_verified_utc: str | None = None,
    ) -> MeasurementPoint:
        if not replicates:
            raise ValueError("replicates must contain at least one reading")
        arr = [float(x) for x in replicates]
        mean_val = sum(arr) / len(arr)
        if len(arr) > 1:
            var = sum((x - mean_val) ** 2 for x in arr) / (len(arr) - 1)
            sd = math.sqrt(max(var, 0.0))
        else:
            sd = 0.0
        unit = CANONICAL_METRICS[metric][0]
        return cls(
            metric=metric,
            time_h=round(float(time_h), 6),
            zone=zone,
            value=round(mean_val, 6),
            unit=unit,
            instrument_sigma=round(float(instrument_sigma), 6),
            species_id=species_id,
            analyte_id=analyte_id,
            replicates=tuple(round(x, 6) for x in arr),
            std=round(sd, 6),
            temp_c=round(float(temp_c), 3) if temp_c is not None else None,
            instrument_id=instrument_id,
            method=method,
            cal_verified_utc=cal_verified_utc,
        )

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "metric": self.metric,
            "time_h": round(float(self.time_h), 6),
            "zone": self.zone,
            "value": round(float(self.value), 6),
            "unit": self.unit,
            "instrument_sigma": round(float(self.instrument_sigma), 6),
        }
        if self.species_id is not None:
            d["species_id"] = self.species_id
        if self.analyte_id is not None:
            d["analyte_id"] = self.analyte_id
        if self.replicates is not None:
            d["replicates"] = [round(float(r), 6) for r in self.replicates]
        if self.std is not None:
            d["std"] = round(float(self.std), 6)
        if self.temp_c is not None:
            d["temp_c"] = round(float(self.temp_c), 3)
        if self.instrument_id is not None:
            d["instrument_id"] = self.instrument_id
        if self.method is not None:
            d["method"] = self.method
        if self.cal_verified_utc is not None:
            d["cal_verified_utc"] = self.cal_verified_utc
        return d

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> MeasurementPoint:
        reps_raw = raw.get("replicates")
        reps = tuple(float(x) for x in reps_raw) if reps_raw is not None else None
        metric = str(raw["metric"])
        unit = str(raw.get("unit") or CANONICAL_METRICS[metric][0])
        if reps is not None and "value" not in raw:
            return cls.from_replicates(
                metric=metric,
                time_h=float(raw["time_h"]),
                zone=str(raw["zone"]),
                replicates=reps,
                instrument_sigma=float(raw["instrument_sigma"]),
                species_id=raw.get("species_id"),
                analyte_id=raw.get("analyte_id"),
                temp_c=float(raw["temp_c"]) if raw.get("temp_c") is not None else None,
                instrument_id=raw.get("instrument_id"),
                method=raw.get("method"),
                cal_verified_utc=raw.get("cal_verified_utc"),
            )
        return cls(
            metric=metric,
            time_h=float(raw["time_h"]),
            zone=str(raw["zone"]),
            value=float(raw["value"]),
            unit=unit,
            instrument_sigma=float(raw["instrument_sigma"]),
            species_id=raw.get("species_id"),
            analyte_id=raw.get("analyte_id"),
            replicates=reps,
            std=float(raw["std"]) if raw.get("std") is not None else None,
            temp_c=float(raw["temp_c"]) if raw.get("temp_c") is not None else None,
            instrument_id=raw.get("instrument_id"),
            method=raw.get("method"),
            cal_verified_utc=raw.get("cal_verified_utc"),
        )


@dataclass(frozen=True)
class ProtocolContext:
    """Experimental, commercial, or simulation-linked context for an observation."""

    recipe_id: str | None = None
    run_sha256: str | None = None
    cheese_family: str | None = None
    commercial_name: str | None = None
    shape: str | None = None
    consortium_strains: tuple[str, ...] = ()
    milk_species: str = "cow"
    init_moisture: float | None = None
    init_fat: float | None = None
    init_sm_pct: float | None = None
    ripening_temp_c: float | None = None
    notes: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"milk_species": self.milk_species}
        if self.recipe_id is not None:
            d["recipe_id"] = self.recipe_id
        if self.run_sha256 is not None:
            d["run_sha256"] = self.run_sha256
        if self.cheese_family is not None:
            d["cheese_family"] = self.cheese_family
        if self.commercial_name is not None:
            d["commercial_name"] = self.commercial_name
        if self.shape is not None:
            d["shape"] = self.shape
        if self.consortium_strains:
            d["consortium_strains"] = list(self.consortium_strains)
        if self.init_moisture is not None:
            d["init_moisture"] = round(float(self.init_moisture), 5)
        if self.init_fat is not None:
            d["init_fat"] = round(float(self.init_fat), 5)
        if self.init_sm_pct is not None:
            d["init_sm_pct"] = round(float(self.init_sm_pct), 4)
        if self.ripening_temp_c is not None:
            d["ripening_temp_c"] = round(float(self.ripening_temp_c), 3)
        if self.notes is not None:
            d["notes"] = self.notes
        return d

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ProtocolContext:
        return cls(
            recipe_id=raw.get("recipe_id"),
            run_sha256=raw.get("run_sha256"),
            cheese_family=raw.get("cheese_family"),
            commercial_name=raw.get("commercial_name"),
            shape=raw.get("shape"),
            consortium_strains=tuple(str(s) for s in raw.get("consortium_strains", [])),
            milk_species=str(raw.get("milk_species", "cow")),
            init_moisture=(
                float(raw["init_moisture"]) if raw.get("init_moisture") is not None else None
            ),
            init_fat=float(raw["init_fat"]) if raw.get("init_fat") is not None else None,
            init_sm_pct=(
                float(raw["init_sm_pct"]) if raw.get("init_sm_pct") is not None else None
            ),
            ripening_temp_c=(
                float(raw["ripening_temp_c"]) if raw.get("ripening_temp_c") is not None else None
            ),
            notes=raw.get("notes"),
        )


@dataclass(frozen=True)
class VatLog:
    """Forward-compatible make-day vat & syneresis record (M5 Phase 0 ready)."""

    milk_ph: float | None = None
    rennet_floc_min: float | None = None
    cut_size_mm: float | None = None
    scald_temp_c: float | None = None
    drain_ph: float | None = None
    press_hours: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            k: round(float(v), 4)
            for k, v in {
                "milk_ph": self.milk_ph,
                "rennet_floc_min": self.rennet_floc_min,
                "cut_size_mm": self.cut_size_mm,
                "scald_temp_c": self.scald_temp_c,
                "drain_ph": self.drain_ph,
                "press_hours": self.press_hours,
            }.items()
            if v is not None
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> VatLog:
        return cls(
            milk_ph=float(raw["milk_ph"]) if raw.get("milk_ph") is not None else None,
            rennet_floc_min=(
                float(raw["rennet_floc_min"]) if raw.get("rennet_floc_min") is not None else None
            ),
            cut_size_mm=(
                float(raw["cut_size_mm"]) if raw.get("cut_size_mm") is not None else None
            ),
            scald_temp_c=(
                float(raw["scald_temp_c"]) if raw.get("scald_temp_c") is not None else None
            ),
            drain_ph=float(raw["drain_ph"]) if raw.get("drain_ph") is not None else None,
            press_hours=(
                float(raw["press_hours"]) if raw.get("press_hours") is not None else None
            ),
        )


@dataclass(frozen=True)
class SensoryEvaluation:
    """Forward-compatible structured human tasting & causal critique record (M4b/M5)."""

    taster_id: str
    blind: bool = True
    saltiness: float | None = None
    sourness: float | None = None
    bitterness: float | None = None
    umami: float | None = None
    sweetness: float | None = None
    firmness: float | None = None
    elasticity: float | None = None
    creaminess: float | None = None
    rind_intensity: float | None = None
    overall_liking: float | None = None
    critiques: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.taster_id.strip():
            raise ValueError("SensoryEvaluation.taster_id must be non-empty")
        for attr in (
            "saltiness",
            "sourness",
            "bitterness",
            "umami",
            "sweetness",
            "firmness",
            "elasticity",
            "creaminess",
            "rind_intensity",
            "overall_liking",
        ):
            val = getattr(self, attr)
            if val is not None:
                vf = _clean_float(val, attr)
                if not (0.0 <= vf <= 10.0):
                    raise ValueError(f"Sensory score '{attr}'={vf} must lie in [0, 10]")

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"taster_id": self.taster_id, "blind": bool(self.blind)}
        for attr in (
            "saltiness",
            "sourness",
            "bitterness",
            "umami",
            "sweetness",
            "firmness",
            "elasticity",
            "creaminess",
            "rind_intensity",
            "overall_liking",
        ):
            val = getattr(self, attr)
            if val is not None:
                d[attr] = round(float(val), 3)
        if self.critiques:
            d["critiques"] = list(self.critiques)
        return d

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SensoryEvaluation:
        return cls(
            taster_id=str(raw["taster_id"]),
            blind=bool(raw.get("blind", True)),
            saltiness=float(raw["saltiness"]) if raw.get("saltiness") is not None else None,
            sourness=float(raw["sourness"]) if raw.get("sourness") is not None else None,
            bitterness=float(raw["bitterness"]) if raw.get("bitterness") is not None else None,
            umami=float(raw["umami"]) if raw.get("umami") is not None else None,
            sweetness=float(raw["sweetness"]) if raw.get("sweetness") is not None else None,
            firmness=float(raw["firmness"]) if raw.get("firmness") is not None else None,
            elasticity=float(raw["elasticity"]) if raw.get("elasticity") is not None else None,
            creaminess=float(raw["creaminess"]) if raw.get("creaminess") is not None else None,
            rind_intensity=(
                float(raw["rind_intensity"]) if raw.get("rind_intensity") is not None else None
            ),
            overall_liking=(
                float(raw["overall_liking"]) if raw.get("overall_liking") is not None else None
            ),
            critiques=tuple(str(c) for c in raw.get("critiques", [])),
        )


@dataclass(frozen=True)
class PairwiseComparison:
    """Blind pairwise preference comparison (feeds Bradley-Terry preference model)."""

    winner_id: str
    loser_id: str
    taster_id: str
    blind: bool = True
    margin: float = 1.0
    critique: str | None = None

    def __post_init__(self) -> None:
        if not self.winner_id or not self.loser_id or self.winner_id == self.loser_id:
            raise ValueError(
                "PairwiseComparison requires distinct non-empty winner_id and loser_id"
            )
        if self.margin <= 0.0:
            raise ValueError(f"PairwiseComparison margin must be > 0, got {self.margin}")

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "winner_id": self.winner_id,
            "loser_id": self.loser_id,
            "taster_id": self.taster_id,
            "blind": bool(self.blind),
            "margin": round(float(self.margin), 4),
        }
        if self.critique is not None:
            d["critique"] = self.critique
        return d

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PairwiseComparison:
        return cls(
            winner_id=str(raw["winner_id"]),
            loser_id=str(raw["loser_id"]),
            taster_id=str(raw["taster_id"]),
            blind=bool(raw.get("blind", True)),
            margin=float(raw.get("margin", 1.0)),
            critique=raw.get("critique"),
        )


@dataclass(frozen=True)
class ObservationRecord:
    """Canonical observation record linking measurements, provenance, and sensory logs."""

    observation_id: str
    source_type: str
    dataset_name: str
    provenance: str
    protocol: ProtocolContext
    measurements: tuple[MeasurementPoint, ...]
    schema_version: str = OBSERVATION_SCHEMA_VERSION
    created_utc: str = field(
        default_factory=lambda: datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    vat_log: VatLog | None = None
    sensory: tuple[SensoryEvaluation, ...] = ()
    pairwise_comparisons: tuple[PairwiseComparison, ...] = ()

    def __post_init__(self) -> None:
        if not self.observation_id.strip():
            raise ValueError("observation_id must be non-empty")
        if self.source_type not in VALID_SOURCE_TYPES:
            raise ValueError(
                f"Invalid source_type '{self.source_type}'. "
                f"Allowed: {sorted(VALID_SOURCE_TYPES)}"
            )
        if not self.measurements and not self.sensory and not self.pairwise_comparisons:
            raise ValueError(
                f"ObservationRecord '{self.observation_id}' must contain at least one "
                "measurement, sensory evaluation, or pairwise comparison"
            )

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "schema_version": self.schema_version,
            "observation_id": self.observation_id,
            "source_type": self.source_type,
            "dataset_name": self.dataset_name,
            "created_utc": self.created_utc,
            "provenance": self.provenance,
            "protocol": self.protocol.to_dict(),
            "measurements": [m.to_dict() for m in self.measurements],
        }
        if self.vat_log is not None:
            vl = self.vat_log.to_dict()
            if vl:
                d["vat_log"] = vl
        if self.sensory:
            d["sensory"] = [s.to_dict() for s in self.sensory]
        if self.pairwise_comparisons:
            d["pairwise_comparisons"] = [p.to_dict() for p in self.pairwise_comparisons]
        return d

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ObservationRecord:
        return cls(
            schema_version=str(raw.get("schema_version", OBSERVATION_SCHEMA_VERSION)),
            observation_id=str(raw["observation_id"]),
            source_type=str(raw["source_type"]),
            dataset_name=str(raw["dataset_name"]),
            created_utc=str(
                raw.get("created_utc") or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            ),
            provenance=str(raw.get("provenance", "")),
            protocol=ProtocolContext.from_dict(raw.get("protocol", {})),
            measurements=tuple(
                MeasurementPoint.from_dict(m) for m in raw.get("measurements", [])
            ),
            vat_log=VatLog.from_dict(raw["vat_log"]) if raw.get("vat_log") else None,
            sensory=tuple(SensoryEvaluation.from_dict(s) for s in raw.get("sensory", [])),
            pairwise_comparisons=tuple(
                PairwiseComparison.from_dict(p) for p in raw.get("pairwise_comparisons", [])
            ),
        )
