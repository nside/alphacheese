"""Importers for open longitudinal cheese datasets (`mi_cheese`, INRAE TANGO, SIDA landmarks)."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from alphacheese_py.ingest.downloader import download_ref_assets
from alphacheese_py.observe.schema import (
    MeasurementPoint,
    ObservationRecord,
    ProtocolContext,
)
from alphacheese_py.observe.store import save_observation, write_observation_index
from alphacheese_py.paths import raw_dir, registry_dir

_MI_CHEESE_CULTURE_STRAINS: dict[str, tuple[str, ...]] = {
    "All": (
        "lactococcus_lactis_chcc10675",
        "streptococcus_thermophilus_chcc4895",
        "lactiplantibacillus_plantarum_tango",
    ),
    "All_HP": (
        "lactococcus_lactis_chcc10675",
        "streptococcus_thermophilus_chcc4895",
        "lactiplantibacillus_plantarum_tango",
    ),
    "All-ST": (
        "lactococcus_lactis_chcc10675",
        "lactiplantibacillus_plantarum_tango",
    ),
    "All-LB": (
        "lactococcus_lactis_chcc10675",
        "streptococcus_thermophilus_chcc4895",
    ),
}


def _to_float_or_none(raw: str | None) -> float | None:
    if raw is None:
        return None
    s = raw.strip()
    if not s or s.lower() in ("nan", "na", "null", "none"):
        return None
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def import_mi_cheese_t1(csv_path: Path | None = None) -> list[ObservationRecord]:
    """Parse Melkonian et al. (2023) `mi_cheese` Tier 1 12-month Cheddar knockout CSV."""
    p = csv_path or (raw_dir() / "ref" / "mi_cheese_t1.csv")
    if not p.exists():
        raise FileNotFoundError(
            f"mi_cheese Tier 1 CSV not found at {p}. Run `curdl observe bootstrap` or download ref."
        )

    with p.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    if len(rows) < 3:
        raise ValueError(f"Unexpected mi_cheese_t1.csv structure in {p}")

    names = [c.strip() for c in rows[1]]
    col_idx = {name: idx for idx, name in enumerate(names)}

    # Group replicates by (culture, ripening_months)
    grouped: dict[tuple[str, float], list[list[str]]] = defaultdict(list)
    for row in rows[2:]:
        if len(row) < 15:
            continue
        cult = row[col_idx["Culture"]].strip()
        months = _to_float_or_none(row[col_idx["Ripening months"]])
        if not cult or months is None:
            continue
        grouped[(cult, months)].append(row)

    cultures = sorted({c for c, _ in grouped})
    records: list[ObservationRecord] = []

    scalar_specs: list[tuple[str, str, float, float, str | None]] = [
        # (csv_col, canonical_metric, scale_mult, instrument_sigma, method)
        ("pH value", "ph", 1.0, 0.02, "spear_electrode_2wk"),
        ("MOISTURE", "moisture_frac", 0.01, 0.005, "oven_moisture_2wk"),
        ("FAT", "fat_fraction", 0.01, 0.005, "dairy_fat_2wk"),
        ("Salt-in-moisture", "sm_pct", 1.0, 0.10, "chloride_sm_2wk"),
        ("Lactic acid", "lactate_mg_g", 1.0, 0.35, "hplc_organic_acids"),
        ("Citric acid", "citrate_mg_g", 1.0, 0.10, "hplc_organic_acids"),
        ("Acetic acid", "acetate_mg_g", 1.0, 0.05, "hplc_organic_acids"),
        ("Butyric acid", "butyric_acid_mg_g", 1.0, 0.05, "hplc_organic_acids"),
        ("Lactose", "lactose_mg_g", 1.0, 0.15, "hplc_sugars"),
        ("Primary proteolysis", "primary_proteolysis_pct", 1.0, 0.50, "ph46_sn_tn"),
        ("Secondary proteolysis", "secondary_proteolysis_pct", 1.0, 0.50, "pta_sn_tn"),
        ("Total Free Amino Acids", "total_faa_mg_kg", 1.0, 500.0, "hplc_faa"),
        ("Histamine", "histamine_mg_kg", 1.0, 5.0, "hplc_biogenic_amines"),
        ("Tyramine", "tyramine_mg_kg", 1.0, 5.0, "hplc_biogenic_amines"),
    ]
    cfu_specs: list[tuple[str, str]] = [
        ("Mesophilic cocci", "lactococcus_lactis_chcc10675"),
        ("Thermophilic cocci", "streptococcus_thermophilus_chcc4895"),
        ("NSLAB", "nslab_wild"),
    ]

    for cult in cultures:
        months_list = sorted(m for c, m in grouped if c == cult)
        meas: list[MeasurementPoint] = []
        init_moist = None
        init_fat = None
        init_sm = None

        for months in months_list:
            subrows = grouped[(cult, months)]
            # 0.5 months = 14 days (336 h); 3/6/9/12 months = 30.4375 d/mo
            time_h = 336.0 if abs(months - 0.5) < 1e-6 else round(months * 30.4375 * 24.0, 2)

            for csv_col, metric, scale, inst_sig, method in scalar_specs:
                if csv_col not in col_idx:
                    continue
                vals = [
                    v * scale
                    for r in subrows
                    if (v := _to_float_or_none(r[col_idx[csv_col]])) is not None
                ]
                if not vals:
                    continue
                mp = MeasurementPoint.from_replicates(
                    metric=metric,
                    time_h=time_h,
                    zone="bulk",
                    replicates=vals,
                    instrument_sigma=inst_sig,
                    temp_c=20.0 if metric == "ph" else None,
                    instrument_id="mi_cheese_t1_lab",
                    method=method,
                )
                meas.append(mp)
                if abs(months - 0.5) < 1e-6:
                    if metric == "moisture_frac":
                        init_moist = mp.value
                    elif metric == "fat_fraction":
                        init_fat = mp.value
                    elif metric == "sm_pct":
                        init_sm = mp.value

            for csv_col, sp_id in cfu_specs:
                if csv_col not in col_idx:
                    continue
                log_vals = [
                    math.log10(v)
                    for r in subrows
                    if (v := _to_float_or_none(r[col_idx[csv_col]])) is not None and v > 0.0
                ]
                if not log_vals:
                    continue
                meas.append(
                    MeasurementPoint.from_replicates(
                        metric="biomass_log10_cfu_g",
                        time_h=time_h,
                        zone="bulk",
                        replicates=log_vals,
                        instrument_sigma=0.25,
                        species_id=sp_id,
                        temp_c=None,
                        instrument_id="mi_cheese_plate_counts",
                        method="selective_plate_cfu",
                    )
                )

        records.append(
            ObservationRecord(
                observation_id=f"mi_cheese_cheddar_{cult}",
                source_type="open_dataset",
                dataset_name="mi_cheese_t1",
                provenance=(
                    "Melkonian et al. 2023 (Nature Communications) mi_cheese Tier 1 Cheddar "
                    f"knockout '{cult}' (MIT license; commit 015bbe51df1e)"
                ),
                protocol=ProtocolContext(
                    recipe_id=f"mi_cheese_cheddar_{cult}",
                    cheese_family="gouda_cheddar",
                    shape="brick",
                    consortium_strains=_MI_CHEESE_CULTURE_STRAINS.get(cult, ()),
                    milk_species="cow",
                    init_moisture=init_moist,
                    init_fat=init_fat,
                    init_sm_pct=init_sm,
                    ripening_temp_c=9.0,
                    notes=(
                        f"Experimental Cheddar knockout group '{cult}' "
                        "aged 2 weeks to 12 months."
                    ),
                ),
                measurements=tuple(meas),
            )
        )

    return records


def import_tango_datasets(ref_dir: Path | None = None) -> list[ObservationRecord]:
    """Parse pinned INRAE TANGO pure experimental growth, metabolite, and community tables."""
    rdir = ref_dir or (raw_dir() / "ref")
    growth_p = rdir / "tango_growth_exp.csv"
    comm_p = rdir / "tango_community_data.tsv"
    freud_p = rdir / "tango_metabolites_freud.tsv"

    for p in (growth_p, comm_p, freud_p):
        if not p.exists():
            raise FileNotFoundError(
                f"TANGO experimental table missing at {p}. Run `curdl observe bootstrap`."
            )

    species_map = {
        "lactis": "lactococcus_lactis_inf517",
        "plantarum": "lactiplantibacillus_plantarum_tango",
        "freudenreichii": "propionibacterium_freudenreichii_tango",
    }

    # 1. Single-species GrowthExp curves (pH & CFU/g replicates)
    growth_buckets: dict[tuple[str, str, float], list[float]] = defaultdict(list)
    with growth_p.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sp = row["species"].strip()
            t_h = _to_float_or_none(row["time"])
            typ = row["type"].strip()
            val = _to_float_or_none(row["value"])
            if sp not in species_map or t_h is None or val is None:
                continue
            if typ == "pH":
                growth_buckets[(sp, "ph", t_h)].append(val)
            elif typ == "numbering" and val > 0.0:
                growth_buckets[(sp, "biomass_log10_cfu_g", t_h)].append(math.log10(val))

    records: list[ObservationRecord] = []
    for sp_key in ("lactis", "plantarum", "freudenreichii"):
        strain_id = species_map[sp_key]
        meas: list[MeasurementPoint] = []
        keys = sorted(
            (typ, t_h) for (s, typ, t_h) in growth_buckets if s == sp_key
        )
        for typ, t_h in keys:
            vals = growth_buckets[(sp_key, typ, t_h)]
            if typ == "ph":
                meas.append(
                    MeasurementPoint.from_replicates(
                        metric="ph",
                        time_h=t_h,
                        zone="bulk",
                        replicates=vals,
                        instrument_sigma=0.03,
                        temp_c=30.0,
                        instrument_id="tango_growth_ph_probe",
                        method="liquid_milk_monoculture_ph",
                    )
                )
            else:
                meas.append(
                    MeasurementPoint.from_replicates(
                        metric="biomass_log10_cfu_g",
                        time_h=t_h,
                        zone="bulk",
                        replicates=vals,
                        instrument_sigma=0.20,
                        species_id=strain_id,
                        temp_c=None,
                        instrument_id="tango_growth_plate_cfu",
                        method="monoculture_plate_counts",
                    )
                )

        # Attach P. freudenreichii 89h metabolite dosage measurements (g/L in lactate broth)
        if sp_key == "freudenreichii":
            met_map = {
                "EX_lac__L_e": ("lactate_g_l", "g/L"),
                "EX_ac_e": ("acetate_g_l", "g/L"),
                "EX_ppa_e": ("propionate_g_l", "g/L"),
                "EX_succ_e": ("succinate_g_l", "g/L"),
            }
            with freud_p.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    met = row["metabolite"].strip()
                    if met not in met_map:
                        continue
                    metric, unit = met_map[met]
                    t_h = float(row["time"])
                    mean_v = float(row["mean"])
                    sd_v = float(row["std"])
                    meas.append(
                        MeasurementPoint(
                            metric=metric,
                            time_h=t_h,
                            zone="bulk",
                            value=mean_v,
                            unit=unit,
                            instrument_sigma=max(sd_v, 0.05),
                            std=sd_v,
                            temp_c=None,
                            instrument_id="tango_freud_hplc",
                            method="hplc_yel_lactate_broth_g_l",
                        )
                    )

        notes = (
            "INRAE TANGO monoculture liquid-milk acidification & growth replicates."
            if sp_key != "freudenreichii"
            else (
                "INRAE TANGO P. freudenreichii monoculture growth + 89h HPLC metabolites "
                "(g/L in racemic DL-lactate YEL broth; EX_lac__L_e measures L-enantiomer)."
            )
        )
        records.append(
            ObservationRecord(
                observation_id=f"tango_growth_{sp_key}",
                source_type="open_dataset",
                dataset_name="inrae_tango",
                provenance=(
                    "INRAE TANGO experimental monoculture dataset "
                    "(forge.inrae.fr/tango/tango_models @ bc0bd9895942; data only, zero GPL code)"
                ),
                protocol=ProtocolContext(
                    recipe_id=f"tango_growth_{sp_key}",
                    cheese_family="swiss" if sp_key == "freudenreichii" else "gouda_cheddar",
                    shape="plug_1d",
                    consortium_strains=(strain_id,),
                    milk_species="cow",
                    init_moisture=0.88,
                    init_fat=0.035,
                    init_sm_pct=0.10,
                    ripening_temp_c=30.0,
                    notes=notes,
                ),
                measurements=tuple(meas),
            )
        )

    # 2. 3-species Swiss-style experimental community (0..1176 h = 49 days)
    comm_meas: list[MeasurementPoint] = []
    with comm_p.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        # Group duplicate time=60 (Demoul vs before_ripening) cleanly by (species, time)
        comm_buckets: dict[tuple[str, float], list[float]] = defaultdict(list)
        for row in reader:
            sp = row["bacteria"].strip()
            t_h = _to_float_or_none(row["time"])
            dens = _to_float_or_none(row["density_com"])
            if sp not in species_map or t_h is None or dens is None:
                continue
            comm_buckets[(sp, t_h)].append(dens)

    for (sp, t_h), vals in sorted(comm_buckets.items()):
        comm_meas.append(
            MeasurementPoint.from_replicates(
                metric="biomass_log10_cfu_g",
                time_h=t_h,
                zone="bulk",
                replicates=vals,
                instrument_sigma=0.25,
                species_id=species_map[sp],
                temp_c=None,
                instrument_id="tango_community_cfu",
                method="cheese_community_plate_counts",
            )
        )

    records.append(
        ObservationRecord(
            observation_id="tango_community_swiss",
            source_type="open_dataset",
            dataset_name="inrae_tango",
            provenance=(
                "INRAE TANGO 3-species Swiss-style cheese community experiment "
                "(49d / 1176h; forge.inrae.fr/tango/tango_models @ bc0bd9895942; data only)"
            ),
            protocol=ProtocolContext(
                recipe_id="tango_community_swiss",
                cheese_family="swiss",
                shape="wheel",
                consortium_strains=(
                    "lactococcus_lactis_inf517",
                    "lactiplantibacillus_plantarum_tango",
                    "propionibacterium_freudenreichii_tango",
                ),
                milk_species="cow",
                init_moisture=0.47,
                init_fat=0.29,
                init_sm_pct=2.20,
                ripening_temp_c=16.0,
                notes=(
                    "3-species community log10(CFU/g) across molding, demolding, "
                    "4wk & 7wk aging."
                ),
            ),
            measurements=tuple(comm_meas),
        )
    )

    return records


def import_sida_landmarks(landmarks_path: Path | None = None) -> list[ObservationRecord]:
    """Import quantitative SIDA/OAV cheese reference profiles from `cheese_landmarks.json`."""
    p = landmarks_path or (registry_dir() / "cheese_landmarks.json")
    raw = json.loads(p.read_text(encoding="utf-8"))
    landmarks = raw.get("landmarks", {})
    records: list[ObservationRecord] = []

    typical_age_h = {
        "gouda": 210.0 * 24.0,
        "cheddar": 180.0 * 24.0,
        "swiss_emmental": 60.0 * 24.0,
        "blue_roquefort": 60.0 * 24.0,
        "washed_rind": 42.0 * 24.0,
        "bloomy_camembert": 35.0 * 24.0,
    }

    for lm_id, cfg in sorted(landmarks.items()):
        t_h = typical_age_h.get(lm_id, 60.0 * 24.0)
        meas: list[MeasurementPoint] = [
            MeasurementPoint(
                metric="ph",
                time_h=t_h,
                zone="bulk",
                value=float(cfg["typical_ph"]),
                unit="pH",
                instrument_sigma=0.10,
                temp_c=float(cfg.get("typical_temp_c", 20.0)),
                instrument_id="literature_sida_anchor",
                method="published_cheese_anchor",
            ),
            MeasurementPoint(
                metric="moisture_frac",
                time_h=t_h,
                zone="bulk",
                value=float(cfg["water_fraction"]),
                unit="frac",
                instrument_sigma=0.02,
                temp_c=None,
                instrument_id="literature_sida_anchor",
                method="published_cheese_anchor",
            ),
            MeasurementPoint(
                metric="fat_fraction",
                time_h=t_h,
                zone="bulk",
                value=float(cfg["fat_fraction"]),
                unit="frac",
                instrument_sigma=0.02,
                temp_c=None,
                instrument_id="literature_sida_anchor",
                method="published_cheese_anchor",
            ),
        ]
        for voc_id, conc in sorted(cfg.get("concentrations_ug_kg", {}).items()):
            c_val = float(conc)
            meas.append(
                MeasurementPoint(
                    metric="voc_ug_kg",
                    time_h=t_h,
                    zone="bulk",
                    value=c_val,
                    unit="ug/kg",
                    instrument_sigma=max(0.25 * c_val, 1.0),
                    analyte_id=voc_id,
                    temp_c=float(cfg.get("typical_temp_c", 20.0)),
                    instrument_id="literature_sida_gcms",
                    method="published_sida_oav",
                )
            )

        records.append(
            ObservationRecord(
                observation_id=f"sida_{lm_id}",
                source_type="open_dataset",
                dataset_name="sida_cheese_landmarks",
                provenance=str(cfg.get("provenance", "registry/cheese_landmarks.json")),
                protocol=ProtocolContext(
                    cheese_family=str(cfg["family"]),
                    commercial_name=str(cfg["display_name"]),
                    init_moisture=float(cfg["water_fraction"]),
                    init_fat=float(cfg["fat_fraction"]),
                    notes="Quantitative published SIDA volatile profile anchor.",
                ),
                measurements=tuple(meas),
            )
        )

    return records


def bootstrap_open_observations(
    out_dir: Path,
    *,
    ensure_downloads: bool = True,
) -> list[ObservationRecord]:
    """Download pinned ref datasets (if needed) and materialize all open observation records."""
    if ensure_downloads:
        download_ref_assets()
    records: list[ObservationRecord] = []
    records.extend(import_mi_cheese_t1())
    records.extend(import_tango_datasets())
    records.extend(import_sida_landmarks())

    for rec in records:
        save_observation(rec, out_dir)
    write_observation_index(records, out_dir)
    return records
