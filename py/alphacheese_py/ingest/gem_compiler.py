"""SBML GEM compiler: cobra (glpk) -> patched sparse numeric Parquet/JSON IR.

Applies:
  - Dual-field MetaNetX (MNXM) extraction from both `met.annotation` and `met.notes`
  - Cross-version MNXM synonym canonicalization + BiGG/MetaCyc fallbacks
  - Verified model patches (iNF517 bound relaxation + homolactic PFL=0; B. linens CH4St+EX_ch4s_e;
    Penicillium 1-line L-lactate uptake)
  - Baseline `milk_plus` medium assignment from registry/milk_base_media.toml
  - Live GLPK FBA verification before exporting sparse Parquet/JSON bundle
"""

from __future__ import annotations

import gzip
import json
import re
import tempfile
import tomllib
import warnings
import zipfile
from pathlib import Path

import cobra
import pyarrow as pa
import pyarrow.parquet as pq
from cobra import Metabolite, Reaction
from cobra.io import read_sbml_model

from alphacheese_py.ingest.downloader import download_strain_sbml, load_allowlist
from alphacheese_py.paths import compiled_dir, registry_dir

COMPILER_VERSION = "0.2"

# Cross-version MetaNetX canonicalization (v2/v3 CarveMe -> canonical v4/BiGG/Yeast9 IDs)
MNXM_CANONICAL_SYNONYMS: dict[str, str] = {
    "MNXM84": "MNXM15",  # NH4+ / NH3 (CarveMe MNXM84 -> MNXM15)
    "MNXM729302": "MNXM15",  # NH4+ MNX v4
    "MNXM89602": "MNXM390",  # D-galactose
    "MNXM1105732": "MNXM179",  # L-lactate
    "MNXM1105735": "MNXM285",  # D-lactate
    "MNXM1107898": "MNXM362",  # Lactose
    "MNXM735438": "MNXM4",  # O2
    "MNXM1107769": "MNXM13",  # CO2
    "MNXM1104431": "MNXM26",  # Acetate
    "MNXM1104834": "MNXM356",  # Propionate (verified from freudenreichii ppa_c: MNXM356)
    "MNXM1107760": "MNXM131",  # Citrate
    "MNXM1108051": "MNXM652",  # Methanethiol
    "MNXM124865": "MNXM89582",  # Hydrogen sulfide (HS- / H2S)
}

# Fallback BiGG / MetaCyc exchange metabolite ID -> canonical MNXM ID
BIGG_TO_MNXM: dict[str, str] = {
    "lcts": "MNXM362",
    "lac__L": "MNXM179",
    "lac__D": "MNXM285",
    "o2": "MNXM4",
    "co2": "MNXM13",
    "nh4": "MNXM15",
    "ppa": "MNXM356",
    "ac": "MNXM26",
    "cit": "MNXM131",
    "ch4s": "MNXM652",
    "h2s": "MNXM89582",
    "diact": "MNXM1467",
    "actn__R": "MNXM664",
    "glc__D": "MNXM41",
    "gal": "MNXM390",
    "na1": "MNXM27",
    "h2o": "MNXM2",
    "h": "MNXM1",
    "pi": "MNXM9",
    "so4": "MNXM58",
    # Penicillium MetaCyc IDs
    "OXYGEN-MOLECULE_CCO-BOUNDARY": "MNXM4",
    "CARBON-DIOXIDE_CCO-EXTRACELLULAR": "MNXM13",
    "AMMONIA_CCO-BOUNDARY": "MNXM15",
    "L-LACTATE_CCO-CYTOSOL": "MNXM179",
    "ALPHA-GLUCOSE_CCO-BOUNDARY": "MNXM41",
    "WATER_CCO-BOUNDARY": "MNXM2",
    "SULFATE_CCO-BOUNDARY": "MNXM58",
    "Pi_CCO-BOUNDARY": "MNXM9",
}

# Dynamic 1D spatial solutes mapped by canonical MNXM ID
DYNAMIC_SOLUTE_BY_MNXM: dict[str, str] = {
    "MNXM362": "lactose",
    "MNXM179": "lactate",
    "MNXM4": "o2",
    "MNXM13": "co2",
    "MNXM15": "nh4",
    "MNXM356": "propionate",
    "MNXM26": "acetate",
    "MNXM131": "citrate",
}

# Volatile sulfur exchanges tracked in meta["voc_exchanges"] (Layer A -> Layer B wiring)
VOC_EXCHANGE_BY_MNXM: dict[str, str] = {
    "MNXM652": "methanethiol",
    "MNXM89582": "hydrogen_sulfide",
}


def load_milk_media_registry(path: Path | None = None) -> dict:
    p = path or (registry_dir() / "milk_base_media.toml")
    with p.open("rb") as f:
        return tomllib.load(f)


def extract_mnxm(met: cobra.Metabolite) -> str | None:
    """Dual-field MNXM extraction from `met.annotation` and `met.notes`, canonicalized."""
    candidates: list[str] = []

    ann = met.annotation.get("metanetx.chemical")
    if ann:
        vals = [ann] if isinstance(ann, str) else list(ann)
        for v in vals:
            candidates.extend(re.findall(r"MNXM\d+", str(v)))

    for v in (met.notes or {}).values():
        candidates.extend(re.findall(r"MNXM\d+", str(v)))

    for cid in candidates:
        return MNXM_CANONICAL_SYNONYMS.get(cid, cid)

    # Fallback on BiGG base ID or Penicillium MetaCyc ID
    if met.id in BIGG_TO_MNXM:
        return BIGG_TO_MNXM[met.id]
    base = re.sub(r"(_e|_c|\[e\]|\[c\])$", "", met.id)
    if base in BIGG_TO_MNXM:
        return BIGG_TO_MNXM[base]
    return None


def _read_sbml_any(path: Path, archive_member: str = "") -> cobra.Model:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if archive_member:
            with zipfile.ZipFile(path) as zf, tempfile.NamedTemporaryFile(suffix=".xml") as tf:
                tf.write(zf.read(archive_member))
                tf.flush()
                return read_sbml_model(tf.name)
        if path.suffix == ".gz":
            with gzip.open(path, "rb") as gz, tempfile.NamedTemporaryFile(suffix=".xml") as tf:
                tf.write(gz.read())
                tf.flush()
                return read_sbml_model(tf.name)
        return read_sbml_model(str(path))


def _apply_patches(model: cobra.Model, patches: list[str]) -> list[str]:
    applied: list[str] = []
    for patch in patches:
        if patch == "relax_all_exchange_bounds":
            for rxn in model.exchanges:
                if rxn.upper_bound < 1000.0:
                    rxn.upper_bound = 1000.0
                if rxn.lower_bound > 0.0:
                    rxn.lower_bound = 0.0
            applied.append(patch)
        elif patch == "block_pfl_homolactic":
            if "PFL" in model.reactions:
                model.reactions.get_by_id("PFL").bounds = (0.0, 0.0)
                applied.append(patch)
        elif patch == "add_lactate_export":
            if "EX_lac__L_e" not in model.reactions and "lac__L_c" in model.metabolites:
                # Match external compartment ID used by existing exchanges (e.g., "C_e" or "e")
                ext_comp = (
                    model.metabolites.get_by_id("h_e").compartment
                    if "h_e" in model.metabolites
                    else "e"
                )
                lac_e = Metabolite(
                    "lac__L_e",
                    formula="C3H5O3",
                    name="L-Lactate",
                    compartment=ext_comp,
                    charge=-1,
                )
                lac_e.annotation["metanetx.chemical"] = "MNXM179"
                r_tr = Reaction(
                    "L_LACt2r",
                    name="L-lactate reversible transport via proton symport",
                    lower_bound=-1000.0,
                    upper_bound=1000.0,
                )
                stoich_tr = {model.metabolites.get_by_id("lac__L_c"): -1.0, lac_e: 1.0}
                if "h_c" in model.metabolites and "h_e" in model.metabolites:
                    stoich_tr[model.metabolites.get_by_id("h_c")] = -1.0
                    stoich_tr[model.metabolites.get_by_id("h_e")] = 1.0
                r_tr.add_metabolites(stoich_tr)
                r_ex = Reaction(
                    "EX_lac__L_e",
                    name="L-lactate exchange",
                    lower_bound=0.0,
                    upper_bound=1000.0,
                )
                r_ex.add_metabolites({lac_e: -1.0})
                model.add_reactions([r_tr, r_ex])
                applied.append(patch)
        elif patch == "enable_wood_werkman_frd":
            # Restore reversible fumarate reductase (fum + mql8 <=> succ + mqn8) for
            # anaerobic Wood-Werkman propionic fermentation (3 lac -> 2 ppa + 1 ac + 1 CO2)
            if "FRD2rpp" in model.reactions:
                model.reactions.get_by_id("FRD2rpp").lower_bound = -1000.0
                applied.append(patch)
        elif patch == "enable_leloir_galactose":
            # Restore reversible UDP-glucose pyrophosphorylase (EC 2.7.7.9, dG' ~ 0) so
            # Leloir pathway completes anaerobic lactose/galactose catabolism
            if "GALUi" in model.reactions:
                model.reactions.get_by_id("GALUi").lower_bound = -1000.0
                applied.append(patch)
        elif patch == "add_ch4s_export":
            if "EX_ch4s_e" not in model.reactions and "ch4s_c" in model.metabolites:
                ch4s_e = Metabolite("ch4s_e", formula="CH4S", name="Methanethiol", compartment="e")
                ch4s_e.annotation["metanetx.chemical"] = "MNXM652"
                r_tr = Reaction(
                    "CH4St",
                    name="Methanethiol passive transport",
                    lower_bound=-1000.0,
                    upper_bound=1000.0,
                )
                r_tr.add_metabolites({model.metabolites.get_by_id("ch4s_c"): -1.0, ch4s_e: 1.0})
                r_ex = Reaction(
                    "EX_ch4s_e",
                    name="Methanethiol exchange",
                    lower_bound=0.0,
                    upper_bound=1000.0,
                )
                r_ex.add_metabolites({ch4s_e: -1.0})
                model.add_reactions([r_tr, r_ex])
                applied.append(patch)
        elif patch == "add_penicillium_lactate_uptake":
            if (
                "EX_lac__L_e" not in model.reactions
                and "L-LACTATE_CCO-CYTOSOL" in model.metabolites
            ):
                met_lac = model.metabolites.get_by_id("L-LACTATE_CCO-CYTOSOL")
                met_lac.annotation["metanetx.chemical"] = "MNXM179"
                r_lac = Reaction(
                    "EX_lac__L_e",
                    name="L-lactate exchange",
                    lower_bound=-10.0,
                    upper_bound=1000.0,
                )
                r_lac.add_metabolites({met_lac: -1.0})
                model.add_reactions([r_lac])
                # Block free glucose uptake so mold relies on curd lactate/O2
                if "EX_ALPHA-GLUCOSE_CCO-BOUNDARY" in model.reactions:
                    model.reactions.get_by_id("EX_ALPHA-GLUCOSE_CCO-BOUNDARY").lower_bound = 0.0
                applied.append(patch)
        elif patch == "add_penicillium_co2_exchange":
            if (
                "EX_co2_e" not in model.reactions
                and "CARBON-DIOXIDE_CCO-EXTRACELLULAR" in model.metabolites
            ):
                met_co2 = model.metabolites.get_by_id("CARBON-DIOXIDE_CCO-EXTRACELLULAR")
                met_co2.annotation["metanetx.chemical"] = "MNXM13"
                r_co2 = Reaction(
                    "EX_co2_e",
                    name="CO2 exchange",
                    lower_bound=0.0,
                    upper_bound=1000.0,
                )
                r_co2.add_metabolites({met_co2: -1.0})
                model.add_reactions([r_co2])
                applied.append(patch)
        elif patch == "add_klactis_lactose_uptake":
            changed = False
            if "s_4652[e]" in model.metabolites:
                met_lcts = model.metabolites.get_by_id("s_4652[e]")
                met_lcts.annotation["metanetx.chemical"] = "MNXM362"
                if "EX_lcts_e" not in model.reactions:
                    r_lcts = Reaction(
                        "EX_lcts_e",
                        name="Lactose exchange",
                        lower_bound=0.0,
                        upper_bound=1000.0,
                    )
                    r_lcts.add_metabolites({met_lcts: -1.0})
                    model.add_reactions([r_lcts])
                    changed = True
            if "r_5119" in model.reactions:
                model.reactions.get_by_id("r_5119").lower_bound = -1000.0
                changed = True
            if changed:
                applied.append(patch)
        elif patch == "set_bacterial_atpm":
            if "ATPM" in model.reactions:
                atpm_rxn = model.reactions.get_by_id("ATPM")
                atpm_rxn.lower_bound = 0.50
                if atpm_rxn.upper_bound < 0.50:
                    atpm_rxn.upper_bound = 1000.0
                applied.append(patch)
        else:
            raise ValueError(f"Unknown GEM patch: {patch}")
    return applied


def _apply_milk_plus_baseline(
    model: cobra.Model,
    strain_cfg: dict,
    milk_reg: dict,
) -> None:
    """Apply baseline milk_plus exchange bounds while leaving dynamic solutes open to dFBA."""
    kingdom = strain_cfg["kingdom"]
    role = strain_cfg["role"]
    compounds = milk_reg["compounds"]
    defaults = milk_reg["defaults"]

    if kingdom == "bacteria":
        aa_lb = (
            float(defaults["amino_acid_rind_lb"])
            if "rind" in role or "smear" in role
            else float(defaults["amino_acid_paste_lb"])
        )
        vit_lb = float(defaults["vitamin_cofactor_lb"])
        inorg_lb = float(defaults["inorganic_lb"])
        trace_lb = float(defaults.get("trace_mineral_lb", -0.05))

        for rxn in model.exchanges:
            rxn.upper_bound = 1000.0
            met = next(iter(rxn.metabolites))
            base = re.sub(r"(_e|\[e\])$", "", met.id)
            if base in compounds:
                c_role = compounds[base]["role"]
                if c_role == "inorganic":
                    rxn.lower_bound = inorg_lb
                elif c_role == "trace_mineral":
                    rxn.lower_bound = trace_lb
                elif c_role == "amino_acid":
                    rxn.lower_bound = aa_lb
                elif c_role == "vitamin_cofactor":
                    rxn.lower_bound = vit_lb
                elif c_role == "dynamic_solute":
                    # Baseline default; dFBA engine overrides each step from grid state
                    rxn.lower_bound = 0.0
                else:
                    rxn.lower_bound = 0.0
            else:
                rxn.lower_bound = 0.0
    elif kingdom == "fungi_yeast":
        # Lu2021 & Yeast9 already ship with clean minimal mineral salts open; close free glucose
        # so rind yeasts grow on dynamically supplied L-lactate + O2.
        for rxn in model.exchanges:
            met = next(iter(rxn.metabolites))
            mx = extract_mnxm(met)
            if rxn.id == "r_1714" or mx == "MNXM41":  # D-glucose
                rxn.lower_bound = 0.0
            rxn.upper_bound = 1000.0
    elif kingdom == "fungi_filamentous":
        # Penicillium models keep minimal mineral salts + NH3 + O2 + patched L-lactate.
        for rxn in model.exchanges:
            rxn.upper_bound = max(rxn.upper_bound, 1000.0)


def _detect_biomass_and_atpm(model: cobra.Model) -> tuple[int, int | None, float]:
    biomass_idx: int | None = None
    atpm_idx: int | None = None
    atpm_lb = 0.0

    for idx, rxn in enumerate(model.reactions):
        if rxn.objective_coefficient != 0.0 and biomass_idx is None:
            biomass_idx = idx
        if (
            rxn.id.lower() == "atpm"
            or rxn.id in ("r_4046", "r1466")
            or "atp maintenance" in rxn.name.lower()
            or "non-growth associated maintenance" in rxn.name.lower()
        ):
            atpm_idx = idx
            atpm_lb = float(rxn.lower_bound)

    if biomass_idx is None:
        raise ValueError(f"Could not detect objective/biomass reaction in model {model.id}")
    return biomass_idx, atpm_idx, atpm_lb


def _live_fba_verify(
    model: cobra.Model,
    strain_cfg: dict,
    dynamic_exchanges: dict[str, int],
    biomass_idx: int | None = None,
) -> dict[str, object]:
    """Run a quick live GLPK L1-pFBA check on realistic substrates to verify model viability."""
    model.solver = "glpk"
    saved_bounds = {idx: model.reactions[idx].bounds for idx in dynamic_exchanges.values()}
    if biomass_idx is None:
        biomass_idx = next(
            i for i, r in enumerate(model.reactions) if r.objective_coefficient != 0.0
        )

    try:
        role = strain_cfg["role"]
        # Open NH4 + milk citrate (9 mM in milk) + appropriate C-source and O2 for verification
        if "nh4" in dynamic_exchanges:
            model.reactions[dynamic_exchanges["nh4"]].lower_bound = -10.0
        if "citrate" in dynamic_exchanges:
            model.reactions[dynamic_exchanges["citrate"]].lower_bound = -1.0

        if role in ("mesophilic_starter", "thermophilic_starter", "nslab_adjunct"):
            if "lactose" in dynamic_exchanges:
                model.reactions[dynamic_exchanges["lactose"]].lower_bound = -5.0
            if "o2" in dynamic_exchanges:
                model.reactions[dynamic_exchanges["o2"]].lower_bound = 0.0
            condition = "anaerobic_lactose"
        elif role == "swiss_eye_adjunct":
            if "lactate" in dynamic_exchanges:
                model.reactions[dynamic_exchanges["lactate"]].lower_bound = -10.0
            if "o2" in dynamic_exchanges:
                model.reactions[dynamic_exchanges["o2"]].lower_bound = 0.0
            condition = "anaerobic_lactate"
        elif role == "dairy_yeast":
            if "lactose" in dynamic_exchanges:
                model.reactions[dynamic_exchanges["lactose"]].lower_bound = -5.0
            if "lactate" in dynamic_exchanges:
                model.reactions[dynamic_exchanges["lactate"]].lower_bound = 0.0
            if "o2" in dynamic_exchanges:
                model.reactions[dynamic_exchanges["o2"]].lower_bound = -20.0
            condition = "aerobic_lactose"
        else:
            # Aerobic rind/blue/yeast/smear cultures
            if "lactate" in dynamic_exchanges:
                model.reactions[dynamic_exchanges["lactate"]].lower_bound = -10.0
            if "o2" in dynamic_exchanges:
                model.reactions[dynamic_exchanges["o2"]].lower_bound = -20.0
            if "lactose" in dynamic_exchanges and role == "washed_rind_adjunct":
                model.reactions[dynamic_exchanges["lactose"]].lower_bound = -2.0
            condition = "aerobic_lactate_or_rind"

        try:
            sol = cobra.flux_analysis.pfba(model)
            status_str = str(sol.status)
            mu = float(sol.fluxes.iloc[biomass_idx]) if sol.status == "optimal" else 0.0
        except cobra.exceptions.OptimizationError as exc:
            sol = None
            status_str = f"infeasible ({exc})"
            mu = 0.0
        result: dict[str, object] = {
            "condition": condition,
            "status": status_str,
            "mu": round(mu, 5),
        }
        for sol_key, r_idx in dynamic_exchanges.items():
            if sol is not None and sol.status == "optimal":
                result[f"flux_{sol_key}"] = round(float(sol.fluxes.iloc[r_idx]), 4)
        return result
    finally:
        for idx, bnd in saved_bounds.items():
            model.reactions[idx].bounds = bnd


def compile_strain(strain_id: str, force: bool = False) -> Path:
    """Download, verify SHA-256, patch, FBA-verify, and export sparse Parquet/JSON IR."""
    out_dir = compiled_dir() / strain_id
    meta_path = out_dir / "meta.json"
    if meta_path.exists() and not force:
        try:
            existing_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing_meta = {}
        if existing_meta.get("compiler_version") == COMPILER_VERSION:
            return out_dir

    allowlist = load_allowlist()
    milk_reg = load_milk_media_registry()
    sbml_path, cfg = download_strain_sbml(strain_id, allowlist)

    model = _read_sbml_any(sbml_path, cfg.get("archive_member", ""))
    model.solver = "glpk"

    patches_applied = _apply_patches(model, cfg.get("patches", []))
    _apply_milk_plus_baseline(model, cfg, milk_reg)

    biomass_idx, atpm_idx, atpm_lb = _detect_biomass_and_atpm(model)

    # Identify exchanges (cobra.exchanges plus 1-met boundary rxns like patched EX_lac__L_e)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exchange_ids = {r.id for r in model.exchanges}
    for r in model.reactions:
        if len(r.metabolites) == 1 and (r.id.startswith("EX_") or r.id.startswith("r_1")):
            exchange_ids.add(r.id)

    met_index = {m.id: i for i, m in enumerate(model.metabolites)}
    met_rows: list[dict] = []
    met_mnxm: list[str] = []
    for i, m in enumerate(model.metabolites):
        mx = extract_mnxm(m) or ""
        met_mnxm.append(mx)
        met_rows.append(
            {
                "idx": i,
                "id": m.id,
                "name": m.name or "",
                "compartment": m.compartment or "",
                "mnxm_id": mx,
                "formula": m.formula or "",
                "charge": int(m.charge) if m.charge is not None else 0,
            }
        )

    rxn_rows: list[dict] = []
    stoich_rows: list[int] = []
    stoich_cols: list[int] = []
    stoich_vals: list[float] = []
    dynamic_exchanges: dict[str, int] = {}
    voc_exchanges: dict[str, int] = {}

    for j, r in enumerate(model.reactions):
        is_ex = r.id in exchange_ids and len(r.metabolites) == 1
        ex_met_id = ""
        ex_bigg = ""
        ex_mnxm = ""
        if is_ex:
            ex_met = next(iter(r.metabolites))
            ex_met_id = ex_met.id
            ex_bigg = re.sub(r"(_e|\[e\])$", "", ex_met.id)
            ex_mnxm = met_mnxm[met_index[ex_met.id]]
            if ex_mnxm in DYNAMIC_SOLUTE_BY_MNXM:
                sol_key = DYNAMIC_SOLUTE_BY_MNXM[ex_mnxm]
                # Prefer canonical EX_ / r_ exchange if duplicate exists
                if sol_key not in dynamic_exchanges or r.id.startswith("EX_"):
                    dynamic_exchanges[sol_key] = j
            if ex_mnxm in VOC_EXCHANGE_BY_MNXM:
                voc_key = VOC_EXCHANGE_BY_MNXM[ex_mnxm]
                if voc_key not in voc_exchanges or r.id.startswith("EX_"):
                    voc_exchanges[voc_key] = j

        rxn_rows.append(
            {
                "idx": j,
                "id": r.id,
                "name": r.name or "",
                "lb": float(r.lower_bound),
                "ub": float(r.upper_bound),
                "obj": float(r.objective_coefficient),
                "is_exchange": bool(is_ex),
                "met_id": ex_met_id,
                "bigg_id": ex_bigg,
                "mnxm_id": ex_mnxm,
            }
        )

        for m, coeff in r.metabolites.items():
            if coeff != 0.0:
                stoich_rows.append(met_index[m.id])
                stoich_cols.append(j)
                stoich_vals.append(float(coeff))

    live_fba = _live_fba_verify(model, cfg, dynamic_exchanges, biomass_idx=biomass_idx)

    out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "row": pa.array(stoich_rows, type=pa.int32()),
                "col": pa.array(stoich_cols, type=pa.int32()),
                "val": pa.array(stoich_vals, type=pa.float64()),
            }
        ),
        out_dir / "stoich.parquet",
    )
    pq.write_table(pa.Table.from_pylist(rxn_rows), out_dir / "reactions.parquet")
    pq.write_table(pa.Table.from_pylist(met_rows), out_dir / "metabolites.parquet")

    meta = {
        "compiler_version": COMPILER_VERSION,
        "strain_id": strain_id,
        "species": cfg["species"],
        "strain": cfg["strain"],
        "role": cfg["role"],
        "kingdom": cfg["kingdom"],
        "safety_tier": cfg["safety_tier"],
        "efsa_qps": bool(cfg["efsa_qps"]),
        "hdca_absent": bool(cfg["hdca_absent"]),
        "tyrdc_absent": bool(cfg["tyrdc_absent"]),
        "sha256": cfg["sha256"],
        "url": cfg["url"],
        "n_mets": len(met_rows),
        "n_rxns": len(rxn_rows),
        "n_nnz": len(stoich_vals),
        "n_exchanges": sum(1 for r in rxn_rows if r["is_exchange"]),
        "n_exchanges_with_mnxm": sum(1 for r in rxn_rows if r["is_exchange"] and r["mnxm_id"]),
        "biomass_idx": biomass_idx,
        "biomass_id": model.reactions[biomass_idx].id,
        "atpm_idx": atpm_idx,
        "atpm_id": model.reactions[atpm_idx].id if atpm_idx is not None else None,
        "atpm_lb": atpm_lb,
        "patches_applied": patches_applied,
        "dynamic_exchanges": dynamic_exchanges,
        "voc_exchanges": voc_exchanges,
        "live_fba_verification": live_fba,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_dir


def compile_core_strains(
    strain_ids: list[str] | None = None, force: bool = False
) -> dict[str, dict]:
    """Compile selected (or all allowlisted) strains into data/compiled/."""
    targets = (
        strain_ids
        if strain_ids is not None
        else list(load_allowlist()["strains"].keys())
    )
    summaries: dict[str, dict] = {}
    for sid in targets:
        out_dir = compile_strain(sid, force=force)
        summaries[sid] = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    return summaries


compile_all_strains = compile_core_strains


if __name__ == "__main__":
    res = compile_core_strains(force=True)
    for sid, m in res.items():
        fba = m["live_fba_verification"]
        print(
            f"{sid:42s} M={m['n_mets']:4d} R={m['n_rxns']:4d} "
            f"MNX={m['n_exchanges_with_mnxm']:3d}/{m['n_exchanges']:3d} "
            f"dyn={sorted(m['dynamic_exchanges'].keys())} "
            f"mu={fba['mu']:.4f} ({fba['condition']})"
        )
