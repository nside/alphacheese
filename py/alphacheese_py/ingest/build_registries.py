"""Reproducible builders for curated registry files from verified raw upstream datasets.

Generates:
  - registry/milk_base_media.toml (from mi_cheese milk.tsv + milk_plus additions)
  - registry/cheese_odorants.csv  (from Hvard24, abraham_2012, Sander Hvcc.f90, RDKit, OpenPOM)
"""

from __future__ import annotations

import csv
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors

from alphacheese_py.paths import openpom_catalogue_path, raw_dir, registry_dir

# Canonical 36 cheese VOCs: (id, name, cas, smiles, category, pka_or_none)
CANONICAL_CHEESE_VOCS: list[tuple[str, str, str, str, str, float | None]] = [
    ("diacetyl", "Diacetyl (2,3-butanedione)", "431-03-8", "CC(=O)C(=O)C", "diketone", None),
    ("acetoin", "Acetoin (3-hydroxy-2-butanone)", "513-86-0", "CC(O)C(C)=O", "hydroxyketone", None),
    ("acetic_acid", "Acetic acid", "64-19-7", "CC(=O)O", "volatile_acid", 4.76),
    ("propionic_acid", "Propionic acid", "79-09-4", "CCC(=O)O", "volatile_acid", 4.87),
    ("butyric_acid", "Butanoic acid", "107-92-6", "CCCC(=O)O", "volatile_acid", 4.82),
    ("isobutyric_acid", "2-Methylpropanoic acid", "79-31-2", "CC(C)C(=O)O", "volatile_acid", 4.84),
    ("isovaleric_acid", "3-Methylbutanoic acid", "503-74-2", "CC(C)CC(=O)O", "volatile_acid", 4.77),
    (
        "2_methylbutyric_acid",
        "2-Methylbutanoic acid",
        "116-53-0",
        "CCC(C)C(=O)O",
        "volatile_acid",
        4.76,
    ),
    ("hexanoic_acid", "Hexanoic acid", "142-62-1", "CCCCCC(=O)O", "volatile_acid", 4.88),
    ("octanoic_acid", "Octanoic acid", "124-07-2", "CCCCCCCC(=O)O", "volatile_acid", 4.89),
    ("methanethiol", "Methanethiol", "74-93-1", "CS", "sulfur", None),
    ("dimethyl_sulfide", "Dimethyl sulfide", "75-18-3", "CSC", "sulfur", None),
    ("dimethyl_disulfide", "Dimethyl disulfide", "624-92-0", "CSSC", "sulfur", None),
    ("dimethyl_trisulfide", "Dimethyl trisulfide", "3658-80-8", "CSSSC", "sulfur", None),
    ("methional", "Methional", "3268-49-3", "CSCCC=O", "sulfur_aldehyde", None),
    ("3_methylbutanal", "3-Methylbutanal", "590-86-3", "CC(C)CC=O", "strecker_aldehyde", None),
    ("2_methylbutanal", "2-Methylbutanal", "96-17-3", "CCC(C)C=O", "strecker_aldehyde", None),
    ("2_methylpropanal", "2-Methylpropanal", "78-84-2", "CC(C)C=O", "strecker_aldehyde", None),
    (
        "phenylacetaldehyde",
        "Phenylacetaldehyde",
        "122-78-1",
        "O=CCc1ccccc1",
        "strecker_aldehyde",
        None,
    ),
    ("2_phenylethanol", "2-Phenylethanol", "60-12-8", "OCCc1ccccc1", "alcohol", None),
    ("3_methyl_1_butanol", "3-Methyl-1-butanol", "123-51-3", "CC(C)CCO", "alcohol", None),
    ("2_pentanone", "2-Pentanone", "107-87-9", "CCCC(C)=O", "methyl_ketone", None),
    ("2_heptanone", "2-Heptanone", "110-43-0", "CCCCCC(C)=O", "methyl_ketone", None),
    ("2_nonanone", "2-Nonanone", "821-55-6", "CCCCCCCC(C)=O", "methyl_ketone", None),
    ("2_undecanone", "2-Undecanone", "112-12-9", "CCCCCCCCCC(C)=O", "methyl_ketone", None),
    ("2_heptanol", "2-Heptanol", "543-49-7", "CCCCCC(C)O", "secondary_alcohol", None),
    ("2_nonanol", "2-Nonanol", "628-99-9", "CCCCCCCC(C)O", "secondary_alcohol", None),
    ("1_octen_3_ol", "1-Octen-3-ol", "3391-86-4", "CCCCCC(O)C=C", "mushroom_alcohol", None),
    ("delta_decalactone", "delta-Decalactone", "705-86-2", "CCCCCC1CCCC(=O)O1", "lactone", None),
    (
        "delta_dodecalactone",
        "delta-Dodecalactone",
        "713-95-1",
        "CCCCCCCC1CCCC(=O)O1",
        "lactone",
        None,
    ),
    ("ethyl_butyrate", "Ethyl butanoate", "105-54-4", "CCCC(=O)OCC", "ester", None),
    ("ethyl_hexanoate", "Ethyl hexanoate", "123-66-0", "CCCCCC(=O)OCC", "ester", None),
    ("indole", "Indole", "120-72-9", "c1ccc2[nH]ccc2c1", "nitrogen_aromatic", None),
    (
        "skatole",
        "Skatole (3-methylindole)",
        "83-34-1",
        "Cc1c[nH]c2ccccc12",
        "nitrogen_aromatic",
        None,
    ),
    ("ammonia", "Ammonia", "7664-41-7", "N", "inorganic_defect", 9.25),
    ("hydrogen_sulfide", "Hydrogen sulfide", "7783-06-4", "S", "inorganic_defect", 7.04),
]

# Audited water ODT overrides (mg/L) for documented high-potency outliers in Hvard24 S1/S2
# and compounds absent from Hvard24, with explicit literature citations.
AUDITED_WATER_ODT_MG_L: dict[str, tuple[float, str]] = {
    "diacetyl": (
        0.005,
        "Audited override of Hvard24_S2 outlier (1.158 mg/L ~230x high); "
        "Czerny 2008 / PMC11100000 (4.5 ug/L oil)",
    ),
    "3_methylbutanal": (
        0.0012,
        "Audited override of Hvard24_S1 outlier (0.585 mg/L) and Abraham 2012 air-panel extreme "
        "(1e-4 ppm_v); PMC13682184 (1.2 ug/kg) / PMC11100000 (5.4 ug/L oil, OAV=17)",
    ),
    "2_methylbutanal": (
        0.0015,
        "Audited override of Hvard24_S2 outlier (0.361 mg/L); Czerny 2008 / PMC7570616",
    ),
    "2_methylpropanal": (
        0.001,
        "Abraham 2012 air ODT + Czerny 2008 water ODT (0.001 mg/L)",
    ),
    "1_octen_3_ol": (
        0.0015,
        "Audited override of Hvard24_S1 (0.164 mg/L); "
        "PMC13682184 (1.0 ug/kg) / Kubickova & Grosch 1998",
    ),
    "methanethiol": (
        0.0002,
        "Abraham 2012 air ODT (7.0e-5 ppm_v) / Czerny 2008 water ODT (0.2 ug/L)",
    ),
    "dimethyl_sulfide": (
        0.001,
        "Abraham 2012 air ODT (3.0e-3 ppm_v) / Van Gemert water ODT (0.001 mg/L)",
    ),
    "hydrogen_sulfide": (
        0.005,
        "Abraham 2012 air ODT (4.1e-4 ppm_v)",
    ),
}

# Fallback Kaw(298.15 K) [C_air/C_aq] and dH/R [K] for 3 VOCs absent from Sander v5.0.0 Hvcc.f90
SANDER_GAP_FALLBACKS: dict[str, tuple[float, float, str]] = {
    "methional": (2.2e-4, -5500.0, "EPI_HENRYWIN_EST (Sander v5.0.0 missing CAS 3268-49-3)"),
    "delta_decalactone": (1.5e-4, -6200.0, "EPI_HENRYWIN_EST (Sander v5.0.0 missing CAS 705-86-2)"),
    "delta_dodecalactone": (
        2.5e-4,
        -6500.0,
        "EPI_HENRYWIN_EST (Sander v5.0.0 missing CAS 713-95-1)",
    ),
}


def parse_sander_hvcc(zip_path: Path) -> dict[str, tuple[float, float, int]]:
    """Parse Sander v5.0.0 Hvcc.f90 by '! casrn:' blocks.

    Takes the geometric median of type L/M/V entries with non-positive enthalpy sign
    (fixing the line-1 skatole 160,000x outlier and CAS substring collisions).
    """
    sander: dict[str, tuple[float, float, int]] = {}
    with zipfile.ZipFile(zip_path) as zf:
        hv_txt = zf.read("Hvcc.f90").decode("utf-8", errors="replace")

    rx_val = re.compile(
        r"=\s*([0-9.E+-]+)(?:\s*\*\s*EXP\(\s*([+-]?\d+\.?\d*)\s*\*)?.*type:\s*([A-Z?]+)"
    )

    cur_cas: str | None = None
    entries: list[tuple[float, float | None, str]] = []

    def _flush(cas: str | None, ents: list[tuple[float, float | None, str]]) -> None:
        if not cas or not ents:
            return
        good = [e for e in ents if e[2] in ("L", "M", "V") and (e[1] is None or e[1] <= 0.0)]
        if not good:
            good = [e for e in ents if e[2] in ("L", "M", "V")]
        if not good:
            good = ents
        h_vals = [e[0] for e in good if e[0] > 0.0]
        dh_vals = [e[1] for e in good if e[1] is not None and e[1] < 0.0]
        if h_vals:
            med_h = float(np.exp(np.median(np.log(h_vals))))
            med_dh = float(np.median(dh_vals)) if dh_vals else -4500.0
            sander[cas] = (med_h, med_dh, len(good))

    for line in hv_txt.splitlines():
        if line.startswith("! casrn:"):
            _flush(cur_cas, entries)
            cur_cas = line.split(":", 1)[1].strip()
            entries = []
        elif "=" in line and cur_cas and not line.strip().startswith("!"):
            m = rx_val.search(line)
            if m:
                hv = float(m.group(1))
                dh = float(m.group(2)) if m.group(2) else None
                tp = m.group(3)
                entries.append((hv, dh, tp))
    _flush(cur_cas, entries)
    return sander


def build_cheese_odorants_csv(out_path: Path | None = None) -> Path:
    """Build registry/cheese_odorants.csv from downloaded raw reference datasets."""
    raw = raw_dir()
    out = out_path or (registry_dir() / "cheese_odorants.csv")
    out.parent.mkdir(parents=True, exist_ok=True)

    # Load OpenPOM catalogue canonical SMILES index
    cat = np.load(openpom_catalogue_path(), allow_pickle=True)
    pom_map: dict[str, str] = {}
    for c, sm in zip(cat["canon"], cat["smells"], strict=True):
        c_str = str(c)
        pom_map[c_str] = str(sm)
        mol = Chem.MolFromSmiles(c_str)
        if mol is not None:
            pom_map[Chem.MolToSmiles(mol, canonical=True)] = str(sm)

    # Load Hvard24 S1 & S2
    s1 = pd.read_csv(raw / "ref" / "hvard24_S1.csv")
    s2 = pd.read_csv(raw / "ref" / "hvard24_S2.csv")
    s1_cas = {
        str(r["CAS_number"]).strip(): float(r["ODT_geometric_mean_mg_L"])
        for _, r in s1.iterrows()
        if pd.notna(r["CAS_number"])
    }
    s2_cas = {
        str(r["CAS_number"]).strip(): float(r["Experimental_ODT_mg_L"])
        for _, r in s2.iterrows()
        if pd.notna(r["CAS_number"])
    }

    # Load abraham_2012 air ODTs (Log(1/ODT_ppmv))
    ab_b = pd.read_csv(raw / "ref" / "abraham_2012_behavior.csv")
    ab_m = pd.read_csv(raw / "ref" / "abraham_2012_molecules.csv")
    ab = ab_b.merge(ab_m, left_on="Stimulus", right_on="CID")
    ab_smi: dict[str, float] = {}
    for _, r in ab.iterrows():
        mol = Chem.MolFromSmiles(str(r["IsomericSMILES"]))
        if mol is not None:
            cs = Chem.MolToSmiles(mol, canonical=True)
            ab_smi[cs] = float(10.0 ** (-float(r["Log (1/ODT)"])))

    # Parse Sander Hvcc.f90
    sander = parse_sander_hvcc(raw / "ref" / "henry_5.0.0_f90.zip")

    vm_298 = 24.465  # L/mol ideal gas molar volume at 298.15 K, 1 atm

    rows: list[dict[str, object]] = []
    for vid, name, cas, smi, cat_name, pka in CANONICAL_CHEESE_VOCS:
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None, f"Invalid SMILES for {vid}: {smi}"
        canon_smi = Chem.MolToSmiles(mol, canonical=True)
        mw = round(float(Descriptors.MolWt(mol)), 3)
        logp = round(float(Crippen.MolLogP(mol)), 3)

        in_openpom = canon_smi in pom_map
        pom_smells = pom_map.get(canon_smi, "")

        raw_hvard = s1_cas.get(cas)
        hvard_src = "Hvard24_S1" if raw_hvard is not None else ""
        if raw_hvard is None and cas in s2_cas:
            raw_hvard = s2_cas[cas]
            hvard_src = "Hvard24_S2"

        air_odt_abraham = ab_smi.get(cas) if cas in ab_smi else ab_smi.get(canon_smi)

        if cas in sander:
            kaw_298, dh_r_k, n_sander = sander[cas]
            henry_src = f"Sander_v5.0.0_Hvcc_geom_median(n={n_sander})"
        elif vid in SANDER_GAP_FALLBACKS:
            kaw_298, dh_r_k, henry_src = SANDER_GAP_FALLBACKS[vid]
        else:
            raise ValueError(f"Missing Henry constant for {vid} ({cas})")

        # Determine audited water ODT (mg/L) and air ODT (ppm_v)
        if vid in AUDITED_WATER_ODT_MG_L:
            odt_water_mg_l, odt_audit = AUDITED_WATER_ODT_MG_L[vid]
        elif raw_hvard is not None:
            odt_water_mg_l = raw_hvard
            odt_audit = f"{hvard_src} (verified)"
        else:
            raise ValueError(f"Missing water ODT for {vid}")

        # Convert audited water ODT to air ppm_v when Abraham 2012 is absent or audited as
        # discordant with cheese/water SIDA OAV benchmarks (PMC11100000 / PMC13682184).
        abraham_audited_skip = {"3_methylbutanal", "octanoic_acid", "2_nonanone"}
        if air_odt_abraham is not None and vid not in abraham_audited_skip:
            odt_air_ppmv = air_odt_abraham
            air_src = "abraham_2012"
        else:
            c_aq_mol_l = (odt_water_mg_l * 1e-3) / mw
            f_neut_ref = 1.0
            if pka is not None and cat_name == "volatile_acid":
                f_neut_ref = 1.0 / (1.0 + 10.0 ** (6.5 - pka))
            odt_air_ppmv = kaw_298 * c_aq_mol_l * f_neut_ref * vm_298 * 1e6
            if air_odt_abraham is not None and vid in abraham_audited_skip:
                air_src = (
                    "derived_from_water_ODT_x_Kaw298 (audited override of "
                    f"abraham_2012={air_odt_abraham:.2e} against PMC11100000/PMC13682184)"
                )
            else:
                air_src = f"derived_from_water_ODT_x_Kaw298 ({odt_audit.split(';')[0]})"

        rows.append(
            {
                "id": vid,
                "name": name,
                "cas": cas,
                "canonical_smiles": canon_smi,
                "category": cat_name,
                "mw_g_mol": mw,
                "logp_rdkit": logp,
                "pka": "" if pka is None else pka,
                "kaw_298": f"{kaw_298:.4e}",
                "dh_r_k": round(dh_r_k, 1),
                "henry_source": henry_src,
                "raw_hvard24_odt_mg_l": "" if raw_hvard is None else f"{raw_hvard:.6g}",
                "audited_odt_water_mg_l": f"{odt_water_mg_l:.6g}",
                "abraham_odt_air_ppmv": (
                    "" if air_odt_abraham is None else f"{air_odt_abraham:.4e}"
                ),
                "audited_odt_air_ppmv": f"{odt_air_ppmv:.4e}",
                "odt_air_source": air_src,
                "odt_audit_note": odt_audit,
                "in_openpom": str(in_openpom).lower(),
                "openpom_smells": pom_smells,
            }
        )

    fieldnames = list(rows[0].keys())
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return out


def build_milk_base_media_toml(out_path: Path | None = None) -> Path:
    """Build registry/milk_base_media.toml from mi_cheese milk.tsv + milk_plus additions."""
    raw = raw_dir()
    out = out_path or (registry_dir() / "milk_base_media.toml")
    out.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw / "ref" / "mi_cheese_milk.tsv", sep="\t")
    compounds: dict[str, str] = {}
    for _, row in df.iterrows():
        cid = str(row["compound"]).strip()
        cname = str(row["name"]).strip()
        compounds[cid] = cname

    # milk_plus additions verified in feasibility audit (prevents auxotrophy crashes)
    milk_plus_additions = {
        "arg__L": "L-Arginine (milk_plus addition)",
        "cys__L": "L-Cysteine (milk_plus addition)",
        "met__L": "L-Methionine (milk_plus addition)",
        "ncam": "Nicotinamide (milk_plus addition)",
        "nmn": "Nicotinamide mononucleotide (milk_plus addition for L. plantarum)",
    }
    for k, v in milk_plus_additions.items():
        compounds.setdefault(k, v)

    inorganics = {
        "h2o",
        "h",
        "pi",
        "so4",
        "ca2",
        "cl",
        "k",
        "mg2",
        "na1",
        "nh4",
        "co2",
        "o2",
        "h2s",
    }
    trace_minerals = {
        "cobalt2",
        "cu2",
        "fe2",
        "fe3",
        "mn2",
        "mobd",
        "ni2",
        "zn2",
    }
    dynamic_solutes = {
        "lcts",
        "lac__L",
        "lac__D",
        "o2",
        "co2",
        "nh4",
        "ppa",
        "ac",
        "cit",
    }
    blocked_background_sugars = {
        "glc__D",
        "gal",
        "gal_bD",
        "fru",
        "sucr",
        "mal__L",
        "fum",
        "succ",
        "pyr",
        "for",
        "etoh",
        "peamn",
    }

    lines = [
        "# AlphaCheese Base Milk Medium: milk_plus (V0.2)",
        "#",
        "# Derived from Chrats-Melkonian/mi_cheese milk.tsv (MIT license, 78 compounds)",
        "# plus 5 verified essential auxotrophy additions {arg__L, cys__L, met__L, ncam, nmn}.",
        "#",
        "# Role classification controls dFBA exchange bounds:",
        "#   - inorganic: non-limiting bulk mineral ions/water (lb = -1000 mmol/gDW/h)",
        "#   - trace_mineral: trace transition metals capped at -0.05 mmol/gDW/h (prevents",
        "#     unphysical anaerobic Fe3+->Fe2+ respiration while exceeding biomass demand ~10x)",
        "#   - dynamic_solute: dynamically coupled to the 1D spatial grid concentrations",
        "#   - amino_acid: realistic milk/curd proteolysis cap (-0.35 paste / -1.2 rind)",
        "#   - vitamin_cofactor: trace milk vitamins/nucleobases (-0.05 to -0.10 mmol/gDW/h)",
        "#   - blocked_sugar: zeroed in fresh milk so starters ferment lactose",
        "",
        "[metadata]",
        'source_url = "https://raw.githubusercontent.com/Chrats-Melkonian/mi_cheese/015bbe51df1ed676a890e324dfed1717a90d5f53/data/Models/data/milk.tsv"',
        'source_sha256 = "516d4ee04607715b42ad9285d277936dab8f3ecdc0b0c71572da9357855c3091"',
        'license = "MIT (mi_cheese)"',
        f"total_compounds = {len(compounds)}",
        "",
        "[defaults]",
        "inorganic_lb = -1000.0",
        "trace_mineral_lb = -0.05",
        "amino_acid_paste_lb = -0.35",
        "amino_acid_rind_lb = -1.2",
        "vitamin_cofactor_lb = -0.10",
        "",
    ]

    for cid in sorted(compounds):
        cname = compounds[cid].replace('"', "'")
        if cid in dynamic_solutes:
            role = "dynamic_solute"
            lb = 0.0
        elif cid in trace_minerals:
            role = "trace_mineral"
            lb = -0.05
        elif cid in inorganics:
            role = "inorganic"
            lb = -1000.0
        elif cid in blocked_background_sugars:
            role = "blocked_sugar"
            lb = 0.0
        elif cid.endswith("__L") or cid == "gly":
            role = "amino_acid"
            lb = -0.35
        else:
            role = "vitamin_cofactor"
            lb = -0.10

        lines.append(f"[compounds.{cid}]")
        lines.append(f'name = "{cname}"')
        lines.append(f'role = "{role}"')
        lines.append(f"default_lb = {lb}")
        lines.append("")

    out.write_text("\n".join(lines), encoding="utf-8")
    return out


if __name__ == "__main__":
    p1 = build_cheese_odorants_csv()
    p2 = build_milk_base_media_toml()
    print(f"Wrote {p1} and {p2}")
