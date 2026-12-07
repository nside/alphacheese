"""Quantitative cheese landmark calibration scorer with explicit NH3/H2S defect penalties."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from alphacheese_py.aroma.openpom import (
    OpenPOMCatalogue,
    compute_oav_intensity_metrics,
    cosine_similarity,
    pool_mixture_embedding,
)
from alphacheese_py.paths import registry_dir
from alphacheese_py.sim.partitioning import (
    HeadspaceResult,
    OdorantSpec,
    compute_profile_headspace,
    load_odorant_specs,
)


@dataclass(frozen=True)
class CheeseLandmark:
    id: str
    family: str
    display_name: str
    typical_ph: float
    typical_temp_c: float
    water_fraction: float
    fat_fraction: float
    provenance: str
    concentrations_ug_kg: dict[str, float]
    headspace: dict[str, HeadspaceResult]
    embedding: np.ndarray
    weights: dict[str, float]


# Upper sensory-aversion concentration ceilings (soft, hard) [ug/kg] safely above all 6
# cheese_landmarks.json SIDA anchors so authentic classics incur 0.0 overload penalty while
# 10x-1000x extreme accumulation (e.g. 9-11 g/kg butyric acid) ramps to 1.0.
VOC_OVERLOAD_CEILINGS_UG_KG: dict[str, tuple[float, float]] = {
    "butyric_acid": (600_000.0, 3_000_000.0),
    "isovaleric_acid": (200_000.0, 1_000_000.0),
    "isobutyric_acid": (120_000.0, 600_000.0),
    "2_methylbutyric_acid": (120_000.0, 600_000.0),
    "hexanoic_acid": (400_000.0, 2_000_000.0),
    "octanoic_acid": (300_000.0, 1_500_000.0),
    "acetic_acid": (3_000_000.0, 10_000_000.0),
    "propionic_acid": (6_000_000.0, 18_000_000.0),
    "methanethiol": (1_000.0, 5_000.0),
    "dimethyl_trisulfide": (500.0, 2_500.0),
    "dimethyl_disulfide": (2_000.0, 10_000.0),
    "skatole": (100.0, 500.0),
    "indole": (500.0, 2_500.0),
}
VOC_OAV_SOFT_CEILING = 5_000.0
VOC_OAV_HARD_CEILING = 50_000.0
VOC_TOTAL_LOG_OAV_SOFT = 75.0
VOC_TOTAL_LOG_OAV_HARD = 150.0


@dataclass(frozen=True)
class DefectReport:
    nh3_ppmv: float
    nh3_oav: float
    h2s_ppmv: float
    h2s_oav: float
    nh3_penalty: float
    h2s_penalty: float
    total_defect_penalty: float
    voc_overload_penalty: float = 0.0
    overloaded_odorants: tuple[str, ...] = ()


@dataclass(frozen=True)
class AromaScoreReport:
    embedding: np.ndarray
    headspace: dict[str, HeadspaceResult]
    weights: dict[str, float]
    top_contributors: list[tuple[str, float, float]]  # (id, oav, weight)
    landmark_similarities: dict[str, float]
    nearest_landmark: str
    nearest_family: str
    nearest_similarity: float
    defects: DefectReport


def compute_voc_overload_penalty(
    concentrations_ug_kg: dict[str, float] | None = None,
    oavs: dict[str, float] | None = None,
    specs: dict[str, OdorantSpec] | None = None,
) -> tuple[float, tuple[str, ...]]:
    """Compute [0, 1] sensory-aversion penalty for extreme organic VOC overload.

    Prevents L2 normalization in ``pool_mixture_embedding`` from hiding 10x-1000x
    rancid/putrid/solvent overloads (e.g. 9-11 g/kg butyric acid). Calibrated above
    all 6 ``cheese_landmarks.json`` SIDA anchors so classic cheeses score 0.0.
    """
    compound_pens: dict[str, float] = {}

    if concentrations_ug_kg is not None:
        for oid, (soft, hard) in VOC_OVERLOAD_CEILINGS_UG_KG.items():
            conc = float(concentrations_ug_kg.get(oid, 0.0))
            if conc > soft:
                pen = min(1.0, (conc - soft) / max(hard - soft, 1e-6))
                compound_pens[oid] = max(compound_pens.get(oid, 0.0), pen)

    if oavs is not None:
        for oid, raw_oav in oavs.items():
            if oid in ("ammonia", "hydrogen_sulfide"):
                continue
            if specs is not None:
                spec = specs.get(oid)
                if spec is not None and spec.category == "inorganic_defect":
                    continue
            oav = float(raw_oav)
            if oav > VOC_OAV_SOFT_CEILING:
                pen = min(
                    1.0,
                    (oav - VOC_OAV_SOFT_CEILING)
                    / max(VOC_OAV_HARD_CEILING - VOC_OAV_SOFT_CEILING, 1e-6),
                )
                compound_pens[oid] = max(compound_pens.get(oid, 0.0), pen)

    tot_pen = 0.0
    if oavs is not None and specs is not None:
        intensity = compute_oav_intensity_metrics(oavs, specs)
        tot_log = float(intensity["total_log_oav"])
        if tot_log > VOC_TOTAL_LOG_OAV_SOFT:
            tot_pen = min(
                1.0,
                (tot_log - VOC_TOTAL_LOG_OAV_SOFT)
                / max(VOC_TOTAL_LOG_OAV_HARD - VOC_TOTAL_LOG_OAV_SOFT, 1e-6),
            )

    compound_sum = sum(compound_pens.values())
    total_voc_pen = float(min(1.0, max(compound_sum, tot_pen)))
    overloaded = tuple(sorted(compound_pens.keys()))
    if tot_pen > 0.0 and not overloaded:
        overloaded = ("total_voc_intensity",)
    return total_voc_pen, overloaded


def compute_defect_penalty(
    nh3_ppmv: float,
    h2s_ppmv: float,
    nh3_soft_limit_ppmv: float = 15.0,
    nh3_hard_limit_ppmv: float = 25.0,
    h2s_soft_limit_ppmv: float = 0.005,
    h2s_hard_limit_ppmv: float = 0.05,
    *,
    concentrations_ug_kg: dict[str, float] | None = None,
    oavs: dict[str, float] | None = None,
    specs: dict[str, OdorantSpec] | None = None,
) -> DefectReport:
    """Explicit defect penalty for inorganic gases (NH3, H2S) and extreme VOC overload.

    Washed/bloomy rinds naturally have mild background NH3 (<10-15 ppm_v headspace),
    while ammoniacal spoilage exceeds 25 ppm_v. H2S has an extremely low human ODT
    (4.1e-4 ppm_v = 0.41 ppb_v) and produces rotten-egg off-notes above ~5 ppb_v.
    """
    nh3_oav = nh3_ppmv / 1.5  # Abraham 2012 NH3 air ODT = 1.5 ppm_v
    h2s_oav = h2s_ppmv / 4.1e-4  # Abraham 2012 H2S air ODT = 4.1e-4 ppm_v

    if nh3_ppmv <= nh3_soft_limit_ppmv:
        nh3_pen = 0.0
    else:
        nh3_pen = min(
            1.0,
            (nh3_ppmv - nh3_soft_limit_ppmv) / max(nh3_hard_limit_ppmv - nh3_soft_limit_ppmv, 1e-6),
        )

    if h2s_ppmv <= h2s_soft_limit_ppmv:
        h2s_pen = 0.0
    else:
        h2s_pen = min(
            1.0,
            math.log1p((h2s_ppmv - h2s_soft_limit_ppmv) / max(h2s_soft_limit_ppmv, 1e-9))
            / math.log1p(
                (h2s_hard_limit_ppmv - h2s_soft_limit_ppmv) / max(h2s_soft_limit_ppmv, 1e-9)
            ),
        )

    voc_overload_pen, overloaded = compute_voc_overload_penalty(
        concentrations_ug_kg=concentrations_ug_kg,
        oavs=oavs,
        specs=specs,
    )

    return DefectReport(
        nh3_ppmv=float(nh3_ppmv),
        nh3_oav=float(nh3_oav),
        h2s_ppmv=float(h2s_ppmv),
        h2s_oav=float(h2s_oav),
        nh3_penalty=float(nh3_pen),
        h2s_penalty=float(h2s_pen),
        total_defect_penalty=float(min(1.0, nh3_pen + h2s_pen + voc_overload_pen)),
        voc_overload_penalty=float(voc_overload_pen),
        overloaded_odorants=overloaded,
    )


class CheeseAromaScorer:
    """Scores simulated or empirical cheese VOC profiles against OpenPOM SIDA landmarks."""

    def __init__(
        self,
        catalogue: OpenPOMCatalogue | None = None,
        specs: dict[str, OdorantSpec] | None = None,
        landmarks_path: Path | None = None,
    ) -> None:
        self.catalogue = catalogue or OpenPOMCatalogue()
        self.specs = specs or load_odorant_specs()
        self.landmarks_path = landmarks_path or (registry_dir() / "cheese_landmarks.json")
        self.landmarks: dict[str, CheeseLandmark] = self._load_landmarks()

    def _load_landmarks(self) -> dict[str, CheeseLandmark]:
        raw = json.loads(self.landmarks_path.read_text(encoding="utf-8"))
        out: dict[str, CheeseLandmark] = {}
        for lid, item in raw["landmarks"].items():
            concs = {k: float(v) for k, v in item["concentrations_ug_kg"].items()}
            hs = compute_profile_headspace(
                concentrations_ug_kg=concs,
                ph=float(item["typical_ph"]),
                temp_c=float(item["typical_temp_c"]),
                water_fraction=float(item["water_fraction"]),
                fat_fraction=float(item["fat_fraction"]),
                specs=self.specs,
            )
            oavs = {k: r.oav for k, r in hs.items()}
            emb, weights = pool_mixture_embedding(oavs, self.specs, self.catalogue)
            out[lid] = CheeseLandmark(
                id=lid,
                family=str(item["family"]),
                display_name=str(item["display_name"]),
                typical_ph=float(item["typical_ph"]),
                typical_temp_c=float(item["typical_temp_c"]),
                water_fraction=float(item["water_fraction"]),
                fat_fraction=float(item["fat_fraction"]),
                provenance=str(item["provenance"]),
                concentrations_ug_kg=concs,
                headspace=hs,
                embedding=emb,
                weights=weights,
            )
        return out

    def landmark_similarity_matrix(self) -> tuple[list[str], np.ndarray]:
        """Compute pairwise cosine similarity matrix across all cheese landmarks."""
        ids = list(self.landmarks.keys())
        n = len(ids)
        mat = np.zeros((n, n), dtype=np.float64)
        for i, id_i in enumerate(ids):
            for j, id_j in enumerate(ids):
                mat[i, j] = cosine_similarity(
                    self.landmarks[id_i].embedding,
                    self.landmarks[id_j].embedding,
                )
        return ids, mat

    def score_profile(
        self,
        concentrations_ug_kg: dict[str, float],
        ph: float,
        temp_c: float = 20.0,
        water_fraction: float = 0.44,
        fat_fraction: float = 0.30,
        override_nh3_ppmv: float | None = None,
    ) -> AromaScoreReport:
        """Compute OAVs, OpenPOM embedding, landmark similarities, and defect penalties."""
        hs = compute_profile_headspace(
            concentrations_ug_kg=concentrations_ug_kg,
            ph=ph,
            temp_c=temp_c,
            water_fraction=water_fraction,
            fat_fraction=fat_fraction,
            specs=self.specs,
        )
        oavs = {k: r.oav for k, r in hs.items()}
        emb, weights = pool_mixture_embedding(oavs, self.specs, self.catalogue)

        sims: dict[str, float] = {}
        for lid, lm in self.landmarks.items():
            sims[lid] = cosine_similarity(emb, lm.embedding)

        nearest_id = max(sims, key=lambda k: sims[k])
        nearest_lm = self.landmarks[nearest_id]

        nh3_ppmv = (
            override_nh3_ppmv if override_nh3_ppmv is not None else hs["ammonia"].headspace_ppmv
        )
        h2s_ppmv = hs["hydrogen_sulfide"].headspace_ppmv
        defects = compute_defect_penalty(
            nh3_ppmv=nh3_ppmv,
            h2s_ppmv=h2s_ppmv,
            concentrations_ug_kg=concentrations_ug_kg,
            oavs=oavs,
            specs=self.specs,
        )

        top = sorted(
            [(oid, hs[oid].oav, w) for oid, w in weights.items()],
            key=lambda x: -x[2],
        )[:8]

        return AromaScoreReport(
            embedding=emb,
            headspace=hs,
            weights=weights,
            top_contributors=top,
            landmark_similarities=sims,
            nearest_landmark=nearest_id,
            nearest_family=nearest_lm.family,
            nearest_similarity=sims[nearest_id],
            defects=defects,
        )
