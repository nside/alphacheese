"""Precomputed 256-D OpenPOM embedding lookup and OAV-weighted mixture pooling."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from rdkit import Chem

from alphacheese_py.paths import openpom_catalogue_path
from alphacheese_py.sim.partitioning import OdorantSpec


class OpenPOMCatalogue:
    """Zero-PyTorch lookup table over sachin-kukkar/ai-nose-openpom catalogue.npz."""

    def __init__(self, npz_path: Path | None = None) -> None:
        self.path = npz_path or openpom_catalogue_path()
        if not self.path.exists():
            raise FileNotFoundError(
                f"OpenPOM catalogue not found at {self.path}. Run `alphacheese ingest` first."
            )
        data = np.load(self.path, allow_pickle=True)
        self.embeddings: np.ndarray = np.asarray(data["emb"], dtype=np.float32)
        self.dim: int = int(self.embeddings.shape[1])

        # Compute global unit-vector centroid across all 4,983 molecules to remove GNN cone
        # anisotropy (raw mean unit vector norm ~0.683 -> mean random cosine ~+0.463).
        emb64 = self.embeddings.astype(np.float64)
        norms = np.linalg.norm(emb64, axis=1, keepdims=True)
        unit_emb = np.divide(emb64, np.where(norms > 0.0, norms, 1.0))
        self.mean_unit_vector: np.ndarray = unit_emb.mean(axis=0)
        centered = unit_emb - self.mean_unit_vector
        c_norms = np.linalg.norm(centered, axis=1, keepdims=True)
        self.centered_unit_embeddings: np.ndarray = np.divide(
            centered, np.where(c_norms > 0.0, c_norms, 1.0)
        ).astype(np.float32)

        self._canon_to_idx: dict[str, int] = {}
        self._smells: dict[int, str] = {}
        for idx, (canon, smells) in enumerate(zip(data["canon"], data["smells"], strict=True)):
            c_str = str(canon)
            self._canon_to_idx[c_str] = idx
            self._smells[idx] = str(smells)

    @staticmethod
    def canonicalize_smiles(smiles: str) -> str:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES: {smiles}")
        return Chem.MolToSmiles(mol, canonical=True)

    def lookup(self, smiles: str) -> np.ndarray | None:
        """Return 256-D OpenPOM float32 embedding for a SMILES string, or None if absent."""
        idx = self._canon_to_idx.get(smiles)
        if idx is None:
            canon = self.canonicalize_smiles(smiles)
            idx = self._canon_to_idx.get(canon)
        if idx is None:
            return None
        return self.embeddings[idx]

    def lookup_unit(self, smiles: str, centered: bool = True) -> np.ndarray | None:
        """Return L2-normalized (and by default catalogue-centered) 256-D OpenPOM embedding."""
        idx = self._canon_to_idx.get(smiles)
        if idx is None:
            canon = self.canonicalize_smiles(smiles)
            idx = self._canon_to_idx.get(canon)
        if idx is None:
            return None
        if centered:
            return self.centered_unit_embeddings[idx]
        vec = self.embeddings[idx]
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0.0 else vec

    def smells(self, smiles: str) -> str:
        idx = self._canon_to_idx.get(smiles)
        if idx is None:
            canon = self.canonicalize_smiles(smiles)
            idx = self._canon_to_idx.get(canon)
        return self._smells.get(idx, "") if idx is not None else ""


def oav_weight(oav: float, threshold: float = 0.25) -> float:
    """Psychophysical suprathreshold Fechner-Weber weight for an odorant's OAV.

    Compounds far below detection threshold (OAV < threshold) contribute 0;
    perceptible compounds scale logarithmically via ln(1 + OAV) so potent odorants
    drive the sensory vector without a single high-OAV species drowning out the blend.
    """
    if oav < threshold:
        return 0.0
    return math.log1p(oav)


def pool_mixture_embedding(
    oavs: dict[str, float],
    specs: dict[str, OdorantSpec],
    catalogue: OpenPOMCatalogue,
    oav_threshold: float = 0.25,
) -> tuple[np.ndarray, dict[str, float]]:
    """Compute L2-normalized OAV-weighted 256-D OpenPOM mixture embedding.

    Returns (embedding_256d, weights_by_odorant_id).
    Inorganic gases absent from OpenPOM (NH3, H2S) are skipped here and scored
    as explicit defect penalties in aroma.scorer.
    """
    accum = np.zeros(catalogue.dim, dtype=np.float64)
    weights: dict[str, float] = {}

    for oid, oav in oavs.items():
        spec = specs.get(oid)
        if spec is None or not spec.in_openpom:
            continue
        w = oav_weight(float(oav), threshold=oav_threshold)
        if w <= 0.0:
            continue
        emb = catalogue.lookup_unit(spec.canonical_smiles)
        if emb is None:
            continue
        accum += w * emb.astype(np.float64)
        weights[oid] = w

    norm = float(np.linalg.norm(accum))
    if norm > 0.0:
        accum /= norm
    return accum.astype(np.float32), weights


def compute_oav_intensity_metrics(
    oavs: dict[str, float],
    specs: dict[str, OdorantSpec],
    oav_threshold: float = 0.25,
) -> dict[str, float]:
    """Compute intensity-aware OAV summary metrics prior to L2 embedding normalization.

    Returns ``{"total_log_oav": ..., "max_oav": ..., "n_active_oav_ge_1": ...}``
    over organic VOCs represented in OpenPOM (excluding inorganic defects NH3/H2S).
    """
    total_log_oav = 0.0
    max_oav = 0.0
    n_active_ge_1 = 0

    for oid, raw_oav in oavs.items():
        spec = specs.get(oid)
        if spec is None or not spec.in_openpom or spec.category == "inorganic_defect":
            continue
        oav = max(0.0, float(raw_oav))
        if oav > max_oav:
            max_oav = oav
        if oav >= 1.0:
            n_active_ge_1 += 1
        total_log_oav += oav_weight(oav, threshold=oav_threshold)

    return {
        "total_log_oav": float(total_log_oav),
        "max_oav": float(max_oav),
        "n_active_oav_ge_1": float(n_active_ge_1),
    }


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two embeddings."""
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))
