"""Workspace path helpers for AlphaCheese."""

from __future__ import annotations

from pathlib import Path


def repo_root() -> Path:
    """Return the repository root directory (/.../alphacheese)."""
    # .../alphacheese/py/alphacheese_py/paths.py -> parents[2] is repo root
    return Path(__file__).resolve().parents[2]


def registry_dir() -> Path:
    return repo_root() / "registry"


def data_dir() -> Path:
    return repo_root() / "data"


def raw_dir() -> Path:
    return data_dir() / "raw"


def compiled_dir() -> Path:
    return data_dir() / "compiled"


def openpom_catalogue_path() -> Path:
    return raw_dir() / "openpom" / "catalogue.npz"
