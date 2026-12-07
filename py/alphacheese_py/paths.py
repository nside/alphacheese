"""Workspace path helpers for AlphaCheese."""

from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    """Return the repository root directory (/.../alphacheese)."""
    # .../alphacheese/py/alphacheese_py/paths.py -> parents[2] is repo root
    return Path(__file__).resolve().parents[2]


def registry_dir() -> Path:
    override = os.environ.get("ALPHACHEESE_REGISTRY_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return repo_root() / "registry"


def data_dir() -> Path:
    override = os.environ.get("ALPHACHEESE_DATA_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return repo_root() / "data"


def raw_dir() -> Path:
    return data_dir() / "raw"


def compiled_dir() -> Path:
    return data_dir() / "compiled"


def stdlib_dir() -> Path:
    return repo_root() / "stdlib"


def examples_dir() -> Path:
    return repo_root() / "examples"


def openpom_catalogue_path() -> Path:
    return raw_dir() / "openpom" / "catalogue.npz"
