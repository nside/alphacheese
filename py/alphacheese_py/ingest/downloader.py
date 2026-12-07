"""Downloader and SHA-256 verifier for allowlisted GEMs and OpenPOM catalogue."""

from __future__ import annotations

import hashlib
import tomllib
from pathlib import Path

import httpx

from alphacheese_py.paths import raw_dir, registry_dir


def load_allowlist(path: Path | None = None) -> dict:
    p = path or (registry_dir() / "gras_allowlist.toml")
    with p.open("rb") as f:
        return tomllib.load(f)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_verified_file(
    url: str,
    dest: Path,
    expected_sha256: str,
    timeout_s: float = 120.0,
) -> Path:
    """Ensure `dest` exists and matches `expected_sha256`; download if missing."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        actual = sha256_file(dest)
        if actual == expected_sha256:
            return dest
        raise ValueError(
            f"SHA-256 mismatch for existing file {dest}: expected {expected_sha256}, got {actual}"
        )

    tmp = dest.with_suffix(dest.suffix + ".part")
    with httpx.Client(follow_redirects=True, timeout=timeout_s) as client:
        r = client.get(url)
        r.raise_for_status()
        tmp.write_bytes(r.content)

    actual = sha256_file(tmp)
    if actual != expected_sha256:
        tmp.unlink(missing_ok=True)
        raise ValueError(
            f"SHA-256 verification failed for {url}: expected {expected_sha256}, got {actual}"
        )
    tmp.replace(dest)
    return dest


def download_openpom_catalogue(allowlist: dict | None = None) -> Path:
    al = allowlist or load_allowlist()
    cfg = al["openpom"]
    dest = raw_dir() / cfg["filename"]
    return ensure_verified_file(cfg["url"], dest, cfg["sha256"])


def download_strain_sbml(strain_id: str, allowlist: dict | None = None) -> tuple[Path, dict]:
    """Download and SHA-256 verify a single allowlisted strain SBML archive/file."""
    al = allowlist or load_allowlist()
    strains = al["strains"]
    if strain_id not in strains:
        raise KeyError(
            f"Strain '{strain_id}' is NOT in registry/gras_allowlist.toml! "
            f"Allowed: {sorted(strains.keys())}"
        )
    cfg = strains[strain_id]
    dest = raw_dir() / cfg["filename"]
    path = ensure_verified_file(cfg["url"], dest, cfg["sha256"])
    return path, cfg


def verify_all_allowlisted_assets(strain_ids: list[str] | None = None) -> dict[str, str]:
    """Download and verify OpenPOM catalogue + selected (or all) allowlisted GEMs."""
    al = load_allowlist()
    verified: dict[str, str] = {}
    cat_p = download_openpom_catalogue(al)
    verified["openpom"] = sha256_file(cat_p)

    targets = strain_ids if strain_ids is not None else list(al["strains"].keys())
    for sid in targets:
        p, _ = download_strain_sbml(sid, al)
        verified[sid] = sha256_file(p)
    return verified
