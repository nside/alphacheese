"""Offline tests for reproducible ingest, SHA-pinning, and ALPHACHEESE_ASSET_MIRROR."""

from __future__ import annotations

import os
import re
import shutil
import tomllib
from pathlib import Path

import httpx
import pytest

from alphacheese_py.cli import main as alphacheese_main
from alphacheese_py.ingest.downloader import (
    download_ref_assets,
    ensure_verified_file,
    load_allowlist,
    sha256_file,
)
from alphacheese_py.ingest.gem_compiler import compile_all_strains, compile_core_strains
from alphacheese_py.paths import compiled_dir, data_dir, raw_dir, registry_dir, repo_root

EXPECTED_REF_ASSETS = {
    "abraham_2012_behavior",
    "abraham_2012_molecules",
    "henry_5_0_0_f90",
    "hvard24_s1",
    "hvard24_s2",
    "mi_cheese_milk",
    "mi_cheese_t1",
    "tango_community",
    "tango_growth_exp",
    "tango_metabolites_freud",
}

EXPECTED_SCIENTIFIC_TABLES = {
    "cheese_odorants.csv",
    "cheese_landmarks.json",
    "milk_base_media.toml",
    "solutes.toml",
}


def _assert_immutable_url(url: str, label: str) -> None:
    assert "/main/" not in url, f"{label} still uses mutable /main/ branch URL: {url}"
    assert "/master/" not in url, f"{label} still uses mutable /master/ branch URL: {url}"
    assert "resolve/main" not in url, f"{label} still uses mutable resolve/main URL: {url}"

    has_commit_sha = re.search(r"/[0-9a-f]{40}/", url) is not None
    is_static_archive = (
        url.startswith("http://bigg.ucsd.edu/static/")
        or url.startswith("https://bigg.ucsd.edu/static/")
        or url.startswith("https://www.ebi.ac.uk/biomodels/model/download/")
        or url.startswith("https://www.henrys-law.org/henry_data/")
    )
    assert has_commit_sha or is_static_archive, (
        f"{label} URL is neither pinned to a 40-char commit SHA "
        f"nor a static versioned archive: {url}"
    )


def _populate_mirror_from_repo_raw(mirror_root: Path) -> Path:
    src_raw = repo_root() / "data" / "raw"
    allowlist = tomllib.loads((repo_root() / "registry" / "gras_allowlist.toml").read_text())

    needed_relpaths = [allowlist["openpom"]["filename"]]
    needed_relpaths.extend(cfg["filename"] for cfg in allowlist["strains"].values())
    needed_relpaths.extend(cfg["filename"] for cfg in allowlist["ref_assets"].values())

    for rel in needed_relpaths:
        src = src_raw / rel
        if not src.exists():
            pytest.skip(f"Local raw fixture missing at {src}")
        dst = mirror_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(src, dst)
    return mirror_root


def _block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    class _ForbiddenHttpxClient:
        def __init__(self, *args, **kwargs) -> None:
            raise AssertionError("httpx.Client must not be invoked during offline mirror tests")

    monkeypatch.setattr(httpx, "Client", _ForbiddenHttpxClient)


def _invoke_alphacheese(argv: list[str]) -> int:
    try:
        rc = alphacheese_main(argv)
        return 0 if rc is None else int(rc)
    except SystemExit as exc:
        return 0 if exc.code is None else int(exc.code)


def test_registry_urls_are_pinned_to_immutable_shas() -> None:
    reg = repo_root() / "registry"
    allowlist = tomllib.loads((reg / "gras_allowlist.toml").read_text())
    milk = tomllib.loads((reg / "milk_base_media.toml").read_text())

    _assert_immutable_url(allowlist["openpom"]["url"], "openpom")
    assert len(allowlist["strains"]) == 14
    for sid, cfg in allowlist["strains"].items():
        _assert_immutable_url(cfg["url"], f"strains.{sid}")

    assert set(allowlist.get("ref_assets", {}).keys()) == EXPECTED_REF_ASSETS
    for key, cfg in allowlist["ref_assets"].items():
        _assert_immutable_url(cfg["url"], f"ref_assets.{key}")
        assert len(cfg["sha256"]) == 64

    _assert_immutable_url(milk["metadata"]["source_url"], "milk_base_media.metadata.source_url")


def test_gitignore_and_scientific_tables_layout() -> None:
    root = repo_root()
    gitignore_lines = {
        line.strip()
        for line in (root / ".gitignore").read_text().splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for required_pattern in ("data/", "runs/", "*.npz", "!registry/**"):
        assert required_pattern in gitignore_lines

    reg = root / "registry"
    for fname in EXPECTED_SCIENTIFIC_TABLES | {"gras_allowlist.toml", "strain_kinetics.toml"}:
        assert (reg / fname).is_file(), f"Missing tracked registry file: {fname}"


def test_asset_mirror_file_uri_and_lookup_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _block_network(monkeypatch)
    mirror = tmp_path / "mirror"
    mirror.mkdir()

    payload_a = b"alpha-cheese-mirror-file-uri\n"
    sha_a = __import__("hashlib").sha256(payload_a).hexdigest()
    rel_file = mirror / "ref" / "sample_a.tsv"
    rel_file.parent.mkdir(parents=True)
    rel_file.write_bytes(payload_a)

    # 1. file:// URI pointing to mirror root
    monkeypatch.setenv("ALPHACHEESE_ASSET_MIRROR", mirror.as_uri())
    dest_a = tmp_path / "dest" / "ref" / "sample_a.tsv"
    got_a = ensure_verified_file(
        "https://example.invalid/sample_a.tsv",
        dest_a,
        sha_a,
        mirror_relpath="ref/sample_a.tsv",
    )
    assert got_a == dest_a
    assert dest_a.read_bytes() == payload_a

    # 2. Flat basename fallback (mirror_root / Path(rel).name)
    payload_b = b"flat-basename-fallback\n"
    sha_b = __import__("hashlib").sha256(payload_b).hexdigest()
    (mirror / "sample_b.csv").write_bytes(payload_b)
    monkeypatch.setenv("ALPHACHEESE_ASSET_MIRROR", str(mirror))
    dest_b = tmp_path / "dest" / "ref" / "sample_b.csv"
    ensure_verified_file(
        "https://example.invalid/sample_b.csv",
        dest_b,
        sha_b,
        mirror_relpath="ref/sample_b.csv",
    )
    assert dest_b.read_bytes() == payload_b

    # 3. SHA-256 content-addressed fallback (mirror_root / expected_sha256)
    payload_c = b"sha256-content-addressed-fallback\n"
    sha_c = __import__("hashlib").sha256(payload_c).hexdigest()
    (mirror / sha_c).write_bytes(payload_c)
    dest_c = tmp_path / "dest" / "gems" / "sample_c.xml"
    ensure_verified_file(
        "https://example.invalid/sample_c.xml",
        dest_c,
        sha_c,
        mirror_relpath="gems/sample_c.xml",
    )
    assert dest_c.read_bytes() == payload_c


def test_asset_mirror_fail_closed_on_missing_or_corrupt_asset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _block_network(monkeypatch)
    mirror = tmp_path / "mirror"
    mirror.mkdir()

    # Missing asset in directory mirror must raise FileNotFoundError (no network fallback)
    monkeypatch.setenv("ALPHACHEESE_ASSET_MIRROR", str(mirror))
    dest_missing = tmp_path / "out" / "missing.xml"
    with pytest.raises(FileNotFoundError):
        ensure_verified_file(
            "https://example.invalid/missing.xml",
            dest_missing,
            "0" * 64,
            mirror_relpath="gems/missing.xml",
        )

    # Missing asset in file:// mirror must also fail closed
    monkeypatch.setenv("ALPHACHEESE_ASSET_MIRROR", mirror.as_uri())
    with pytest.raises(FileNotFoundError):
        ensure_verified_file(
            "https://example.invalid/missing.xml",
            dest_missing,
            "0" * 64,
            mirror_relpath="gems/missing.xml",
        )

    # Corrupt asset in mirror must raise ValueError and clean up .part without creating dest
    bad_file = mirror / "gems" / "corrupt.xml"
    bad_file.parent.mkdir(parents=True)
    bad_file.write_bytes(b"corrupted-sbml-bytes")
    dest_corrupt = tmp_path / "out" / "corrupt.xml"
    with pytest.raises(ValueError, match="SHA-256"):
        ensure_verified_file(
            "https://example.invalid/corrupt.xml",
            dest_corrupt,
            "f" * 64,
            mirror_relpath="gems/corrupt.xml",
        )
    assert not dest_corrupt.exists()
    assert not dest_corrupt.with_suffix(".xml.part").exists()

    # Corrupt pre-existing destination file must fail closed immediately
    dest_corrupt.parent.mkdir(parents=True, exist_ok=True)
    dest_corrupt.write_bytes(b"tampered-local-cache")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ensure_verified_file(
            "https://example.invalid/corrupt.xml",
            dest_corrupt,
            "0" * 64,
            mirror_relpath="gems/corrupt.xml",
        )


def test_offline_ingest_rebuild_registries_and_14_strains_compiled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _block_network(monkeypatch)
    mirror = _populate_mirror_from_repo_raw(tmp_path / "mirror")

    iso_data = tmp_path / "data"
    iso_reg = tmp_path / "registry"
    iso_reg.mkdir(parents=True)
    shutil.copy2(repo_root() / "registry" / "gras_allowlist.toml", iso_reg / "gras_allowlist.toml")

    monkeypatch.setenv("ALPHACHEESE_DATA_DIR", str(iso_data))
    monkeypatch.setenv("ALPHACHEESE_REGISTRY_DIR", str(iso_reg))
    monkeypatch.setenv("ALPHACHEESE_ASSET_MIRROR", mirror.as_uri())

    assert data_dir() == iso_data.resolve()
    assert registry_dir() == iso_reg.resolve()

    # Record git-tracked registry mtimes to prove zero mutation
    tracked_milk = repo_root() / "registry" / "milk_base_media.toml"
    tracked_odor = repo_root() / "registry" / "cheese_odorants.csv"
    tracked_mtimes = (tracked_milk.stat().st_mtime_ns, tracked_odor.stat().st_mtime_ns)

    # Full offline `alphacheese ingest --rebuild-registries`
    rc = _invoke_alphacheese(["ingest", "--rebuild-registries"])
    assert rc == 0

    # Verify ref assets were fetched offline into tmp_path/data/raw/ref with exact SHA-256
    allowlist = load_allowlist()
    for key, cfg in allowlist["ref_assets"].items():
        p = raw_dir() / cfg["filename"]
        assert p.is_file(), f"Missing fetched ref asset {key} at {p}"
        assert sha256_file(p) == cfg["sha256"]

    # Verify download_ref_assets() helper directly as well
    ref_paths = download_ref_assets(allowlist)
    assert set(ref_paths.keys()) == EXPECTED_REF_ASSETS

    # Verify registries rebuilt into tmp_path/registry without mutating git-tracked registry/
    assert (iso_reg / "milk_base_media.toml").is_file()
    assert (iso_reg / "cheese_odorants.csv").is_file()
    rebuilt_milk = tomllib.loads((iso_reg / "milk_base_media.toml").read_text())
    assert rebuilt_milk["metadata"]["total_compounds"] == 83
    assert (tracked_milk.stat().st_mtime_ns, tracked_odor.stat().st_mtime_ns) == tracked_mtimes

    # Verify all 14/14 strains compiled by default into tmp_path/data/compiled
    assert compile_all_strains is compile_core_strains
    compiled = compile_core_strains(force=False)
    assert set(compiled.keys()) == set(allowlist["strains"].keys())
    assert len(compiled) == 14

    for sid in allowlist["strains"]:
        sdir = compiled_dir() / sid
        for fname in ("stoich.parquet", "reactions.parquet", "metabolites.parquet", "meta.json"):
            assert (sdir / fname).is_file(), f"Missing {fname} for compiled strain {sid}"
