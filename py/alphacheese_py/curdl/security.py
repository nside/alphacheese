"""Trusted culture allowlist enforcement and mandatory food-safety guard checks."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from alphacheese_py import paths
from alphacheese_py.curdl.errors import CurdlSecurityError, CurdlValidationError, SourceSpan
from alphacheese_py.ingest.downloader import load_allowlist

if TYPE_CHECKING:
    from alphacheese_py.curdl.evaluator import CultureDef, GuardsDef, RecipeDef


def canonical_cultures_stdlib_path() -> Path:
    """Return the canonical resolved path to `stdlib/cultures.curdl`."""
    stdlib_fn = getattr(paths, "stdlib_dir", lambda: paths.repo_root() / "stdlib")
    return (stdlib_fn() / "cultures.curdl").resolve()


def validate_culture_security(
    culture: CultureDef,
    allowlist: dict | None = None,
    span: SourceSpan | None = None,
) -> None:
    """Verify `(culture ...)` origin, allowlist entry, SHA-256, and biogenic-amine flags."""
    trusted_origin = canonical_cultures_stdlib_path()
    if culture.origin_file is None or culture.origin_file.resolve() != trusted_origin:
        raise CurdlSecurityError(
            f"Untrusted culture '{culture.name}' defined outside canonical "
            f"stdlib/cultures.curdl ({culture.origin_file})",
            span,
        )

    al = allowlist if allowlist is not None else load_allowlist()
    strains = al.get("strains", {})
    if culture.strain_id not in strains:
        raise CurdlSecurityError(
            f"Culture strain_id {culture.strain_id!r} is NOT in registry/gras_allowlist.toml",
            span,
        )

    entry = strains[culture.strain_id]
    expected_sha = str(entry["sha256"])
    if culture.sbml_sha256 != expected_sha:
        raise CurdlSecurityError(
            f"SBML SHA-256 mismatch for strain {culture.strain_id!r}: "
            f"culture has {culture.sbml_sha256}, allowlist requires {expected_sha}",
            span,
        )

    expected_tier = str(entry["safety_tier"])
    if culture.safety_tier != expected_tier:
        raise CurdlSecurityError(
            f"Safety tier mismatch for strain {culture.strain_id!r}: "
            f"culture has {culture.safety_tier!r}, allowlist requires {expected_tier!r}",
            span,
        )

    if not culture.hdca_absent or not bool(entry.get("hdca_absent", False)):
        raise CurdlSecurityError(
            f"Culture {culture.strain_id!r} failed biogenic-amine hdcA absence check",
            span,
        )
    if not culture.tyrdc_absent or not bool(entry.get("tyrdc_absent", False)):
        raise CurdlSecurityError(
            f"Culture {culture.strain_id!r} failed biogenic-amine tyrDC absence check",
            span,
        )

    if culture.safety_tier == "FILAMENTOUS_FUNGI_STRAIN_CURATED":
        if not culture.mycotoxin_curated or not bool(
            entry.get("mycotoxin_curated_domesticated", False)
        ):
            raise CurdlSecurityError(
                f"Filamentous fungus {culture.strain_id!r} requires mycotoxin_curated = true",
                span,
            )


def validate_guards(guards: GuardsDef, span: SourceSpan | None = None) -> None:
    """Enforce mandatory non-bypassable food-safety guard invariants."""
    if not (3.0 < guards.ph_at_24h_max <= 5.30):
        raise CurdlValidationError(
            f"Mandatory guard ph_at_24h_max must be in (3.0, 5.30], got {guards.ph_at_24h_max}",
            span,
        )
    if not (0.0 < guards.max_headspace_nh3_ppmv <= 35.0):
        raise CurdlValidationError(
            f"Mandatory guard max_headspace_nh3_ppmv must be in (0, 35.0], "
            f"got {guards.max_headspace_nh3_ppmv}",
            span,
        )
    if not (0.75 <= guards.min_aw < guards.max_aw <= 0.999):
        raise CurdlValidationError(
            f"Mandatory guard a_w bounds must satisfy 0.75 <= min_aw < max_aw <= 0.999, "
            f"got [{guards.min_aw}, {guards.max_aw}]",
            span,
        )
    if guards.require_no_negative_mass is not True:
        raise CurdlValidationError(
            "Mandatory guard require_no_negative_mass cannot be disabled",
            span,
        )
    if guards.require_allowlist is not True:
        raise CurdlValidationError(
            "Mandatory guard require_allowlist cannot be disabled",
            span,
        )


def validate_recipe_security(
    recipe: RecipeDef,
    allowlist: dict | None = None,
    span: SourceSpan | None = None,
) -> None:
    """Validate all consortium cultures and mandatory guards for a compiled recipe."""
    al = allowlist if allowlist is not None else load_allowlist()
    for item in recipe.consortium.strains:
        validate_culture_security(item.culture, allowlist=al, span=span)
    validate_guards(recipe.guards, span=span)
