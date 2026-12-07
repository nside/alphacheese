"""Unit, compiler, and end-to-end tests for first-class cheese shapes in curdl and grid.py."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from alphacheese_py.curdl.cli import main as curdl_main
from alphacheese_py.curdl.errors import CurdlEvalError, CurdlValidationError
from alphacheese_py.curdl.evaluator import evaluate_source
from alphacheese_py.curdl.manifest import build_manifest
from alphacheese_py.sim.grid import (
    _inset_volume_and_area,
    compute_max_depth_mm,
    crank_nicolson_step,
    make_stretched_grid,
)


def _recipe_with_geom(geom_expr: str, recipe_id: str = "shape-test") -> str:
    return (
        '(use "stdlib/cultures.curdl")\n'
        '(use "stdlib/substrates.curdl")\n'
        '(use "stdlib/caves.curdl")\n'
        f"(recipe {recipe_id}\n"
        '  :version "0.1"\n'
        "  :seed 42\n"
        f"  {geom_expr}\n"
        "  curd-semi-soft\n"
        "  (consortium (strain lactococcus-lactis-inf517 :at :paste :init 0.05g-dw/L))\n"
        "  (schedule (stage acidification :for 24h :temp 30C :rh 90% :max-dt 0.5h))\n"
        "  guards-standard)\n"
    )


@pytest.mark.parametrize(
    ("shape", "kwargs", "expected_vol_cm3", "expected_area_cm2"),
    [
        # 110mm x 32mm Camembert wheel
        (
            "wheel",
            {"diameter_mm": 110.0, "height_mm": 32.0},
            math.pi * (5.5**2) * 3.2,
            2.0 * math.pi * 5.5 * (3.2 + 5.5),
        ),
        # 45mm x 160mm goat log (Sainte-Maure)
        (
            "log",
            {"diameter_mm": 45.0, "length_mm": 160.0},
            math.pi * (2.25**2) * 16.0,
            2.0 * math.pi * 2.25 * (16.0 + 2.25),
        ),
        # 18mm Quebec poutine cheese curd sphere
        (
            "sphere",
            {"diameter_mm": 18.0},
            (4.0 / 3.0) * math.pi * (0.9**3),
            4.0 * math.pi * (0.9**2),
        ),
        # 180mm x 180mm x 50mm Taleggio brick
        (
            "brick",
            {"length_mm": 180.0, "width_mm": 180.0, "height_mm": 50.0},
            18.0 * 18.0 * 5.0,
            2.0 * (18.0 * 18.0 + 18.0 * 5.0 + 18.0 * 5.0),
        ),
        # 75mm base, 35mm top, 70mm height Valencay truncated pyramid
        (
            "pyramid",
            {"base_mm": 75.0, "top_mm": 35.0, "height_mm": 70.0},
            (7.0 / 3.0) * (7.5**2 + 7.5 * 3.5 + 3.5**2),
            7.5**2 + 3.5**2 + 2.0 * (7.5 + 3.5) * math.hypot(7.0, 2.0),
        ),
        # Pointed pyramid (top_mm = 0)
        (
            "pyramid",
            {"base_mm": 80.0, "top_mm": 0.0, "height_mm": 90.0},
            (1.0 / 3.0) * (8.0**2) * 9.0,
            8.0**2 + 2.0 * 8.0 * math.hypot(9.0, 4.0),
        ),
    ],
)
def test_exact_shape_volume_surface_area_derivative_and_mass_conservation(
    shape: str,
    kwargs: dict[str, float],
    expected_vol_cm3: float,
    expected_area_cm2: float,
) -> None:
    grid = make_stretched_grid(n_shells=12, surface_dz_mm=0.25, shape=shape, **kwargs)
    assert grid.shape == shape
    assert grid.total_volume_cm3 == pytest.approx(expected_vol_cm3, rel=1e-9)
    assert grid.surface_area_cm2 == pytest.approx(expected_area_cm2, rel=1e-9)
    assert grid.sv_ratio_per_m == pytest.approx(
        (expected_area_cm2 * 1e-4) / (expected_vol_cm3 * 1e-6), rel=1e-9
    )
    assert float(grid.volume_weights.sum()) == pytest.approx(1.0, abs=1e-12)
    assert np.all(grid.volumes_m3 > 0.0)

    # Check A(z) == -dV_rem/dz numerically at interior points
    max_depth_m = compute_max_depth_mm(shape, **kwargs) * 1e-3
    dim_m = {
        k.replace("_mm", "_m"): v * 1e-3
        for k, v in kwargs.items()
    }
    eps = 1e-7
    for frac in (0.15, 0.45, 0.85):
        z = frac * max_depth_m
        v_plus, _ = _inset_volume_and_area(shape, z + eps, max_depth_m, **dim_m)
        v_minus, _ = _inset_volume_and_area(shape, z - eps, max_depth_m, **dim_m)
        _, area_z = _inset_volume_and_area(shape, z, max_depth_m, **dim_m)
        dv_dz = -(v_plus - v_minus) / (2.0 * eps)
        assert area_z == pytest.approx(dv_dz, rel=1e-5)

    # Zero-flux Crank-Nicolson diffusion must strictly conserve total mass sum(V_i * C_i)
    c0 = np.linspace(120.0, 5.0, grid.n_shells)
    mass0 = float(np.dot(grid.volumes_m3, c0))
    c1 = crank_nicolson_step(c0, grid=grid, d_eff_m2_s=3.2e-10, dt_s=3600.0 * 4.0)
    mass1 = float(np.dot(grid.volumes_m3, c1))
    assert mass1 == pytest.approx(mass0, rel=1e-11)


def test_shape_sv_ratio_accelerates_surface_brine_uptake() -> None:
    """At the same max depth (L=10mm), sphere (S/V=3/L) absorbs brine faster than slab (S/V=1/L)."""
    slab = make_stretched_grid(half_thickness_mm=10.0, n_shells=10, surface_dz_mm=0.25)
    cyl = make_stretched_grid(
        n_shells=10, surface_dz_mm=0.25, shape="log", diameter_mm=20.0, length_mm=200.0
    )
    sph = make_stretched_grid(n_shells=10, surface_dz_mm=0.25, shape="sphere", diameter_mm=20.0)

    assert sph.sv_ratio_per_m > cyl.sv_ratio_per_m > slab.sv_ratio_per_m
    assert sph.sv_ratio_per_m == pytest.approx(3.0 * slab.sv_ratio_per_m, rel=1e-9)

    c_slab = np.zeros(10)
    c_cyl = np.zeros(10)
    c_sph = np.zeros(10)
    for _ in range(12):
        c_slab = crank_nicolson_step(
            c_slab, slab, d_eff_m2_s=5e-10, dt_s=1800.0, surface_k_m_s=3.5e-6, surface_c_eq=1000.0
        )
        c_cyl = crank_nicolson_step(
            c_cyl, cyl, d_eff_m2_s=5e-10, dt_s=1800.0, surface_k_m_s=3.5e-6, surface_c_eq=1000.0
        )
        c_sph = crank_nicolson_step(
            c_sph, sph, d_eff_m2_s=5e-10, dt_s=1800.0, surface_k_m_s=3.5e-6, surface_c_eq=1000.0
        )

    mean_slab = float(np.dot(slab.volume_weights, c_slab))
    mean_cyl = float(np.dot(cyl.volume_weights, c_cyl))
    mean_sph = float(np.dot(sph.volume_weights, c_sph))
    assert mean_sph > mean_cyl > mean_slab


@pytest.mark.parametrize(
    ("geom_expr", "expected_model"),
    [
        ("(geometry plug-1d :half-thickness 20mm)", "plug_1d"),
        ("(geometry wheel :diameter 110mm :height 32mm)", "wheel"),
        ("(geometry log :diameter 45mm :length 160mm)", "log"),
        ("(geometry sphere :diameter 18mm)", "sphere"),
        ("(geometry brick :length 180mm :width 180mm :height 50mm)", "brick"),
        ("(geometry pyramid :base 75mm :top 35mm :height 70mm)", "pyramid"),
        ("(geometry pyramid :base 80mm :height 90mm)", "pyramid"),
    ],
)
def test_curdl_parses_all_shapes_with_defaults_and_deterministic_hash(
    geom_expr: str, expected_model: str
) -> None:
    src = _recipe_with_geom(geom_expr)
    mod1 = evaluate_source(src, file="<shape1>")
    mod2 = evaluate_source(src, file="<shape2>")
    rec1 = mod1.recipes["shape-test"]
    rec2 = mod2.recipes["shape-test"]
    assert rec1.geometry.model == expected_model
    assert rec1.geometry.n_shells == 10
    assert rec1.geometry.surface_dz_mm == pytest.approx(0.25)

    m1 = build_manifest(rec1)
    m2 = build_manifest(rec2)
    assert m1["run_sha256"] == m2["run_sha256"]
    assert m1["scientific_payload"]["geometry"]["model"] == expected_model


def test_curdl_rejects_invalid_shape_dimensions_and_mismatched_sweep_axes() -> None:
    # Pyramid top > base must fail
    with pytest.raises(CurdlValidationError, match="top"):
        evaluate_source(
            _recipe_with_geom("(geometry pyramid :base 60mm :top 70mm :height 70mm)"),
            file="<bad-pyr>",
        )

    # Mismatched keyword (:length on wheel) must fail
    with pytest.raises(CurdlEvalError, match="length"):
        evaluate_source(
            _recipe_with_geom("(geometry wheel :diameter 100mm :length 40mm)"),
            file="<bad-wheel>",
        )

    # Sweeping :geometry.diameter on a brick must fail
    bad_sweep = (
        _recipe_with_geom("(geometry brick :length 100mm :width 100mm :height 40mm)", "b0")
        + "(sweep bad-geo :base b0 :axes ((:geometry.diameter [80mm 100mm])))\n"
    )
    with pytest.raises(CurdlValidationError, match="diameter"):
        evaluate_source(bad_sweep, file="<bad-sweep>")


def test_curdl_shape_sweep_and_end_to_end_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src = (
        _recipe_with_geom("(geometry wheel :diameter 100mm :height 44mm)", "fromaggio-wheel")
        + "(sweep wheel-size :base fromaggio-wheel :axes ((:geometry.diameter [90mm 120mm])))\n"
    )
    f = tmp_path / "wheel.curdl"
    f.write_text(src, encoding="utf-8")

    # Verify sweep expansion updates dimensions cleanly
    mod = evaluate_source(src, file=str(f))
    pts = mod.sweeps["wheel-size"].points
    assert len(pts) == 2
    assert pts[0].recipe.geometry.diameter_mm == pytest.approx(90.0)
    assert pts[1].recipe.geometry.diameter_mm == pytest.approx(120.0)

    # Execute 24h simulation end-to-end on the Fromaggio wheel via curdl CLI
    out_dir = tmp_path / "run_wheel"
    rc = curdl_main(["run", str(f), "--recipe", "fromaggio-wheel", "--out", str(out_dir)])
    capsys.readouterr()
    assert rc == 0

    guards = json.loads((out_dir / "guards.json").read_text(encoding="utf-8"))
    assert guards["guards"]["all_passed"] is True
    assert guards["geometry"]["shape"] == "wheel"
    # 100mm dia x 44mm height wheel ~= 345.6 cm^3 ~= 362.9 g (fits 3L Fromaggio batch!)
    assert guards["geometry"]["volume_cm3"] == pytest.approx(345.58, rel=1e-2)
    assert guards["geometry"]["est_mass_g"] == pytest.approx(362.9, rel=1e-2)
