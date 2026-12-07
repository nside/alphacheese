"""Black-box compiler tests for curdl lexer, parser, SI units, evaluator, security & manifest."""

from __future__ import annotations

import json
import shutil
import tomllib
from pathlib import Path

import pytest

from alphacheese_py.curdl.ast import (
    BoolNode,
    KeywordNode,
    ListNode,
    NumberNode,
    QuantityNode,
    StringNode,
    SymbolNode,
    VecNode,
)
from alphacheese_py.curdl.cli import main as curdl_main
from alphacheese_py.curdl.errors import CurdlSyntaxError, SourceSpan
from alphacheese_py.curdl.parser import parse
from alphacheese_py.paths import repo_root, stdlib_dir


def _invoke_curdl(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    try:
        rc = curdl_main(argv)
        code = 0 if rc is None else int(rc)
    except SystemExit as exc:
        code = 0 if exc.code is None else int(exc.code)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _minimal_valid_recipe_text(
    *,
    recipe_id: str = "test-curd",
    substrate_body: str = ":lactose 34mM :citrate 9mM :moisture 50% :fat 0.27",
    stage_body: str = "(stage acid :for 24h :temp 30C :rh 90%)",
    guards_body: str = (
        "(guards :ph-at-24h-max 5.30 :max-headspace-nh3 35ppm "
        ":min-aw 0.80 :max-aw 0.999 :require-no-negative-mass true :require-allowlist true)"
    ),
    include_guards: bool = True,
    geometry_body: str = (
        "(geometry plug-1d :half-thickness 20mm :shells 10 :surface-dz 0.25mm)"
    ),
    consortium_body: str = (
        "(consortium (strain lactococcus-lactis-inf517 :at :paste :init 0.05g-dw/L))"
    ),
) -> str:
    parts = [
        '(use "stdlib/cultures.curdl")',
        f"(recipe {recipe_id}",
        '  :version "0.1"',
        "  :seed 42",
        f"  {geometry_body}",
        f"  (substrate {substrate_body})",
        f"  {consortium_body}",
        f"  (schedule {stage_body})",
    ]
    if include_guards:
        parts.append(f"  {guards_body}")
    parts.append(")")
    return "\n".join(parts) + "\n"


def _lock_to_manifest(
    tmp_path: Path,
    source: str,
    capsys: pytest.CaptureFixture[str],
    filename: str = "recipe.curdl",
    recipe_name: str | None = None,
) -> dict:
    src_path = tmp_path / filename
    src_path.write_text(source, encoding="utf-8")
    out_manifest = tmp_path / "manifest.json"
    argv = ["lock", str(src_path), "--out", str(out_manifest)]
    if recipe_name is not None:
        argv.extend(["--recipe", recipe_name])
    code, out, err = _invoke_curdl(argv, capsys)
    assert code == 0, f"curdl lock failed unexpectedly:\nstdout={out}\nstderr={err}"
    assert out_manifest.is_file()
    return json.loads(out_manifest.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. Lexer, Parser & UTF-8 SourceSpan Verification
# ---------------------------------------------------------------------------


def test_parser_ast_and_exact_utf8_byte_spans() -> None:
    source = (
        ";; café naïve 🧀\n"
        '(def label "Époisses — crème")\n'
        "(example :2-heptanone :schedule.rind-aging.temp [13C 10eV -2.5e-3mM #t #f true false])\n"
    )
    raw_bytes = source.encode("utf-8")
    forms = parse(source, file="utf8_case.curdl")
    assert len(forms) == 2

    def_node = forms[0]
    assert isinstance(def_node, ListNode)
    assert def_node.span.file == "utf8_case.curdl"
    assert def_node.span.line == 2
    assert def_node.span.col == 1
    assert raw_bytes[def_node.span.start_byte : def_node.span.end_byte] == (
        '(def label "Époisses — crème")'.encode()
    )

    sym_def, sym_label, str_node = def_node.items
    assert isinstance(sym_def, SymbolNode) and sym_def.name == "def"
    assert isinstance(sym_label, SymbolNode) and sym_label.name == "label"
    assert isinstance(str_node, StringNode) and str_node.value == "Époisses — crème"
    assert raw_bytes[str_node.span.start_byte : str_node.span.end_byte] == (
        '"Époisses — crème"'.encode()
    )

    ex_node = forms[1]
    assert isinstance(ex_node, ListNode)
    assert ex_node.span.line == 3
    kw1, kw2, vec = ex_node.items[1], ex_node.items[2], ex_node.items[3]
    assert isinstance(kw1, KeywordNode) and kw1.name == "2-heptanone"
    assert raw_bytes[kw1.span.start_byte : kw1.span.end_byte] == b":2-heptanone"
    assert isinstance(kw2, KeywordNode) and kw2.name == "schedule.rind-aging.temp"
    assert raw_bytes[kw2.span.start_byte : kw2.span.end_byte] == b":schedule.rind-aging.temp"

    assert isinstance(vec, VecNode)
    q_temp, q_ev, q_conc, b_t, b_f, b_true, b_false = vec.items
    assert isinstance(q_temp, QuantityNode) and q_temp.value == 13.0 and q_temp.unit == "C"
    assert raw_bytes[q_temp.span.start_byte : q_temp.span.end_byte] == b"13C"
    assert isinstance(q_ev, QuantityNode) and q_ev.value == 10.0 and q_ev.unit == "eV"
    assert raw_bytes[q_ev.span.start_byte : q_ev.span.end_byte] == b"10eV"
    assert isinstance(q_conc, QuantityNode) and q_conc.value == pytest.approx(-0.0025)
    assert q_conc.unit == "mM"
    assert raw_bytes[q_conc.span.start_byte : q_conc.span.end_byte] == b"-2.5e-3mM"

    assert [b.value for b in (b_t, b_f, b_true, b_false)] == [True, False, True, False]
    assert all(isinstance(b, BoolNode) for b in (b_t, b_f, b_true, b_false))

    # Multi-byte UTF-8 column tracking on line 2 after string (col is Unicode chars, not bytes)
    num_forms = parse('("É" 42)', file="col.curdl")
    outer = num_forms[0]
    assert isinstance(outer, ListNode)
    num = outer.items[1]
    assert isinstance(num, NumberNode) and num.is_int and num.value == 42.0
    assert num.span.line == 1 and num.span.col == 6
    assert ' ("É" 42)'.encode()[0]  # sanity


@pytest.mark.parametrize(
    ("bad_src", "expected_line", "expected_col"),
    [
        ('  "unterminated', 1, 3),
        ("(\n  10.)", 2, 3),
        ("(foo : bar)", 1, 6),
        ("(foo :@bar)", 1, 6),
        ("(foo #x)", 1, 6),
        ("(foo #)", 1, 6),
        ("(foo @bar)", 1, 6),
        ("(1 2]", 1, 5),
        ("[1 2)", 1, 5),
        (")", 1, 1),
        ("(def x 1", 1, 1),
    ],
)
def test_parser_syntax_errors_report_exact_span_and_format(
    bad_src: str, expected_line: int, expected_col: int
) -> None:
    with pytest.raises(CurdlSyntaxError) as exc_info:
        parse(bad_src, file="bad.curdl")
    err = exc_info.value
    assert isinstance(err.span, SourceSpan)
    assert err.span.file == "bad.curdl"
    assert err.span.line == expected_line
    assert err.span.col == expected_col
    formatted = err.format()
    assert formatted.startswith(f"bad.curdl:{expected_line}:{expected_col}: error: ")


# ---------------------------------------------------------------------------
# 2. Dimensional SI Unit Normalization & Diagnostics
# ---------------------------------------------------------------------------


def test_si_unit_normalizations_across_dimensions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src = _minimal_valid_recipe_text(
        geometry_body="(geometry plug-1d :half-thickness 2cm :shells 12 :surface-dz 250um)",
        substrate_body=":lactose 0.034M :citrate 9000uM :moisture 50% :fat 0.27 :nacl 1.0%",
        consortium_body=(
            "(consortium (strain lactococcus-lactis-inf517 :at :paste :init 50mg-dw/L))"
        ),
        stage_body="(stage brine-step :for 1d :temp 286.15K :rh 94% :brine 5% :max-dt 3600s)",
    )
    manifest = _lock_to_manifest(tmp_path, src, capsys)
    sci = manifest["scientific_payload"]

    assert sci["geometry"]["half_thickness_mm"] == pytest.approx(20.0)
    assert sci["geometry"]["surface_dz_mm"] == pytest.approx(0.25)
    assert sci["substrate"]["init_lactose_mM"] == pytest.approx(34.0)
    assert sci["substrate"]["init_citrate_mM"] == pytest.approx(9.0)
    assert sci["substrate"]["init_moisture"] == pytest.approx(0.50)
    assert sci["substrate"]["init_nacl_mM"] == pytest.approx(1.0 * 10000.0 / 58.44)
    assert sci["consortium"][0]["inoculum_gdw_l"] == pytest.approx(0.05)

    st = sci["schedule"][0]
    assert st["duration_h"] == pytest.approx(24.0)
    assert st["temp_c"] == {"kind": "const", "value": 13.0}
    assert st["rh_percent"] == {"kind": "const", "value": 94.0}
    assert st["brine"]["kind"] == "const"
    assert st["brine"]["nacl_mM"] == pytest.approx(5.0 * 10000.0 / 58.44)
    assert st["max_dt_h"] == pytest.approx(1.0)


def test_substrate_nacl_optional_defaults_to_20mM_and_accepts_mM(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    m_default = _lock_to_manifest(
        tmp_path,
        _minimal_valid_recipe_text(
            substrate_body=":lactose 34mmol/L :citrate 9mM :moisture 0.5 :fat 0.27"
        ),
        capsys,
        filename="default_nacl.curdl",
    )
    assert m_default["scientific_payload"]["substrate"]["init_nacl_mM"] == pytest.approx(20.0)

    m_mm = _lock_to_manifest(
        tmp_path,
        _minimal_valid_recipe_text(
            substrate_body=":lactose 34mM :citrate 9mM :moisture 0.5 :fat 0.27 :nacl 171.1mM"
        ),
        capsys,
        filename="mm_nacl.curdl",
    )
    assert m_mm["scientific_payload"]["substrate"]["init_nacl_mM"] == pytest.approx(171.1)


@pytest.mark.parametrize(
    ("case_name", "kwargs"),
    [
        ("bare_temp", {"stage_body": "(stage s :for 24h :temp 13 :rh 90%)"}),
        ("bare_duration", {"stage_body": "(stage s :for 24 :temp 13C :rh 90%)"}),
        ("bare_rh_int", {"stage_body": "(stage s :for 24h :temp 13C :rh 94)"}),
        ("bare_rh_frac", {"stage_body": "(stage s :for 24h :temp 13C :rh 0.94)"}),
        ("rh_out_of_range", {"stage_body": "(stage s :for 24h :temp 13C :rh 105%)"}),
        ("bare_brine", {"stage_body": "(stage s :for 24h :temp 13C :rh 90% :brine 5)"}),
        (
            "bare_substrate_nacl",
            {"substrate_body": ":lactose 34mM :citrate 9mM :moisture 0.5 :fat 0.27 :nacl 1.0"},
        ),
        (
            "bare_half_thickness",
            {
                "geometry_body": (
                    "(geometry plug-1d :half-thickness 20 :shells 10 :surface-dz 0.25mm)"
                )
            },
        ),
        (
            "bare_inoculum",
            {
                "consortium_body": (
                    "(consortium (strain lactococcus-lactis-inf517 :at :paste :init 0.05))"
                )
            },
        ),
        ("unknown_unit_suffix", {"stage_body": "(stage s :for 24foo :temp 13C :rh 90%)"}),
        ("negative_kelvin", {"stage_body": "(stage s :for 24h :temp -5K :rh 90%)"}),
        ("temp_dimension_mismatch", {"stage_body": "(stage s :for 24h :temp 13mm :rh 90%)"}),
    ],
)
def test_unit_errors_report_file_line_col_diagnostics(
    case_name: str,
    kwargs: dict[str, str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bad_file = tmp_path / f"{case_name}.curdl"
    bad_file.write_text(_minimal_valid_recipe_text(**kwargs), encoding="utf-8")
    code, _, err = _invoke_curdl(["check", str(bad_file)], capsys)
    assert code == 1
    assert f"{bad_file}:" in err
    assert ": error: " in err


# ---------------------------------------------------------------------------
# 3. Static Cycle / Recursion Rejection, Curves, Imports & Sweep Selectors
# ---------------------------------------------------------------------------


def test_static_cycle_and_import_cycle_rejection(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Self-cycle (even when unused by any recipe)
    self_cyc = tmp_path / "self_cycle.curdl"
    self_cyc.write_text("(def x x)\n", encoding="utf-8")
    code, _, err = _invoke_curdl(["check", str(self_cyc)], capsys)
    assert code == 1
    assert f"{self_cyc}:1:" in err

    # Mutual cycle (even when unused)
    mutual = tmp_path / "mutual_cycle.curdl"
    mutual.write_text("(def a b)\n(def b a)\n", encoding="utf-8")
    code, _, err = _invoke_curdl(["check", str(mutual)], capsys)
    assert code == 1
    assert f"{mutual}:" in err

    # Cyclic sweep base reference
    cyc_sweep = tmp_path / "sweep_cycle.curdl"
    cyc_sweep.write_text("(sweep g :base g :axes ((:seed [1 2])))\n", encoding="utf-8")
    code, _, err = _invoke_curdl(["check", str(cyc_sweep)], capsys)
    assert code == 1
    assert f"{cyc_sweep}:1:" in err

    # Cyclic (use ...) import chain
    mod_a = tmp_path / "mod_a.curdl"
    mod_b = tmp_path / "mod_b.curdl"
    mod_a.write_text('(use "mod_b.curdl")\n(def val-a 1)\n', encoding="utf-8")
    mod_b.write_text('(use "mod_a.curdl")\n(def val-b 2)\n', encoding="utf-8")
    code, _, err = _invoke_curdl(["check", str(mod_a)], capsys)
    assert code == 1
    assert "error:" in err


def test_direct_only_imports_and_diamond_imports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Diamond import of stdlib/cultures.curdl via two paths must succeed
    left = tmp_path / "left.curdl"
    right = tmp_path / "right.curdl"
    top = tmp_path / "top.curdl"
    left.write_text('(use "stdlib/caves.curdl")\n(def my-t cave-cellar-temp)\n', encoding="utf-8")
    right.write_text('(use "stdlib/caves.curdl")\n(def my-rh cave-cellar-rh)\n', encoding="utf-8")
    top.write_text(
        '(use "stdlib/cultures.curdl")\n'
        '(use "stdlib/substrates.curdl")\n'
        '(use "stdlib/caves.curdl")\n'
        '(use "left.curdl")\n'
        '(use "right.curdl")\n'
        "(recipe diamond-ok\n"
        "  (geometry plug-1d :half-thickness 20mm :shells 10 :surface-dz 0.25mm)\n"
        "  curd-semi-soft\n"
        "  (consortium (strain lactococcus-lactis-inf517 :at :paste :init 0.05g-dw/L))\n"
        "  (schedule (stage cellaring :for 24h :temp my-t :rh my-rh))\n"
        "  guards-standard)\n",
        encoding="utf-8",
    )
    code, _, err = _invoke_curdl(["check", str(top)], capsys)
    assert code == 0, err

    # Direct-only imports: `top_no_caves` uses `left.curdl` (which uses `stdlib/caves.curdl`),
    # so `guards-standard` is NOT transitively imported.
    no_trans = tmp_path / "no_transitive.curdl"
    no_trans.write_text(
        '(use "stdlib/cultures.curdl")\n'
        '(use "stdlib/substrates.curdl")\n'
        '(use "left.curdl")\n'
        "(recipe missing-guards-sym\n"
        "  (geometry plug-1d :half-thickness 20mm :shells 10 :surface-dz 0.25mm)\n"
        "  curd-semi-soft\n"
        "  (consortium (strain lactococcus-lactis-inf517 :at :paste :init 0.05g-dw/L))\n"
        "  (schedule (stage cellaring :for 24h :temp my-t :rh 85%))\n"
        "  guards-standard)\n",
        encoding="utf-8",
    )
    code, _, err = _invoke_curdl(["check", str(no_trans)], capsys)
    assert code == 1
    assert "guards-standard" in err


def test_brine_and_wash_mutually_exclusive_on_stage(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "both_brine_wash.curdl"
    bad.write_text(
        _minimal_valid_recipe_text(
            stage_body=(
                "(stage bad-stage :for 48h :temp 13C :rh 94% "
                ":brine 5% :wash (every 24h (brine 5%) :for 2h))"
            )
        ),
        encoding="utf-8",
    )
    code, _, err = _invoke_curdl(["check", str(bad)], capsys)
    assert code == 1
    assert "error:" in err


def test_sweep_cartesian_order_and_curve_selectors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sweep_file = tmp_path / "sweep_test.curdl"
    sweep_file.write_text(
        '(use "stdlib/cultures.curdl")\n'
        '(use "stdlib/substrates.curdl")\n'
        '(use "stdlib/caves.curdl")\n'
        "(recipe base-alpine\n"
        "  (geometry plug-1d :half-thickness 20mm :shells 10 :surface-dz 0.25mm)\n"
        "  curd-semi-soft\n"
        "  (consortium (strain lactococcus-lactis-inf517 :at :paste :init 0.05g-dw/L))\n"
        "  (schedule\n"
        "    (stage acid :for 24h :temp 30C :rh 90%)\n"
        "    (stage rind-aging :for 10d :temp (ramp 14C 10C :over 5d) :rh 92% "
        ":wash (every 24h (brine 5%) :for 2h)))\n"
        "  guards-standard)\n"
        "(sweep grid-2x2\n"
        "  :base base-alpine\n"
        "  :axes ((:schedule.rind-aging.temp [11C (pulse 12C 15C :at 2d :for 12h)])\n"
        "         (:substrate.nacl [20mM 1.0%])))\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "locked_sweep"
    code, out, err = _invoke_curdl(["lock", str(sweep_file), "--out", str(out_dir)], capsys)
    assert code == 0, err

    sm = json.loads((out_dir / "sweep_manifest.json").read_text(encoding="utf-8"))
    assert sm["sweep_id"] == "grid-2x2"
    assert sm["base_recipe_id"] == "base-alpine"
    assert len(sm["points"]) == 4

    # Deterministic declaration order: first axis outer, second axis inner
    expected_temps = [11.0, 11.0, "pulse", "pulse"]
    expected_nacls = [20.0, 1.0 * 10000.0 / 58.44] * 2
    for idx, pt in enumerate(sm["points"]):
        assert pt["index"] == idx
        assert pt["recipe_id"] == f"grid-2x2__{idx:04d}"
        m_path = out_dir / pt["manifest_path"]
        m = json.loads(m_path.read_text(encoding="utf-8"))
        assert m["run_sha256"] == pt["run_sha256"]
        assert m["sweep"]["sweep_id"] == "grid-2x2"
        assert m["sweep"]["index"] == idx
        assert m["scientific_payload"]["substrate"]["init_nacl_mM"] == pytest.approx(
            expected_nacls[idx]
        )
        t_curve = m["scientific_payload"]["schedule"][1]["temp_c"]
        if expected_temps[idx] == "pulse":
            assert t_curve == {
                "kind": "pulse",
                "base": 12.0,
                "peak": 15.0,
                "at_h": 48.0,
                "for_h": 12.0,
            }
        else:
            assert t_curve == {"kind": "const", "value": 11.0}


# ---------------------------------------------------------------------------
# 4. Security Allowlist & Mandatory Guard Validation
# ---------------------------------------------------------------------------


def test_security_rejects_culture_outside_stdlib_cultures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Even with exact allowlisted strain-id and valid sha256, (culture ...) outside
    # stdlib/cultures.curdl MUST raise CurdlSecurityError / exit 1.
    allowlist = tomllib.loads((repo_root() / "registry" / "gras_allowlist.toml").read_text())
    sha = allowlist["strains"]["lactococcus_lactis_inf517"]["sha256"]

    rogue = tmp_path / "rogue_culture.curdl"
    rogue.write_text(
        "(culture lactococcus-lactis-inf517\n"
        '  :strain-id "lactococcus_lactis_inf517"\n'
        '  :species "Lactococcus lactis"\n'
        '  :strain "MG1363"\n'
        "  :role :mesophilic-starter\n"
        "  :kingdom :bacteria\n"
        "  :safety-tier :qps-recommended\n"
        "  :efsa-qps true\n"
        "  :fda-21cfr133 true\n"
        "  :hdca-absent true\n"
        "  :tyrdc-absent true\n"
        f'  :sbml-sha256 "{sha}"\n'
        "  :t-min 4C :t-opt 30C :t-max 42C\n"
        "  :ph-min 4.55 :ph-opt 6.4 :ph-max 8.2\n"
        "  :aw-min 0.945 :aw-opt 0.995\n"
        "  :decay-rate 0.0008h^-1\n"
        "  :proteolysis-rate 0.14\n"
        "  :lipolysis-rate 0.05\n"
        "  :v-max ((lactose 9mmol/g-dw/h) (lactate 0mmol/g-dw/h) (o2 2mmol/g-dw/h) "
        "(nh4 3mmol/g-dw/h) (citrate 1.2mmol/g-dw/h))\n"
        "  :ks ((lactose 2mM) (lactate 5mM) (o2 0.02mM) (nh4 0.2mM) (citrate 1mM))\n"
        "  :voc-rates ())\n",
        encoding="utf-8",
    )
    code, _, err = _invoke_curdl(["check", str(rogue)], capsys)
    assert code == 1
    assert f"{rogue}:1:1: error: " in err


def test_security_rejects_tampered_allowlist_sha_and_hdca(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Unknown strain reference in consortium
    unknown_strain = tmp_path / "unknown_strain.curdl"
    unknown_strain.write_text(
        _minimal_valid_recipe_text(
            consortium_body="(consortium (strain e-coli-k12 :at :paste :init 0.05g-dw/L))"
        ),
        encoding="utf-8",
    )
    code, _, err = _invoke_curdl(["check", str(unknown_strain)], capsys)
    assert code == 1
    assert "error:" in err

    # Tampered sbml_sha256 in ALPHACHEESE_REGISTRY_DIR/gras_allowlist.toml
    reg_copy = tmp_path / "reg_bad_sha"
    shutil.copytree(repo_root() / "registry", reg_copy)
    al_path = reg_copy / "gras_allowlist.toml"
    al_text = al_path.read_text(encoding="utf-8")
    real_sha = tomllib.loads(al_text)["strains"]["lactococcus_lactis_inf517"]["sha256"]
    al_path.write_text(al_text.replace(real_sha, "0" * 64), encoding="utf-8")

    monkeypatch.setenv("ALPHACHEESE_REGISTRY_DIR", str(reg_copy))
    valid_file = tmp_path / "valid_for_tamper.curdl"
    valid_file.write_text(_minimal_valid_recipe_text(), encoding="utf-8")
    code, _, err = _invoke_curdl(["check", str(valid_file)], capsys)
    assert code == 1
    assert "sha" in err.lower() or "allowlist" in err.lower()

    # hdca_absent = false in allowlist
    reg_hdca = tmp_path / "reg_bad_hdca"
    shutil.copytree(repo_root() / "registry", reg_hdca)
    al_hdca = reg_hdca / "gras_allowlist.toml"
    hdca_txt = al_hdca.read_text(encoding="utf-8")
    # Flip the first occurrence (lactococcus_lactis_inf517)
    al_hdca.write_text(hdca_txt.replace("hdca_absent = true", "hdca_absent = false", 1))
    monkeypatch.setenv("ALPHACHEESE_REGISTRY_DIR", str(reg_hdca))
    code, _, err = _invoke_curdl(["check", str(valid_file)], capsys)
    assert code == 1
    assert "error:" in err


@pytest.mark.parametrize(
    ("case_name", "kwargs"),
    [
        ("missing_guards", {"include_guards": False}),
        (
            "weak_ph_guard",
            {
                "guards_body": (
                    "(guards :ph-at-24h-max 5.31 :max-headspace-nh3 35ppm :min-aw 0.80 "
                    ":max-aw 0.999 :require-no-negative-mass true :require-allowlist true)"
                )
            },
        ),
        (
            "weak_nh3_guard",
            {
                "guards_body": (
                    "(guards :ph-at-24h-max 5.30 :max-headspace-nh3 36ppm :min-aw 0.80 "
                    ":max-aw 0.999 :require-no-negative-mass true :require-allowlist true)"
                )
            },
        ),
        (
            "disabled_mass_guard",
            {
                "guards_body": (
                    "(guards :ph-at-24h-max 5.30 :max-headspace-nh3 35ppm :min-aw 0.80 "
                    ":max-aw 0.999 :require-no-negative-mass false :require-allowlist true)"
                )
            },
        ),
        (
            "disabled_allowlist_guard",
            {
                "guards_body": (
                    "(guards :ph-at-24h-max 5.30 :max-headspace-nh3 35ppm :min-aw 0.80 "
                    ":max-aw 0.999 :require-no-negative-mass true :require-allowlist false)"
                )
            },
        ),
    ],
)
def test_mandatory_guards_validation_rejects_missing_or_weakened(
    case_name: str,
    kwargs: dict,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    f = tmp_path / f"{case_name}.curdl"
    f.write_text(_minimal_valid_recipe_text(**kwargs), encoding="utf-8")
    code, _, err = _invoke_curdl(["check", str(f)], capsys)
    assert code == 1
    assert "error:" in err


# ---------------------------------------------------------------------------
# 5. stdlib/*.curdl & Canonical manifest.json run_sha256 Determinism
# ---------------------------------------------------------------------------


def test_all_4_stdlib_modules_pass_curdl_check_and_define_expected_entities(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sdir = stdlib_dir()
    for mod in ("cultures.curdl", "substrates.curdl", "caves.curdl", "classics.curdl"):
        mod_path = sdir / mod
        assert mod_path.is_file()
        code, out, err = _invoke_curdl(["check", str(mod_path)], capsys)
        assert code == 0, f"curdl check failed on {mod}: stdout={out}\nstderr={err}"

    # Verify all 14 allowlisted strains can be referenced via stdlib/cultures.curdl
    allowlist = tomllib.loads((repo_root() / "registry" / "gras_allowlist.toml").read_text())
    assert len(allowlist["strains"]) == 14
    for sid in allowlist["strains"]:
        kebab_sid = sid.replace("_", "-")
        m = _lock_to_manifest(
            tmp_path,
            _minimal_valid_recipe_text(
                recipe_id=f"check-{kebab_sid}",
                consortium_body=f"(consortium (strain {kebab_sid} :at :paste :init 0.05g-dw/L))",
            ),
            capsys,
            filename=f"{kebab_sid}.curdl",
        )
        assert m["scientific_payload"]["consortium"][0]["strain_id"] == sid

    # Verify exact kinetic parity for all 14 strains in registry/strain_kinetics.toml
    kinetics = tomllib.loads((repo_root() / "registry" / "strain_kinetics.toml").read_text())
    assert len(kinetics["strains"]) == 14
    for sid, expected_k in kinetics["strains"].items():
        kebab_sid = sid.replace("_", "-")
        m = _lock_to_manifest(
            tmp_path,
            _minimal_valid_recipe_text(
                recipe_id=f"kin-{kebab_sid}",
                consortium_body=f"(consortium (strain {kebab_sid} :at :paste :init 0.05g-dw/L))",
            ),
            capsys,
            filename=f"kin_{kebab_sid}.curdl",
        )
        got_k = m["scientific_payload"]["consortium"][0]["kinetics"]
        for field in ("t_min", "t_opt", "t_max", "ph_min", "ph_opt", "ph_max", "aw_min", "aw_opt"):
            assert got_k[field] == pytest.approx(expected_k[field])
        assert got_k["decay_rate_h"] == pytest.approx(expected_k["decay_rate_h"])
        assert got_k["proteolysis_rate"] == pytest.approx(expected_k["proteolysis_rate"])
        assert got_k["lipolysis_rate"] == pytest.approx(expected_k["lipolysis_rate"])
        assert got_k["voc_rates_ug_gdw_h"] == pytest.approx(expected_k["voc_rates_ug_gdw_h"])


def test_manifest_run_sha256_determinism_and_sensitivity(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dir_a = tmp_path / "copy_a"
    dir_b = tmp_path / "copy_b"
    dir_a.mkdir()
    dir_b.mkdir()

    # Same semantics, different directory, different whitespace/comments, reordered components
    src_a = _minimal_valid_recipe_text(recipe_id="canon-check")
    src_b = (
        ';; different comment and formatting\n'
        '(use "stdlib/cultures.curdl")\n'
        "(recipe canon-check\n"
        "  (guards :require-allowlist true :require-no-negative-mass true "
        ":max-aw 0.999 :min-aw 0.80 :max-headspace-nh3 35ppm :ph-at-24h-max 5.30)\n"
        "  (schedule (stage acid :rh 90% :temp 303.15K :for 1d))\n"
        "  (consortium (strain lactococcus-lactis-inf517 :init 50mg-dw/L :at :paste))\n"
        "  (substrate :fat 27% :moisture 0.5 :citrate 0.009M :lactose 34mmol/L)\n"
        "  (geometry plug-1d :surface-dz 250um :shells 10 :half-thickness 2cm)\n"
        '  :seed 42 :version "0.1")\n'
    )

    m_a = _lock_to_manifest(dir_a, src_a, capsys)
    m_b = _lock_to_manifest(dir_b, src_b, capsys)

    assert m_a["schema_version"] == "0.1"
    assert len(m_a["run_sha256"]) == 64
    assert m_a["sweep"] is None
    assert m_a["scientific_payload"] == m_b["scientific_payload"]
    assert m_a["run_sha256"] == m_b["run_sha256"]

    # Changing schedule temperature changes run_sha256
    dir_c = tmp_path / "copy_c"
    dir_c.mkdir()
    m_c = _lock_to_manifest(
        dir_c,
        _minimal_valid_recipe_text(
            recipe_id="canon-check",
            stage_body="(stage acid :for 24h :temp 31C :rh 90%)",
        ),
        capsys,
    )
    assert m_c["run_sha256"] != m_a["run_sha256"]
