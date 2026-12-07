"""Tests for allowlist SHA-256 verification, dual-field MNXM extraction, and GEM IR compilation."""

from __future__ import annotations

import json

import pyarrow.parquet as pq
import pytest

from alphacheese_py.ingest.downloader import load_allowlist, sha256_file
from alphacheese_py.ingest.gem_compiler import compile_strain
from alphacheese_py.paths import compiled_dir, raw_dir
from alphacheese_py.sim.engine import run_simulation
from alphacheese_py.sim.recipes import CultureSpec, GeometrySpec, RecipeSpec, StageSpec


def test_allowlist_hashes_and_tiers() -> None:
    al = load_allowlist()
    assert al["openpom"]["sha256"] == sha256_file(raw_dir() / al["openpom"]["filename"])
    assert len(al["strains"]) >= 12
    for sid, cfg in al["strains"].items():
        assert cfg["safety_tier"] in {
            "QPS_RECOMMENDED",
            "TRADITIONAL_DAIRY",
            "FILAMENTOUS_FUNGI_STRAIN_CURATED",
        }
        assert cfg["hdca_absent"] is True
        assert cfg["tyrdc_absent"] is True
        p = raw_dir() / cfg["filename"]
        if p.exists():
            assert sha256_file(p) == cfg["sha256"], f"SHA mismatch for {sid}"


def test_compiled_gem_bundles_and_patches() -> None:
    # 1. iNF517: relaxed forced-uptake bounds, blocked PFL, homolactic L-lactate production
    d_ll = compile_strain("lactococcus_lactis_inf517", force=False)
    m_ll = json.loads((d_ll / "meta.json").read_text())
    assert "relax_all_exchange_bounds" in m_ll["patches_applied"]
    assert "block_pfl_homolactic" in m_ll["patches_applied"]
    assert m_ll["n_exchanges_with_mnxm"] >= 90
    assert m_ll["live_fba_verification"]["mu"] > 0.20
    assert m_ll["live_fba_verification"]["flux_lactate"] > 15.0
    assert "propionate" not in m_ll["dynamic_exchanges"]

    rxns_ll = pq.read_table(d_ll / "reactions.parquet").to_pylist()
    pfl = next(r for r in rxns_ll if r["id"] == "PFL")
    assert pfl["lb"] == 0.0 and pfl["ub"] == 0.0
    # No forced-uptake ub < 0 remains on any exchange
    assert all(r["ub"] >= 0.0 for r in rxns_ll if r["is_exchange"])

    # 2. B. linens SMQ-1335: CH4St + EX_ch4s_e patch applied + aerobic growth
    d_bl = compile_strain("brevibacterium_linens_smq1335", force=False)
    m_bl = json.loads((d_bl / "meta.json").read_text())
    assert "add_ch4s_export" in m_bl["patches_applied"]
    rxn_ids_bl = set(pq.read_table(d_bl / "reactions.parquet")["id"].to_pylist())
    assert {"CH4St", "EX_ch4s_e", "METGL"}.issubset(rxn_ids_bl)
    assert m_bl["live_fba_verification"]["mu"] > 0.05

    # 3. P. freudenreichii: propionate mapped to MNXM356 + Wood-Werkman FRD2rpp patch active
    d_pf = compile_strain("propionibacterium_freudenreichii_tango", force=False)
    m_pf = json.loads((d_pf / "meta.json").read_text())
    assert "enable_wood_werkman_frd" in m_pf["patches_applied"]
    assert "propionate" in m_pf["dynamic_exchanges"]
    rxns_pf = pq.read_table(d_pf / "reactions.parquet").to_pylist()
    ppa_r = rxns_pf[m_pf["dynamic_exchanges"]["propionate"]]
    assert ppa_r["id"] == "EX_ppa_e"
    assert ppa_r["mnxm_id"] == "MNXM356"
    assert m_pf["live_fba_verification"]["flux_propionate"] > 4.0

    # 4. S. thermophilus & L. lactis CHCC10675: patched L-lactate export active
    for sid in ("streptococcus_thermophilus_chcc4895", "lactococcus_lactis_chcc10675"):
        d_lab = compile_strain(sid, force=False)
        m_lab = json.loads((d_lab / "meta.json").read_text())
        assert "add_lactate_export" in m_lab["patches_applied"]
        assert "lactate" in m_lab["dynamic_exchanges"]
        assert m_lab["live_fba_verification"]["flux_lactate"] > 15.0

    # 5. L. plantarum: Leloir galactose patch enables homolactic lactose fermentation
    d_lp = compile_strain("lactiplantibacillus_plantarum_tango", force=False)
    m_lp = json.loads((d_lp / "meta.json").read_text())
    assert "enable_leloir_galactose" in m_lp["patches_applied"]
    assert m_lp["live_fba_verification"]["mu"] > 0.15
    assert m_lp["live_fba_verification"]["flux_lactate"] > 15.0

    # 6. P. roqueforti: 1-line lactate uptake patch works aerobically
    d_pr = compile_strain("penicillium_roqueforti_sysbio", force=False)
    m_pr = json.loads((d_pr / "meta.json").read_text())
    assert "add_penicillium_lactate_uptake" in m_pr["patches_applied"]
    assert m_pr["live_fba_verification"]["mu"] > 0.30

    # 7. ALL 14 allowlisted strains compile cleanly with positive FBA growth (incl. S. xylosus)
    al = load_allowlist()
    for sid in al["strains"]:
        d_s = compile_strain(sid, force=False)
        m_s = json.loads((d_s / "meta.json").read_text())
        assert m_s["live_fba_verification"]["mu"] > 0.05, (
            f"Allowlisted strain {sid} failed live FBA verification: {m_s['live_fba_verification']}"
        )

    # 8. Sparse parquet schema + milk_plus trace mineral / blocked sugar sanity
    from alphacheese_py.ingest.gem_compiler import load_milk_media_registry

    milk = load_milk_media_registry()
    assert milk["compounds"]["fe3"]["role"] == "trace_mineral"
    assert milk["compounds"]["fe3"]["default_lb"] == -0.05
    assert milk["compounds"]["gal_bD"]["role"] == "blocked_sugar"
    assert milk["compounds"]["peamn"]["role"] == "blocked_sugar"

    st = pq.read_table(compiled_dir() / "lactococcus_lactis_inf517" / "stoich.parquet")
    assert set(st.column_names) == {"row", "col", "val"}
    assert st.num_rows > 1000


def test_unallowlisted_strain_is_rejected_fail_closed() -> None:
    bad_rec = RecipeSpec(
        id="unsafe_test",
        display_name="Unsafe unallowlisted test",
        expected_family=None,
        geometry=GeometrySpec(),
        cultures=[CultureSpec("escherichia_coli_k12", zone="paste", inoculum_gdw_l=0.05)],
        stages=[StageSpec("test", duration_h=1.0, temp_c=30.0, rh_percent=85.0)],
    )
    with pytest.raises(PermissionError, match="gras_allowlist.toml"):
        run_simulation(bad_rec)
