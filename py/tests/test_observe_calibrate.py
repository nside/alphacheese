"""Tests for M4a: `curdl observe`, `curdl calibrate` (ES-MDA + residual GP), and uncertainty."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from alphacheese_py.calibrate import (
    DEFAULT_CALIBRATION_SPECS,
    CalibrationPosterior,
    fit_residual_gp,
    make_gp_feature_vector,
    predict_with_uncertainty,
    run_esmda_calibration,
)
from alphacheese_py.curdl.cli import main as curdl_main
from alphacheese_py.observe import (
    MeasurementPoint,
    ObservationRecord,
    PairwiseComparison,
    ProtocolContext,
    SensoryEvaluation,
    VatLog,
    bootstrap_open_observations,
    load_observation_store,
    register_observation_file,
)
from alphacheese_py.paths import repo_root
from alphacheese_py.sim.lp_solver import PersistentHighsSolver, load_compiled_gem
from alphacheese_py.sim.ph_buffer import (
    DEFAULT_BUFFER,
    scaled_buffer_params,
    solve_ph_scalar,
)
from alphacheese_py.sim.recipes import recipe_gouda_cheddar


def test_measurement_point_replicates_and_validation() -> None:
    mp = MeasurementPoint.from_replicates(
        metric="ph",
        time_h=24.0,
        zone="rind_0_2mm",
        replicates=[6.82, 6.86, 6.84],
        instrument_sigma=0.02,
        temp_c=20.0,
        instrument_id="hanna_hi99165_fc2423",
        method="spear_direct_2pt_nist",
        cal_verified_utc="2026-12-07T16:00:00Z",
    )
    assert math.isclose(mp.value, 6.84, abs_tol=1e-9)
    assert math.isclose(mp.std or 0.0, 0.02, abs_tol=1e-9)
    assert math.isclose(mp.effective_sigma, math.sqrt(0.02**2 + 0.02**2), abs_tol=1e-9)

    rt = MeasurementPoint.from_dict(mp.to_dict())
    assert rt == mp

    with pytest.raises(ValueError, match="outside physical bounds"):
        MeasurementPoint(
            metric="ph",
            time_h=24.0,
            zone="bulk",
            value=15.0,
            unit="pH",
            instrument_sigma=0.02,
        )
    with pytest.raises(ValueError, match="canonical unit"):
        MeasurementPoint(
            metric="aw",
            time_h=24.0,
            zone="bulk",
            value=0.95,
            unit="%",
            instrument_sigma=0.003,
        )
    with pytest.raises(ValueError, match="requires analyte_id"):
        MeasurementPoint(
            metric="voc_ug_kg",
            time_h=24.0,
            zone="bulk",
            value=10.0,
            unit="ug/kg",
            instrument_sigma=1.0,
        )
    with pytest.raises(ValueError, match="requires species_id"):
        MeasurementPoint(
            metric="biomass_log10_cfu_g",
            time_h=24.0,
            zone="bulk",
            value=8.5,
            unit="log10(CFU/g)",
            instrument_sigma=0.25,
        )


def test_observation_record_roundtrip_with_pdo_atlas_and_sensory(tmp_path: Path) -> None:
    rec = ObservationRecord(
        observation_id="pdo_comte_18mo_001",
        source_type="pdo_atlas",
        dataset_name="bay_area_pdo_atlas",
        provenance="Rainbow Grocery SF wedge, Hanna HI99165 + ISO-17025 lab cert",
        protocol=ProtocolContext(
            cheese_family="swiss",
            commercial_name="Comte AOP 18 Months",
            shape="wheel",
            milk_species="cow",
            init_moisture=0.355,
            init_fat=0.34,
            init_sm_pct=2.8,
        ),
        measurements=(
            MeasurementPoint.from_replicates(
                metric="ph",
                time_h=18 * 30.4375 * 24.0,
                zone="core",
                replicates=[5.62, 5.64, 5.63],
                instrument_sigma=0.02,
                temp_c=20.0,
                instrument_id="hanna_hi99165_fc2423",
                method="spear_direct_2pt_nist",
            ),
            MeasurementPoint(
                metric="aw",
                time_h=18 * 30.4375 * 24.0,
                zone="core",
                value=0.934,
                unit="aw",
                instrument_sigma=0.003,
                temp_c=20.0,
                instrument_id="aqualab_4te_iso17025",
                method="chilled_mirror_20C",
            ),
        ),
        vat_log=VatLog(milk_ph=6.66, rennet_floc_min=14.0, scald_temp_c=54.0),
        sensory=(
            SensoryEvaluation(
                taster_id="panel_01",
                blind=True,
                saltiness=5.5,
                bitterness=1.0,
                umami=8.5,
                sweetness=6.5,
                firmness=8.0,
                overall_liking=9.2,
                critiques=("roasted hazelnut", "tyrosine crunch", "clean sweet finish"),
            ),
        ),
        pairwise_comparisons=(
            PairwiseComparison(
                winner_id="pdo_comte_18mo_001",
                loser_id="pdo_emmental_001",
                taster_id="panel_01",
                blind=True,
                margin=2.0,
                critique="deeper nutty umami and crystalline texture",
            ),
        ),
    )

    in_file = tmp_path / "comte_input.json"
    in_file.write_text(json.dumps(rec.to_dict()), encoding="utf-8")

    store_dir = tmp_path / "obs_store"
    reg, saved = register_observation_file(in_file, store_dir)
    assert saved.exists()
    assert reg.observation_id == "pdo_comte_18mo_001"

    loaded = load_observation_store(store_dir)
    assert len(loaded) == 1
    assert loaded[0] == rec
    idx_tbl = pq.read_table(store_dir / "observations_index.parquet")
    assert idx_tbl.num_rows == 1
    assert idx_tbl["n_sensory"][0].as_py() == 1
    assert idx_tbl["n_pairwise"][0].as_py() == 1


def test_bootstrap_open_observations_populates_mi_cheese_tango_sida(tmp_path: Path) -> None:
    recs = bootstrap_open_observations(tmp_path, ensure_downloads=False)
    ids = {r.observation_id for r in recs}
    assert len(recs) == 14
    assert {
        "mi_cheese_cheddar_All",
        "mi_cheese_cheddar_All-ST",
        "mi_cheese_cheddar_All-LB",
        "mi_cheese_cheddar_All_HP",
        "tango_growth_lactis",
        "tango_growth_plantarum",
        "tango_growth_freudenreichii",
        "tango_community_swiss",
        "sida_gouda",
        "sida_swiss_emmental",
    }.issubset(ids)

    idx_tbl = pq.read_table(tmp_path / "observations_index.parquet")
    assert idx_tbl.num_rows == 14


def test_scaled_buffer_params_preserves_initial_ph_and_scales_slope() -> None:
    ph_base_init = solve_ph_scalar(1.5, 1.5, 0.2, 0.0, 9.0, 20.0, buf=DEFAULT_BUFFER)
    buf_milk = scaled_buffer_params(0.38)
    buf_dense = scaled_buffer_params(1.40)

    ph_milk_init = solve_ph_scalar(1.5, 1.5, 0.2, 0.0, 9.0, 20.0, buf=buf_milk)
    ph_dense_init = solve_ph_scalar(1.5, 1.5, 0.2, 0.0, 9.0, 20.0, buf=buf_dense)
    assert abs(ph_milk_init - ph_base_init) < 1e-3
    assert abs(ph_dense_init - ph_base_init) < 1e-3

    # Same lactate load drops liquid-milk pH more than dense pressed curd
    ph_milk_acid = solve_ph_scalar(140.0, 1.5, 0.2, 0.0, 9.0, 20.0, buf=buf_milk)
    ph_base_acid = solve_ph_scalar(140.0, 1.5, 0.2, 0.0, 9.0, 20.0, buf=DEFAULT_BUFFER)
    ph_dense_acid = solve_ph_scalar(140.0, 1.5, 0.2, 0.0, 9.0, 20.0, buf=buf_dense)
    assert ph_milk_acid < ph_base_acid < ph_dense_acid


def test_l_plantarum_d_lactate_export_counted_in_lactate_flux() -> None:
    gem = load_compiled_gem("lactiplantibacillus_plantarum_tango")
    assert len(gem.extra_lactate_exchanges) >= 1
    solver = PersistentHighsSolver(gem, warm_start=True)
    res = solver.solve({"lactose": 6.0, "o2": 0.05, "nh4": 2.0, "citrate": 1.0}, aa_scale=1.0)
    assert res.feasible is True
    assert res.mu > 0.1
    assert res.fluxes["lactate"] > 15.0


def test_residual_gp_interpolation_extrapolation_and_serialization() -> None:
    rng = np.random.default_rng(7)
    xs = np.array(
        [
            make_gp_feature_vector(
                time_h=24.0 * d, temp_c=10.0, init_moisture=0.37, init_sm_pct=5.0
            )
            for d in [14, 30, 90, 180, 270, 365]
        ],
        dtype=np.float64,
    )
    true_bias = np.array([0.15, 0.14, 0.12, 0.10, 0.08, 0.06], dtype=np.float64)
    obs = true_bias + rng.normal(0.0, 0.01, size=len(true_bias))
    sig = np.full(len(true_bias), 0.02, dtype=np.float64)

    gp = fit_residual_gp(metric="ph", x_raw=xs, residuals=obs, obs_sigma=sig)
    gp_rt = type(gp).from_dict(gp.to_dict())

    q_near = make_gp_feature_vector(
        time_h=24.0 * 90.0, temp_c=10.0, init_moisture=0.37, init_sm_pct=5.0
    )
    q_far = make_gp_feature_vector(
        time_h=24.0 * 2.0, temp_c=35.0, init_moisture=0.80, init_sm_pct=0.2
    )
    m_near, s_near = gp.predict(q_near)
    m_near_rt, s_near_rt = gp_rt.predict(q_near)
    m_far, s_far = gp.predict(q_far)

    assert abs(m_near - m_near_rt) < 1e-5
    assert abs(s_near - s_near_rt) < 1e-5
    assert abs(m_near - 0.12) < 0.08
    assert s_far > s_near
    assert abs(m_far) < abs(m_near)


def test_esmda_calibration_improves_fit_and_propagates_uncertainty(tmp_path: Path) -> None:
    obs_dir = tmp_path / "obs"
    cal_dir = tmp_path / "cal"
    recs = bootstrap_open_observations(obs_dir, ensure_downloads=False)

    # Use fast subset (mi_cheese All + TANGO growth lactis & plantarum) for crisp test speed
    subset = [
        r
        for r in recs
        if r.observation_id
        in ("mi_cheese_cheddar_All", "tango_growth_lactis", "tango_growth_plantarum")
    ]
    posterior, written = run_esmda_calibration(
        subset,
        out_dir=cal_dir,
        n_ensemble=8,
        n_steps=2,
        workers=2,
        seed=42,
    )

    assert written["posterior_json"].exists()
    assert written["calibration_report_md"].exists()

    pr = posterior.fit_diagnostics["prior_predictive"]
    po = posterior.fit_diagnostics["posterior_predictive"]
    assert po["rms_z"] < pr["rms_z"]

    # Reload posterior and verify parameter bounds & non-collapsed ensemble spread
    reloaded = CalibrationPosterior.load(written["posterior_json"])
    assert reloaded.posterior_id == posterior.posterior_id
    assert len(reloaded.ensemble_params) == 8
    for sp in DEFAULT_CALIBRATION_SPECS:
        ps = reloaded.param_summaries[sp.name]
        assert sp.low <= ps["post_p05"] <= ps["post_p50"] <= ps["post_p95"] <= sp.high
        assert ps["post_std"] > 0.0

    # Propagate uncertainty through canonical Gouda/Cheddar recipe
    pred = predict_with_uncertainty(
        recipe_gouda_cheddar(),
        reloaded,
        n_samples=4,
        workers=2,
        score_aroma=True,
    )
    assert pred.n_samples == 4
    assert 0.0 <= pred.p_safe_wilson_lower_95 <= pred.p_safe <= 1.0
    ph24 = pred.metrics["ph_at_24h_max"]
    assert ph24.p05 <= ph24.p50 <= ph24.p95
    assert ph24.total_std >= ph24.std


def test_curdl_cli_observe_calibrate_and_run_posterior(tmp_path: Path) -> None:
    obs_dir = tmp_path / "obs_cli"
    cal_dir = tmp_path / "cal_cli"
    run_dir = tmp_path / "run_cli"

    rc_boot = curdl_main(["observe", "bootstrap", "--no-download", "--out", str(obs_dir)])
    assert rc_boot == 0

    rc_list = curdl_main(["observe", "list", "--store", str(obs_dir)])
    assert rc_list == 0

    # Keep only 2 fast observation files in a separate store to keep CLI e2e snappy
    mini_obs = tmp_path / "mini_obs"
    mini_obs.mkdir()
    for fname in ("mi_cheese_cheddar_All.json", "tango_growth_lactis.json"):
        src_txt = (obs_dir / fname).read_text(encoding="utf-8")
        (mini_obs / fname).write_text(src_txt, encoding="utf-8")

    rc_cal = curdl_main(
        [
            "calibrate",
            "--observations",
            str(mini_obs),
            "--ensemble",
            "6",
            "--steps",
            "2",
            "--workers",
            "2",
            "--seed",
            "7",
            "--out",
            str(cal_dir),
        ]
    )
    assert rc_cal == 0
    post_json = cal_dir / "posterior.json"
    assert post_json.exists()

    classics = repo_root() / "stdlib" / "classics.curdl"
    rc_run = curdl_main(
        [
            "run",
            str(classics),
            "--recipe",
            "gouda-cheddar",
            "--posterior",
            str(post_json),
            "--samples",
            "3",
            "--workers",
            "2",
            "--out",
            str(run_dir),
        ]
    )
    assert rc_run == 0
    pred_json = run_dir / "posterior_prediction.json"
    assert pred_json.exists()
    pred_data = json.loads(pred_json.read_text(encoding="utf-8"))
    assert pred_data["n_samples"] == 3
    assert "ph_at_24h_max" in pred_data["metrics"]
