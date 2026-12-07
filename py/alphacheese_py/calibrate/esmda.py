"""ES-MDA Bayesian System ID + Residual GP pipeline (`curdl calibrate`)."""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from alphacheese_py.calibrate.benchmarks import (
    BenchmarkScenario,
    CalibrationTarget,
    build_benchmark_scenarios,
    evaluate_benchmarks_for_params,
)
from alphacheese_py.calibrate.params import (
    DEFAULT_CALIBRATION_SPECS,
    ParameterSpec,
    u_vector_to_params,
)
from alphacheese_py.calibrate.posterior import (
    POSTERIOR_SCHEMA_VERSION,
    CalibrationPosterior,
)
from alphacheese_py.calibrate.residual_gp import MetricResidualGP, fit_residual_gp
from alphacheese_py.observe.schema import ObservationRecord
from alphacheese_py.sim.kinetics import load_strain_kinetics


def _eval_member_worker(
    task: tuple[np.ndarray, tuple[ParameterSpec, ...], list[BenchmarkScenario]],
) -> np.ndarray:
    u_vec, specs, scenarios = task
    params = u_vector_to_params(u_vec, specs)
    return evaluate_benchmarks_for_params(params, scenarios)


def _evaluate_ensemble(
    u_ens: np.ndarray,
    specs: tuple[ParameterSpec, ...],
    scenarios: list[BenchmarkScenario],
    workers: int,
) -> np.ndarray:
    """Evaluate forward predictions G(u_j) for all J ensemble members -> shape (J, M)."""
    j_size = u_ens.shape[0]
    if workers <= 1:
        base_kin = load_strain_kinetics()
        rows = [
            evaluate_benchmarks_for_params(
                u_vector_to_params(u_ens[j], specs),
                scenarios,
                base_kinetics=base_kin,
            )
            for j in range(j_size)
        ]
        return np.vstack(rows)

    tasks = [(u_ens[j], specs, scenarios) for j in range(j_size)]
    with ProcessPoolExecutor(max_workers=min(int(workers), j_size)) as pool:
        rows = list(pool.map(_eval_member_worker, tasks))
    return np.vstack(rows)


def _esmda_kalman_update(
    u_ens: np.ndarray,
    g_ens: np.ndarray,
    y_obs: np.ndarray,
    sigma_obs: np.ndarray,
    alpha: float,
    rng: np.random.Generator,
    u_step_clip: float = 2.0,
) -> np.ndarray:
    """One stochastic ES-MDA Kalman update step in whitened observation coordinates."""
    j_size = u_ens.shape[0]
    # Whiten residuals by observation standard deviation for numerical stability across scales
    inv_sig = 1.0 / np.maximum(sigma_obs, 1e-6)
    gw = g_ens * inv_sig[None, :]
    yw = y_obs * inv_sig

    u_mean = np.mean(u_ens, axis=0, keepdims=True)
    g_mean = np.mean(gw, axis=0, keepdims=True)
    du = u_ens - u_mean  # (J, P)
    dg = gw - g_mean  # (J, M)

    # Low-rank SVD formulation of K = C_ug (C_gg + alpha * I)^-1 avoids M x M inversion
    scale = 1.0 / math.sqrt(max(j_size - 1, 1))
    a_mat = dg.T * scale  # (M, J)
    b_mat = du.T * scale  # (P, J)

    # Perturbed observations in whitened space: y_tilde_j = yw + sqrt(alpha) * eps_j
    eps = rng.standard_normal(size=(j_size, yw.shape[0]))
    innov = (yw[None, :] + math.sqrt(alpha) * eps) - gw  # (J, M)

    # Woodbury identity: (A A^T + alpha I)^-1 r = (1/alpha) [r - A (alpha I_J + A^T A)^-1 A^T r]
    # Equivalent exact solve in J x J ensemble subspace (fast & well-conditioned!)
    gram = a_mat.T @ a_mat + alpha * np.eye(j_size, dtype=np.float64)  # (J, J)
    # rhs: A^T innov^T -> shape (J, J)
    at_innov = a_mat.T @ innov.T  # (J, J)
    w_sol = np.linalg.solve(gram, at_innov)  # (J, J)
    # du_update = B (A^T (A A^T + alpha I)^-1 innov^T) = B * w_sol -> shape (P, J)
    # Wait: check algebra!
    # A^T (A A^T + alpha I)^-1 = (A^T A + alpha I)^-1 A^T  (exact push-through identity!)
    # Therefore: C_ug (C_gg + alpha I)^-1 innov^T = B A^T (A A^T + alpha I)^-1 innov^T
    #          = B (A^T A + alpha I)^-1 (A^T innov^T) = B @ w_sol !
    delta_u = (b_mat @ w_sol).T  # (J, P)
    delta_u = np.clip(delta_u, -u_step_clip, u_step_clip)
    return np.clip(u_ens + delta_u, -8.0, 8.0)


def _compute_fit_metrics(
    targets: list[CalibrationTarget],
    g_ens: np.ndarray,
) -> dict[str, Any]:
    """Compute standardized RMS z-score, per-metric RMSE, and 90% CI empirical coverage."""
    y_obs = np.array([t.y_obs for t in targets], dtype=np.float64)
    sig = np.array([t.sigma_eff for t in targets], dtype=np.float64)

    pred_mean = np.mean(g_ens, axis=0)
    pred_std = np.std(g_ens, axis=0, ddof=1) if g_ens.shape[0] > 1 else np.zeros_like(pred_mean)
    pred_p05 = np.percentile(g_ens, 5, axis=0)
    pred_p95 = np.percentile(g_ens, 95, axis=0)

    z = (pred_mean - y_obs) / np.maximum(sig, 1e-6)
    rms_z = float(np.sqrt(np.mean(z * z)))
    mean_abs_z = float(np.mean(np.abs(z)))

    # Predictive interval including observation sigma: [mean - 1.645*tot_sd, mean + 1.645*tot_sd]
    tot_sd = np.sqrt(pred_std**2 + sig**2)
    covered_90 = np.abs(y_obs - pred_mean) <= 1.645 * tot_sd
    cov_90 = float(np.mean(covered_90))

    by_metric: dict[str, list[int]] = defaultdict(list)
    for idx, t in enumerate(targets):
        by_metric[t.metric].append(idx)

    per_metric: dict[str, dict[str, float | int]] = {}
    for m_name, idxs in sorted(by_metric.items()):
        err = pred_mean[idxs] - y_obs[idxs]
        zm = z[idxs]
        per_metric[m_name] = {
            "n": len(idxs),
            "rmse": round(float(np.sqrt(np.mean(err * err))), 5),
            "mae": round(float(np.mean(np.abs(err))), 5),
            "bias": round(float(np.mean(err)), 5),
            "rms_z": round(float(np.sqrt(np.mean(zm * zm))), 4),
            "mean_ensemble_std": round(float(np.mean(pred_std[idxs])), 5),
            "mean_p95_minus_p05": round(float(np.mean(pred_p95[idxs] - pred_p05[idxs])), 5),
        }

    return {
        "n_targets": len(targets),
        "rms_z": round(rms_z, 4),
        "mean_abs_z": round(mean_abs_z, 4),
        "predictive_90pct_coverage": round(cov_90, 4),
        "per_metric": per_metric,
    }


def _render_calibration_report(posterior: CalibrationPosterior) -> str:
    diag = posterior.fit_diagnostics
    prior_m = diag["prior_predictive"]
    post_m = diag["posterior_predictive"]

    cov_delta = (post_m["predictive_90pct_coverage"] - prior_m["predictive_90pct_coverage"]) * 100.0
    lines: list[str] = [
        f"# AlphaCheese Bayesian Calibration Report (`{posterior.posterior_id}`)",
        "",
        f"- **Created (UTC):** `{posterior.created_utc}`",
        f"- **Method:** ES-MDA (`J = {posterior.n_ensemble}` ensemble members x "
        f"`{posterior.n_assimilation_steps}` assimilation steps, seed `{posterior.seed}`) + "
        "heteroscedastic Matérn-5/2 residual GP",
        f"- **Observations Assimilated ({len(posterior.observation_ids)} records, "
        f"`{posterior.n_targets}` targets):** "
        + ", ".join(f"`{oid}`" for oid in posterior.observation_ids),
        f"- **Wall Time:** `{diag.get('wall_time_s', 0.0):.2f} s`",
        "",
        "## 1. Overall Fit Improvement (Prior vs. Posterior Predictive)",
        "",
        "| Metric | Prior Predictive | Posterior Predictive | Change |",
        "| :--- | ---: | ---: | ---: |",
        f"| **Standardized RMS z-score** | `{prior_m['rms_z']:.3f}` | `{post_m['rms_z']:.3f}` | "
        f"`{post_m['rms_z'] - prior_m['rms_z']:+.3f}` |",
        f"| **Mean \\|z\\|** | `{prior_m['mean_abs_z']:.3f}` | `{post_m['mean_abs_z']:.3f}` | "
        f"`{post_m['mean_abs_z'] - prior_m['mean_abs_z']:+.3f}` |",
        f"| **90% Predictive Coverage** | `{prior_m['predictive_90pct_coverage']*100:.1f}%` | "
        f"`{post_m['predictive_90pct_coverage']*100:.1f}%` | `{cov_delta:+.1f}%` |",
        "",
        "## 2. Per-Metric RMSE & Residual GP Diagnostics",
        "",
        "| Metric | N | Prior RMSE | Posterior RMSE | Posterior Bias "
        "| GP Amplitude | GP Lengthscale |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m_name, pm in sorted(post_m["per_metric"].items()):
        pr = prior_m["per_metric"][m_name]
        gp = posterior.residual_gps.get(m_name)
        gp_amp = f"`{gp.amplitude:.4g}`" if gp is not None else "—"
        gp_ls = f"`{gp.lengthscale:.2f}`" if gp is not None else "—"
        lines.append(
            f"| `{m_name}` | {pm['n']} | `{pr['rmse']:.4g}` | `{pm['rmse']:.4g}` | "
            f"`{pm['bias']:+.4g}` | {gp_amp} | {gp_ls} |"
        )

    lines.extend(
        [
            "",
            "## 3. Parameter Prior vs. Posterior Credible Intervals",
            "",
            "| Parameter | Unit | Prior Default | Posterior Mean "
            "| Posterior 90% CI | Prior->Post SD Ratio |",
            "| :--- | :--- | ---: | ---: | :---: | ---: |",
        ]
    )
    for sp in posterior.param_specs:
        ps = posterior.param_summaries[sp.name]
        sd_ratio = ps["post_std"] / max(ps["prior_std"], 1e-12)
        lines.append(
            f"| `{sp.name}` | `{sp.unit}` | `{sp.default:.4g}` | `{ps['post_mean']:.4g}` | "
            f"`[{ps['post_p05']:.4g}, {ps['post_p95']:.4g}]` | `{sd_ratio:.2f}x` |"
        )

    lines.append("")
    return "\n".join(lines)


def run_esmda_calibration(
    records: list[ObservationRecord],
    *,
    out_dir: Path | None = None,
    n_ensemble: int = 24,
    n_steps: int = 4,
    workers: int = 1,
    seed: int = 42,
    specs: tuple[ParameterSpec, ...] = DEFAULT_CALIBRATION_SPECS,
) -> tuple[CalibrationPosterior, dict[str, Path]]:
    """Run ES-MDA Bayesian System ID + Matérn-5/2 residual GP against `records`."""
    t0 = time.perf_counter()
    if n_ensemble < 4:
        raise ValueError(f"n_ensemble must be >= 4, got {n_ensemble}")
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}")

    scenarios = build_benchmark_scenarios(records)
    if not scenarios:
        raise ValueError(
            "No calibratable benchmark scenarios matched the provided observation store."
        )

    targets: list[CalibrationTarget] = [t for sc in scenarios for t in sc.targets]
    y_obs = np.array([t.y_obs for t in targets], dtype=np.float64)
    sig_obs = np.array([t.sigma_eff for t in targets], dtype=np.float64)

    rng = np.random.default_rng(int(seed))
    u_prior_mean = np.array([sp.prior_u_mean for sp in specs], dtype=np.float64)
    u_prior_std = np.array([sp.prior_u_std for sp in specs], dtype=np.float64)

    # Sample prior ensemble in unconstrained logit space (member 0 = prior mean for stability)
    u_prior = rng.normal(
        loc=u_prior_mean[None, :],
        scale=u_prior_std[None, :],
        size=(n_ensemble, len(specs)),
    )
    u_prior[0] = u_prior_mean.copy()
    u_prior = np.clip(u_prior, -7.0, 7.0)

    # Evaluate prior predictive ensemble
    g_prior = _evaluate_ensemble(u_prior, specs, scenarios, workers=workers)
    prior_metrics = _compute_fit_metrics(targets, g_prior)

    # ES-MDA assimilation loop: sum(1 / alpha_k) == 1.0 (exact Bayes for linear-Gaussian)
    alpha = float(n_steps)
    u_cur = u_prior.copy()
    g_cur = g_prior
    step_history: list[dict[str, float | int]] = [
        {"step": 0, "rms_z": prior_metrics["rms_z"], "mean_abs_z": prior_metrics["mean_abs_z"]}
    ]

    for step in range(1, n_steps + 1):
        u_cur = _esmda_kalman_update(
            u_ens=u_cur,
            g_ens=g_cur,
            y_obs=y_obs,
            sigma_obs=sig_obs,
            alpha=alpha,
            rng=rng,
        )
        g_cur = _evaluate_ensemble(u_cur, specs, scenarios, workers=workers)
        m_step = _compute_fit_metrics(targets, g_cur)
        step_history.append(
            {"step": step, "rms_z": m_step["rms_z"], "mean_abs_z": m_step["mean_abs_z"]}
        )

    post_metrics = _compute_fit_metrics(targets, g_cur)

    # Summarize prior & posterior parameter distributions in physical units
    prior_phys = np.array(
        [
            [sp.from_u(float(u_prior[j, i])) for i, sp in enumerate(specs)]
            for j in range(n_ensemble)
        ],
        dtype=np.float64,
    )
    post_phys = np.array(
        [[sp.from_u(float(u_cur[j, i])) for i, sp in enumerate(specs)] for j in range(n_ensemble)],
        dtype=np.float64,
    )

    param_summaries: dict[str, dict[str, float]] = {}
    for i, sp in enumerate(specs):
        pr_col = prior_phys[:, i]
        po_col = post_phys[:, i]
        param_summaries[sp.name] = {
            "default": round(sp.default, 6),
            "prior_mean": round(float(np.mean(pr_col)), 6),
            "prior_std": round(float(np.std(pr_col, ddof=1)), 6),
            "post_mean": round(float(np.mean(po_col)), 6),
            "post_std": round(float(np.std(po_col, ddof=1)), 6),
            "post_p05": round(float(np.percentile(po_col, 5)), 6),
            "post_p50": round(float(np.percentile(po_col, 50)), 6),
            "post_p95": round(float(np.percentile(po_col, 95)), 6),
        }

    ensemble_params = tuple(u_vector_to_params(u_cur[j], specs) for j in range(n_ensemble))

    # Fit per-metric heteroscedastic Matérn-5/2 residual GP to posterior-mean residuals
    post_pred_mean = np.mean(g_cur, axis=0)
    residuals_all = y_obs - post_pred_mean
    metric_buckets: dict[str, list[int]] = defaultdict(list)
    for idx, t in enumerate(targets):
        metric_buckets[t.metric].append(idx)

    residual_gps: dict[str, MetricResidualGP] = {}
    for m_name, idxs in sorted(metric_buckets.items()):
        x_m = np.array([targets[i].gp_features for i in idxs], dtype=np.float64)
        r_m = residuals_all[idxs]
        s_m = sig_obs[idxs]
        residual_gps[m_name] = fit_residual_gp(
            metric=m_name,
            x_raw=x_m,
            residuals=r_m,
            obs_sigma=s_m,
        )

    obs_ids = tuple(sorted({sc.observation_id for sc in scenarios}))
    wall_s = time.perf_counter() - t0
    id_hash = hashlib.sha256(
        json.dumps(
            {
                "obs_ids": obs_ids,
                "seed": seed,
                "n_ensemble": n_ensemble,
                "n_steps": n_steps,
                "post_rms_z": post_metrics["rms_z"],
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:12]

    posterior = CalibrationPosterior(
        schema_version=POSTERIOR_SCHEMA_VERSION,
        posterior_id=f"esmda_{id_hash}",
        created_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        seed=int(seed),
        n_ensemble=int(n_ensemble),
        n_assimilation_steps=int(n_steps),
        observation_ids=obs_ids,
        n_targets=len(targets),
        param_specs=specs,
        ensemble_params=ensemble_params,
        param_summaries=param_summaries,
        fit_diagnostics={
            "wall_time_s": round(wall_s, 3),
            "step_history": step_history,
            "prior_predictive": prior_metrics,
            "posterior_predictive": post_metrics,
        },
        residual_gps=residual_gps,
    )

    written: dict[str, Path] = {}
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        post_path = posterior.save(out_dir / "posterior.json")
        report_path = out_dir / "calibration_report.md"
        report_path.write_text(_render_calibration_report(posterior), encoding="utf-8")
        written["posterior_json"] = post_path
        written["calibration_report_md"] = report_path

    return posterior, written
