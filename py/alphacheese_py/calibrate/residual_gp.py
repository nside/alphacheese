"""Heteroscedastic Matérn-5/2 sim-to-real residual Gaussian Process (pure numpy/scipy)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

# Normalized context feature order: [log1p(time_days), temp_c, init_moisture, init_sm_pct]
GP_FEATURE_NAMES: tuple[str, ...] = (
    "log1p_time_days",
    "temp_c",
    "init_moisture",
    "init_sm_pct",
)


def make_gp_feature_vector(
    *,
    time_h: float,
    temp_c: float,
    init_moisture: float,
    init_sm_pct: float,
) -> np.ndarray:
    """Build standardized 4D physical context feature vector for residual GP lookup."""
    return np.array(
        [
            math.log1p(max(0.0, float(time_h)) / 24.0),
            float(temp_c),
            float(init_moisture),
            float(init_sm_pct),
        ],
        dtype=np.float64,
    )


def _matern52_kernel(
    x1: np.ndarray,
    x2: np.ndarray,
    *,
    amplitude: float,
    lengthscale: float,
) -> np.ndarray:
    """Isotropic Matérn-5/2 covariance matrix K(x1, x2) on standardized coordinates."""
    ls = max(float(lengthscale), 1e-4)
    diff = (x1[:, None, :] - x2[None, :, :]) / ls
    sq_dist = np.sum(diff * diff, axis=-1)
    r = np.sqrt(np.maximum(sq_dist, 0.0))
    s5 = math.sqrt(5.0) * r
    return (float(amplitude) ** 2) * (1.0 + s5 + (5.0 / 3.0) * sq_dist) * np.exp(-s5)


@dataclass(frozen=True)
class MetricResidualGP:
    """Trained Matérn-5/2 residual GP for a single observed metric."""

    metric: str
    x_mean: tuple[float, ...]
    x_std: tuple[float, ...]
    x_train_std: tuple[tuple[float, ...], ...]
    y_train: tuple[float, ...]
    noise_var: tuple[float, ...]
    amplitude: float
    lengthscale: float
    nugget_std: float
    train_rmse: float

    def predict(self, x_raw: np.ndarray) -> tuple[float, float]:
        """Predict `(residual_mean, residual_std)` at a single 4D raw feature vector."""
        x_arr = np.asarray(x_raw, dtype=np.float64).reshape(1, -1)
        xm = np.asarray(self.x_mean, dtype=np.float64)
        xs = np.asarray(self.x_std, dtype=np.float64)
        x_q = (x_arr - xm) / xs

        x_tr = np.asarray(self.x_train_std, dtype=np.float64)
        y_tr = np.asarray(self.y_train, dtype=np.float64)
        nv = np.asarray(self.noise_var, dtype=np.float64)

        if x_tr.shape[0] == 0:
            return 0.0, float(math.sqrt(self.amplitude**2 + self.nugget_std**2))

        k_xx = _matern52_kernel(
            x_tr, x_tr, amplitude=self.amplitude, lengthscale=self.lengthscale
        )
        k_xx[np.diag_indices_from(k_xx)] += nv + self.nugget_std**2 + 1e-8
        c_fac = cho_factor(k_xx, lower=True)
        alpha = cho_solve(c_fac, y_tr)

        k_xq = _matern52_kernel(
            x_tr, x_q, amplitude=self.amplitude, lengthscale=self.lengthscale
        )
        mean_val = float((k_xq.T @ alpha)[0])
        v = cho_solve(c_fac, k_xq)
        prior_var = float(self.amplitude**2 + self.nugget_std**2)
        post_var = max(1e-10, prior_var - float((k_xq.T @ v)[0, 0]))
        return mean_val, float(math.sqrt(post_var))

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "x_mean": [round(v, 6) for v in self.x_mean],
            "x_std": [round(v, 6) for v in self.x_std],
            "x_train_std": [[round(c, 6) for c in row] for row in self.x_train_std],
            "y_train": [round(v, 6) for v in self.y_train],
            "noise_var": [round(v, 8) for v in self.noise_var],
            "amplitude": round(self.amplitude, 6),
            "lengthscale": round(self.lengthscale, 6),
            "nugget_std": round(self.nugget_std, 6),
            "train_rmse": round(self.train_rmse, 6),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> MetricResidualGP:
        return cls(
            metric=str(raw["metric"]),
            x_mean=tuple(float(v) for v in raw["x_mean"]),
            x_std=tuple(float(v) for v in raw["x_std"]),
            x_train_std=tuple(tuple(float(c) for c in row) for row in raw["x_train_std"]),
            y_train=tuple(float(v) for v in raw["y_train"]),
            noise_var=tuple(float(v) for v in raw["noise_var"]),
            amplitude=float(raw["amplitude"]),
            lengthscale=float(raw["lengthscale"]),
            nugget_std=float(raw["nugget_std"]),
            train_rmse=float(raw["train_rmse"]),
        )


def fit_residual_gp(
    *,
    metric: str,
    x_raw: np.ndarray,
    residuals: np.ndarray,
    obs_sigma: np.ndarray,
) -> MetricResidualGP:
    """Fit a heteroscedastic Matérn-5/2 GP to mechanistic residuals via LML optimization."""
    x = np.asarray(x_raw, dtype=np.float64)
    y = np.asarray(residuals, dtype=np.float64)
    sig = np.maximum(np.asarray(obs_sigma, dtype=np.float64), 1e-4)
    nv = sig * sig
    n = len(y)

    if n == 0:
        raise ValueError(f"Cannot fit residual GP for metric '{metric}' with 0 points")

    xm = np.mean(x, axis=0)
    xs = np.std(x, axis=0)
    xs = np.where(xs < 1e-3, 1.0, xs)
    x_std = (x - xm) / xs

    y_scale = max(float(np.sqrt(np.mean(y * y))), float(np.median(sig)), 1e-3)

    if n < 3:
        amp = y_scale
        ls = 1.5
        nug = 0.25 * y_scale
    else:
        def neg_lml(log_hp: np.ndarray) -> float:
            amp_c = math.exp(float(log_hp[0]))
            ls_c = math.exp(float(log_hp[1]))
            nug_c = math.exp(float(log_hp[2]))
            k_mat = _matern52_kernel(x_std, x_std, amplitude=amp_c, lengthscale=ls_c)
            k_mat[np.diag_indices_from(k_mat)] += nv + nug_c * nug_c + 1e-8
            try:
                c_fac = cho_factor(k_mat, lower=True)
            except np.linalg.LinAlgError:
                return 1e12
            alpha = cho_solve(c_fac, y)
            log_det = 2.0 * float(np.sum(np.log(np.diag(c_fac[0]))))
            quad = float(y @ alpha)
            # Mild hyperprior keeping lengthscale & nugget well-behaved on sparse data
            reg = (
                0.25 * (float(log_hp[1]) - math.log(1.5)) ** 2
                + 0.15 * (float(log_hp[0]) - math.log(y_scale)) ** 2
            )
            return 0.5 * (quad + log_det + n * math.log(2.0 * math.pi)) + reg

        init_hp = np.array([math.log(y_scale), math.log(1.5), math.log(0.2 * y_scale)])
        bounds = [
            (math.log(max(y_scale * 0.05, 1e-5)), math.log(max(y_scale * 5.0, 1e-2))),
            (math.log(0.35), math.log(10.0)),
            (math.log(max(y_scale * 0.01, 1e-5)), math.log(max(y_scale * 2.0, 1e-2))),
        ]
        res = minimize(neg_lml, init_hp, method="L-BFGS-B", bounds=bounds)
        amp = math.exp(float(res.x[0]))
        ls = math.exp(float(res.x[1]))
        nug = math.exp(float(res.x[2]))

    gp = MetricResidualGP(
        metric=metric,
        x_mean=tuple(float(v) for v in xm),
        x_std=tuple(float(v) for v in xs),
        x_train_std=tuple(tuple(float(c) for c in row) for row in x_std),
        y_train=tuple(float(v) for v in y),
        noise_var=tuple(float(v) for v in nv),
        amplitude=float(amp),
        lengthscale=float(ls),
        nugget_std=float(nug),
        train_rmse=float(np.sqrt(np.mean(y * y))),
    )
    return gp
