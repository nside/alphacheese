"""1D stretched finite-volume grid and conservative Crank-Nicolson diffusion solver."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded


@dataclass(frozen=True)
class StretchedGrid1D:
    """Non-uniform 1D finite-volume grid from rind surface (z=0) to paste core (z=L)."""

    dz_m: np.ndarray  # shell thicknesses [m], shape (Nz,)
    z_centers_m: np.ndarray  # cell-center depths from surface [m], shape (Nz,)
    z_edges_m: np.ndarray  # cell face depths [m], shape (Nz + 1,)
    length_m: float  # total half-thickness L [m]

    @property
    def n_shells(self) -> int:
        return int(self.dz_m.shape[0])

    @property
    def dz_mm(self) -> np.ndarray:
        return self.dz_m * 1e3

    @property
    def z_mm(self) -> np.ndarray:
        return self.z_centers_m * 1e3

    @property
    def volume_weights(self) -> np.ndarray:
        """Normalized volume weights (planar 1D slab: dz_i / L) summing to 1.0."""
        return self.dz_m / self.length_m


def make_stretched_grid(
    half_thickness_mm: float = 20.0,
    n_shells: int = 10,
    surface_dz_mm: float = 0.25,
) -> StretchedGrid1D:
    """Create a geometrically stretched 1D grid with fine surface resolution.

    Solves sum_{i=0}^{N-1} surface_dz * r^i = half_thickness via bisection so the
    surface shell is exactly `surface_dz_mm` (~0.25 mm) and total depth is exact.
    """
    if n_shells < 2:
        raise ValueError("n_shells must be >= 2")
    if surface_dz_mm <= 0.0 or surface_dz_mm * n_shells >= half_thickness_mm:
        # Fallback to uniform grid if surface_dz_mm is already >= L / N
        dz_mm = np.full(n_shells, half_thickness_mm / n_shells, dtype=np.float64)
    else:
        lo, hi = 1.0 + 1e-9, 10.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            total = surface_dz_mm * (mid**n_shells - 1.0) / (mid - 1.0)
            if total < half_thickness_mm:
                lo = mid
            else:
                hi = mid
        r = 0.5 * (lo + hi)
        dz_mm = surface_dz_mm * (r ** np.arange(n_shells, dtype=np.float64))
        dz_mm *= half_thickness_mm / float(dz_mm.sum())

    dz_m = dz_mm * 1e-3
    edges = np.concatenate(([0.0], np.cumsum(dz_m)))
    centers = 0.5 * (edges[:-1] + edges[1:])
    return StretchedGrid1D(
        dz_m=dz_m,
        z_centers_m=centers,
        z_edges_m=edges,
        length_m=float(edges[-1]),
    )


def diffusivity_at_temp(d_eff_20c: float, temp_c: float) -> float:
    """Stokes-Einstein temperature scaling of aqueous/curd diffusivity from 20 C."""

    # Water viscosity approximation mu(T) [Pa*s] via Vogel equation
    def _mu(tc: float) -> float:
        tk = tc + 273.15
        return 2.414e-5 * (10.0 ** (247.8 / max(tk - 140.0, 50.0)))

    return float(d_eff_20c * ((temp_c + 273.15) / 293.15) * (_mu(20.0) / _mu(temp_c)))


def crank_nicolson_step(
    c: np.ndarray,
    grid: StretchedGrid1D,
    d_eff_m2_s: float,
    dt_s: float,
    surface_k_m_s: float = 0.0,
    surface_c_eq: float = 0.0,
    linear_sink_s: np.ndarray | None = None,
    source_rate_s: np.ndarray | None = None,
) -> np.ndarray:
    """Conservative 1D finite-volume Crank-Nicolson diffusion step (supports 1D or 2D (Nz, K)).

    Boundary conditions:
      - Core (i = N-1): Neumann zero-flux symmetry plane
      - Surface (i = 0): Robin mass transfer J_in = k * (c_eq - c_0)
        (reduces to zero-flux Neumann when surface_k_m_s == 0)
    Optional implicit reaction terms (for coupled gas/sink solutes like O2):
      - `linear_sink_s` [1/s], shape (Nz,): implicit diagonal sink (-linear_sink_s * C)
      - `source_rate_s` [conc/s], shape (Nz,): explicit volumetric source (+source_rate_s)
    """
    n = grid.n_shells
    has_rxn = linear_sink_s is not None or source_rate_s is not None
    if dt_s <= 0.0 or (d_eff_m2_s <= 0.0 and surface_k_m_s <= 0.0 and not has_rxn):
        return c.copy()

    dz = grid.dz_m
    # Face conductances G_{i+1/2} = D / (0.5*(dz_i + dz_{i+1})) [m/s]
    dist = 0.5 * (dz[:-1] + dz[1:])
    g_face = d_eff_m2_s / dist  # length n-1

    # Interior finite-volume diffusion operator L_int (strictly mass-conservative):
    # (L_int C)_i = (g_{i-1/2} C_{i-1} - (g_{i-1/2} + g_{i+1/2}) C_i + g_{i+1/2} C_{i+1}) / dz_i
    lower = np.zeros(n, dtype=np.float64)
    diag = np.zeros(n, dtype=np.float64)
    upper = np.zeros(n, dtype=np.float64)

    lower[1:] = g_face / dz[1:]
    upper[:-1] = g_face / dz[:-1]
    diag[:-1] -= g_face / dz[:-1]
    diag[1:] -= g_face / dz[1:]

    # Use Crank-Nicolson (theta=0.5) when interior Fourier number is moderate, and smoothly
    # switch to L-stable Backward Euler (theta=1.0) on stiff steps to guarantee zero oscillation.
    max_fourier = float(np.max(np.abs(diag))) * dt_s
    theta = 0.5 if max_fourier <= 2.0 else 1.0

    # Robin surface mass-transfer BC is always integrated implicitly (Backward Euler) so stiff
    # gas/brine equilibration (k * dt / dz_0 >> 1) approaches c_eq monotonically without overshoot.
    robin_rate = (surface_k_m_s / dz[0]) if surface_k_m_s > 0.0 else 0.0

    is_2d = c.ndim == 2
    rhs = c.copy()
    if theta < 1.0:
        exp_dt = (1.0 - theta) * dt_s
        if is_2d:
            rhs += exp_dt * (diag[:, None] * c)
            rhs[1:, :] += exp_dt * lower[1:, None] * c[:-1, :]
            rhs[:-1, :] += exp_dt * upper[:-1, None] * c[1:, :]
        else:
            rhs += exp_dt * (diag * c)
            rhs[1:] += exp_dt * lower[1:] * c[:-1]
            rhs[:-1] += exp_dt * upper[:-1] * c[1:]
    if robin_rate > 0.0:
        if is_2d:
            rhs[0, :] += dt_s * robin_rate * surface_c_eq
        else:
            rhs[0] += dt_s * robin_rate * surface_c_eq
    if source_rate_s is not None:
        rhs += dt_s * source_rate_s

    # LHS banded matrix (I - theta * dt * L_int + dt * (robin_rate * e_0 e_0^T + diag(sink)))
    imp_dt = theta * dt_s
    ab = np.zeros((3, n), dtype=np.float64)
    ab[0, 1:] = -imp_dt * upper[:-1]  # superdiagonal
    ab[1, :] = 1.0 - imp_dt * diag  # main diagonal
    ab[1, 0] += dt_s * robin_rate  # implicit Robin surface term
    if linear_sink_s is not None:
        ab[1, :] += dt_s * linear_sink_s
    ab[2, :-1] = -imp_dt * lower[1:]  # subdiagonal

    c_new = solve_banded((1, 1), ab, rhs, overwrite_ab=True, overwrite_b=True, check_finite=False)
    return np.maximum(c_new, 0.0)
