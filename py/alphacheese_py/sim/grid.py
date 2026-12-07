"""1D stretched finite-volume grid (multi-shape exact S/V) and Crank-Nicolson diffusion solver."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded

SUPPORTED_SHAPES: tuple[str, ...] = (
    "plug_1d",
    "wheel",
    "log",
    "sphere",
    "brick",
    "pyramid",
)

# Approximate curd density [g / cm^3] used for pilot-batch mass estimates
CURD_DENSITY_G_CM3 = 1.05


@dataclass(frozen=True)
class StretchedGrid1D:
    """Non-uniform 1D finite-volume grid from rind surface (z=0) to paste core (z=L).

    Each shell i spans depth [z_edges_m[i], z_edges_m[i+1]] inward from the exposed rind.
    For 3D shapes (`wheel`, `log`, `sphere`, `brick`, `pyramid`), `face_areas_m2` and
    `shell_volumes_m3` hold exact parallel-inset surface areas A(z) and shell volumes
    V_i = V_rem(z_i) - V_rem(z_{i+1}), preserving exact S/V ratio and machine-precision
    mass conservation across Crank-Nicolson diffusion with zero extra solver cost.
    """

    dz_m: np.ndarray  # shell thicknesses [m], shape (Nz,)
    z_centers_m: np.ndarray  # cell-center depths from surface [m], shape (Nz,)
    z_edges_m: np.ndarray  # cell face depths [m], shape (Nz + 1,)
    length_m: float  # max depth from surface to core L [m]
    shape: str = "plug_1d"
    shell_volumes_m3: np.ndarray | None = None  # shape (Nz,) [m^3] (unit-area [m] for plug_1d)
    face_areas_m2: np.ndarray | None = None  # shape (Nz + 1,) [m^2] (1.0 for plug_1d)

    def __post_init__(self) -> None:
        if self.shell_volumes_m3 is None:
            object.__setattr__(self, "shell_volumes_m3", self.dz_m.copy())
        if self.face_areas_m2 is None:
            object.__setattr__(
                self, "face_areas_m2", np.ones(self.z_edges_m.shape[0], dtype=np.float64)
            )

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
    def volumes_m3(self) -> np.ndarray:
        assert self.shell_volumes_m3 is not None
        return self.shell_volumes_m3

    @property
    def areas_m2(self) -> np.ndarray:
        assert self.face_areas_m2 is not None
        return self.face_areas_m2

    @property
    def volume_weights(self) -> np.ndarray:
        """Normalized shell volume weights summing to 1.0."""
        vols = self.volumes_m3
        return vols / float(vols.sum())

    @property
    def total_volume_m3(self) -> float:
        return float(self.volumes_m3.sum())

    @property
    def surface_area_m2(self) -> float:
        return float(self.areas_m2[0])

    @property
    def sv_ratio_per_m(self) -> float:
        """Exact exposed rind surface-area-to-volume ratio S/V [1/m]."""
        return self.surface_area_m2 / self.total_volume_m3

    @property
    def total_volume_cm3(self) -> float | None:
        """Exact 3D volume [cm^3] for closed shapes, or None for unbounded planar `plug_1d`."""
        if self.shape == "plug_1d":
            return None
        return self.total_volume_m3 * 1e6

    @property
    def surface_area_cm2(self) -> float | None:
        """Exact 3D surface area [cm^2] for closed shapes, or None for unbounded `plug_1d`."""
        if self.shape == "plug_1d":
            return None
        return self.surface_area_m2 * 1e4

    @property
    def est_mass_g(self) -> float | None:
        """Estimated curd mass [g] assuming ~1.05 g/cm^3 curd density (None for `plug_1d`)."""
        vol_cm3 = self.total_volume_cm3
        return None if vol_cm3 is None else vol_cm3 * CURD_DENSITY_G_CM3


def compute_max_depth_mm(
    shape: str,
    *,
    half_thickness_mm: float | None = None,
    diameter_mm: float | None = None,
    height_mm: float | None = None,
    length_mm: float | None = None,
    width_mm: float | None = None,
    base_mm: float | None = None,
    top_mm: float = 0.0,
) -> float:
    """Compute exact maximum inward depth L [mm] from rind surface to core for `shape`."""
    if shape == "plug_1d":
        if half_thickness_mm is None or half_thickness_mm <= 0.0:
            raise ValueError("plug_1d requires half_thickness_mm > 0")
        return float(half_thickness_mm)

    if shape == "sphere":
        if diameter_mm is None or diameter_mm <= 0.0:
            raise ValueError("sphere requires diameter_mm > 0")
        return 0.5 * float(diameter_mm)

    if shape == "wheel":
        if diameter_mm is None or diameter_mm <= 0.0 or height_mm is None or height_mm <= 0.0:
            raise ValueError("wheel requires diameter_mm > 0 and height_mm > 0")
        return min(0.5 * float(diameter_mm), 0.5 * float(height_mm))

    if shape == "log":
        if diameter_mm is None or diameter_mm <= 0.0 or length_mm is None or length_mm <= 0.0:
            raise ValueError("log requires diameter_mm > 0 and length_mm > 0")
        return min(0.5 * float(diameter_mm), 0.5 * float(length_mm))

    if shape == "brick":
        if (
            length_mm is None
            or length_mm <= 0.0
            or width_mm is None
            or width_mm <= 0.0
            or height_mm is None
            or height_mm <= 0.0
        ):
            raise ValueError("brick requires length_mm > 0, width_mm > 0, and height_mm > 0")
        return 0.5 * min(float(length_mm), float(width_mm), float(height_mm))

    if shape == "pyramid":
        if base_mm is None or base_mm <= 0.0 or height_mm is None or height_mm <= 0.0:
            raise ValueError("pyramid requires base_mm > 0 and height_mm > 0")
        b0 = float(base_mm)
        b1 = float(top_mm)
        h = float(height_mm)
        if b1 < 0.0 or b1 > b0:
            raise ValueError(f"pyramid requires 0 <= top_mm <= base_mm, got top={b1}, base={b0}")
        delta = 0.5 * (b0 - b1)
        s = math.hypot(h, delta)
        z0 = (b0 * h) / (2.0 * (s + delta))
        return min(0.5 * h, z0)

    raise ValueError(f"Unsupported geometry shape: {shape!r} (expected one of {SUPPORTED_SHAPES})")


def _inset_volume_and_area(
    shape: str,
    z_m: float,
    max_depth_m: float,
    *,
    diameter_m: float | None = None,
    height_m: float | None = None,
    length_m: float | None = None,
    width_m: float | None = None,
    base_m: float | None = None,
    top_m: float = 0.0,
) -> tuple[float, float]:
    """Return exact (remaining core volume V_rem(z) [m^3], inset surface area A(z) [m^2])."""
    z = min(max(float(z_m), 0.0), max_depth_m)

    if shape == "plug_1d":
        return max(0.0, max_depth_m - z), 1.0

    if shape == "sphere":
        assert diameter_m is not None
        r = max(0.0, 0.5 * diameter_m - z)
        return (4.0 / 3.0) * math.pi * (r**3), 4.0 * math.pi * (r**2)

    if shape in ("wheel", "log"):
        assert diameter_m is not None
        h_tot = height_m if shape == "wheel" else length_m
        assert h_tot is not None
        r = max(0.0, 0.5 * diameter_m - z)
        h = max(0.0, h_tot - 2.0 * z)
        vol = math.pi * (r**2) * h
        area = 2.0 * math.pi * r * (h + r) if (r > 0.0 and h > 0.0) else 0.0
        return vol, area

    if shape == "brick":
        assert length_m is not None and width_m is not None and height_m is not None
        a = max(0.0, length_m - 2.0 * z)
        b = max(0.0, width_m - 2.0 * z)
        c = max(0.0, height_m - 2.0 * z)
        vol = a * b * c
        area = 2.0 * (a * b + b * c + a * c) if (a > 0.0 and b > 0.0 and c > 0.0) else 0.0
        return vol, area

    if shape == "pyramid":
        assert base_m is not None and height_m is not None
        b0 = base_m
        b1 = top_m
        h = height_m
        if abs(b0 - b1) <= 1e-12:
            # Square prism degenerate case
            a = max(0.0, b0 - 2.0 * z)
            hz = max(0.0, h - 2.0 * z)
            vol = (a**2) * hz
            area = 2.0 * (a**2 + 2.0 * a * hz) if (a > 0.0 and hz > 0.0) else 0.0
            return vol, area

        delta = 0.5 * (b0 - b1)
        s = math.hypot(h, delta)
        z_apex = (b1 * h) / (2.0 * (s - delta)) if b1 > 0.0 else 0.0

        if z <= z_apex and z < max_depth_m:
            hz = max(0.0, h - 2.0 * z)
            b0z = max(0.0, b0 - 2.0 * z * (s + delta) / h)
            b1z = max(0.0, b1 - 2.0 * z * (s - delta) / h)
            vol = (hz / 3.0) * (b0z * b0z + b0z * b1z + b1z * b1z)
            sz = math.hypot(hz, 0.5 * (b0z - b1z))
            area = (
                (b0z * b0z + b1z * b1z + 2.0 * (b0z + b1z) * sz)
                if (hz > 0.0 and b0z > 0.0)
                else 0.0
            )
            return vol, area

        # Above z_apex (or pointed pyramid b1 == 0): inset solid is a pointed square pyramid
        b0z = max(0.0, b0 - 2.0 * z * (s + delta) / h)
        if b0z <= 0.0:
            return 0.0, 0.0
        hp = (h / (2.0 * delta)) * b0z
        vol = (1.0 / 3.0) * (b0z * b0z) * hp
        sp = math.hypot(hp, 0.5 * b0z)
        area = b0z * b0z + 2.0 * b0z * sp
        return vol, area

    raise ValueError(f"Unsupported geometry shape: {shape!r}")


def make_stretched_grid(
    half_thickness_mm: float = 20.0,
    n_shells: int = 10,
    surface_dz_mm: float = 0.25,
    *,
    shape: str = "plug_1d",
    diameter_mm: float | None = None,
    height_mm: float | None = None,
    length_mm: float | None = None,
    width_mm: float | None = None,
    base_mm: float | None = None,
    top_mm: float = 0.0,
) -> StretchedGrid1D:
    """Create a geometrically stretched 1D depth-from-rind finite-volume grid.

    Supports planar `plug_1d` plus exact 3D cheese shapes (`wheel`, `log`, `sphere`,
    `brick`, `pyramid`). Solves sum_{i=0}^{N-1} surface_dz * r^i = max_depth via
    bisection so the surface shell is ~`surface_dz_mm` and total depth is exact.
    """
    if n_shells < 2:
        raise ValueError("n_shells must be >= 2")

    max_depth_mm = compute_max_depth_mm(
        shape,
        half_thickness_mm=half_thickness_mm,
        diameter_mm=diameter_mm,
        height_mm=height_mm,
        length_mm=length_mm,
        width_mm=width_mm,
        base_mm=base_mm,
        top_mm=top_mm,
    )

    if surface_dz_mm <= 0.0 or surface_dz_mm * n_shells >= max_depth_mm:
        dz_mm = np.full(n_shells, max_depth_mm / n_shells, dtype=np.float64)
    else:
        lo, hi = 1.0 + 1e-9, 10.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            total = surface_dz_mm * (mid**n_shells - 1.0) / (mid - 1.0)
            if total < max_depth_mm:
                lo = mid
            else:
                hi = mid
        r = 0.5 * (lo + hi)
        dz_mm = surface_dz_mm * (r ** np.arange(n_shells, dtype=np.float64))
        dz_mm *= max_depth_mm / float(dz_mm.sum())

    dz_m = dz_mm * 1e-3
    edges = np.concatenate(([0.0], np.cumsum(dz_m)))
    max_depth_m = float(edges[-1])
    centers = 0.5 * (edges[:-1] + edges[1:])

    if shape == "plug_1d":
        shell_vols = dz_m.copy()
        face_areas = np.ones(n_shells + 1, dtype=np.float64)
    else:
        v_rem = np.empty(n_shells + 1, dtype=np.float64)
        face_areas = np.empty(n_shells + 1, dtype=np.float64)
        dim_kwargs = {
            "diameter_m": None if diameter_mm is None else diameter_mm * 1e-3,
            "height_m": None if height_mm is None else height_mm * 1e-3,
            "length_m": None if length_mm is None else length_mm * 1e-3,
            "width_m": None if width_mm is None else width_mm * 1e-3,
            "base_m": None if base_mm is None else base_mm * 1e-3,
            "top_m": top_mm * 1e-3,
        }
        for i, z_e in enumerate(edges):
            v_rem[i], face_areas[i] = _inset_volume_and_area(
                shape, float(z_e), max_depth_m, **dim_kwargs
            )
        shell_vols = np.maximum(v_rem[:-1] - v_rem[1:], 1e-30)

    return StretchedGrid1D(
        dz_m=dz_m,
        z_centers_m=centers,
        z_edges_m=edges,
        length_m=max_depth_m,
        shape=shape,
        shell_volumes_m3=shell_vols,
        face_areas_m2=face_areas,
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
    porosity: np.ndarray | None = None,
) -> np.ndarray:
    """Conservative 1D finite-volume Crank-Nicolson diffusion step (supports 1D or 2D (Nz, K)).

    Supports both planar `plug_1d` and curved/closed 3D cheese shapes (`wheel`, `log`,
    `sphere`, `brick`, `pyramid`) via exact face areas A_{i+1/2} and shell volumes V_i,
    conserving sum_i(V_i * w_i * C_i) to machine precision (where w_i = porosity[i] if
    provided, else 1.0).

    Boundary conditions:
      - Core (i = N-1): Neumann zero-flux symmetry plane
      - Surface (i = 0): Robin mass transfer J_in = A_0 * k * (c_eq - c_0)
        (reduces to zero-flux Neumann when surface_k_m_s == 0)
    Optional implicit reaction terms (for coupled gas/sink solutes like O2):
      - `linear_sink_s` [1/s], shape (Nz,): implicit diagonal sink (-linear_sink_s * C)
      - `source_rate_s` [conc/s], shape (Nz,): explicit volumetric source (+source_rate_s)
    Optional moisture/porosity weighting:
      - `porosity` [-], shape (Nz,): strictly positive aqueous volume fraction w_i so
        aqueous mole inventory sum_i(V_i * w_i * C_i) is conserved identically and
        spatially uniform C_i = const remains an exact fixed point.
    """
    n = grid.n_shells
    has_rxn = linear_sink_s is not None or source_rate_s is not None
    if dt_s <= 0.0 or (d_eff_m2_s <= 0.0 and surface_k_m_s <= 0.0 and not has_rxn):
        return c.copy()

    dz = grid.dz_m
    vols = grid.volumes_m3
    areas = grid.areas_m2

    dist = 0.5 * (dz[:-1] + dz[1:])
    if porosity is not None:
        w = np.asarray(porosity, dtype=np.float64)
        if w.shape != (n,):
            raise ValueError(f"porosity must have shape ({n},), got {w.shape}")
        if np.any(w <= 0.0):
            raise ValueError("porosity must be strictly positive in all shells")
        vols_eff = vols * w
        w_face = (2.0 * w[:-1] * w[1:]) / np.maximum(w[:-1] + w[1:], 1e-12)
        k_face = areas[1:-1] * w_face * (d_eff_m2_s / dist)
    else:
        vols_eff = vols
        # Face conductances K_{i+1/2} = A_{i+1} * D / (0.5*(dz_i + dz_{i+1})) [m^3/s]
        k_face = areas[1:-1] * (d_eff_m2_s / dist)  # length n-1

    # Interior finite-volume diffusion operator L_int (strictly mass-conservative):
    # V_eff,i * (L_int C)_i = K_{i-1/2}(C_{i-1} - C_i) - K_{i+1/2}(C_i - C_{i+1})
    lower = np.zeros(n, dtype=np.float64)
    diag = np.zeros(n, dtype=np.float64)
    upper = np.zeros(n, dtype=np.float64)

    lower[1:] = k_face / vols_eff[1:]
    upper[:-1] = k_face / vols_eff[:-1]
    diag[:-1] -= k_face / vols_eff[:-1]
    diag[1:] -= k_face / vols_eff[1:]

    # Use Crank-Nicolson (theta=0.5) when interior Fourier number is moderate, and smoothly
    # switch to L-stable Backward Euler (theta=1.0) on stiff steps to guarantee zero oscillation.
    max_fourier = float(np.max(np.abs(diag))) * dt_s
    theta = 0.5 if max_fourier <= 2.0 else 1.0

    # Robin surface mass-transfer BC is always integrated implicitly (Backward Euler) so stiff
    # gas/brine equilibration approaches c_eq monotonically without overshoot.
    robin_rate = (
        (surface_k_m_s * float(areas[0]) / float(vols_eff[0])) if surface_k_m_s > 0.0 else 0.0
    )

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
