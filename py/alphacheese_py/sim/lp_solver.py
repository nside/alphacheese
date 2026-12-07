"""Persistent warm-started HiGHS LP solver (highspy) with ATPM starvation slack."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import highspy
import numpy as np
import pyarrow.parquet as pq
from scipy.sparse import csc_matrix

from alphacheese_py.paths import compiled_dir


@dataclass(frozen=True)
class CompiledGEM:
    strain_id: str
    meta: dict
    n_mets: int
    n_rxns: int
    lb: np.ndarray
    ub: np.ndarray
    obj: np.ndarray
    rxn_ids: list[str]
    stoich_csc: csc_matrix
    biomass_idx: int
    atpm_idx: int | None
    atpm_lb: float
    dynamic_exchanges: dict[str, int]
    is_exchange: np.ndarray
    exchange_roles_aa: np.ndarray  # mask of background AA exchanges scaled by environmental gamma
    voc_exchanges: dict[str, int] = field(default_factory=dict)
    extra_lactate_exchanges: tuple[int, ...] = ()


def load_compiled_gem(strain_id: str, base_dir: Path | None = None) -> CompiledGEM:
    """Load sparse Parquet/JSON IR bundle compiled by gem_compiler."""
    cdir = (base_dir or compiled_dir()) / strain_id
    meta = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
    st_tbl = pq.read_table(cdir / "stoich.parquet")
    rxn_tbl = pq.read_table(cdir / "reactions.parquet")

    n_mets = int(meta["n_mets"])
    n_rxns = int(meta["n_rxns"])

    rows = st_tbl["row"].to_numpy(zero_copy_only=False)
    cols = st_tbl["col"].to_numpy(zero_copy_only=False)
    vals = st_tbl["val"].to_numpy(zero_copy_only=False)
    stoich_csc = csc_matrix((vals, (rows, cols)), shape=(n_mets, n_rxns), dtype=np.float64)

    lb = rxn_tbl["lb"].to_numpy(zero_copy_only=False).astype(np.float64)
    ub = rxn_tbl["ub"].to_numpy(zero_copy_only=False).astype(np.float64)
    obj = rxn_tbl["obj"].to_numpy(zero_copy_only=False).astype(np.float64)
    rxn_ids = rxn_tbl["id"].to_pylist()
    is_ex = rxn_tbl["is_exchange"].to_numpy(zero_copy_only=False).astype(bool)
    bigg_ids = rxn_tbl["bigg_id"].to_pylist()
    mnxm_ids = rxn_tbl["mnxm_id"].to_pylist()

    aa_mask = np.array(
        [
            bool(is_ex[i]) and (bigg_ids[i].endswith("__L") or bigg_ids[i] == "gly") and lb[i] < 0.0
            for i in range(n_rxns)
        ],
        dtype=bool,
    )

    dyn_ex = {k: int(v) for k, v in meta["dynamic_exchanges"].items()}
    primary_lac = dyn_ex.get("lactate")
    extra_lac = tuple(
        i
        for i in range(n_rxns)
        if bool(is_ex[i])
        and i != primary_lac
        and (mnxm_ids[i] == "MNXM285" or rxn_ids[i] in ("EX_lac__D_e", "EX_lac_D_e"))
    )

    return CompiledGEM(
        strain_id=strain_id,
        meta=meta,
        n_mets=n_mets,
        n_rxns=n_rxns,
        lb=lb,
        ub=ub,
        obj=obj,
        rxn_ids=rxn_ids,
        stoich_csc=stoich_csc,
        biomass_idx=int(meta["biomass_idx"]),
        atpm_idx=int(meta["atpm_idx"]) if meta["atpm_idx"] is not None else None,
        atpm_lb=float(meta["atpm_lb"]),
        dynamic_exchanges=dyn_ex,
        is_exchange=is_ex,
        exchange_roles_aa=aa_mask,
        voc_exchanges={k: int(v) for k, v in meta.get("voc_exchanges", {}).items()},
        extra_lactate_exchanges=extra_lac,
    )


@dataclass(frozen=True)
class FBAResult:
    mu: float
    fluxes: dict[str, float]
    feasible: bool
    atpm_deficit: float
    solve_time_s: float
    voc_fluxes: dict[str, float] = field(default_factory=dict)


class PersistentHighsSolver:
    """Warm-started persistent HiGHS LP solver (highspy) with single-LP L1-pFBA regularization.

    Configuration:
      - Single-LP L1-regularized parsimonious FBA: reversible and exchange columns are split into
        non-negative components (v_j = v_j^+ - v_j^-, zero extra rows) with tiny secondary L1
        penalty -eps * |v_j| (eps = 1e-5, plus tiny deterministic index tie-breaker). This
        eliminates FBA simplex degeneracy so warm-started and cold-started solves converge to the
        exact same flux vertex and prevents futile ATPM substrate burning.
      - Call 0 solves with `presolve = "on"` (automatically postsolving a valid optimal simplex
        basis); subsequent warm-started calls switch to `presolve = "off"` + dual simplex to reuse
        the basis across bound edits in <1 ms/LP.
      - `threads = 1`, `output_flag = False`.
      - Soft ATPM starvation slack (`v_atpm + s_atpm >= atpm_lb`, obj `-100 * s_atpm`) guarantees
        zero infeasibility crashes under substrate starvation.
    """

    L1_EPS: float = 1e-5

    def __init__(
        self,
        gem: CompiledGEM,
        warm_start: bool = True,
        cold_presolve: str = "on",
    ) -> None:
        self.gem = gem
        self.warm_start = warm_start
        self.cold_presolve = cold_presolve
        self.lp_calls: int = 0
        self.total_solve_time_s: float = 0.0
        self._has_atpm_slack = gem.atpm_idx is not None and gem.atpm_lb > 0.0
        self._slack_col_idx: int | None = None
        self._base_lb = gem.lb.copy()
        self._base_ub = gem.ub.copy()
        self._aa_indices = np.nonzero(gem.exchange_roles_aa)[0]
        self._aa_base_lb = gem.lb[self._aa_indices].copy()
        self._last_bounds: dict[int, tuple[float, float]] = {}
        self._last_atpm_demand: float = gem.atpm_lb
        self._neg_col = np.full(gem.n_rxns, -1, dtype=np.int32)
        self._presolve_switched_off = False

        self._lp_template = self._build_lp_template()
        self._h = self._create_highs(self._lp_template)

    def _build_lp_template(self) -> highspy.HighsLp:
        gem = self.gem
        n_mets = gem.n_mets
        n_rxns = gem.n_rxns
        csc = gem.stoich_csc
        eps = self.L1_EPS

        # Split all originally reversible reactions and all exchanges into v = v_pos - v_neg >= 0
        # so L1 parsimony (-eps * |v|) adds zero extra rows and handles dynamic bound edits cleanly.
        split_mask = ((gem.lb < 0.0) & (gem.ub > 0.0)) | gem.is_exchange
        next_col = n_rxns
        for j in range(n_rxns):
            if split_mask[j]:
                self._neg_col[j] = next_col
                next_col += 1

        if self._has_atpm_slack and gem.atpm_idx is not None:
            self._slack_col_idx = next_col
            n_cols = next_col + 1
            n_rows = n_mets + 1
        else:
            self._slack_col_idx = None
            n_cols = next_col
            n_rows = n_mets

        col_cost = np.zeros(n_cols, dtype=np.float64)
        col_lower = np.zeros(n_cols, dtype=np.float64)
        col_upper = np.zeros(n_cols, dtype=np.float64)
        indptr = np.empty(n_cols + 1, dtype=np.int32)
        indices_list: list[np.ndarray] = []
        values_list: list[np.ndarray] = []
        nnz = 0

        for j in range(n_rxns):
            indptr[j] = nnz
            s, e = int(csc.indptr[j]), int(csc.indptr[j + 1])
            col_idx = csc.indices[s:e]
            col_val = csc.data[s:e]
            if self._has_atpm_slack and j == gem.atpm_idx:
                col_idx = np.append(col_idx, n_mets)
                col_val = np.append(col_val, 1.0)
            indices_list.append(col_idx.astype(np.int32))
            values_list.append(col_val.astype(np.float64))
            nnz += col_idx.shape[0]

            # Deterministic tiny tie-breaker breaks exact isoenzyme pathway symmetries
            w_l1 = eps * (1.0 + 1e-3 * (j / max(n_rxns, 1)))
            if split_mask[j]:
                col_lower[j] = max(0.0, float(gem.lb[j]))
                col_upper[j] = max(0.0, float(gem.ub[j]))
                col_cost[j] = float(gem.obj[j]) - w_l1
            else:
                lb_j = 0.0 if (self._has_atpm_slack and j == gem.atpm_idx) else float(gem.lb[j])
                ub_j = (
                    max(float(gem.ub[j]), 100.0)
                    if (self._has_atpm_slack and j == gem.atpm_idx)
                    else float(gem.ub[j])
                )
                col_lower[j] = lb_j
                col_upper[j] = ub_j
                sgn = 1.0 if ub_j <= 0.0 else -1.0
                col_cost[j] = float(gem.obj[j]) + sgn * w_l1

        # Add negative-direction columns v_neg >= 0 representing -v_j (stoich column = -S_j)
        for j in range(n_rxns):
            nc = int(self._neg_col[j])
            if nc >= 0:
                indptr[nc] = nnz
                s, e = int(csc.indptr[j]), int(csc.indptr[j + 1])
                indices_list.append(csc.indices[s:e].astype(np.int32))
                values_list.append((-csc.data[s:e]).astype(np.float64))
                nnz += e - s
                w_l1 = eps * (1.0 + 1e-3 * (j / max(n_rxns, 1)))
                col_lower[nc] = max(0.0, -float(gem.ub[j]))
                col_upper[nc] = max(0.0, -float(gem.lb[j]))
                col_cost[nc] = -float(gem.obj[j]) - w_l1

        if self._has_atpm_slack and self._slack_col_idx is not None:
            indptr[self._slack_col_idx] = nnz
            indices_list.append(np.array([n_mets], dtype=np.int32))
            values_list.append(np.array([1.0], dtype=np.float64))
            nnz += 1
            col_lower[self._slack_col_idx] = 0.0
            col_upper[self._slack_col_idx] = gem.atpm_lb
            col_cost[self._slack_col_idx] = -100.0

        indptr[n_cols] = nnz

        lp = highspy.HighsLp()
        lp.num_col_ = n_cols
        lp.num_row_ = n_rows
        lp.col_cost_ = col_cost
        lp.col_lower_ = col_lower
        lp.col_upper_ = col_upper
        if self._has_atpm_slack:
            lp.row_lower_ = np.append(np.zeros(n_mets, dtype=np.float64), gem.atpm_lb)
            lp.row_upper_ = np.append(np.zeros(n_mets, dtype=np.float64), highspy.kHighsInf)
        else:
            lp.row_lower_ = np.zeros(n_mets, dtype=np.float64)
            lp.row_upper_ = np.zeros(n_mets, dtype=np.float64)
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_ = indptr
        lp.a_matrix_.index_ = np.concatenate(indices_list)
        lp.a_matrix_.value_ = np.concatenate(values_list)
        return lp

    def _create_highs(self, lp: highspy.HighsLp) -> highspy.Highs:
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)
        h.setOptionValue("solver", "simplex")
        # Warm-start uses presolve="on" for call 0 only (fast initial basis postsolve),
        # then switches to presolve="off" so calls 1..N reuse the simplex basis directly.
        h.setOptionValue("presolve", "on" if self.warm_start else self.cold_presolve)
        h.passModel(lp)
        h.changeObjectiveSense(highspy.ObjSense.kMaximize)
        return h

    def _set_col_bounds(self, h: highspy.Highs, col: int, lb: float, ub: float) -> None:
        if lb > ub:
            lb = ub
        prev = self._last_bounds.get(col)
        if prev is not None and prev[0] == lb and prev[1] == ub:
            return
        h.changeColBounds(int(col), float(lb), float(ub))
        self._last_bounds[col] = (lb, ub)

    def _set_split_rxn_bounds(self, h: highspy.Highs, rxn_idx: int, lb: float, ub: float) -> None:
        if lb > ub:
            lb = ub
        pos_lb = max(0.0, lb)
        pos_ub = max(0.0, ub)
        self._set_col_bounds(h, rxn_idx, pos_lb, pos_ub)
        nc = int(self._neg_col[rxn_idx])
        if nc >= 0:
            neg_lb = max(0.0, -ub)
            neg_ub = max(0.0, -lb)
            self._set_col_bounds(h, nc, neg_lb, neg_ub)

    def solve(
        self,
        uptake_caps: dict[str, float],
        gamma_env: float = 1.0,
        aa_scale: float = 1.0,
        atpm_demand: float | None = None,
    ) -> FBAResult:
        """Update dynamic exchange uptake lower bounds and solve L1-regularized FBA LP.

        `uptake_caps` maps dynamic solute key -> max positive uptake magnitude [mmol/(gDW*h)].
        `gamma_env` scales background amino-acid uptake so environmental inhibition applies
        consistently even for amino-acid-driven smear strains (e.g. B. linens).
        `atpm_demand` optionally updates the ATPM maintenance row lower bound (e.g., weak-acid
        proton-pumping maintenance at low curd pH).
        """
        t0 = time.perf_counter()

        h = self._h
        if not self.warm_start:
            # True HiGHS cold-start: clear basis/solution without Python CSC rebuild overhead
            h.clearSolver()

        # Optional dynamic ATPM maintenance demand update (e.g. weak-acid stress H+-ATPase load)
        if self._has_atpm_slack and self._slack_col_idx is not None:
            eff_atpm = (
                max(0.0, float(atpm_demand)) if atpm_demand is not None else self.gem.atpm_lb
            )
            if eff_atpm != self._last_atpm_demand:
                h.changeRowBounds(int(self.gem.n_mets), eff_atpm, highspy.kHighsInf)
                self._set_col_bounds(h, self._slack_col_idx, 0.0, max(eff_atpm, 1e-6))
                self._last_atpm_demand = eff_atpm

        # Update dynamic exchange lower bounds
        for sol_key, rxn_idx in self.gem.dynamic_exchanges.items():
            cap = max(0.0, float(uptake_caps.get(sol_key, 0.0)))
            ub = float(self._base_ub[rxn_idx])
            self._set_split_rxn_bounds(h, rxn_idx, -cap, ub)

        # Scale background amino acid uptake bounds by gamma_env * aa_scale
        eff_aa = max(0.0, float(gamma_env * aa_scale))
        if self._aa_indices.size > 0:
            for k in range(self._aa_indices.size):
                col = int(self._aa_indices[k])
                lb_val = float(self._aa_base_lb[k]) * eff_aa
                self._set_split_rxn_bounds(h, col, lb_val, float(self._base_ub[col]))

        status = h.run()
        model_status = h.getModelStatus()

        if status != highspy.HighsStatus.kOk or model_status != highspy.HighsModelStatus.kOptimal:
            # Clean infeasibility fallback: retry once with presolve on fresh basis
            h.clearSolver()
            h.setOptionValue("presolve", "on")
            h.run()
            model_status = h.getModelStatus()
            if self.warm_start:
                h.setOptionValue("presolve", "off")
                self._presolve_switched_off = True
            else:
                h.setOptionValue("presolve", self.cold_presolve)
        elif self.warm_start and not self._presolve_switched_off:
            # Postsolved optimal basis is now resident; disable presolve for subsequent warm solves
            h.setOptionValue("presolve", "off")
            self._presolve_switched_off = True

        dt = time.perf_counter() - t0
        self.lp_calls += 1
        self.total_solve_time_s += dt

        if model_status != highspy.HighsModelStatus.kOptimal:
            return FBAResult(
                mu=0.0,
                fluxes={k: 0.0 for k in self.gem.dynamic_exchanges},
                feasible=False,
                atpm_deficit=self.gem.atpm_lb,
                solve_time_s=dt,
                voc_fluxes={k: 0.0 for k in self.gem.voc_exchanges},
            )

        sol = h.getSolution()
        col_val = sol.col_value
        b_idx = self.gem.biomass_idx
        b_nc = int(self._neg_col[b_idx])
        mu = max(0.0, float(col_val[b_idx]) - (float(col_val[b_nc]) if b_nc >= 0 else 0.0))
        atpm_def = (
            max(0.0, float(col_val[self._slack_col_idx]))
            if self._slack_col_idx is not None
            else 0.0
        )
        # If maintenance could not be fully satisfied, zero out spurious numerical growth
        if atpm_def > 1e-4:
            mu = 0.0

        fluxes: dict[str, float] = {}
        for k, idx in self.gem.dynamic_exchanges.items():
            nc = int(self._neg_col[idx])
            v = float(col_val[idx]) - (float(col_val[nc]) if nc >= 0 else 0.0)
            fluxes[k] = v
        # Include D-lactate (EX_lac__D_e / MNXM285) secretion into total cheese DL-lactate
        if self.gem.extra_lactate_exchanges:
            extra_v = 0.0
            for idx in self.gem.extra_lactate_exchanges:
                nc = int(self._neg_col[idx])
                extra_v += float(col_val[idx]) - (float(col_val[nc]) if nc >= 0 else 0.0)
            fluxes["lactate"] = fluxes.get("lactate", 0.0) + extra_v

        voc_fluxes: dict[str, float] = {}
        for k, idx in self.gem.voc_exchanges.items():
            nc = int(self._neg_col[idx])
            v = float(col_val[idx]) - (float(col_val[nc]) if nc >= 0 else 0.0)
            voc_fluxes[k] = v

        return FBAResult(
            mu=mu,
            fluxes=fluxes,
            feasible=True,
            atpm_deficit=atpm_def,
            solve_time_s=dt,
            voc_fluxes=voc_fluxes,
        )
