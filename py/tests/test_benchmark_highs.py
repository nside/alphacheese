"""Spike 0 Validation #4: Warm-Start HiGHS 60-Day Trajectory Benchmark."""

from __future__ import annotations

from alphacheese_py.cli import run_benchmark


def test_validation_4_warm_start_highs_benchmark() -> None:
    bench = run_benchmark()

    assert bench["simulated_days"] == 60.0
    assert bench["infeasible_lps"] == 0
    assert bench["total_lp_calls"] > 500
    assert bench["pruned_lp_skips"] > 0

    # Warm-start simplex basis reuse must beat cold-start substantially
    assert bench["warm_start_speedup_lp"] >= 5.0
    assert bench["warm_start_speedup"] >= 4.0
    assert bench["warm_wall_time_s"] < 15.0
    assert bench["warm_ms_per_lp"] < 3.0
    assert bench["projected_sweep_traj_per_min_16core"] >= 60.0

    # Warm-start and cold-start trajectories must be numerically equivalent (zero basis drift!)
    assert bench["warm_vs_cold_max_dph"] < 1e-4, (
        f"Warm vs cold pH diverged: {bench['warm_vs_cold_max_dph']:.3e}"
    )
    assert bench["warm_vs_cold_max_dbio"] < 1e-4
    assert bench["warm_vs_cold_max_dsol"] < 1e-3
