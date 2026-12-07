"""Bayesian System ID (ES-MDA), sim-to-real residual GP, and posterior uncertainty propagation."""

from alphacheese_py.calibrate.benchmarks import (
    BenchmarkScenario,
    CalibrationTarget,
    build_benchmark_scenarios,
    evaluate_benchmarks_for_params,
)
from alphacheese_py.calibrate.esmda import run_esmda_calibration
from alphacheese_py.calibrate.params import (
    DEFAULT_CALIBRATION_SPECS,
    ParameterSpec,
    apply_params_to_kinetics,
    default_params_dict,
    params_to_u_vector,
    u_vector_to_params,
)
from alphacheese_py.calibrate.posterior import (
    CalibrationPosterior,
    MetricUncertaintySummary,
    PosteriorPrediction,
    predict_with_uncertainty,
)
from alphacheese_py.calibrate.residual_gp import (
    MetricResidualGP,
    fit_residual_gp,
    make_gp_feature_vector,
)

__all__ = [
    "BenchmarkScenario",
    "CalibrationPosterior",
    "CalibrationTarget",
    "DEFAULT_CALIBRATION_SPECS",
    "MetricResidualGP",
    "MetricUncertaintySummary",
    "ParameterSpec",
    "PosteriorPrediction",
    "apply_params_to_kinetics",
    "build_benchmark_scenarios",
    "default_params_dict",
    "evaluate_benchmarks_for_params",
    "fit_residual_gp",
    "make_gp_feature_vector",
    "params_to_u_vector",
    "predict_with_uncertainty",
    "run_esmda_calibration",
    "u_vector_to_params",
]
