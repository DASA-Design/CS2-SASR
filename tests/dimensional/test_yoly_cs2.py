# -*- coding: utf-8 -*-
"""
Module test_yoly_cs2.py
=======================

Shape + invariant checks for the CS-2 yoly (design-space sweep) helpers that `04-yoly.ipynb` uses. These run against the live configuration.

    - **TestComponentsSweep** `sweep_arch` on the Components `NetCfg` aligns arrays across the 13 stations and feeds `aggregate_sweep_to_arch`.
    - **TestDeploymentSweep** `sweep_deployment_arch` returns the four real LQN tasks with aligned, finite, positive-yield coefficients.
    - **TestOpPointsCS2** `load_dim_op_points_cs2` reads the persisted dimensional `dc.arch` per scenario.

Trimmed grids keep the module fast (a handful of stable points per sweep).
"""
# data types
from typing import Any, Dict

# scientific stack
import numpy as np

# testing framework
import pytest

# modules under test
from src.dimensional import (aggregate_sweep_to_arch, load_dim_op_points_cs2,
                             sweep_arch, sweep_deployment_arch)
from src.io import load_profile

# trimmed grid: one design combo, few lambda steps
_QUICK: Dict[str, Any] = {
    "mu_factor": [1.0],
    "c": [1],
    "K": [16],
    "lambda_steps": 4,
    "lambda_factor_min": 0.1,
    "util_threshold": 0.95,
}


def _point_counts(sweep: Dict[str, Dict[str, np.ndarray]]) -> set:
    """*_point_counts()* the set of per-node array lengths (a size-1 set means aligned)."""
    return {len(next(iter(_block.values()))) for _block in sweep.values()}


class TestComponentsSweep:
    """The Components flat-QN yoly sweep (`sweep_arch`)."""

    def test_aligned_and_finite(self) -> None:
        """*test_aligned_and_finite()* the 13-station sweep aligns arrays across nodes; the aggregate theta cloud is finite and non-empty."""
        _cfg = load_profile(adaptation="baseline", perspective="components")
        _sw = sweep_arch(_cfg, _QUICK)
        assert len(_sw) == 13
        assert len(_point_counts(_sw)) == 1
        _arch = aggregate_sweep_to_arch(_sw, tag="SC_baseline")
        _theta = _arch["\\theta_{SC_baseline}"]
        assert _theta.size > 0
        assert bool(np.isfinite(_theta).all())


class TestDeploymentSweep:
    """The Deployment visit-ratio yoly sweep (`sweep_deployment_arch`)."""

    def test_four_tasks_aligned(self) -> None:
        """*test_four_tasks_aligned()* the sweep returns the four real FCFS tasks with aligned arrays and a finite, positive effective-yield aggregate."""
        _sw = sweep_deployment_arch("baseline", _QUICK)
        assert len(_sw) == 4
        assert len(_point_counts(_sw)) == 1
        _arch = aggregate_sweep_to_arch(_sw, tag="HW_baseline")
        _eta = _arch["\\eta_{HW_baseline}"]
        assert _eta.size > 0
        assert bool(np.isfinite(_eta).all())
        assert bool((_eta > 0).all())


class TestOpPointsCS2:
    """The CS-2 dimensional op-point loader (`load_dim_op_points_cs2`)."""

    @pytest.mark.parametrize("persp", ["components", "deployment"])
    def test_reads_three_scenarios(self, persp: str) -> None:
        """*test_reads_three_scenarios()* each perspective yields a theta/sigma/eta/phi op-point per scenario from the persisted dc.arch."""
        _op = load_dim_op_points_cs2(persp, ["baseline", "E1", "E3"])
        assert set(_op.keys()) == {"baseline", "E1", "E3"}
        for _row in _op.values():
            assert set(_row.keys()) == {"theta", "sigma", "eta", "phi"}
