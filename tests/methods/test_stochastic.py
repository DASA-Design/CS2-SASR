# -*- coding: utf-8 -*-
"""
Module test_stochastic.py
=========================

End-to-end checks for the CS-2 stochastic-method orchestrator in `src.methods.stochastic`.

The stochastic runner solves the same three perspectives as the analytic runner
through simulation (LINE JMT for Components, LINE lqsim for Deployment, the
Monte-Carlo mobility walk for Network) and composes the same `t_e2e` partition and
R1 / R2 verdict. The heavy fixtures (`baseline`, `E1`) are module-scoped and shared.

    - **TestEndToEnd**: each scenario solves end-to-end, exposing the three perspectives, the bracketed `t_e2e` interval, the write-path cross-validation, and the aggregated verdict.
    - **TestE1Trigger**: E1 is the adaptation trigger (the same story the analytic method tells).
    - **TestCongruence**: the stochastic baseline agrees with the analytic baseline on the binding stations and the deterministic network availability.
"""
# data types
from typing import Any, Dict

# testing framework
import pytest

# modules under test
from src.methods.analytic import run as run_analytic
from src.methods.stochastic import run as run_stochastic


@pytest.fixture(scope="module")
def result_baseline() -> Dict[str, Any]:
    """*result_baseline()* one stochastic baseline solve, shared across the module."""
    return run_stochastic("baseline", wrt=False)


@pytest.fixture(scope="module")
def result_e1() -> Dict[str, Any]:
    """*result_e1()* one stochastic E1 solve, shared across the module."""
    return run_stochastic("E1", wrt=False)


@pytest.fixture(scope="module")
def analytic_baseline() -> Dict[str, Any]:
    """*analytic_baseline()* one analytic baseline solve for the congruence checks."""
    return run_analytic("baseline", wrt=False)


class TestEndToEnd:
    """The composed stochastic run contract."""

    def test_three_perspectives(self, result_baseline: Dict[str, Any]) -> None:
        """*test_three_perspectives()* the run carries components / deployment / network results."""
        _p = result_baseline["perspectives"]
        assert set(_p.keys()) == {"components", "deployment", "network"}
        for _name in _p:
            assert _p[_name]["method"] == "stochastic"

    def test_e2e_interval(self, result_baseline: Dict[str, Any]) -> None:
        """*test_e2e_interval()* t_proc is bracketed (lo <= hi) and t_e2e = t_net + t_proc on both ends."""
        _e = result_baseline["e2e"]
        assert _e["t_proc_lo"] <= _e["t_proc_hi"]
        assert _e["t_e2e_lo"] == pytest.approx(_e["t_net"] + _e["t_proc_lo"])
        assert _e["t_e2e_hi"] == pytest.approx(_e["t_net"] + _e["t_proc_hi"])

    def test_cross_validation(self, result_baseline: Dict[str, Any]) -> None:
        """*test_cross_validation()* the write path is read at CMW (components) and MDB_w (deployment)."""
        _x = result_baseline["cross_validation"]
        assert _x["components_binding"] == "CMW"
        assert _x["deployment_binding"] == "MDB_{w}"

    def test_verdict_shape(self, result_baseline: Dict[str, Any]) -> None:
        """*test_verdict_shape()* the aggregated verdict carries the three perspective verdicts and an overall flag."""
        _req = result_baseline["requirements"]
        assert set(_req.keys()) == {"components", "deployment", "network", "adapt_needed"}
        _pkeys = {"R1", "R2", "operating", "availability", "performance",
                  "detected", "detection_axis", "adapt_needed"}
        for _name in ("components", "deployment", "network"):
            assert set(_req[_name].keys()) == _pkeys

    def test_baseline_no_adaptation(self, result_baseline: Dict[str, Any]) -> None:
        """*test_baseline_no_adaptation()* the baseline sits within every bound (no adaptation)."""
        assert result_baseline["requirements"]["adapt_needed"] is False


class TestE1Trigger:
    """E1 is the adaptation trigger."""

    def test_e1_adapts(self, result_e1: Dict[str, Any]) -> None:
        """*test_e1_adapts()* E1 fires adaptation overall and on every perspective."""
        _req = result_e1["requirements"]
        assert _req["adapt_needed"] is True
        for _name in ("components", "deployment", "network"):
            assert _req[_name]["adapt_needed"] is True


class TestCongruence:
    """The stochastic and analytic baselines tell the same story."""

    def test_same_binding_stations(self,
                                   result_baseline: Dict[str, Any],
                                   analytic_baseline: Dict[str, Any]) -> None:
        """*test_same_binding_stations()* both methods bind the write path at CMW and MDB_w."""
        _st = result_baseline["cross_validation"]
        _an = analytic_baseline["cross_validation"]
        assert _st["components_binding"] == _an["components_binding"]
        assert _st["deployment_binding"] == _an["deployment_binding"]

    def test_network_availability_matches(self,
                                          result_baseline: Dict[str, Any],
                                          analytic_baseline: Dict[str, Any]) -> None:
        """*test_network_availability_matches()* A_net is composition-driven, so it matches the analytic value exactly."""
        _st = float(result_baseline["perspectives"]["network"]["network"].iloc[0]["a_net_pct"])
        _an = float(analytic_baseline["perspectives"]["network"]["network"].iloc[0]["a_net_pct"])
        assert _st == pytest.approx(_an)
