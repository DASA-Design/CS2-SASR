# -*- coding: utf-8 -*-
"""
Module test_dimensional.py
==========================

End-to-end checks for the CS-2 dimensional-method orchestrator in `src.methods.dimensional`.

The dimensional runner solves the same three perspectives as the stochastic runner
on the simulated operating point (LINE jmt / lqsim / Monte-Carlo) and overlays the
DASA Dimensionless-Coefficient families (evaluation.md section 8.4.3), composing the
same `t_e2e` partition and R1 / R2 verdict. The heavy fixtures (`baseline`, `E1`)
are module-scoped and shared (each is one full three-perspective simulated solve).

    - **TestEndToEnd**: each scenario solves end-to-end, exposing the three perspectives with their DC overlay, the bracketed `t_e2e` interval, the DASA summary, and the aggregated verdict.
    - **TestDCOverlay**: the per-perspective DC blocks carry the canonical coefficient family (Components / Deployment) and the two network submodel families with the binding identities.
    - **TestE1Trigger**: E1 is the adaptation trigger and breaches the Components per-station DC bounds.
    - **TestCongruence**: the dimensional verdict matches the stochastic verdict (same simulated operating point).
"""
# data types
from typing import Any, Dict

# testing framework
import pytest

# modules under test
from src.methods.dimensional import run as run_dimensional
from src.methods.stochastic import run as run_stochastic


@pytest.fixture(scope="module")
def result_baseline() -> Dict[str, Any]:
    """*result_baseline()* one dimensional baseline solve, shared across the module."""
    return run_dimensional("baseline", wrt=False)


@pytest.fixture(scope="module")
def result_e1() -> Dict[str, Any]:
    """*result_e1()* one dimensional E1 solve, shared across the module."""
    return run_dimensional("E1", wrt=False)


@pytest.fixture(scope="module")
def stochastic_baseline() -> Dict[str, Any]:
    """*stochastic_baseline()* one stochastic baseline solve for the congruence checks."""
    return run_stochastic("baseline", wrt=False)


class TestEndToEnd:
    """The composed dimensional run contract."""

    def test_three_perspectives(self, result_baseline: Dict[str, Any]) -> None:
        """*test_three_perspectives()* the run carries components / deployment / network results tagged dimensional."""
        _p = result_baseline["perspectives"]
        assert set(_p.keys()) == {"components", "deployment", "network"}
        for _name in _p:
            assert _p[_name]["method"] == "dimensional"

    def test_e2e_interval(self, result_baseline: Dict[str, Any]) -> None:
        """*test_e2e_interval()* t_proc is bracketed (lo <= hi) and t_e2e = t_net + t_proc on both ends."""
        _e = result_baseline["e2e"]
        assert _e["t_proc_lo"] <= _e["t_proc_hi"]
        assert _e["t_e2e_lo"] == pytest.approx(_e["t_net"] + _e["t_proc_lo"])
        assert _e["t_e2e_hi"] == pytest.approx(_e["t_net"] + _e["t_proc_hi"])

    def test_dc_summary(self, result_baseline: Dict[str, Any]) -> None:
        """*test_dc_summary()* the method-level DASA summary spans the three perspectives."""
        _dc = result_baseline["dc"]
        assert set(_dc.keys()) == {"components", "deployment", "network"}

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


class TestDCOverlay:
    """The DASA coefficient overlay per perspective."""

    def test_components_arch_family(self, result_baseline: Dict[str, Any]) -> None:
        """*test_components_arch_family()* Components carries per-node {theta, sigma, eta, phi} and an arch aggregate."""
        _dc = result_baseline["perspectives"]["components"]["dc"]
        _cols = set(_dc["nodes"].columns)
        assert {"key", "theta", "sigma", "eta", "phi", "rho"}.issubset(_cols)
        assert set(_dc["arch"].keys()) == {"theta_arch", "sigma_arch", "eta_arch", "phi_arch"}

    def test_components_cmw_binds(self, result_baseline: Dict[str, Any]) -> None:
        """*test_components_cmw_binds()* the binding (worst-rho) Components station is the writer CMW."""
        _dc = result_baseline["perspectives"]["components"]["dc"]
        assert _dc["conditions"]["binding"]["rho"]["node"] == "CMW"

    def test_deployment_phi_system(self, result_baseline: Dict[str, Any]) -> None:
        """*test_deployment_phi_system()* Deployment collapses phi to a single gateway-wide phi^system <= 1."""
        _dc = result_baseline["perspectives"]["deployment"]["dc"]
        assert _dc["phi_system"] <= 1.0
        assert _dc["conditions"]["binding"]["rho"]["node"] == "MDB_{w}"

    def test_network_prop_identity(self, result_baseline: Dict[str, Any]) -> None:
        """*test_network_prop_identity()* the propagation slowdown satisfies sigma_prop = kappa_s + kappa_m."""
        _bind = result_baseline["perspectives"]["network"]["dc"]["propagation"]["bind"]
        assert _bind["sigma_prop"] == pytest.approx(_bind["kappa_s"] + _bind["kappa_m"], rel=1e-6)

    def test_network_trans_binding(self, result_baseline: Dict[str, Any]) -> None:
        """*test_network_trans_binding()* sigma_trans is the MAX of the three bottlenecks; A_net is the availability ratio."""
        _bind = result_baseline["perspectives"]["network"]["dc"]["transfer"]["bind"]
        _cands = (_bind["beta_src"], _bind["beta_cl"], _bind["psi_dist"])
        assert _bind["sigma_trans"] == pytest.approx(max(_cands))
        assert 0.0 < _bind["a_net"] <= 1.0


class TestE1Trigger:
    """E1 is the adaptation trigger."""

    def test_e1_adapts(self, result_e1: Dict[str, Any]) -> None:
        """*test_e1_adapts()* E1 fires adaptation overall and on every perspective."""
        _req = result_e1["requirements"]
        assert _req["adapt_needed"] is True
        for _name in ("components", "deployment", "network"):
            assert _req[_name]["adapt_needed"] is True

    def test_e1_components_dc_breach(self, result_e1: Dict[str, Any]) -> None:
        """*test_e1_components_dc_breach()* E1 breaches the Components per-station safe-operating bounds."""
        _dc = result_e1["perspectives"]["components"]["dc"]
        assert _dc["conditions"]["all_within"] is False


class TestCongruence:
    """The dimensional and stochastic runs share the operating point and verdict."""

    def test_verdict_matches_stochastic(self,
                                        result_baseline: Dict[str, Any],
                                        stochastic_baseline: Dict[str, Any]) -> None:
        """*test_verdict_matches_stochastic()* the baseline adapt verdict matches the stochastic method (same simulated solve)."""
        _dim = result_baseline["requirements"]["adapt_needed"]
        _st = stochastic_baseline["requirements"]["adapt_needed"]
        assert _dim == _st
