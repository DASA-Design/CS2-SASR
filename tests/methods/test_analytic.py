# -*- coding: utf-8 -*-
"""
Module test_analytic.py
=======================

End-to-end checks for the CS-2 analytic-method orchestrator in
`src.methods.analytic`, which composes the three architectural perspectives
(Components, Deployment, Network) into one verdict + the end-to-end partition.

    - **TestCompose** the runner returns the three perspectives, the cross-validation block, and the `t_e2e = t_net + t_proc` interval.
    - **TestVerdict** the aggregated `adapt_needed` is the OR of the three perspectives: baseline / E3 hold, E1 triggers.

Skipped when `line_solver` is not importable (the Components perspective needs LINE).
"""
# testing framework
import pytest

pytest.importorskip("line_solver")

# module under test
from src.methods.analytic import run


class TestCompose:
    """The three-perspective composition."""

    def test_perspectives_present(self) -> None:
        """*test_perspectives_present()* the run returns all three per-perspective results."""
        _r = run("baseline", wrt=False)
        assert set(_r["perspectives"].keys()) == {"components", "deployment", "network"}

    def test_e2e_interval_ordered(self) -> None:
        """*test_e2e_interval_ordered()* the t_proc bracket and the t_e2e interval are well-ordered (lo <= hi)."""
        _e = run("baseline", wrt=False)["e2e"]
        assert _e["t_proc_lo"] <= _e["t_proc_hi"]
        assert _e["t_e2e_lo"] <= _e["t_e2e_hi"]
        assert _e["t_e2e_lo"] == pytest.approx(_e["t_net"] + _e["t_proc_lo"])

    def test_cross_validation_pair(self) -> None:
        """*test_cross_validation_pair()* the write path is cross-validated as CMW (components) vs MDB_w (deployment)."""
        _x = run("baseline", wrt=False)["cross_validation"]
        assert _x["components_binding"] == "CMW"
        assert _x["deployment_binding"] == "MDB_{w}"


class TestVerdict:
    """The aggregated adaptation verdict."""

    def test_baseline_no_adapt(self) -> None:
        """*test_baseline_no_adapt()* baseline holds within every perspective's bounds."""
        assert run("baseline", wrt=False)["requirements"]["adapt_needed"] is False

    def test_e1_triggers(self) -> None:
        """*test_e1_triggers()* E1 breaches in every perspective, so the overall verdict adapts."""
        _req = run("E1", wrt=False)["requirements"]
        assert _req["adapt_needed"] is True
        assert _req["components"]["adapt_needed"] is True
        assert _req["deployment"]["adapt_needed"] is True
        assert _req["network"]["adapt_needed"] is True

    def test_e3_no_adapt(self) -> None:
        """*test_e3_no_adapt()* the mild E3 surge stays within bounds, so no adaptation fires."""
        assert run("E3", wrt=False)["requirements"]["adapt_needed"] is False
