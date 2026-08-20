# -*- coding: utf-8 -*-
"""
Module test_components.py
=========================

Checks for the Components perspective solver in `src.perspectives.components`,
which solves the 13-node gateway flat QN through LINE.

    - **TestRun** the run contract: the CMW binding station and the E1 ceiling-breach trigger.

Skipped when `line_solver` is not importable.
"""
# testing framework
import pytest

pytest.importorskip("line_solver")

# module under test
from src.perspectives import components


class TestRun:
    """The components run contract (LINE flat-QN solve)."""

    def test_baseline_binding_cmw(self) -> None:
        """*test_baseline_binding_cmw()* baseline binds at the writer CMW (~0.26), within the 0.65 ceiling, no adaptation."""
        _r = components.run("baseline", wrt=False)
        _row = _r["network"].iloc[0]
        assert _row["binding_station"] == "CMW"
        assert float(_row["binding_rho"]) == pytest.approx(0.26, abs=0.02)
        assert _r["requirements"]["adapt_needed"] is False

    def test_e1_cmw_breach(self) -> None:
        """*test_e1_cmw_breach()* E1 drives CMW to ~0.78, breaching the 0.65 ceiling so adaptation fires."""
        _r = components.run("E1", wrt=False)
        _row = _r["network"].iloc[0]
        assert float(_row["binding_rho"]) == pytest.approx(0.78, abs=0.02)
        assert _r["requirements"]["adapt_needed"] is True

    def test_node_count(self) -> None:
        """*test_node_count()* the gateway carries the 13 service stations."""
        _r = components.run("baseline", wrt=False)
        assert len(_r["nodes"]) == 13
