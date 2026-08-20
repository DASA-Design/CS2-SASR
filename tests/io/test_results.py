# -*- coding: utf-8 -*-
"""
Module test_results.py
======================

Checks for the CS-2 persisted-result loaders in `src.io.results`
(`load_perspective_result`, `load_perspective_reqs`, `load_e2e_result`). The
loaders are thin wrappers over `json.load` against the
`data/results/analytic/<perspective>/<scenario>/...` tree the method runner writes;
the tests verify path resolution, the returned dict shape, and the clear-error
contract for unknown perspective / scenario names.

These read the on-disk artifacts, so they assume `python -m src.methods.analytic
--all` has been run; the module-scope fixture regenerates them when absent.
"""
# testing framework
import pytest

# modules under test
from src.io.results import (load_e2e_result, load_perspective_reqs,
                           load_perspective_result)


@pytest.fixture(scope="module", autouse=True)
def _ensure_results() -> None:
    """*_ensure_results()* write the analytic result tree if it is missing."""
    pytest.importorskip("line_solver")
    try:
        load_e2e_result("baseline")
    except FileNotFoundError:
        from src.methods.analytic import run
        for _scn in ("baseline", "E1", "E3"):
            run(_scn, wrt=True)


class TestLoadPerspectiveResult:
    """The per-perspective result envelope loader."""

    def test_deployment_envelope_shape(self) -> None:
        """*test_deployment_envelope_shape()* the deployment envelope carries network + nodes + routing."""
        _doc = load_perspective_result("deployment", "baseline")
        assert "network" in _doc
        assert len(_doc["nodes"]) == 11
        assert len(_doc["routing"]) == 11

    def test_network_envelope_shape(self) -> None:
        """*test_network_envelope_shape()* the network envelope carries the mobility sweep records."""
        _doc = load_perspective_result("network", "E1")
        assert "network" in _doc
        assert len(_doc["sweep"]) == 5

    def test_unknown_perspective_raises(self) -> None:
        """*test_unknown_perspective_raises()* an unknown perspective raises ValueError."""
        with pytest.raises(ValueError):
            load_perspective_result("nope", "baseline")

    def test_unknown_scenario_raises(self) -> None:
        """*test_unknown_scenario_raises()* an unknown scenario raises ValueError."""
        with pytest.raises(ValueError):
            load_perspective_result("components", "s1")


class TestLoadReqsAndE2e:
    """The verdict + composition loaders."""

    def test_perspective_reqs(self) -> None:
        """*test_perspective_reqs()* the network E1 verdict carries the R1 / R2 / adapt fields."""
        _req = load_perspective_reqs("network", "E1")
        assert set(_req.keys()) >= {"R1", "R2", "adapt_needed"}

    def test_e2e_composition(self) -> None:
        """*test_e2e_composition()* the E1 composition carries the three perspectives + the e2e interval + the verdict."""
        _doc = load_e2e_result("E1")
        assert set(_doc["perspectives"].keys()) == {"components", "deployment", "network"}
        assert "t_e2e_hi" in _doc["e2e"]
        assert _doc["requirements"]["adapt_needed"] is True

    def test_missing_scenario_raises(self) -> None:
        """*test_missing_scenario_raises()* an unknown scenario raises ValueError before touching disk."""
        with pytest.raises(ValueError):
            load_e2e_result("aggregate")
