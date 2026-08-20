# -*- coding: utf-8 -*-
"""
Module test_adapter.py
======================

Checks for the LINE-engine flat-QN resource layer in `src.line.adapter`, the
engine the CS-2 Components perspective solves through (`solve_nodes`).

    - **TestBuildLineNet** the config->LINE builder: a Queue handle per artifact and the zero-arrival guard.
    - **TestSolveNodes** the drop-in per-node solver: same column schema + order as `src.analytic.solve_network`, per-node lambda to machine precision, the binding CMW reading, and the unknown-solver guard.

The whole module is skipped when `line_solver` is not importable. It reads the
13-node Components gateway config (`load_profile(perspective="components")`).
"""
# data types
from typing import Any

# scientific stack
import numpy as np

# testing framework
import pytest

pytest.importorskip("line_solver")

# modules under test
from src.analytic import solve_network
from src.io import load_profile
from src.line import build_line_net, solve_nodes, table_to_nodes_df


@pytest.fixture(scope="module")
def comp_cfg() -> Any:
    """*comp_cfg()* the resolved baseline Components NetCfg (13-node gateway), module-cached."""
    return load_profile(adaptation="baseline", perspective="components")


class _ZeroLamCfg:
    """A NetCfg-like stub whose external-arrival vector is all zero (drives the guard)."""

    def __init__(self, inner: Any) -> None:
        self.profile = inner.profile
        self.scenario = inner.scenario
        self.artifacts = inner.artifacts
        self.routing = inner.routing

    def build_lam_z_vec(self) -> np.ndarray:
        """*build_lam_z_vec()* all-zero arrival vector."""
        return np.zeros(len(self.artifacts), dtype=float)


class TestBuildLineNet:
    """Build the LINE network from the resolved Components config."""

    def test_queue_per_artifact(self, comp_cfg: Any) -> None:
        """*test_queue_per_artifact()* handles['nodes'] has a Queue for every artifact key plus source/sink/class."""
        _model, _h = build_line_net(comp_cfg)
        assert set(_h["nodes"].keys()) == set(comp_cfg.list_node_keys())
        assert _h["source"] is not None
        assert _h["sink"] is not None
        assert _h["class"] is not None

    def test_zero_arrival_raises(self, comp_cfg: Any) -> None:
        """*test_zero_arrival_raises()* a config with zero total lambda_z raises ValueError."""
        with pytest.raises(ValueError):
            build_line_net(_ZeroLamCfg(comp_cfg))


class TestSolveNodes:
    """The drop-in per-node solver, cross-checked against the homegrown Jackson solve."""

    def test_schema_matches_solve_network(self, comp_cfg: Any) -> None:
        """*test_schema_matches_solve_network()* solve_nodes columns + keys equal solve_network, in order."""
        _native = solve_network(comp_cfg)
        _line = solve_nodes(comp_cfg, solver="mva")
        assert list(_line.columns) == list(_native.columns)
        assert list(_line["key"]) == list(_native["key"])
        assert len(_line) == 13

    def test_lambda_matches_native(self, comp_cfg: Any) -> None:
        """*test_lambda_matches_native()* per-node lambda agree with solve_network to machine precision."""
        _native = solve_network(comp_cfg)["lambda"].to_numpy(dtype=float)
        _line = solve_nodes(comp_cfg, solver="mva")["lambda"].to_numpy(dtype=float)
        assert np.allclose(_native, _line, atol=1e-6)

    def test_binding_cmw(self, comp_cfg: Any) -> None:
        """*test_binding_cmw()* the writer CMW is the binding station at ~0.26 utilisation."""
        _df = solve_nodes(comp_cfg, solver="mva")
        _cmw = float(_df[_df["key"] == "CMW"]["rho"].iloc[0])
        assert _cmw == pytest.approx(0.26, abs=0.02)
        assert _cmw == _df["rho"].max()

    def test_unknown_solver_raises(self, comp_cfg: Any) -> None:
        """*test_unknown_solver_raises()* an unrecognised solver name raises ValueError."""
        with pytest.raises(ValueError):
            solve_nodes(comp_cfg, solver="nope")

    def test_table_converter_direct(self, comp_cfg: Any) -> None:
        """*test_table_converter_direct()* table_to_nodes_df maps a LINE table to the project frame."""
        from line_solver import MVA
        _model, _ = build_line_net(comp_cfg)
        _df = table_to_nodes_df(MVA(_model).avg_table(), comp_cfg)
        assert list(_df["key"]) == comp_cfg.list_node_keys()
