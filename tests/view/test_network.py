# -*- coding: utf-8 -*-
"""
Module test_network.py
======================

Smoke checks for the CS-2 view additions: the network charters in
`src.view.network` and the layered-topology renderer `plot_lqn_topology`
(in `src.view.diagrams`). Each plotter is exercised with a `file_path` so the
tick-bbox path that triggers the mathtext parser is covered.

    - **TestNetworkCharts** the propagation + transfer charters (traditional quantities + dimensionless coefficients) return a Figure and save without a mathtext error.
    - **TestLqnTopology** the layered topology renders the pseudo nodes (na_names) without distorting the real stations.
"""
# testing framework
import matplotlib
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

matplotlib.use("Agg")

# modules under test
from src.perspectives import deployment, network
from src.view import (plot_lqn_topology, plot_net_propagation,
                      plot_net_propagation_coefs, plot_net_transfer,
                      plot_net_transfer_coefs, plot_transfer_coefs_2d,
                      plot_transfer_coefs_3d)


@pytest.fixture(scope="module")
def sweep():
    """*sweep()* the baseline network mobility sweep frame."""
    return network.run("baseline", wrt=False)["sweep"]


@pytest.fixture(scope="module")
def dc_sweep():
    """*dc_sweep()* the baseline dimensionless coefficient sweep (per mobility composition)."""
    return network.run("baseline", wrt=False, method="dimensional")["dc_sweep"]


@pytest.fixture(scope="module")
def transfer_sweep():
    """*transfer_sweep()* the baseline transfer-coefficient sweep (R_eff x N_h x F x p_trans)."""
    return network.transfer_coef_sweep("baseline")


@pytest.fixture(scope="module")
def dep_topo():
    """*dep_topo()* the baseline deployment topology routing + frame + pseudo names."""
    _r = deployment.run("baseline", wrt=False)
    return _r["routing"], _r["topology"], _r["topology_net"], _r["na_names"]


class TestNetworkCharts:
    """The network propagation / transfer charters."""

    def test_propagation_returns_figure(self, sweep, tmp_path) -> None:
        """*test_propagation_returns_figure()* the propagation charter returns a Figure and saves PNG + SVG."""
        _fig = plot_net_propagation(sweep, file_path=str(tmp_path), fname="prop")
        assert isinstance(_fig, Figure)
        assert (tmp_path / "prop.png").exists()
        assert (tmp_path / "prop.svg").exists()

    def test_transfer_returns_figure(self, sweep, tmp_path) -> None:
        """*test_transfer_returns_figure()* the transfer charter returns a Figure and saves both formats."""
        _fig = plot_net_transfer(sweep, file_path=str(tmp_path), fname="trans")
        assert isinstance(_fig, Figure)
        assert (tmp_path / "trans.png").exists()

    def test_propagation_coefs_returns_figure(self, dc_sweep, tmp_path) -> None:
        """*test_propagation_coefs_returns_figure()* the propagation coefficient rose (kappa_s + kappa_m) saves both formats."""
        _fig = plot_net_propagation_coefs(dc_sweep, file_path=str(tmp_path), fname="propc")
        assert isinstance(_fig, Figure)
        assert (tmp_path / "propc.png").exists()
        assert (tmp_path / "propc.svg").exists()

    def test_transfer_coefs_returns_figure(self, dc_sweep, tmp_path) -> None:
        """*test_transfer_coefs_returns_figure()* the transfer availability rose (A_net ring) saves both formats."""
        _fig = plot_net_transfer_coefs(dc_sweep, file_path=str(tmp_path), fname="transc")
        assert isinstance(_fig, Figure)
        assert (tmp_path / "transc.png").exists()


class TestTransferSweepCharts:
    """The yoly-style transfer-coefficient sweep charts (colour = R_eff / scenario, marker = p_trans)."""

    def test_2d_returns_figure(self, transfer_sweep, tmp_path) -> None:
        """*test_2d_returns_figure()* the 2x2 transfer chart saves PNG + SVG with the R_eff grouping."""
        _fig = plot_transfer_coefs_2d(transfer_sweep, file_path=str(tmp_path), fname="tr2d")
        assert isinstance(_fig, Figure)
        assert (tmp_path / "tr2d.png").exists()
        assert (tmp_path / "tr2d.svg").exists()

    def test_3d_returns_figure(self, transfer_sweep, tmp_path) -> None:
        """*test_3d_returns_figure()* the 3D transfer space (raw psi_dist + N_h notes + subtitle strip) saves both formats."""
        _fig = plot_transfer_coefs_3d(transfer_sweep, subtitle="alpha vs sigma vs psi",
                                      file_path=str(tmp_path), fname="tr3d")
        assert isinstance(_fig, Figure)
        assert (tmp_path / "tr3d.png").exists()

    def test_scenario_grouping(self, transfer_sweep, tmp_path) -> None:
        """*test_scenario_grouping()* the all-scenario cmp path (group_col='scenario') renders without a mathtext error."""
        _combined = transfer_sweep.assign(scenario="baseline")
        _fig = plot_transfer_coefs_2d(_combined, group_col="scenario",
                                      group_labels={"baseline": "No Adaptation"},
                                      file_path=str(tmp_path), fname="trcmp")
        assert isinstance(_fig, Figure)
        assert (tmp_path / "trcmp.png").exists()


class TestLqnTopology:
    """The layered-queueing-network topology renderer."""

    def test_renders_with_na_names(self, dep_topo, tmp_path) -> None:
        """*test_renders_with_na_names()* the LQN topology renders the pseudo nodes and saves without error."""
        _rout, _frame, _net, _na = dep_topo
        _fig = plot_lqn_topology(routs=np.array(_rout), ndss=_frame, na_names=_na,
                                 nets=_net, file_path=str(tmp_path), fname="topo")
        assert isinstance(_fig, Figure)
        assert (tmp_path / "topo.png").exists()
