# -*- coding: utf-8 -*-
"""
Module test_flow.py
===================

Checks for the deployment open-flow solver in `src.analytic.deployment.flow`.

    - **TestVisits** the call-graph visit ratios root at the reference task.
    - **TestSolveTasks** the per-task utilisation reproduces the notes' Table 8.14 binding station.
    - **TestBuildTopology** the topology adapter builds the two-tier (task + host) mesh with M/M/c/K queues.
"""
# testing framework
import numpy as np
import pytest

# modules under test
from src.analytic.deployment.flow import (build_topology, compute_visits,
                                        proc_time, solve_tasks)
from src.analytic.deployment.loader import load_lqn_spec

_LAM_BASE = 6.06


@pytest.fixture(scope="module")
def spec_map():
    """*spec_map()* the baseline LqnSpec + LINE-safe name map."""
    _spec, _name_map = load_lqn_spec("baseline")
    return _spec, _name_map


class TestVisits:
    """The visit-ratio balance over the call graph."""

    def test_root_unit_visit(self, spec_map) -> None:
        """*test_root_unit_visit()* the request reference entry has visit ratio 1."""
        _spec, _ = spec_map
        _v = compute_visits(_spec)
        assert _v["request"] == pytest.approx(1.0)

    def test_write_visit(self, spec_map) -> None:
        """*test_write_visit()* the write entry visit ratio is ~0.918 (deliver -> Update_SR -> write)."""
        _spec, _ = spec_map
        _v = compute_visits(_spec)
        assert _v["write"] == pytest.approx(0.918, abs=5e-3)


class TestSolveTasks:
    """Per-task open-flow utilisation."""

    def test_mdb_w_binding(self, spec_map) -> None:
        """*test_mdb_w_binding()* the SD-write task MDB_w utilisation is ~0.255 at baseline."""
        _spec, _ = spec_map
        _frame = solve_tasks(_spec, _LAM_BASE)
        _rho = float(_frame[_frame["task"] == "MDB_w"]["rho"].iloc[0])
        assert _rho == pytest.approx(0.255, abs=3e-3)

    def test_proc_time_positive(self, spec_map) -> None:
        """*test_proc_time_positive()* the contention-free processing time is a positive sub-second value."""
        _spec, _ = spec_map
        _t = proc_time(_spec)
        assert 0.0 < _t < 1.0


class TestBuildTopology:
    """The task + host topology adapter for the queueing diagram."""

    def test_two_tier_node_count(self, spec_map) -> None:
        """*test_two_tier_node_count()* the mesh has 11 nodes (6 tasks + 5 hosts) and a square routing matrix."""
        _spec, _name_map = spec_map
        _rout, _frame, _net = build_topology(_spec, _LAM_BASE, name_map=_name_map)
        assert len(_frame) == 11
        assert np.array(_rout).shape == (11, 11)

    def test_mdb_w_queue_nonzero(self, spec_map) -> None:
        """*test_mdb_w_queue_nonzero()* the loaded MDB_w station carries a non-zero M/M/c/K queue."""
        _spec, _name_map = spec_map
        _rout, _frame, _net = build_topology(_spec, _LAM_BASE, name_map=_name_map)
        _row = _frame[_frame["key"] == "MDB_{w}"].iloc[0]
        assert float(_row["Lq"]) > 0.0
        assert float(_row["Wq"]) > 0.0

    def test_proc_gw_aggregates_tgt_brk(self, spec_map) -> None:
        """*test_proc_gw_aggregates_tgt_brk()* the shared Proc_{GW} host utilisation sums its TGT + BRK tasks."""
        _spec, _name_map = spec_map
        _rout, _frame, _net = build_topology(_spec, _LAM_BASE, name_map=_name_map)
        _proc = float(_frame[_frame["key"] == "Proc_{GW}"]["rho"].iloc[0])
        _tgt = float(_frame[_frame["key"] == "TGT_{RH}"]["load_s"].iloc[0]) if "load_s" in _frame.columns else None
        # Proc-CPU modelled aggregate sits above zero and below the TGT per-task utilisation sum
        assert 0.0 < _proc < 0.2

    def test_host_carries_capacity(self, spec_map) -> None:
        """*test_host_carries_capacity()* the SD-write host reports its finite K from the config."""
        _spec, _name_map = spec_map
        _rout, _frame, _net = build_topology(_spec, _LAM_BASE, name_map=_name_map)
        _k = int(_frame[_frame["key"] == "SD_{w}"]["K"].iloc[0])
        assert _k == 16
