# -*- coding: utf-8 -*-
"""
Module test_loader.py
=====================

Checks for the deployment config -> LqnSpec loader in `src.analytic.deployment.loader`.

    - **TestLoadLqnSpec** the loader assembles the hosts / tasks / entries with host capacities and a name map.
    - **TestWorkload** the per-scenario workload carries lambda_req + the Proc-CPU anchor.
"""
# testing framework
import pytest

# modules under test
from src.analytic.deployment.loader import (load_deployment_workload,
                                          load_lqn_spec, safe_name)
from src.line.layered import LqnSpec


class TestLoadLqnSpec:
    """The config -> LqnSpec assembly."""

    def test_returns_spec_and_map(self) -> None:
        """*test_returns_spec_and_map()* the loader returns an LqnSpec and a LINE-safe -> LaTeX name map."""
        _spec, _name_map = load_lqn_spec("baseline")
        assert isinstance(_spec, LqnSpec)
        assert _name_map["MDB_w"] == "MDB_{w}"

    def test_host_capacity_threaded(self) -> None:
        """*test_host_capacity_threaded()* the SD-write host carries its finite K = 16 from the config."""
        _spec, _ = load_lqn_spec("baseline")
        _sd_w = [_h for _h in _spec.hosts if _h.name == "SD_w"][0]
        assert _sd_w.K == 16

    def test_safe_name_strips_braces(self) -> None:
        """*test_safe_name_strips_braces()* the LINE-safe sanitiser drops LaTeX braces."""
        assert safe_name("Proc_{GW}") == "Proc_GW"


class TestWorkload:
    """The per-scenario workload anchors."""

    def test_baseline_workload(self) -> None:
        """*test_baseline_workload()* baseline carries lambda_req = 6.06 and the 0.2515 Proc-CPU anchor."""
        _wl = load_deployment_workload("baseline")
        assert _wl["lambda_req"] == pytest.approx(6.06)
        assert _wl["proc_cpu"] == pytest.approx(0.2515)

    def test_e1_proc_cpu_anchor(self) -> None:
        """*test_e1_proc_cpu_anchor()* E1 carries the 0.66 measured Proc-CPU anchor (the trigger)."""
        _wl = load_deployment_workload("E1")
        assert _wl["proc_cpu"] == pytest.approx(0.66)
