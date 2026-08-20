# -*- coding: utf-8 -*-
"""
Module test_deployment.py
=========================

Checks for the Deployment perspective solver in `src.perspectives.deployment`.

    - **TestRun** the run contract: the MDB_w binding, the Proc-CPU E1 trigger, the pseudo-node list.
    - **TestStochastic** the lqsim method runs, binds at MDB_w, keeps the measured Proc-CPU anchor, and is seed-reproducible.
    - **TestMethodSwitch** the dimensional method returns the simulated result plus a DC overlay; an unknown method raises ValueError.
"""
# testing framework
import pytest

# module under test
from src.perspectives import deployment


class TestRun:
    """The deployment run contract."""

    def test_baseline_binding(self) -> None:
        """*test_baseline_binding()* baseline binds at MDB_w (~0.255) with the 0.2515 Proc-CPU anchor, no adaptation."""
        _r = deployment.run("baseline", wrt=False)
        _row = _r["network"].iloc[0]
        assert _row["binding_station"] == "MDB_{w}"
        assert float(_row["binding_rho"]) == pytest.approx(0.255, abs=3e-3)
        assert float(_row["rho_proc"]) == pytest.approx(0.2515)
        assert _r["requirements"]["adapt_needed"] is False

    def test_e1_proc_cpu_trigger(self) -> None:
        """*test_e1_proc_cpu_trigger()* E1 breaches the Proc-CPU ceiling (0.66 > 0.57) so adaptation fires."""
        _r = deployment.run("E1", wrt=False)
        _op = _r["requirements"]["operating"]
        assert _op["pass"] is False
        assert float(_op["rho_proc"]) == pytest.approx(0.66)
        assert _r["requirements"]["adapt_needed"] is True

    def test_pseudo_na_names(self) -> None:
        """*test_pseudo_na_names()* the four solver-only pseudo nodes are flagged for not-applicable rendering."""
        _r = deployment.run("baseline", wrt=False)
        assert set(_r["na_names"]) == {"PEERS", "NET", "Proc_{peers}", "Proc_{NET}"}

    def test_topology_square_routing(self) -> None:
        """*test_topology_square_routing()* the topology carries an 11-node frame and an 11x11 routing matrix."""
        _r = deployment.run("baseline", wrt=False)
        assert len(_r["topology"]) == 11
        assert len(_r["routing"]) == 11


class TestStochastic:
    """The lqsim layered-simulation method."""

    def test_baseline_binding(self) -> None:
        """*test_baseline_binding()* the lqsim baseline binds at MDB_w (~0.23, throttled below the flow 0.255) and keeps the 0.2515 Proc-CPU anchor, no adaptation."""
        _r = deployment.run("baseline", wrt=False, method="stochastic", seed=42)
        _row = _r["network"].iloc[0]
        assert _row["binding_station"] == "MDB_{w}"
        assert 0.18 < float(_row["binding_rho"]) < 0.28
        assert float(_row["rho_proc"]) == pytest.approx(0.2515)
        assert _r["requirements"]["adapt_needed"] is False

    def test_e1_proc_cpu_trigger(self) -> None:
        """*test_e1_proc_cpu_trigger()* the lqsim E1 keeps the measured Proc-CPU breach (0.66 > 0.57) so adaptation fires."""
        _r = deployment.run("E1", wrt=False, method="stochastic", seed=42)
        assert float(_r["network"].iloc[0]["rho_proc"]) == pytest.approx(0.66)
        assert _r["requirements"]["adapt_needed"] is True

    def test_t_deployment_inflated(self) -> None:
        """*test_t_deployment_inflated()* the lqsim per-request time exceeds the contention-free analytic reading (queue inflation)."""
        _st = float(deployment.run("baseline", wrt=False, method="stochastic", seed=42)
                    ["network"].iloc[0]["t_deployment"])
        _an = float(deployment.run("baseline", wrt=False, method="analytic")
                    ["network"].iloc[0]["t_deployment"])
        assert _st > _an

    def test_seed_reproducible(self) -> None:
        """*test_seed_reproducible()* the same seed gives the same E1 binding utilisation (pure run)."""
        _a = float(deployment.run("E1", wrt=False, method="stochastic", seed=42)
                   ["network"].iloc[0]["binding_rho"])
        _b = float(deployment.run("E1", wrt=False, method="stochastic", seed=42)
                   ["network"].iloc[0]["binding_rho"])
        assert _a == pytest.approx(_b)


class TestMethodSwitch:
    """The analytic / stochastic / dimensional seam."""

    def test_dimensional_overlay(self) -> None:
        """*test_dimensional_overlay()* the dimensional method returns the lqsim result plus a DC overlay (theta / sigma / eta + phi^system)."""
        _r = deployment.run("baseline", wrt=False, method="dimensional")
        assert _r["dc"] is not None
        _cols = set(_r["dc"]["nodes"].columns)
        assert {"key", "theta", "sigma", "eta"}.issubset(_cols)
        assert _r["dc"]["phi_system"] <= 1.0

    def test_unknown_method_raises(self) -> None:
        """*test_unknown_method_raises()* an unrecognised method raises ValueError."""
        with pytest.raises(ValueError):
            deployment.run("baseline", wrt=False, method="nope")
