# -*- coding: utf-8 -*-
"""
Module test_network.py
======================

Checks for the Network perspective solver in `src.perspectives.network`.

    - **TestRun** the run contract: A_net availability, the E1 surge trigger, traditional sweep columns.
    - **TestMethodSwitch** the dimensional method returns the simulated result plus the two-submodel DC overlay; an unknown method raises ValueError.

The Monte-Carlo stochastic method is covered (fast) in `tests/stochastic/test_network.py`; the full `network.run(method="stochastic")` integration runs once in `tests/methods/test_stochastic.py`.
"""
# testing framework
import pytest

# module under test
from src.perspectives import network


class TestRun:
    """The network run contract."""

    def test_baseline_availability(self) -> None:
        """*test_baseline_availability()* baseline A_net is 67.5% and R1 passes with no adaptation."""
        _r = network.run("baseline", wrt=False)
        _row = _r["network"].iloc[0]
        assert float(_row["a_net_pct"]) == pytest.approx(67.5, abs=0.1)
        assert _r["requirements"]["R1"]["pass"] is True
        assert _r["requirements"]["adapt_needed"] is False

    def test_e1_surge_triggers(self) -> None:
        """*test_e1_surge_triggers()* E1 shifts the composition to the all-mobile tail so A_net drops to 35% (< 60%) and the Availability detection fires; v(art) also breaches but is evidence only (performance never DETECTs)."""
        _r = network.run("E1", wrt=False)
        _req = _r["requirements"]
        assert float(_r["network"].iloc[0]["a_net_pct"]) == pytest.approx(35.0, abs=0.1)
        assert _req["detected"] is True
        assert _req["detection_axis"] == "A_net"
        assert _req["performance"]["detect"] is False
        assert _req["adapt_needed"] is True

    def test_mobility_floor(self) -> None:
        """*test_mobility_floor()* the sweep reaches the 35% all-mobile availability floor."""
        _r = network.run("baseline", wrt=False)
        assert float(_r["network"].iloc[0]["min_a_net_pct"]) == pytest.approx(35.0, abs=0.1)

    def test_sweep_is_traditional(self) -> None:
        """*test_sweep_is_traditional()* the sweep carries the dimensional columns and no DASA coefficient."""
        _r = network.run("baseline", wrt=False)
        _cols = set(_r["sweep"].columns)
        assert {"r_eff", "t_prop", "t_trans", "l_s", "l_m"} <= _cols
        assert "sigma_trans" not in _cols


class TestMethodSwitch:
    """The analytic / stochastic / dimensional seam."""

    def test_dimensional_overlay(self) -> None:
        """*test_dimensional_overlay()* the dimensional method returns the simulated result plus the two-submodel DC overlay (sigma_prop = kappa_s + kappa_m)."""
        _r = network.run("baseline", wrt=False, method="dimensional")
        assert _r["dc"] is not None
        _b = _r["dc"]["propagation"]["bind"]
        assert _b["sigma_prop"] == pytest.approx(_b["kappa_s"] + _b["kappa_m"], rel=1e-6)
        assert 0.0 < _r["dc"]["transfer"]["bind"]["a_net"] <= 1.0

    def test_unknown_method_raises(self) -> None:
        """*test_unknown_method_raises()* an unrecognised method raises ValueError."""
        with pytest.raises(ValueError):
            network.run("baseline", wrt=False, method="nope")


class TestTransferSweep:
    """The transfer-coefficient sweep for the network yoly (`transfer_coef_sweep`)."""

    def test_columns_and_packet_swing(self) -> None:
        """*test_columns_and_packet_swing()* the sweep carries the transfer coefficients, and the binding stall scales inversely with packet size (smaller p_trans -> more packets -> larger MAX)."""
        _df = network.transfer_coef_sweep(
            "baseline", r_eff_grid=[1.0e8], n_h_grid=[3], f_grid=[1.596e8],
            p_trans_grid=[2.56e5, 2.0e6])
        assert {"sigma_trans", "max_trans", "alpha_trans", "psi_dist",
                "p_trans_kb"} <= set(_df.columns)
        _small = float(_df[_df["p_trans_bits"] == 2.56e5]["max_trans"].iloc[0])
        _large = float(_df[_df["p_trans_bits"] == 2.0e6]["max_trans"].iloc[0])
        assert _small > _large

    def test_alpha_trans_is_rate_ratio(self) -> None:
        """*test_alpha_trans_is_rate_ratio()* alpha_trans = R_prov / R_eff, so it rises as the effective rate drops."""
        _df = network.transfer_coef_sweep(
            "baseline", r_eff_grid=[1.0e8, 3.5e7], n_h_grid=[2], f_grid=[1.596e8],
            p_trans_grid=[2.56e5])
        _fast = float(_df[_df["r_eff_mbps"] == 100.0]["alpha_trans"].iloc[0])
        _slow = float(_df[_df["r_eff_mbps"] == 35.0]["alpha_trans"].iloc[0])
        assert _slow > _fast
        assert _fast == pytest.approx(1.0, abs=1e-6)
