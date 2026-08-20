# -*- coding: utf-8 -*-
"""
Module test_network.py
======================

Checks for the Network Monte-Carlo registry-resolution walk in `src.stochastic.network`.

    - **TestSimulateSplit** the realised wired fraction is bounded, hits the pure compositions exactly, the hop count `N_h` is a path of >= 2 vertices and rises as the registry-hit probability falls, and the walk is seed-reproducible.
    - **TestNetworkPerspective** the stochastic Network perspective surfaces `N_h` (the dimensional psi_dist input) and it is scenario-dependent (E1 registry collapse lengthens the path).

A small population / step budget keeps each case sub-second; the production walk
runs 500 peers x 60 steps from `simulate_split`'s defaults.
"""
# testing framework
import pytest

# module under test
from src.stochastic.network import SplitResult, simulate_split

# small, fast walk for the unit tests
_N = 80
_STEPS = 20


class TestSimulateSplit:
    """The realised wired / wireless path split."""

    def test_all_stationary_fully_wired(self) -> None:
        """*test_all_stationary_fully_wired()* a 100 % stationary composition realises frac_wired == 1.0."""
        _r = simulate_split(_N, 0, seed=42, steps=_STEPS, n_total=_N)
        assert isinstance(_r, SplitResult)
        assert _r.frac_wired == pytest.approx(1.0)

    def test_all_mobile_fully_wireless(self) -> None:
        """*test_all_mobile_fully_wireless()* a 100 % mobile composition realises frac_wired == 0.0."""
        _r = simulate_split(0, _N, seed=42, steps=_STEPS, n_total=_N)
        assert _r.frac_wired == pytest.approx(0.0)

    def test_mixed_in_unit_interval(self) -> None:
        """*test_mixed_in_unit_interval()* a 50/50 composition realises a fraction strictly inside (0, 1), near the closed-form (n_s/N)^2 = 0.25."""
        _r = simulate_split(_N // 2, _N // 2, seed=42, steps=_STEPS, n_total=_N)
        assert 0.0 < _r.frac_wired < 1.0
        assert _r.frac_wired == pytest.approx(0.25, abs=0.25)

    def test_seed_reproducible(self) -> None:
        """*test_seed_reproducible()* the same seed gives the same fraction across a cache clear."""
        _a = simulate_split(_N // 2, _N // 2, seed=7, steps=_STEPS, n_total=_N)
        simulate_split.cache_clear()
        _b = simulate_split(_N // 2, _N // 2, seed=7, steps=_STEPS, n_total=_N)
        assert _a.frac_wired == pytest.approx(_b.frac_wired)

    def test_hop_count_at_least_two(self) -> None:
        """*test_hop_count_at_least_two()* the realised hop count (the dimensional psi_dist input) is a path of at least two vertices."""
        _r = simulate_split(_N // 2, _N // 2, hit_prob=0.60, seed=42, steps=_STEPS, n_total=_N)
        assert _r.n_h_mean >= 2.0

    def test_low_hit_lengthens_path(self) -> None:
        """*test_low_hit_lengthens_path()* a low registry-hit probability (E1 collapse) gives a longer forwarding chain than the baseline hit rate."""
        _base = simulate_split(_N // 2, _N // 2, hit_prob=0.60, seed=42, steps=_STEPS, n_total=_N)
        _e1 = simulate_split(_N // 2, _N // 2, hit_prob=0.10, seed=42, steps=_STEPS, n_total=_N)
        assert _e1.n_h_mean > _base.n_h_mean


class TestNetworkPerspective:
    """The stochastic Network perspective surfaces the realised hop count."""

    def test_n_h_in_outputs(self) -> None:
        """*test_n_h_in_outputs()* the stochastic network row + sweep carry n_h (the dimensional coefficient input); the analytic path does not (no walk)."""
        from src.perspectives import network
        _st = network.run("baseline", wrt=False, method="stochastic", seed=42)
        assert "n_h" in _st["network"].columns
        assert "n_h" in _st["sweep"].columns
        assert float(_st["network"].iloc[0]["n_h"]) >= 2.0
        _an = network.run("baseline", wrt=False, method="analytic")
        assert "n_h" not in _an["network"].columns

    def test_n_h_scenario_dependent(self) -> None:
        """*test_n_h_scenario_dependent()* E1's registry collapse (SR% 0.60 -> 0.10) lengthens the lookup path, so its N_h exceeds the baseline N_h."""
        from src.perspectives import network
        _base = float(network.run("baseline", wrt=False, method="stochastic", seed=42)
                      ["network"].iloc[0]["n_h"])
        _e1 = float(network.run("E1", wrt=False, method="stochastic", seed=42)
                    ["network"].iloc[0]["n_h"])
        assert _e1 > _base + 1.0
