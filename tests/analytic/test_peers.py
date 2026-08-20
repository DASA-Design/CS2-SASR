# -*- coding: utf-8 -*-
"""
Module test_peers.py
==================

Checks for the traditional P2P network model in `src.analytic.peers` and its config
loader `src.io.load_net_params`.

    - **TestSplitPath** the wired / wireless path split is the stationary-fraction squared.
    - **TestTransfer** the transfer formulas (R_eff, u_peers, t_trans, A_net) match the §8.4.1.1 equations.
    - **TestEvaluatePoint** the full reading is traditional-only and surge scales the payload, not A_net.
    - **TestLoadNetParams** the IO loader reads the relevance-list setpoints + the per-scenario surge / sweep.
"""
# testing framework
import pytest

# modules under test
from src.analytic.peers import (NetParams, calc_a_net, calc_r_eff, calc_t_prop,
                             calc_t_trans, calc_u_peers, evaluate_point,
                             split_path)
from src.io import load_net_params

_PARAMS = NetParams(c0=3.0e8, l_hop=847.885, v_s=2.31e8, v_m=3.0e8,
                    f_bits=159.6e6, n_net=500, r_prov=1.0e8, r_eth=1.0e8,
                    r_wifi=3.5e7, u_s=1.0e6, d_min=1.0e6)


class TestSplitPath:
    """The wired/wireless split is the closed-form of the per-hop classify rule."""

    def test_all_stationary_wired(self) -> None:
        """*test_all_stationary_wired()* all-stationary puts the whole path on the wired medium."""
        _l_s, _l_m = split_path(800.0, 500, 0)
        assert _l_s == pytest.approx(800.0)
        assert _l_m == pytest.approx(0.0)

    def test_all_mobile_wireless(self) -> None:
        """*test_all_mobile_wireless()* all-mobile puts the whole path on the wireless medium."""
        _l_s, _l_m = split_path(800.0, 0, 500)
        assert _l_s == pytest.approx(0.0)
        assert _l_m == pytest.approx(800.0)

    def test_half_gives_quarter_wired(self) -> None:
        """*test_half_gives_quarter_wired()* a 50/50 mix is (1/2)^2 = 1/4 wired."""
        _l_s, _l_m = split_path(800.0, 250, 250)
        assert _l_s == pytest.approx(200.0)
        assert _l_m == pytest.approx(600.0)


class TestTransfer:
    """The transfer submodel formulas (Equations 8.11 / 8.12 / 8.13)."""

    def test_r_eff_5050(self) -> None:
        """*test_r_eff_5050()* the 50/50 effective rate is 67.5 Mbps."""
        assert calc_r_eff(250, 250, 1.0e8, 3.5e7) == pytest.approx(6.75e7)

    def test_a_net_baseline(self) -> None:
        """*test_a_net_baseline()* baseline availability is 0.675."""
        assert calc_a_net(6.75e7, 1.0e8) == pytest.approx(0.675)

    def test_a_net_all_mobile_floor(self) -> None:
        """*test_a_net_all_mobile_floor()* the all-mobile availability floor is 0.35."""
        assert calc_a_net(calc_r_eff(0, 500, 1.0e8, 3.5e7), 1.0e8) == pytest.approx(0.35)

    def test_u_peers_symmetric(self) -> None:
        """*test_u_peers_symmetric()* the aggregate pool is (N_net + 1) * u_s."""
        assert calc_u_peers(1.0e6, 500) == pytest.approx(501e6)

    def test_t_trans_source_binds(self) -> None:
        """*test_t_trans_source_binds()* with d_min = u_s the source upload binds at F / u_s."""
        _t, _con = calc_t_trans(159.6e6, 1.0e6, 1.0e6, 501e6, 500)
        assert _t == pytest.approx(159.6)
        assert _con in ("t_s", "t_client")

    def test_t_prop_per_medium_sum(self) -> None:
        """*test_t_prop_per_medium_sum()* propagation is the per-medium transit-time sum."""
        assert calc_t_prop(200.0, 600.0, 2.31e8, 3.0e8) == pytest.approx(200.0 / 2.31e8 + 600.0 / 3.0e8)


class TestEvaluatePoint:
    """The composed reading is traditional-only; surge scales the payload, not A_net."""

    def test_traditional_keys_only(self) -> None:
        """*test_traditional_keys_only()* the reading carries the dimensional quantities and no DASA coefficient."""
        _pt = evaluate_point(_PARAMS, 250, 250, surge=1.0)
        for _k in ("t_prop", "t_trans", "r_eff", "a_net", "t_net", "t_s", "l_s"):
            assert _k in _pt
        for _k in ("sigma_trans", "sigma_prop", "beta_src", "kappa_s", "psi_dist"):
            assert _k not in _pt

    def test_a_net_5050(self) -> None:
        """*test_a_net_5050()* the 50/50 reading carries A_net = 0.675."""
        _pt = evaluate_point(_PARAMS, 250, 250, surge=1.0)
        assert _pt["a_net"] == pytest.approx(0.675)

    def test_surge_scales_t_trans(self) -> None:
        """*test_surge_scales_t_trans()* the surge multiplies the payload, so t_trans scales with it."""
        _base = evaluate_point(_PARAMS, 250, 250, surge=1.0)
        _e1 = evaluate_point(_PARAMS, 250, 250, surge=2.5)
        assert _e1["t_trans"] == pytest.approx(2.5 * _base["t_trans"])

    def test_a_net_surge_invariant(self) -> None:
        """*test_a_net_surge_invariant()* A_net is composition-driven and does not move with the surge."""
        _base = evaluate_point(_PARAMS, 250, 250, surge=1.0)
        _e1 = evaluate_point(_PARAMS, 250, 250, surge=2.5)
        assert _e1["a_net"] == pytest.approx(_base["a_net"])

    def test_f_band_and_local_scope(self) -> None:
        """*test_f_band_and_local_scope()* an F range gives a band (t_net_lo < t_net_hi, headline t_net = t_net_hi) and u_peers is the local (N_h + 1) * u_s pool (6e6), not the 500-node federation."""
        _p = NetParams(c0=3.0e8, l_hop=847.885, v_s=2.31e8, v_m=3.0e8,
                       f_bits=159.6e6, n_net=500, r_prov=1.0e8, r_eth=1.0e8,
                       r_wifi=3.5e7, u_s=1.0e6, d_min=1.0e6,
                       n_h=5, f_min=256000.0, f_max=159.6e6)
        _pt = evaluate_point(_p, 250, 250, surge=1.0)
        assert _pt["t_net_lo"] < _pt["t_net_hi"]
        assert _pt["t_net"] == pytest.approx(_pt["t_net_hi"])
        assert _pt["u_peers"] == pytest.approx(6.0e6)


class TestLoadNetParams:
    """The centralised src.io config -> NetParams + scenario levers loader."""

    def test_returns_params_and_env(self) -> None:
        """*test_returns_params_and_env()* the loader returns a NetParams and an env with surge / composition / sweep."""
        _params, _env = load_net_params("baseline")
        assert isinstance(_params, NetParams)
        assert set(_env.keys()) >= {"surge", "composition", "sweep"}

    def test_baseline_constants(self) -> None:
        """*test_baseline_constants()* the loaded constants match the config (F, R_prov, R_wifi, N_net)."""
        _params, _ = load_net_params("baseline")
        assert _params.f_bits == pytest.approx(159.6e6)
        assert _params.r_prov == pytest.approx(1.0e8)
        assert _params.r_wifi == pytest.approx(3.5e7)
        assert _params.n_net == 500

    def test_e1_surge(self) -> None:
        """*test_e1_surge()* E1 carries the 2.5x payload surge; baseline is unity."""
        _, _base = load_net_params("baseline")
        _, _e1 = load_net_params("E1")
        assert _base["surge"] == pytest.approx(1.0)
        assert _e1["surge"] == pytest.approx(2.5)

    def test_sweep_five_compositions(self) -> None:
        """*test_sweep_five_compositions()* the mobility sweep has the five stationary/mobile splits."""
        _, _env = load_net_params("baseline")
        assert len(_env["sweep"]) == 5

    def test_n_h_and_f_range(self) -> None:
        """*test_n_h_and_f_range()* the loader reads the local hop count N_h = 5 and the shared-file band F in [32 kB, 19.95 MB]."""
        _params, _ = load_net_params("baseline")
        assert _params.n_h == 5
        assert _params.f_min == pytest.approx(256000.0)
        assert _params.f_max == pytest.approx(159.6e6)

    def test_e1_composition_all_mobile(self) -> None:
        """*test_e1_composition_all_mobile()* E1 shifts the composition to the all-mobile tail (0 / 500)."""
        _, _e1 = load_net_params("E1")
        assert _e1["composition"] == {"n_s": 0, "n_m": 500}
