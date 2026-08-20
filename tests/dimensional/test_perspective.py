# -*- coding: utf-8 -*-
"""
Module test_perspective.py
==========================

Unit checks for the CS-2 dimensional-coefficient overlay in `src.dimensional.perspective`.

These exercise the DASA coefficient glue on synthetic operating points (no simulator),
so they are fast and deterministic: the canonical coefficient family `{theta, sigma, eta, phi}`
(Equations 8.25 / 8.26), the two-submodel Network coefficients (Equations 8.22 to
8.24) with their binding rules, the architecture-level aggregate, and the
per-station pass-condition evidence.

    - **TestRelevance**: `mark_arch_relevance` selects the Table 8.14 ten-variable relevance list (one OUTPUT, epsilon / L_q / W_q dropped).
    - **TestPacsArtifact**: `analyse_arch_artifact` reproduces the closed-form coefficient values (theta = L/K, sigma = lambda W/K, eta = chi K/(c mu) with chi = (1 - eps) lambda, phi = M_act/M_buf).
    - **TestNetSubmodels**: `analyse_net_submodel` + `bind_prop` / `bind_trans` reproduce the propagation additive identity, the transfer MAX rule, and A_net = R_eff/R_prov.
    - **TestAggregate**: `aggregate_arch_dc` is sum-first-divide-after and honours an explicit phi^system.
    - **TestConditions**: `arch_node_conditions` flags the worst station per bound and skips NaN coefficients.
"""
# native python modules
import copy
import json
from pathlib import Path

# data types
from typing import Any, Dict, List

# testing framework
import pytest

# modules under test
from src.dimensional.perspective import (aggregate_arch_dc,
                                         analyse_net_submodel,
                                         analyse_arch_artifact, bind_prop,
                                         bind_trans, build_dim_schema,
                                         mark_arch_relevance,
                                         arch_node_conditions)
from src.io import load_method_cfg, load_profile

_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def mcfg() -> Dict[str, Any]:
    """*mcfg()* the dimensional method config (FDUs + coefficient specs)."""
    return load_method_cfg("dimensional")


@pytest.fixture(scope="module")
def schema(mcfg: Dict[str, Any]) -> Any:
    """*schema()* the shared 4-FDU {T, S, D, L} schema."""
    return build_dim_schema(mcfg)


@pytest.fixture()
def cmw_vars() -> Dict[str, Dict[str, Any]]:
    """*cmw_vars()* a fresh copy of the CMW components vars block (mutated per test)."""
    _cfg = load_profile(adaptation="baseline", perspective="components")
    _art = [_a for _a in _cfg.artifacts if _a.key == "CMW"][0]
    return copy.deepcopy(_art.vars)


@pytest.fixture(scope="module")
def net_vars() -> Dict[str, Dict[str, Dict[str, Any]]]:
    """*net_vars()* fresh propagation + transfer relevance-list vars blocks."""
    _doc = json.load((_ROOT / "data/config/profile/dflt.json").open(encoding="utf-8"))
    return {
        "prop": _doc["artifacts"]["net_propagation"]["vars"],
        "trans": _doc["artifacts"]["net_transfer"]["vars"],
    }


class TestRelevance:
    """mark_arch_relevance selects the Table 8.14 relevance list."""

    def test_drops_eps_and_q_vars(self, cmw_vars: Dict[str, Dict[str, Any]]) -> None:
        """*test_drops_eps_and_q_vars()* epsilon, L_q, W_q become irrelevant; one OUTPUT (W) remains."""
        mark_arch_relevance(cmw_vars)
        assert cmw_vars["\\epsilon_{CMW}"]["relevant"] is False
        assert cmw_vars["L_{q, CMW}"]["relevant"] is False
        assert cmw_vars["W_{q, CMW}"]["relevant"] is False
        _outs = [_k for _k, _v in cmw_vars.items()
                 if _v.get("_cat") == "OUT" and _v.get("relevant", True)]
        assert _outs == ["W_{CMW}"]

    def test_relevant_count_is_ten(self, cmw_vars: Dict[str, Dict[str, Any]]) -> None:
        """*test_relevant_count_is_ten()* ten relevant variables remain (yielding seven Pi-groups over three FDUs)."""
        mark_arch_relevance(cmw_vars)
        _rel = [_k for _k, _v in cmw_vars.items() if _v.get("relevant", True)]
        assert len(_rel) == 10


class TestPacsArtifact:
    """analyse_arch_artifact reproduces the closed-form coefficients."""

    def test_coef_values(self, cmw_vars: Dict[str, Dict[str, Any]],
                         schema: Any, mcfg: Dict[str, Any]) -> None:
        """*test_coef_values()* theta = L/K, sigma = lambda W/K, eta = chi K/(c mu), phi = M_act/M_buf with chi = (1 - eps) lambda."""
        _lam, _mu, _c, _K, _L, _W, _eps = 5.6, 21.8, 1.0, 78.0, 0.351, 0.062, 0.05
        _d = float(cmw_vars["d_{CMW}"]["_setpoint"])
        _mbuf = float(cmw_vars["M_{buf_{CMW}}"]["_setpoint"])
        _res = analyse_arch_artifact("CMW", cmw_vars, schema, mcfg["coefficients"],
                                     lam=_lam, mu=_mu, c=_c, K=_K, rho=0.26,
                                     L=_L, Lq=0.09, W=_W, Wq=0.015, eps=_eps)
        _chi = (1.0 - _eps) * _lam
        assert _res["theta"] == pytest.approx(_L / _K, rel=1e-6)
        assert _res["sigma"] == pytest.approx(_lam * _W / _K, rel=1e-6)
        assert _res["eta"] == pytest.approx(_chi * _K / (_c * _mu), rel=1e-6)
        assert _res["phi"] == pytest.approx((_L * _d) / _mbuf, rel=1e-6)

    def test_explicit_chi(self, cmw_vars: Dict[str, Dict[str, Any]],
                          schema: Any, mcfg: Dict[str, Any]) -> None:
        """*test_explicit_chi()* an explicit chi (the Deployment Tput) overrides the (1 - eps) lambda default."""
        _res = analyse_arch_artifact("CMW", cmw_vars, schema, mcfg["coefficients"],
                                     lam=5.0, mu=21.8, c=1.0, K=78.0, rho=0.2,
                                     L=0.3, Lq=0.05, W=0.05, Wq=0.01, eps=0.0, chi=4.2)
        assert _res["eta"] == pytest.approx(4.2 * 78.0 / (1.0 * 21.8), rel=1e-6)


class TestNetSubmodels:
    """The two-submodel Network coefficients and their binding rules."""

    def test_prop_additive_identity(self, net_vars: Dict[str, Any],
                                    schema: Any, mcfg: Dict[str, Any]) -> None:
        """*test_prop_additive_identity()* sigma_prop = kappa_s + kappa_m (Equation 8.22)."""
        _vars = copy.deepcopy(net_vars["prop"])
        _ls, _lm = 200.0, 647.885
        _tp = _ls / 231e6 + _lm / 300e6
        _res = analyse_net_submodel("propagation", _vars, schema,
                                    mcfg["coefficients_net_prop"],
                                    ops={"l_{s}": _ls, "l_{m}": _lm, "t_{prop}": _tp})
        _b = bind_prop(_res["values"])
        assert _b["sigma_prop"] == pytest.approx(_b["kappa_s"] + _b["kappa_m"], rel=1e-6)

    def test_trans_max_rule_and_a_net(self, net_vars: Dict[str, Any],
                                      schema: Any, mcfg: Dict[str, Any]) -> None:
        """*test_trans_max_rule_and_a_net()* sigma_trans = MAX(beta_src, beta_cl, psi_dist); A_net = R_eff/R_prov."""
        _vars = copy.deepcopy(net_vars["trans"])
        _reff, _us, _nnet, _F = 67.5e6, 1e6, 500, 159.6e6
        _upeers = (_nnet + 1) * _us
        _ttrans = max(_F / _us, _nnet * _F / _upeers)
        _res = analyse_net_submodel("transfer", _vars, schema,
                                    mcfg["coefficients_net_trans"],
                                    ops={"R_{eff}": _reff, "u_{peers}": _upeers,
                                         "t_{trans}": _ttrans, "N_{h}": 2.6})
        _b = bind_trans(_res["values"])
        assert _b["sigma_trans"] == pytest.approx(max(_b["beta_src"], _b["beta_cl"], _b["psi_dist"]))
        assert _b["a_net"] == pytest.approx(_reff / 100e6, rel=1e-6)

    def test_psi_dist_consumes_n_h(self, net_vars: Dict[str, Any],
                                   schema: Any, mcfg: Dict[str, Any]) -> None:
        """*test_psi_dist_consumes_n_h()* psi_dist scales inversely with the simulated hop count N_h."""
        _ops = {"R_{eff}": 67.5e6, "u_{peers}": 501e6, "t_{trans}": 159.6,
                "N_{h}": 2.6}
        _low = bind_trans(analyse_net_submodel(
            "transfer", copy.deepcopy(net_vars["trans"]), schema,
            mcfg["coefficients_net_trans"], ops=_ops)["values"])["psi_dist"]
        _ops_hi = dict(_ops, **{"N_{h}": 5.2})
        _high = bind_trans(analyse_net_submodel(
            "transfer", copy.deepcopy(net_vars["trans"]), schema,
            mcfg["coefficients_net_trans"], ops=_ops_hi)["values"])["psi_dist"]
        # doubling N_h halves psi_dist (psi_dist = N_net F R_eff / (N_h p_trans u_peers))
        assert _high == pytest.approx(_low / 2.0, rel=1e-6)


class TestAggregate:
    """aggregate_arch_dc is sum-first-divide-after."""

    def _rows(self) -> List[Dict[str, Any]]:
        """*_rows()* two synthetic stations with raw blocks for the aggregate."""
        return [
            {"key": "A", "theta": 0.1, "sigma": 0.1, "eta": 2.0, "phi": 0.1, "rho": 0.3,
             "raw": {"lam": 5.0, "mu": 20.0, "c": 1.0, "K": 78.0, "L": 1.0, "W": 0.1,
                     "chi": 5.0, "m_act": 100.0, "m_buf": 1000.0}},
            {"key": "B", "theta": 0.2, "sigma": 0.2, "eta": 4.0, "phi": 0.2, "rho": 0.5,
             "raw": {"lam": 8.0, "mu": 25.0, "c": 2.0, "K": 78.0, "L": 2.0, "W": 0.2,
                     "chi": 8.0, "m_act": 300.0, "m_buf": 1000.0}},
        ]

    def test_sum_first(self) -> None:
        """*test_sum_first()* theta_arch = sum(L)/sum(K), eta_arch = sum(chi K)/sum(mu c)."""
        _arch = aggregate_arch_dc(self._rows())
        assert _arch["theta_arch"] == pytest.approx((1.0 + 2.0) / (78.0 + 78.0))
        _eta = (5.0 * 78.0 + 8.0 * 78.0) / (20.0 * 1.0 + 25.0 * 2.0)
        assert _arch["eta_arch"] == pytest.approx(_eta)
        assert _arch["phi_arch"] == pytest.approx((100.0 + 300.0) / (1000.0 + 1000.0))

    def test_phi_system_override(self) -> None:
        """*test_phi_system_override()* an explicit phi_system replaces the summed memory ratio (Deployment)."""
        _arch = aggregate_arch_dc(self._rows(), phi_system=0.42)
        assert _arch["phi_arch"] == pytest.approx(0.42)


class TestConditions:
    """arch_node_conditions flags bounds and skips NaN coefficients."""

    def test_binding_and_breach(self) -> None:
        """*test_binding_and_breach()* the worst rho station is reported; a rho above 0.65 makes all_within False."""
        _rows = [
            {"key": "A", "theta": 0.1, "sigma": 0.1, "eta": 2.0, "phi": 0.1, "rho": 0.30},
            {"key": "B", "theta": 0.2, "sigma": 0.2, "eta": 4.0, "phi": 0.2, "rho": 0.80},
        ]
        _cond = arch_node_conditions(_rows)
        assert _cond["binding"]["rho"]["node"] == "B"
        assert _cond["all_within"] is False

    def test_skips_nan_phi(self) -> None:
        """*test_skips_nan_phi()* a NaN per-station phi (Deployment) is skipped, not treated as a breach."""
        _rows = [
            {"key": "A", "theta": 0.1, "sigma": 0.1, "eta": 2.0, "phi": float("nan"), "rho": 0.30},
        ]
        _cond = arch_node_conditions(_rows)
        assert "phi" not in _cond["binding"]
        assert _cond["all_within"] is True
