# -*- coding: utf-8 -*-
"""
Module network.py
=================

Network perspective solver for the CS-2 SASR case study.

Evaluates the analytic P2P network model (`src.network.model`) for one scenario:
the propagation submodel (`t_prop`, the medium-slowdown `sigma_prop`) and the
transfer submodel (`t_trans`, availability `A_net = R_eff / R_prov`, performance
`sigma_trans`). The end-to-end network time is `t_net = t_prop + t_trans`. It
emits the R1 / R2 verdict (R1 Availability = `A_net% >= 60`; R2 Performance =
relative response-time change `v(art) <= 0.2`) and the 5-point mobility-composition
availability sweep. This is one of the three perspective solvers the analytic
method runner composes.

The mobility composition (`n_s` stationary / `n_m` mobile) is the network's primary
lever: it sets `R_eff` and so `A_net`. The headline reading uses the composition
setpoint; the sweep shows the availability envelope down to the all-mobile floor.
The E1 / E3 offered-load surge scales the payload `F` (the amount of transmittable
data), inflating `t_trans` and the `v(art)` reading; it does not move `A_net`.

The `method` switch keeps the analytic / stochastic / dimensional seam: this
session implements `analytic`; the other methods raise a clear `NotImplementedError`.

Public API:
    - `run(scn, wrt, *, method)` standard perspective-solver contract.
    - `main()` CLI entry point.

CLI::

    python -m src.perspectives.network --scenario baseline
    python -m src.perspectives.network --all
"""
# native python modules
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# scientific stack
import pandas as pd

# local modules
from src.analytic import (NetParams, calc_a_net, calc_r_eff, calc_t_trans,
                          calc_u_peers, check_reqs, evaluate_point, v_art)
from src.dimensional.perspective import (analyse_net_submodel, bind_prop,
                                         bind_trans, build_dim_schema)
from src.io import (load_method_cfg, load_net_params, load_network_profile,
                    load_sr_hit)
from src.stochastic.network import simulate_split

# R1 availability reference: the freshness-of-delivery floor A_net >= 60% (data/reference/baseline.json)
_A_NET_FLOOR = 0.60

_ROOT = Path(__file__).resolve().parents[2]
_RESULTS_BASE = _ROOT / "data" / "results"

_SCENARIOS = ("baseline", "E1", "E3")


def _solve(scn: str) -> Tuple[NetParams, Dict[str, Any], Dict[str, float], pd.DataFrame]:
    """*_solve()* evaluate the network model for one scenario (headline + mobility sweep).

    Args:
        scn (str): scenario name.

    Returns:
        Tuple[NetParams, Dict[str, Any], Dict[str, float], pd.DataFrame]: the constants, the `env` levers, the headline reading at the composition setpoint, and the 5-point mobility sweep frame.
    """
    _params, _env = load_net_params(scn)
    _surge = float(_env["surge"])
    _comp = _env["composition"]
    _n_s = int(_comp["n_s"])
    _n_m = int(_comp["n_m"])
    _head = evaluate_point(_params, _n_s, _n_m, surge=_surge)

    _rows = []
    for _label, _sp in _env["sweep"].items():
        _pt = evaluate_point(_params, int(_sp["n_s"]), int(_sp["n_m"]), surge=_surge)
        _row: Dict[str, Any] = {
            "split": _label,
            "n_s": int(_sp["n_s"]),
            "n_m": int(_sp["n_m"]),
            "a_net_pct": _pt["a_net"] * 100.0,
        }
        _row.update(_pt)
        _rows.append(_row)
    _sweep = pd.DataFrame(_rows)
    return _params, _env, _head, _sweep


def _eval_point_sim(params: NetParams, n_s: int, n_m: int, *,
                    surge: float, seed: int, hit_prob: float,
                    walk_opts: Optional[Dict[str, Any]] = None) -> Dict[str, float]:
    """*_eval_point_sim()* network reading for one point with a simulated registry-resolution walk.

    The stochastic counterpart of `src.analytic.evaluate_point`: a registry lookup is forwarded peer to peer through the seeded Monte-Carlo mobility mesh (`src.stochastic.simulate_split`), resolving at each peer with probability `hit_prob` (the per-scenario registry-hit `SR%`). The realised hop count `N_h` (mean path vertex count) is the transfer-layer (V-dimension) quantity the DASA distribution coefficient `psi_dist` consumes, and it also scopes the transfer to the local request neighbourhood: the involved-peer pool is `u_peers = (N_h + 1) * u_s`, NOT the 500-node federation (the analytic path uses the fixed config `N_h`; here it is the simulated mean). Lower `SR%` (the E1 registry collapse) lengthens the path, raising `N_h`. The same path gives the wired / wireless split applied to the config hop distance `l_hop`. Availability (`R_eff`, `A_net`) stays closed-form over the full federation; the transfer time is a band `[t_net_lo, t_net_hi]` over the shared-file range `F` in `[f_min, f_max]` (the headline `t_net` is the worst-case upper endpoint).

    Args:
        params (NetParams): the fixed network constants.
        n_s (int): stationary node count.
        n_m (int): mobile node count.
        surge (float): E1 / E3 offered-load surge factor on the payload (1.0 for baseline).
        seed (int): Monte-Carlo seed for the mobility walk.
        hit_prob (float): per-peer registry-hit probability `SR%` for the scenario (from the Components CMR split).
        walk_opts (Optional[Dict[str, Any]]): extra walk parameters (`steps`, `n_total`, `max_hops`) forwarded to `simulate_split`; None uses its defaults.

    Returns:
        Dict[str, float]: the same keys as `evaluate_point` plus `frac_wired`, `frac_wired_std`, and the realised hop count `n_h`.
    """
    _extra = walk_opts or {}
    _split = simulate_split(n_s, n_m, hit_prob=hit_prob, seed=seed, **_extra)
    _frac = _split.frac_wired
    _l_s = params.l_hop * _frac
    _l_m = params.l_hop * (1.0 - _frac)
    _t_wired = _l_s / params.v_s
    _t_wireless = _l_m / params.v_m
    _t_prop = _t_wired + _t_wireless
    _r_eff = calc_r_eff(n_s, n_m, params.r_eth, params.r_wifi)
    _a_net = calc_a_net(_r_eff, params.r_prov)
    # transfer is scoped to the local request neighbourhood: the SIMULATED hop count
    # (not the config N_h and not the 500-node federation) sets the involved-peer pool
    _n_h = _split.n_h_mean
    _u_peers = calc_u_peers(params.u_s, _n_h)
    # shared-file band endpoints (fall back to the single worst-case F when unset)
    if params.f_max > 0.0:
        _f_hi = params.f_max * surge
    else:
        _f_hi = params.f_bits * surge
    if params.f_min > 0.0:
        _f_lo = params.f_min * surge
    else:
        _f_lo = _f_hi
    _t_trans_hi, _con = calc_t_trans(_f_hi, params.u_s, params.d_min, _u_peers, _n_h)
    _t_trans_lo, _ = calc_t_trans(_f_lo, params.u_s, params.d_min, _u_peers, _n_h)
    _t_net_hi = _t_prop + _t_trans_hi
    _t_net_lo = _t_prop + _t_trans_lo
    _t_s = _f_hi / params.u_s
    _t_cl = _f_hi / params.d_min
    _t_dist = _n_h * _f_hi / _u_peers
    return {
        "l_s": _l_s,
        "l_m": _l_m,
        "t_wired": _t_wired,
        "t_wireless": _t_wireless,
        "t_prop": _t_prop,
        "r_eff": _r_eff,
        "a_net": _a_net,
        "u_peers": _u_peers,
        "f_lo": _f_lo,
        "f_hi": _f_hi,
        "t_s": _t_s,
        "t_cl": _t_cl,
        "t_dist": _t_dist,
        "t_trans": _t_trans_hi,
        "t_trans_lo": _t_trans_lo,
        "t_trans_hi": _t_trans_hi,
        "constraint": _con,
        "t_net": _t_net_hi,
        "t_net_lo": _t_net_lo,
        "t_net_hi": _t_net_hi,
        "frac_wired": _frac,
        "frac_wired_std": _split.frac_wired_std,
        "n_h": _n_h,
    }


def _solve_stochastic(scn: str, *, seed: int,
                      walk_opts: Optional[Dict[str, Any]] = None) -> Tuple[NetParams, Dict[str, Any],
                                                       Dict[str, float], pd.DataFrame]:
    """*_solve_stochastic()* evaluate the network model with the Monte-Carlo propagation split.

    Mirrors `_solve` but routes each point through `_eval_point_sim`, so the realised hop count `N_h` (and the wired split, `t_prop`, `t_net`) carry the simulated registry-resolution walk while the availability / transfer reading stays closed-form. The per-scenario registry-hit probability `SR%` (the Components CMR split, baseline 0.60 / E1 0.10 / E3 0.53) sets how deep a lookup must hop, so `N_h` is scenario-dependent.

    Args:
        scn (str): scenario name.
        seed (int): Monte-Carlo seed for the mobility walk.
        walk_opts (Optional[Dict[str, Any]]): extra walk parameters (`steps`, `n_total`, `max_hops`); None uses the `simulate_split` defaults.

    Returns:
        Tuple[NetParams, Dict[str, Any], Dict[str, float], pd.DataFrame]: constants, levers, headline reading, and the 5-point mobility sweep frame.
    """
    _params, _env = load_net_params(scn)
    _surge = float(_env["surge"])
    _hit = load_sr_hit(scn)
    _comp = _env["composition"]
    _head = _eval_point_sim(_params, int(_comp["n_s"]), int(_comp["n_m"]),
                            surge=_surge, seed=seed, hit_prob=_hit, walk_opts=walk_opts)

    _rows = []
    for _label, _sp in _env["sweep"].items():
        _pt = _eval_point_sim(_params, int(_sp["n_s"]), int(_sp["n_m"]),
                              surge=_surge, seed=seed, hit_prob=_hit, walk_opts=walk_opts)
        _row: Dict[str, Any] = {
            "split": _label,
            "n_s": int(_sp["n_s"]),
            "n_m": int(_sp["n_m"]),
            "a_net_pct": _pt["a_net"] * 100.0,
        }
        _row.update(_pt)
        _rows.append(_row)
    _sweep = pd.DataFrame(_rows)
    return _params, _env, _head, _sweep


def _network_row(scn: str, env: Dict[str, Any], head: Dict[str, float],
                 sweep: pd.DataFrame) -> pd.DataFrame:
    """*_network_row()* reduce the headline reading + sweep into a single network-wide row.

    Args:
        scn (str): scenario name.
        env (Dict[str, Any]): the scenario levers (`surge`, `composition`).
        head (Dict[str, float]): the headline reading at the composition setpoint.
        sweep (pd.DataFrame): the mobility sweep frame.

    Returns:
        pd.DataFrame: single-row frame with `a_net`, `a_net_pct`, `min_a_net_pct`, `binding_constraint`, `r_eff`, `t_prop`, `t_trans`, `t_net`, `surge`, `n_s`, `n_m`, and (stochastic method only) the realised hop count `n_h`.
    """
    _comp = env["composition"]
    _row = {
        "a_net": head["a_net"],
        "a_net_pct": head["a_net"] * 100.0,
        "min_a_net_pct": float(sweep["a_net_pct"].min()),
        "binding_constraint": head["constraint"],
        "r_eff": head["r_eff"],
        "t_prop": head["t_prop"],
        "t_trans": head["t_trans"],
        "t_net": head["t_net"],
        "t_net_lo": head.get("t_net_lo", head["t_net"]),
        "t_net_hi": head.get("t_net_hi", head["t_net"]),
        "surge": float(env["surge"]),
        "n_s": int(_comp["n_s"]),
        "n_m": int(_comp["n_m"]),
    }
    # the simulated hop count is a stochastic-only transfer quantity (the dimensional
    # psi_dist coefficient consumes it; the config N_{h} setpoint is a 0.0 placeholder)
    if "n_h" in head:
        _row["n_h"] = float(head["n_h"])
    return pd.DataFrame([_row])


def _dispatch_solve(scn: str, method: str, seed: int,
                    walk_opts: Optional[Dict[str, Any]]) -> Tuple[NetParams, Dict[str, Any],
                                        Dict[str, float], pd.DataFrame]:
    """*_dispatch_solve()* run the network solve for the requested method.

    Args:
        scn (str): scenario name.
        method (str): `"analytic"` (closed-form), `"stochastic"`, or `"dimensional"` (both read the Monte-Carlo registry-resolution walk; the dimensional method needs the simulated hop count `N_h` for `psi_dist`).
        seed (int): Monte-Carlo seed (stochastic / dimensional).
        walk_opts (Optional[Dict[str, Any]]): extra walk parameters (stochastic / dimensional).

    Returns:
        Tuple[NetParams, Dict[str, Any], Dict[str, float], pd.DataFrame]: constants, levers, headline, sweep.
    """
    if method in ("stochastic", "dimensional"):
        return _solve_stochastic(scn, seed=seed, walk_opts=walk_opts)
    return _solve(scn)


def run(scn: Optional[str] = None,
        wrt: bool = True,
        *,
        method: str = "analytic",
        seed: int = 42,
        walk_opts: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """*run()* solve the Network P2P model for one scenario.

    The `analytic` method evaluates the closed-form propagation split `(n_s / N)^2`; the `stochastic` method draws the wired / wireless split + the hop count `N_h` from the seeded Monte-Carlo registry-resolution walk (`src.stochastic.simulate_split`) while keeping the availability / transfer reading closed-form. Both feed the shared `check_reqs` verdict (R1 availability, R2 `v(art)`).

    Args:
        scn (Optional[str]): scenario name (`baseline`, `E1`, `E3`); defaults to `baseline`.
        wrt (bool): if True, write JSON artifacts to `data/results/<method>/network/<scenario>/`. Defaults to True.
        method (str): solution method. `"analytic"` (closed-form) or `"stochastic"` (Monte-Carlo propagation); `"dimensional"` is a wired seam not implemented this session.
        seed (int): Monte-Carlo seed for the stochastic method (from `stochastic.json`). Defaults to 42.
        walk_opts (Optional[Dict[str, Any]]): extra walk parameters (`steps`, `n_total`, `max_hops`) for the stochastic method; None uses the `simulate_split` defaults.

    Raises:
        NotImplementedError: when `method` is `"dimensional"`.
        ValueError: when `method` is unrecognised.

    Returns:
        Dict[str, Any]: uniform perspective envelope `{scenario, sweep, network, requirements, method, paths}`.
    """
    _scn = scn or "baseline"
    if method not in ("analytic", "stochastic", "dimensional"):
        _msg = f"unknown method {method!r}; allowed: analytic, stochastic, dimensional"
        raise ValueError(_msg)

    _params, _env, _head, _sweep = _dispatch_solve(_scn, method, seed, walk_opts)
    _net = _network_row(_scn, _env, _head, _sweep)
    _t_net = float(_head["t_net"])
    # R2 v(art): relative t_net change vs the baseline (its own reference -> 0)
    if _scn == "baseline":
        _vart: float = 0.0
    else:
        _t_base = float(_dispatch_solve("baseline", method, seed, walk_opts)[2]["t_net"])
        _vart = v_art(_t_net, _t_base)
    _metrics = {
        "A_net_pct": float(_head["a_net"] * 100.0),
        "v_art": _vart,
    }
    _req = check_reqs("network", _scn, _metrics)
    # dimensional overlay: the two-submodel DASA coefficients on the simulated operating point
    _dc: Optional[Dict[str, Any]] = None
    _dc_sweep: Optional[pd.DataFrame] = None
    if method == "dimensional":
        _dc = _network_dc(_scn, _head)
        _dc_sweep = _network_dc_sweep(_scn, _sweep)
    _paths: Dict[str, str] = {}
    if wrt:
        _paths = _write_results(_scn, _sweep, _net, _req, method, dc=_dc,
                                dc_sweep=_dc_sweep)

    return {
        "scenario": _scn,
        "sweep": _sweep,
        "network": _net,
        "requirements": _req,
        "dc": _dc,
        "dc_sweep": _dc_sweep,
        "method": method,
        "paths": _paths,
    }


def _network_dc(scn: str, head: Dict[str, float]) -> Dict[str, Any]:
    """*_network_dc()* build the two-submodel DASA coefficient overlay for the Network perspective.

    Unlike Components / Deployment, the Network carries its own coefficients (Equations 8.22 to 8.24), not the canonical coefficient family. The propagation submodel `{[L], [T]}` yields `sigma_prop = kappa_s + kappa_m`; the transfer submodel `{[S], [D], [T]}` yields `sigma_trans = MAX(beta_src, beta_cl, psi_dist)` and `A_net = R_eff / R_prov`. The distribution-dispersion `psi_dist` consumes the simulated hop count `N_h` (the config `N_{h}` setpoint is a `0.0` placeholder). PyDASA derives the individual Pi-monomial coefficients; the non-monomial binding rules are applied in Python.

    Args:
        scn (str): scenario name.
        head (Dict[str, float]): the simulated headline reading (`l_s`, `l_m`, `t_prop`, `r_eff`, `u_peers`, `t_trans`, `n_h`, `a_net`).

    Returns:
        Dict[str, Any]: `{propagation, transfer, conditions}`; each submodel block carries `coefficients`, `values`, `pi_groups`, and `bind`.
    """
    _prof = load_network_profile(scn)
    _mcfg = load_method_cfg("dimensional")
    _sch = build_dim_schema(_mcfg)

    _prop_vars = _prof["net_propagation"]["artifacts"]["vars"]
    _prop = analyse_net_submodel(
        "propagation", _prop_vars, _sch, _mcfg["coefficients_net_prop"],
        ops={"l_{s}": head["l_s"], "l_{m}": head["l_m"], "t_{prop}": head["t_prop"]})
    _prop["bind"] = bind_prop(_prop["values"])

    _trans_vars = _prof["net_transfer"]["artifacts"]["vars"]
    # local-scope dispersion: N_net -> N_h so psi_dist = beta_src/(N_h+1) (dasa-modelling.md)
    _trans = analyse_net_submodel(
        "transfer", _trans_vars, _sch, _mcfg["coefficients_net_trans"],
        ops={"R_{eff}": head["r_eff"], "u_{peers}": head["u_peers"],
             "t_{trans}": head["t_trans"], "N_{h}": head["n_h"],
             "N_{net}": head["n_h"]})
    _trans["bind"] = bind_trans(_trans["values"])

    _a_net = float(_trans["bind"]["a_net"])
    _conditions = {
        "a_net": {"value": _a_net, "floor": _A_NET_FLOOR,
                  "within": _a_net > _A_NET_FLOOR},
        "sigma_trans": {"value": float(_trans["bind"]["sigma_trans"]),
                        "binding": _trans["bind"]["binding"]},
        "sigma_prop": {"value": float(_prop["bind"]["sigma_prop"])},
    }
    return {"propagation": _prop, "transfer": _trans, "conditions": _conditions}


def _network_dc_sweep(scn: str, sweep: pd.DataFrame) -> pd.DataFrame:
    """*_network_dc_sweep()* the network dimensionless coefficients across the mobility-composition sweep.

    The dimensional counterpart of the operational mobility sweep: for each composition the propagation `(kappa_s, kappa_m, sigma_prop)` and transfer `(A_net, sigma_trans, psi_dist)` coefficients are derived via PyDASA from that composition's simulated operating point (the same `analyse_net_submodel` the headline uses). This is the per-composition frame the coefficient roses (`src.view.plot_net_propagation_coefs` / `plot_net_transfer_coefs`) consume.

    Args:
        scn (str): scenario name.
        sweep (pd.DataFrame): the operational mobility sweep (`split`, `n_s`, `n_m`, `l_s`, `l_m`, `t_prop`, `r_eff`, `u_peers`, `t_trans`, `n_h`).

    Returns:
        pd.DataFrame: one row per composition with `split`, `n_s`, `n_m`, `kappa_s`, `kappa_m`, `sigma_prop`, `a_net`, `sigma_trans`, `psi_dist`.
    """
    _prof = load_network_profile(scn)
    _mcfg = load_method_cfg("dimensional")
    _sch = build_dim_schema(_mcfg)
    _prop_vars = _prof["net_propagation"]["artifacts"]["vars"]
    _trans_vars = _prof["net_transfer"]["artifacts"]["vars"]
    _rows = []
    for _, _r in sweep.iterrows():
        _prop = analyse_net_submodel(
            "propagation", _prop_vars, _sch, _mcfg["coefficients_net_prop"],
            ops={"l_{s}": _r["l_s"], "l_{m}": _r["l_m"], "t_{prop}": _r["t_prop"]})
        _pb = bind_prop(_prop["values"])
        _trans = analyse_net_submodel(
            "transfer", _trans_vars, _sch, _mcfg["coefficients_net_trans"],
            ops={"R_{eff}": _r["r_eff"], "u_{peers}": _r["u_peers"],
                 "t_{trans}": _r["t_trans"], "N_{h}": _r["n_h"],
                 "N_{net}": _r["n_h"]})
        _tb = bind_trans(_trans["values"])
        _rows.append({
            "split": _r["split"],
            "n_s": int(_r["n_s"]),
            "n_m": int(_r["n_m"]),
            "kappa_s": _pb["kappa_s"],
            "kappa_m": _pb["kappa_m"],
            "sigma_prop": _pb["sigma_prop"],
            "a_net": _tb["a_net"],
            "sigma_trans": _tb["sigma_trans"],
            "psi_dist": _tb["psi_dist"],
        })
    return pd.DataFrame(_rows)


def transfer_coef_sweep(scn: str,
                        *,
                        r_eff_grid: Optional[List[float]] = None,
                        n_h_grid: Optional[List[int]] = None,
                        f_grid: Optional[List[float]] = None,
                        p_trans_grid: Optional[List[float]] = None
                        ) -> pd.DataFrame:
    """*transfer_coef_sweep()* Network TRANSFER-submodel coefficient sweep over the effective rate, hop count, and object size.

    The transfer counterpart of the mobility `_network_dc_sweep`: it varies the four transfer levers, the effective channel rate `R_eff` (the stationary/mobile mobility axis), the request-path hop count `N_h`, the shared-file size `F`, and the transfer packet size `p_trans`, and derives the transfer coefficients at each grid point via the same `analyse_net_submodel` (transfer) + `bind_trans` machinery the headline uses. Per point the involved-peer pool is the local `u_peers = (N_h + 1) * u_s` and `t_trans = MAX(F/u_s, F/d_min, N_h*F/u_peers)`. The packet size enters through `beta_src = (F/p_trans)*(R_eff/u_s)`, so the packet count `F/p_trans` swings the transfer stall (~16x across the p_trans range). Propagation is out of scope here (the architect does not control the medium mix), so only the transfer family is returned: `sigma_trans` (the PyDASA `Pi_1`/`t_trans` reading), the binding `max_trans = MAX(beta_src, beta_cl, psi_dist)`, the medium penalty `alpha_trans = R_prov/R_eff`, the availability `A_net = R_eff/R_prov`, and the candidate bottlenecks.

    Args:
        scn (str): scenario name (`baseline`, `E1`, `E3`); sets the payload surge on `F`.
        r_eff_grid (Optional[List[float]]): effective-rate grid in bit/s; None reads `sweep_grid_network.r_eff_mbps` from `dimensional.json` (the five mobility rates).
        n_h_grid (Optional[List[int]]): hop-count grid; None reads `sweep_grid_network.n_h` from the config.
        f_grid (Optional[List[float]]): object-size grid in bits (before surge); None reads `sweep_grid_network.f_bits` from the config. The scenario surge is applied on top.
        p_trans_grid (Optional[List[float]]): packet-size grid in bits; None reads `sweep_grid_network.p_trans_bits` from the config (32 kB .. 256 kB).

    Returns:
        pd.DataFrame: one row per `(R_eff, N_h, F, p_trans)` point with `r_eff`, `r_eff_mbps`, `n_h`, `f_bits`, `f_mb`, `p_trans_bits`, `p_trans_kb`, `sigma_trans`, `max_trans`, `alpha_trans`, `psi_dist`, `beta_src`, `beta_cl`, `a_net`, `binding`.
    """
    _params, _env = load_net_params(scn)
    _surge = float(_env["surge"])
    _prof = load_network_profile(scn)
    _mcfg = load_method_cfg("dimensional")
    _sch = build_dim_schema(_mcfg)
    _trans_vars = _prof["net_transfer"]["artifacts"]["vars"]

    # defaults come from data/config/method/dimensional.json::sweep_grid_network
    _ncfg = _mcfg.get("sweep_grid_network", {})
    if r_eff_grid is None:
        _mbps = _ncfg.get("r_eff_mbps", [100.0, 80.5, 67.5, 54.5, 35.0])
        _r_effs: List[float] = [float(_m) * 1.0e6 for _m in _mbps]
    else:
        _r_effs = list(r_eff_grid)
    if n_h_grid is None:
        _n_hs: List[int] = [int(_v) for _v in _ncfg.get("n_h", [1, 2, 3, 4, 5, 6])]
    else:
        _n_hs = [int(_v) for _v in n_h_grid]
    if f_grid is None:
        _f_base = _ncfg.get("f_bits", [_params.f_min, _params.f_max])
        _fs: List[float] = [float(_f) * _surge for _f in _f_base]
    else:
        _fs = [float(_f) * _surge for _f in f_grid]
    if p_trans_grid is None:
        _pts: List[float] = [float(_p) for _p in _ncfg.get("p_trans_bits", [256000.0])]
    else:
        _pts = [float(_p) for _p in p_trans_grid]

    _rows: List[Dict[str, Any]] = []
    for _r_eff in _r_effs:
        for _n_h in _n_hs:
            for _f in _fs:
                for _p_trans in _pts:
                    _u_peers = calc_u_peers(_params.u_s, _n_h)
                    _t_trans, _ = calc_t_trans(_f, _params.u_s, _params.d_min,
                                               _u_peers, _n_h)
                    # analyse_net_submodel mutates the vars block, so copy per point
                    _tv = copy.deepcopy(_trans_vars)
                    # local-scope dispersion: N_net -> N_h so psi_dist = beta_src/(N_h+1)
                    # (dasa-modelling.md local-scope decision); leaving N_net = 500 would
                    # blow psi_dist up ~250x and wrongly make it bind
                    _trans = analyse_net_submodel(
                        "transfer", _tv, _sch, _mcfg["coefficients_net_trans"],
                        ops={"F": _f, "p_{trans}": _p_trans, "R_{eff}": _r_eff,
                             "u_{peers}": _u_peers, "t_{trans}": _t_trans,
                             "N_{h}": float(_n_h), "N_{net}": float(_n_h)})
                    _tb = bind_trans(_trans["values"])
                    _rows.append({
                        "r_eff": float(_r_eff),
                        "r_eff_mbps": float(_r_eff) / 1e6,
                        "n_h": int(_n_h),
                        "f_bits": float(_f),
                        "f_mb": float(_f) / 8.0e6,
                        "p_trans_bits": float(_p_trans),
                        "p_trans_kb": float(_p_trans) / 8.0e3,
                        "sigma_trans": _tb["sigma_trans_pred"],
                        "max_trans": _tb["sigma_trans"],
                        "alpha_trans": float(_params.r_prov) / float(_r_eff),
                        "psi_dist": _tb["psi_dist"],
                        "beta_src": _tb["beta_src"],
                        "beta_cl": _tb["beta_cl"],
                        "a_net": _tb["a_net"],
                        "binding": _tb["binding"],
                    })
    return pd.DataFrame(_rows)


def _write_results(scn: str,
                   sweep: pd.DataFrame,
                   net: pd.DataFrame,
                   req: Dict[str, Any],
                   method: str,
                   *,
                   dc: Optional[Dict[str, Any]] = None,
                   dc_sweep: Optional[pd.DataFrame] = None) -> Dict[str, str]:
    """*_write_results()* serialise the Network outputs in the standard result envelope.

    Args:
        scn (str): scenario name.
        sweep (pd.DataFrame): the mobility-composition sweep frame.
        net (pd.DataFrame): the network aggregate (one row).
        req (Dict[str, Any]): the R1 / R2 adaptation verdict.
        method (str): solution method used (selects the `data/results/<method>/` subtree).
        dc (Optional[Dict[str, Any]]): the two-submodel dimensional-coefficient overlay (`method="dimensional"` only); None omits it. Already JSON-serialisable (no DataFrame).
        dc_sweep (Optional[pd.DataFrame]): the per-composition dimensionless coefficient sweep (`method="dimensional"` only); serialised to records. None omits it.

    Returns:
        Dict[str, str]: on-disk paths keyed by `profile` and `requirements`, relative to the repo root.
    """
    _out_dir = _RESULTS_BASE / method / "network" / scn
    _out_dir.mkdir(parents=True, exist_ok=True)
    _doc = {
        "scenario": scn,
        "perspective": "network",
        "method": method,
        "network": net.iloc[0].to_dict(),
        "sweep": sweep.to_dict(orient="records"),
    }
    if dc is not None:
        _doc["dc"] = dc
    if dc_sweep is not None:
        _doc["dc_sweep"] = dc_sweep.to_dict(orient="records")
    _profile_path = _out_dir / "network.json"
    with _profile_path.open("w", encoding="utf-8") as _fh:
        json.dump(_doc, _fh, indent=4, ensure_ascii=False)
    _req_path = _out_dir / "requirements.json"
    with _req_path.open("w", encoding="utf-8") as _fh:
        json.dump(req, _fh, indent=4, ensure_ascii=False)
    return {
        "profile": str(_profile_path.relative_to(_ROOT)),
        "requirements": str(_req_path.relative_to(_ROOT)),
    }


def _print_summary(result: Dict[str, Any]) -> None:
    """*_print_summary()* print a one-screen summary of one Network run.

    Args:
        result (Dict[str, Any]): the dict returned by `run()`.
    """
    _net = result["network"].iloc[0]
    _req = result["requirements"]
    _adapt = _req["adapt_needed"]
    print(f"scenario={result['scenario']}  method={result['method']}  surge={_net['surge']:.2f}")
    print(f"\tA_net={_net['a_net_pct']:.2f}% (composition {int(_net['n_s'])}/{int(_net['n_m'])}; "
          f"all-mobile floor {_net['min_a_net_pct']:.2f}%)  "
          f"t_net={_net['t_net']:.3f} s (t_prop={_net['t_prop']*1e6:.3f} us, "
          f"t_trans={_net['t_trans']:.3f} s, binds {_net['binding_constraint']})")
    _r1 = _req["R1"]
    if _r1["pass"] is None:
        _r1_status = "deferred"
    elif _r1["pass"]:
        _r1_status = "PASS"
    else:
        _r1_status = "FAIL"
    print(f"\tR1 A_net={_r1['value']:.2f}% vs >= {_r1['threshold']}% -> {_r1_status}")
    _r2 = _req["R2"]
    if _r2["value"] is not None:
        if _r2["pass"]:
            _r2_status = "PASS"
        else:
            _r2_status = "FAIL"
        print(f"\tR2 v(art)={_r2['value']:.4f} vs <= {_r2['threshold']} -> {_r2_status}  "
              f"adapt_needed={_adapt}")
    if result["paths"]:
        for _k, _p in result["paths"].items():
            print(f"\twrote {_k}: {_p}")


def main() -> None:
    """*main()* CLI entry point.

    Parses flags, runs one scenario (or all with `--all`), and prints a concise summary.
    """
    _parser = argparse.ArgumentParser(
        description="Network-perspective analytic P2P solver for CS-2 SASR.",)
    _parser.add_argument(
        "--scenario",
        choices=list(_SCENARIOS),
        default="baseline",
        help="scenario to solve; defaults to baseline",)
    _parser.add_argument(
        "--all",
        action="store_true",
        help="solve every scenario (baseline, E1, E3)",)
    _parser.add_argument(
        "--no-write",
        action="store_true",
        help="skip writing result files",)
    _args = _parser.parse_args()
    if _args.all:
        _scenarios = list(_SCENARIOS)
    else:
        _scenarios = [_args.scenario]
    for _scn in _scenarios:
        _result = run(scn=_scn, wrt=not _args.no_write)
        _print_summary(_result)


if __name__ == "__main__":
    main()
