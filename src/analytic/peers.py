# -*- coding: utf-8 -*-
"""
Module peers.py
===============

Traditional (physical) P2P network model for the CS-2 SASR Network perspective,
the analytic-solver sibling of `jackson` (flat QN) and `queues` (M/M/c/K). It
the closed-form counterpart of the reference
Monte-Carlo simulation (the Dijkstra path search, mobility walk, and matplotlib
are dropped; the dimensional formulas are kept).

This is the **§8.4.1.1** traditional network model: dimensional quantities (times in
seconds, rates in bit/s, lengths in metres). The **§8.4.3.1** DASA dimensionless
coefficients (sigma_prop, kappa, sigma_trans, beta_src, beta_cl, psi_dist, the
Pi-groups) are a separate reading produced by the dimensional method through
PyDASA's dimensional matrix, NOT here; keeping them out is deliberate so the
analytic and dimensional models stay distinct.

Two independent submodels compose the end-to-end network time `t_net = t_prop + t_trans`:

Propagation (Equation 8.10)
    l_h = l_s + l_m                    wired + wireless path lengths
    t_prop = l_s / v_s + l_m / v_m     per-medium transit-time sum

Transfer (Equations 8.11 / 8.12 / 8.13), scoped to the local request neighbourhood
    u_peers = (N_h + 1) * u_s                            involved-neighbour upload pool (<= 6 nodes)
    t_trans = MAX( F / u_s, F / d_min, N_h * F / u_peers )   source / client / local-dist bound
    R_eff = (N_s * R_eth + N_m * R_wifi) / N_net         mobility-weighted channel rate (full federation)
    A_net = R_eff / R_prov                               availability ratio (R1 reading)

The transfer is read point-to-point over the local request path: only the local
neighbourhood (N_h hops, up to 6 involved gateways) enters `t_trans`, NOT the
500-node federation. The availability reading `R_eff` / `A_net` alone keeps the full
`N_net` proportion. The shared-file size `F` spans `[f_min, f_max]` (32 kB .. 19.95
MB), so `t_net` is read as a band `[t_net_lo, t_net_hi]` across that range (the
headline `t_net` is the worst-case upper endpoint). The mobility composition
(`n_s` stationary / `n_m` mobile) sets R_eff -> A_net and the wired/wireless split;
the E1 / E3 offered-load surge scales `F`, inflating `t_trans`; neither touches A_net.

Public API:
    - `NetParams` config-loaded constants.
    - `split_path`, `calc_t_prop` propagation formulas.
    - `calc_r_eff`, `calc_u_peers`, `calc_t_trans`, `calc_a_net` transfer formulas.
    - `evaluate_point(params, n_s, n_m, *, surge)` full traditional reading for one config point.
"""
# native python modules
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class NetParams:
    """**NetParams** the fixed traditional-model constants read from the config relevance lists.

    Attributes:
        c0 (float): reference signal speed `C_{0}` in m/s.
        l_hop (float): representative hop distance `l_{hop}` in m.
        v_s (float): wired medium speed `V_{s}` (copper) in m/s.
        v_m (float): wireless medium speed `V_{m}` (air) in m/s.
        f_bits (float): worst-case payload size `F` in bits (the band's upper endpoint).
        n_net (int): federation peer count `N_{net}` (vertices); the availability reading `R_eff` is read over this full count.
        r_prov (float): provider allocation `R_{prov}` (availability denominator) in bit/s.
        r_eth (float): wired per-node rate `R_{eth}` in bit/s.
        r_wifi (float): wireless per-node rate `R_{wifi}` in bit/s.
        u_s (float): source upload rate `u_{s}` in bit/s.
        d_min (float): slowest-client download rate `d_{min}` in bit/s.
        n_h (int): request-path hop count `N_{h}` (max 5 hops, up to 6 involved neighbours); scopes the transfer distribution term to the local neighbourhood, NOT the federation. Defaults to 5.
        f_min (float): smallest shared-file size `F` in bits (the band's lower endpoint); 0.0 falls back to `f_bits`. Defaults to 0.0.
        f_max (float): largest shared-file size `F` in bits (the band's upper endpoint); 0.0 falls back to `f_bits`. Defaults to 0.0.
    """

    c0: float
    l_hop: float
    v_s: float
    v_m: float
    f_bits: float
    n_net: int
    r_prov: float
    r_eth: float
    r_wifi: float
    u_s: float
    d_min: float
    n_h: int = 5
    f_min: float = 0.0
    f_max: float = 0.0


def split_path(l_hop: float, n_s: int, n_m: int) -> Tuple[float, float]:
    """*split_path()* representative wired / wireless path-length split for a composition.

    A path hop is wired only when both endpoints are stationary, so the expected wired fraction is the stationary fraction squared `(n_s / N)^2`; the remainder is wireless. Reproduces the demo's per-hop `classify` rule in closed form without the Dijkstra walk.

    Args:
        l_hop (float): total hop distance in m.
        n_s (int): stationary node count.
        n_m (int): mobile node count.

    Returns:
        Tuple[float, float]: `(l_s, l_m)` wired and wireless path lengths in m (`l_s + l_m = l_hop`).
    """
    _total = n_s + n_m
    if _total <= 0:
        return l_hop, 0.0
    _f_s = n_s / _total
    _frac_wired = _f_s * _f_s
    _l_s = l_hop * _frac_wired
    _l_m = l_hop * (1.0 - _frac_wired)
    return _l_s, _l_m


def calc_t_prop(l_s: float, l_m: float, v_s: float, v_m: float) -> float:
    """*calc_t_prop()* propagation time as the per-medium transit-time sum (Equation 8.10).

    Args:
        l_s (float): wired path length in m.
        l_m (float): wireless path length in m.
        v_s (float): wired medium speed in m/s.
        v_m (float): wireless medium speed in m/s.

    Returns:
        float: propagation time `l_s / v_s + l_m / v_m` in seconds.
    """
    return l_s / v_s + l_m / v_m


def calc_r_eff(n_s: int, n_m: int, r_eth: float, r_wifi: float) -> float:
    """*calc_r_eff()* mobility-weighted effective transfer rate (Equation 8.13).

    Args:
        n_s (int): stationary node count (wired rate `r_eth`).
        n_m (int): mobile node count (wireless rate `r_wifi`).
        r_eth (float): wired per-node rate in bit/s.
        r_wifi (float): wireless per-node rate in bit/s.

    Returns:
        float: effective rate `(n_s * r_eth + n_m * r_wifi) / (n_s + n_m)` in bit/s.
    """
    _total = n_s + n_m
    if _total <= 0:
        return r_eth
    return (n_s * r_eth + n_m * r_wifi) / _total


def calc_u_peers(u_s: float, n_peers: float) -> float:
    """*calc_u_peers()* involved-peer upload pool (Equation 8.11, symmetric profile).

    Summed over the `n_peers` peers that participate in the transfer plus the source, so the local-neighbourhood reading passes the hop count `N_h` (up to 6 involved nodes), not the 500-node federation. `n_peers` may be a fractional mean when it comes from the simulated registry-resolution walk.

    Args:
        u_s (float): per-node upload rate in bit/s.
        n_peers (float): number of participating peers (the source's neighbours on the request path); a mean when simulated.

    Returns:
        float: pool rate `(1 + n_peers) * u_s` in bit/s.
    """
    return u_s * (1 + n_peers)


def calc_t_trans(f_bits: float, u_s: float, d_min: float,
                 u_peers: float, n_peers: float) -> Tuple[float, str]:
    """*calc_t_trans()* transfer time as the binding of source / client / distribution bounds (Equation 8.12).

    Args:
        f_bits (float): payload size in bits.
        u_s (float): source upload rate in bit/s.
        d_min (float): slowest-client download rate in bit/s.
        u_peers (float): involved-peer upload pool in bit/s.
        n_peers (float): number of participating peers (the local hop count `N_h`, up to 6); a mean when simulated.

    Returns:
        Tuple[float, str]: `(t_trans, constraint)`; constraint is `t_s`, `t_client`, or `t_dist`.
    """
    _t_s = f_bits / u_s
    _t_cl = f_bits / d_min
    _t_dist = n_peers * f_bits / u_peers
    _t = max(_t_s, _t_cl, _t_dist)
    if _t == _t_s:
        _con = "t_s"
    elif _t == _t_cl:
        _con = "t_client"
    else:
        _con = "t_dist"
    return _t, _con


def calc_a_net(r_eff: float, r_prov: float) -> float:
    """*calc_a_net()* network availability as the effective-to-provider rate ratio.

    Args:
        r_eff (float): effective transfer rate in bit/s.
        r_prov (float): provider allocation in bit/s.

    Returns:
        float: availability `R_eff / R_prov` (dimensionless).
    """
    return r_eff / r_prov


def evaluate_point(params: NetParams, n_s: int, n_m: int, *,
                   surge: float) -> Dict[str, float]:
    """*evaluate_point()* full traditional reading for one (composition, surge) point.

    Applies the offered-load `surge` to the payload `F` (E1 / E3 push more data per transfer). The transfer is read over the local request neighbourhood only (the hop count `N_h`, up to 6 involved peers), NOT the 500-node federation; the availability `R_eff` / `A_net` alone keeps the full `N_net` proportion. Because the shared-file size spans `[f_min, f_max]` (32 kB .. 19.95 MB), the response time is a band `[t_net_lo, t_net_hi]`; the headline `t_net` is the worst-case upper endpoint (`f_max`). No DASA dimensionless coefficient is computed here (that is the dimensional method).

    Args:
        params (NetParams): the fixed network constants.
        n_s (int): stationary node count.
        n_m (int): mobile node count.
        surge (float): E1 / E3 offered-load surge factor on the payload (1.0 for baseline).

    Returns:
        Dict[str, float]: `l_s`, `l_m`, `t_wired`, `t_wireless`, `t_prop`, `r_eff`, `a_net`, `u_peers`, `f_lo`, `f_hi`, `t_s`, `t_cl`, `t_dist`, `t_trans`, `t_trans_lo`, `t_trans_hi`, `constraint`, `t_net`, `t_net_lo`, `t_net_hi`. The plain `t_trans` / `t_net` are the worst-case (`f_max`) endpoints.
    """
    # shared-file band endpoints (fall back to the single worst-case F when unset)
    if params.f_max > 0.0:
        _f_hi = params.f_max * surge
    else:
        _f_hi = params.f_bits * surge
    if params.f_min > 0.0:
        _f_lo = params.f_min * surge
    else:
        _f_lo = _f_hi
    # propagation (F-independent) + availability (full-federation R_eff)
    _l_s, _l_m = split_path(params.l_hop, n_s, n_m)
    _t_wired = _l_s / params.v_s
    _t_wireless = _l_m / params.v_m
    _t_prop = _t_wired + _t_wireless
    _r_eff = calc_r_eff(n_s, n_m, params.r_eth, params.r_wifi)
    _a_net = calc_a_net(_r_eff, params.r_prov)
    # transfer: local neighbourhood only (N_h hops; pool over the involved peers)
    _u_peers = calc_u_peers(params.u_s, params.n_h)
    _t_trans_hi, _con = calc_t_trans(_f_hi, params.u_s, params.d_min, _u_peers, params.n_h)
    _t_trans_lo, _ = calc_t_trans(_f_lo, params.u_s, params.d_min, _u_peers, params.n_h)
    _t_net_hi = _t_prop + _t_trans_hi
    _t_net_lo = _t_prop + _t_trans_lo
    # the worst-case (upper) endpoint drives the headline t_s / t_cl / t_dist breakdown
    _t_s = _f_hi / params.u_s
    _t_cl = _f_hi / params.d_min
    _t_dist = params.n_h * _f_hi / _u_peers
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
    }
