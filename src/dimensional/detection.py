# -*- coding: utf-8 -*-
"""
Module detection.py
===================

Search for a proactive-detection metric (a DQN candidate signal) for the CS-2 SASR case study.

The proactive controller (a DQN) drives adaptation from a blended weighted utility
that flags degradation without naming which perspective or quality attribute caused
it, and it struggles to learn the recurring load pattern. This module SEARCHES for a
dimensionless-coefficient signal the controller could read INSTEAD of that blended
utility: it walks the binding-station availability coefficient `eta = K*rho` along a
load-factor ramp and finds the load factor at which that single coefficient is most
distinguishable from BOTH scenario extremes at once (the baseline and the E1 emergency).
The output is a candidate detection metric and its operating load factor, NOT a detector.
The static coefficient bound alone catches only the acute E1 breach (the mild E3 periodic
event never crosses it, evaluation.md section 8.4.3, Tables 8.17 / 8.18), so the search
targets the load factor midway between the baseline and E1 operating points, where the
degrading trajectory looks neither normal nor already-breached, leaving runway to act.

Detection rides on the Availability face only (evaluation.md:1007). The detection
coefficient per queueing perspective is the binding station's effective yield
`eta = K_binding * rho_binding` (Table 8.17), with the hard bound
`eta_cap = K_binding * 0.65`:

    - Components: the binding `CMW` writer, K = 78, eta_cap = 50.7.
    - Deployment: the binding `MDB_{w}` SD-write task, K = 16, eta_cap = 10.4; its
      E1 breach actually rides on the shared Proc-CPU aggregate crossing 0.57, so
      that anchor is carried alongside `eta_dep`.

The Network availability face (`A_net = R_eff / R_prov`) depends on the mobility
mix alone and is invariant to load / payload, so the periodic event does not move
it (only the full-mobile unforeseen event does). The Network is therefore an
E1-specific mobility detector (reactive-only) and carries no proactive trajectory
here; it is reported as evidence.

The load ramp is the same Jackson / visit-ratio propagation the yoly sweep uses
(`src.dimensional.sweep_arch`), read at the NOMINAL config so the binding station
keeps its real K, and anchored so the load factors `k = 1.0 / 1.17 / 2.5`
reproduce the tabulated baseline / E3 / E1 operating points.

Public API:
    - `compute_detection_bounds()` the shared availability ceilings + scenario load-factor map.
    - `ramp_binding_eta(perspective, k_grid)` the binding-eta load-ramp trajectory + scenario stars.
    - `search_detection_point(ramp)` the per-perspective recommended detection load factor.
    - `pick_congruent_point(points)` the congruent detection load factor across the queueing perspectives.
    - `network_availability(scenarios)` the Network A_net face (reactive-only evidence).
"""
# native python modules
from __future__ import annotations

from typing import Any, Dict, List, Optional

# scientific stack
import numpy as np
import pandas as pd

# local modules
from src.analytic import Queue, evaluate_point, solve_jackson_lams
from src.analytic.deployment import (load_deployment_workload, load_lqn_spec,
                                     solve_tasks)
from src.dimensional.perspective import (aggregate_arch_dc,
                                         analyse_arch_artifact, build_dim_schema)
from src.io import (NetCfg, load_lqn_profile, load_method_cfg, load_net_params,
                    load_profile)

# E-QS utilisation inflection: the availability-face ceiling on the binding station (evaluation.md Table 8.17)
_RHO_CEILING = 0.65
# CPython steady-state shared Proc-CPU ceiling (deployment E1 breach signal, evaluation.md:1020)
_PROC_CPU_CEILING = 0.57
# network freshness-of-delivery availability floor A_net% >= 60 (data/reference/baseline.json)
_A_NET_FLOOR = 0.60

# the four real deployment LQN software servers (LINE-safe names); the binding read runs over these
_REAL_TASKS = ("TGT_RH", "BRK", "MDB_r", "MDB_w")

# City-Entity load factors sampling the shared load lever (evaluation.md:568, 976); baseline / E3 / E1
_SCENARIO_LOAD = {"baseline": 1.0, "E3": 1.17, "E1": 2.5}

# the two load-sensitive queueing perspectives that carry a proactive trajectory
_QUEUEING = ("components", "deployment")


def compute_detection_bounds() -> Dict[str, Any]:
    """*compute_detection_bounds()* the shared availability ceilings and scenario surge map.

    The CS-2 analog of `src.dimensional.search.compute_bounds`: it returns the availability-face ceilings the detector reads against (the binding-station utilisation ceiling `rho <= 0.65`, the deployment Proc-CPU ceiling `<= 0.57`, and the network freshness floor `A_net% >= 60`) plus the scenario load factors that place the baseline / E3 / E1 stars on the load axis. The per-perspective effective-yield cap `eta_cap = K_binding * 0.65` is not fixed here because `K_binding` is discovered by the solve; `ramp_binding_eta` attaches it.

    Returns:
        Dict[str, Any]: `{rho_ceiling, proc_cpu_ceiling, a_net_floor, load}`; `load` maps scenario name to its City-Entity load factor.
    """
    return {
        "rho_ceiling": _RHO_CEILING,
        "proc_cpu_ceiling": _PROC_CPU_CEILING,
        "a_net_floor": _A_NET_FLOOR,
        "load": dict(_SCENARIO_LOAD),
    }


def network_availability(scenarios: List[str]) -> pd.DataFrame:
    """*network_availability()* the Network availability face across the scenarios (reactive-only evidence).

    The Network detection coefficient `A_net = R_eff / R_prov` depends on the mobility mix alone, so the periodic load / payload surge does not move it: only the full-mobile unforeseen event (E1) collapses `R_eff` and breaches the `A_net% >= 60` floor. This reads `A_net` at each scenario's composition setpoint (`src.analytic.evaluate_point`) and flags whether it detects, evidence for the honest asymmetry that the Network is an E1-specific mobility detector and carries no proactive trajectory.

    Args:
        scenarios (List[str]): scenario names in display order (e.g. `["baseline", "E3", "E1"]`).

    Returns:
        pd.DataFrame: one row per scenario with `scenario`, `a_net_pct`, `floor_pct`, `detects` (True when `A_net% < 60`).
    """
    _rows: List[Dict[str, Any]] = []
    for _scn in scenarios:
        _params, _env = load_net_params(_scn)
        _comp = _env["composition"]
        _pt = evaluate_point(_params, int(_comp["n_s"]), int(_comp["n_m"]),
                             surge=float(_env["surge"]))
        _a_pct = float(_pt["a_net"]) * 100.0
        _rows.append({
            "scenario": _scn,
            "a_net_pct": _a_pct,
            "floor_pct": _A_NET_FLOOR * 100.0,
            "detects": bool(_a_pct < _A_NET_FLOOR * 100.0),
        })
    return pd.DataFrame(_rows)


def _solve_components_binding(cfg: NetCfg, lam_scale: float) -> Dict[str, Any]:
    """*_solve_components_binding()* binding-station utilisation for a scaled Components load.

    Propagates the external arrivals scaled by `lam_scale` through the config routing (`solve_jackson_lams`, the same load ramp `sweep_arch` uses), solves every node's M/M/c/K at its NOMINAL design knobs (so the binding station keeps its real `K`), and returns the highest-utilisation node (the `CMW` writer in regime). The effective yield is `eta = K * rho` at that station.

    Args:
        cfg (NetCfg): the resolved Components configuration (nominal design knobs).
        lam_scale (float): multiplicative load factor on the external arrivals.

    Returns:
        Dict[str, Any]: `{station, K, rho, eta}` for the binding node.
    """
    _lams = solve_jackson_lams(cfg.routing, lam_scale * cfg.build_lam_z_vec())
    _best_rho = -1.0
    _best_k = 0
    _best_key = ""
    for _i, _a in enumerate(cfg.artifacts):
        _q = Queue(model="M/M/c/K", lamb=float(_lams[_i]), mu=_a.mu,
                   c_max=_a.c, K_max=_a.K)
        _q.calculate_metrics()
        if _q.rho > _best_rho:
            _best_rho = float(_q.rho)
            _best_k = int(_a.K)
            _best_key = _a.key
    return {
        "station": _best_key,
        "K": _best_k,
        "rho": _best_rho,
        "eta": _best_k * _best_rho,
    }


def _deployment_binding_k(scn: str, station_cfg_key: str) -> int:
    """*_deployment_binding_k()* the DASA capacity `K` of a deployment binding task from the config.

    Reads the per-task `K_{<task>}` setpoint from the deployment artifacts block (the DASA effective-yield uses the task capacity, `K = 16` for the SD-write `MDB_{w}`).

    Args:
        scn (str): scenario name.
        station_cfg_key (str): binding task key in LaTeX subscript form (e.g. `MDB_{w}`).

    Returns:
        int: the task capacity `K`.
    """
    _arts = load_lqn_profile(scn)["artifacts"]
    _vars = _arts[station_cfg_key]["vars"]
    return int(round(float(_vars[f"K_{{{station_cfg_key}}}"]["_setpoint"])))


def _solve_deployment_binding(scn: str, lam_req: float) -> Dict[str, Any]:
    """*_solve_deployment_binding()* binding-task utilisation for a Deployment workload.

    Runs the visit-ratio open-flow solve (`solve_tasks`) at `lam_req`, reads the highest-utilisation real task (the SD-write `MDB_{w}` in regime), maps it back to its config key, reads its DASA capacity `K`, and forms `eta = K * rho`.

    Args:
        scn (str): scenario name (selects the call graph + spec).
        lam_req (float): open gateway arrival rate in req/s.

    Returns:
        Dict[str, Any]: `{station, K, rho, eta}` for the binding task.
    """
    _spec, _name_map = load_lqn_spec(scn)
    _frame = solve_tasks(_spec, lam_req)
    _real = _frame[_frame["task"].isin(_REAL_TASKS)]
    _rhos = _real["rho"].to_numpy(dtype=float)
    _tasks = list(_real["task"])
    _binding_idx = int(np.argmax(_rhos))
    _safe = _tasks[_binding_idx]
    _cfg_key = _name_map.get(_safe, _safe)
    _rho = float(_rhos[_binding_idx])
    _k = _deployment_binding_k(scn, _cfg_key)
    return {
        "station": _cfg_key,
        "K": _k,
        "rho": _rho,
        "eta": _k * _rho,
    }


def _ramp_components(k_grid: List[float]) -> Dict[str, Any]:
    """*_ramp_components()* the Components binding-eta load ramp + scenario stars.

    Ramps the baseline external arrivals by each `k` (pure load surge, routing held at baseline) and reads the binding `eta = K * rho`; the scenario stars are the full solve of each scenario's OWN config (so the E1 star carries its extra routing collapse above the pure-surge ramp).

    Args:
        k_grid (List[float]): load factors to sweep (relative to the baseline load).

    Returns:
        Dict[str, Any]: see `ramp_binding_eta`.
    """
    _base = load_profile(adaptation="baseline", perspective="components")
    _rows: List[Dict[str, Any]] = []
    _station = ""
    _k_binding = 0
    for _k in k_grid:
        _b = _solve_components_binding(_base, float(_k))
        _station = _b["station"]
        _k_binding = _b["K"]
        _rows.append({"k": float(_k), "rho_binding": _b["rho"], "eta": _b["eta"]})
    _traj = pd.DataFrame(_rows)

    _stars: Dict[str, Dict[str, float]] = {}
    for _scn, _surge in _SCENARIO_LOAD.items():
        _cfg = load_profile(adaptation=_scn, perspective="components")
        _b = _solve_components_binding(_cfg, 1.0)
        _stars[_scn] = {"k": float(_surge), "rho_binding": _b["rho"], "eta": _b["eta"]}

    _eta_base = float(_stars["baseline"]["eta"])
    _eta_cap = _k_binding * _RHO_CEILING
    return {
        "perspective": "components",
        "binding_station": _station,
        "K_binding": _k_binding,
        "rho_ceiling": _RHO_CEILING,
        "eta_cap": _eta_cap,
        "eta_base": _eta_base,
        "traj": _traj,
        "stars": _stars,
    }


def _ramp_deployment(k_grid: List[float]) -> Dict[str, Any]:
    """*_ramp_deployment()* the Deployment binding-eta load ramp + scenario stars, with Proc-CPU.

    Ramps the baseline gateway workload `lambda_req` by each `k` (routing held at baseline) and reads the binding `eta = K * rho` on the SD-write task; the shared Proc-CPU aggregate is carried alongside (scaled linearly from the baseline anchor on the ramp, pinned at the measured per-scenario anchors on the stars) since the deployment E1 breach rides on Proc-CPU crossing 0.57, not on `eta_dep` (which stays just under its 10.4 cap).

    Args:
        k_grid (List[float]): load factors to sweep (relative to the baseline `lambda_req`).

    Returns:
        Dict[str, Any]: see `ramp_binding_eta`, plus `proc_cpu_cap` and a `proc_cpu` column / star field.
    """
    _wl_base = load_deployment_workload("baseline")
    _lam_base = float(_wl_base["lambda_req"])
    _proc_base = float(_wl_base["proc_cpu"])
    _rows: List[Dict[str, Any]] = []
    _station = ""
    _k_binding = 0
    for _k in k_grid:
        _b = _solve_deployment_binding("baseline", float(_k) * _lam_base)
        _station = _b["station"]
        _k_binding = _b["K"]
        _rows.append({
            "k": float(_k),
            "rho_binding": _b["rho"],
            "eta": _b["eta"],
            "proc_cpu": _proc_base * float(_k),
        })
    _traj = pd.DataFrame(_rows)

    _stars: Dict[str, Dict[str, float]] = {}
    for _scn, _surge in _SCENARIO_LOAD.items():
        _wl = load_deployment_workload(_scn)
        _b = _solve_deployment_binding(_scn, float(_wl["lambda_req"]))
        _stars[_scn] = {
            "k": float(_surge),
            "rho_binding": _b["rho"],
            "eta": _b["eta"],
            "proc_cpu": float(_wl["proc_cpu"]),
        }

    _eta_base = float(_stars["baseline"]["eta"])
    _eta_cap = _k_binding * _RHO_CEILING
    return {
        "perspective": "deployment",
        "binding_station": _station,
        "K_binding": _k_binding,
        "rho_ceiling": _RHO_CEILING,
        "eta_cap": _eta_cap,
        "eta_base": _eta_base,
        "proc_cpu_cap": _PROC_CPU_CEILING,
        "traj": _traj,
        "stars": _stars,
    }


def ramp_binding_eta(perspective: str,
                     k_grid: Optional[List[float]] = None) -> Dict[str, Any]:
    """*ramp_binding_eta()* the binding-station effective-yield load-ramp trajectory and scenario stars.

    The proactive detector's trajectory: the binding-station `eta = K * rho` as the external load ramps over `k_grid` at the nominal config (so the binding station keeps its real `K`), plus the baseline / E3 / E1 operating stars from the full solve of each scenario's own config. Components reads the `CMW` writer; Deployment reads the `MDB_{w}` SD-write task and carries the shared Proc-CPU aggregate alongside. Only the two load-sensitive queueing perspectives have a trajectory; the Network availability face is load-invariant (see the module docstring) and is not ramped here.

    Args:
        perspective (str): `"components"` or `"deployment"`.
        k_grid (Optional[List[float]]): load factors to sweep (relative to the baseline load); None uses `linspace(1.0, 3.0, 41)` so the ramp spans baseline through past the E1 load.

    Raises:
        ValueError: when `perspective` is not a queueing perspective.

    Returns:
        Dict[str, Any]: `{perspective, binding_station, K_binding, rho_ceiling, eta_cap, eta_base, traj, stars}` (deployment adds `proc_cpu_cap` + a `proc_cpu` column / star field). `traj` is a per-`k` frame; `stars` maps scenario name to `{k, rho_binding, eta[, proc_cpu]}`.
    """
    if perspective not in _QUEUEING:
        _msg = (f"perspective {perspective!r} has no proactive trajectory; use "
                "one of components / deployment (network is load-invariant)")
        raise ValueError(_msg)
    if k_grid is None:
        _grid: List[float] = [float(_v) for _v in np.linspace(1.0, 3.0, 41)]
    else:
        _grid = [float(_v) for _v in k_grid]
    if perspective == "components":
        return _ramp_components(_grid)
    return _ramp_deployment(_grid)


# ---- recommended detection load factor search ----


def _interp_k(traj: pd.DataFrame, col: str, target: float) -> float:
    """*_interp_k()* the load factor `k` at which a monotone trajectory column reaches `target`.

    Linear interpolation of `k` against the (increasing) `col` values. Clamps to the ramp endpoints when the target is outside the swept range.

    Args:
        traj (pd.DataFrame): the ramp frame (`k` plus the signal column, increasing).
        col (str): the signal column to invert (`eta` or `proc_cpu`).
        target (float): the signal value to locate.

    Returns:
        float: the interpolated load factor `k`.
    """
    _y = traj[col].to_numpy(dtype=float)
    _k = traj["k"].to_numpy(dtype=float)
    return float(np.interp(float(target), _y, _k))


def search_detection_point(ramp: Dict[str, Any],
                           *,
                           detect_frac: float = 0.5) -> Dict[str, Any]:
    """*search_detection_point()* the recommended detection load factor for one queueing perspective.

    This does NOT implement a detector; it searches the coefficient trajectory for the LOAD FACTOR at which the binding-station effective yield `eta = K*rho` is MOST DISTINGUISHABLE from BOTH scenario extremes at once: the baseline operating point and the E1 unforeseen-event operating point. On the (linear) eta axis the point that maximises the minimum distance to two fixed values is their midpoint, so the detection level is `eta_detect = eta_base + detect_frac * (eta_E1 - eta_base)`, with `detect_frac = 0.5` placing it midway between baseline and E1 (equal separation from each). That lands the load factor `k` where the degrading trajectory looks neither like normal operation (baseline, plus the mild recurring E3, both low) NOR like the acute emergency (E1, high), the cleanest separating signal. The hard breach `eta_cap = K*0.65` (and, for Deployment, the shared Proc-CPU crossing 0.57) stays the reactive too-late bound; the runway is the load-factor margin from the detection point to that first hard breach.

    Args:
        ramp (Dict[str, Any]): a `ramp_binding_eta` result for `components` or `deployment`.
        detect_frac (float): position of the detection point between the baseline (0) and the E1 operating point (1). Defaults to 0.5 (midway, the point maximally separated from both extremes).

    Returns:
        Dict[str, Any]: `{perspective, binding_station, breach_signal, eta_base, eta_E3, eta_E1, eta_cap, eta_detect, k_detect, k_breach, k_E3, k_E1, runway_k, sep_baseline, sep_e1, detect_frac}`; deployment adds `proc_cpu_cap`, `k_breach_proc`, `k_breach_eta`. `sep_baseline` / `sep_e1` are the eta gaps from the detection point down to baseline and up to E1 (equal at `detect_frac = 0.5`).
    """
    _traj = ramp["traj"]
    _eta_base = float(ramp["eta_base"])
    _eta_cap = float(ramp["eta_cap"])
    _eta_e3 = float(ramp["stars"]["E3"]["eta"])
    _eta_e1 = float(ramp["stars"]["E1"]["eta"])
    _eta_detect = _eta_base + float(detect_frac) * (_eta_e1 - _eta_base)

    _k_detect = _interp_k(_traj, "eta", _eta_detect)
    _k_breach_eta = _interp_k(_traj, "eta", _eta_cap)
    # the detection coefficient is eta = K*rho; the first hard breach sets the runway endpoint
    _breach_signal = "eta"
    _k_breach = _k_breach_eta
    _out: Dict[str, Any] = {
        "perspective": ramp["perspective"],
        "binding_station": ramp["binding_station"],
        "eta_base": _eta_base,
        "eta_E3": _eta_e3,
        "eta_E1": _eta_e1,
        "eta_cap": _eta_cap,
        "eta_detect": _eta_detect,
        "k_E3": float(ramp["stars"]["E3"]["k"]),
        "k_E1": float(ramp["stars"]["E1"]["k"]),
        "detect_frac": float(detect_frac),
    }
    # deployment breaches on the shared Proc-CPU aggregate (0.57) before the eta cap; take the earlier
    if "proc_cpu_cap" in ramp and "proc_cpu" in _traj.columns:
        _k_breach_proc = _interp_k(_traj, "proc_cpu", float(ramp["proc_cpu_cap"]))
        _out["proc_cpu_cap"] = float(ramp["proc_cpu_cap"])
        _out["k_breach_proc"] = _k_breach_proc
        _out["k_breach_eta"] = _k_breach_eta
        if _k_breach_proc < _k_breach:
            _k_breach = _k_breach_proc
            _breach_signal = "proc_cpu"

    _out.update({
        "breach_signal": _breach_signal,
        "k_detect": _k_detect,
        "k_breach": _k_breach,
        "runway_k": _k_breach - _k_detect,
        "sep_baseline": _eta_detect - _eta_base,
        "sep_e1": _eta_e1 - _eta_detect,
    })
    return _out


def pick_congruent_point(points: List[Dict[str, Any]]) -> Dict[str, Any]:
    """*pick_congruent_point()* the congruent recommended detection load factor across the queueing perspectives.

    The recommendation: the load factor `k*` at which BOTH load-sensitive perspectives (Components + Deployment) have reached their detection point, i.e. the max of the per-perspective `k_detect` (both are distinguishable from baseline by then). Deployment reaches its point at a lower load than Components: its E1 operating point sits on the pure-load ramp, while the Components E1 star is lifted above the ramp by the extra routing collapse of the unforeseen event, which pushes the baseline-to-E1 midpoint later. So `k*` is the Components point and Deployment is already past its detection point there. Reports the first perspective to hard-breach (the runway endpoint), the runway from `k*` to that breach, and the per-perspective detection load factors.

    Args:
        points (List[Dict[str, Any]]): per-perspective `search_detection_point` results (Components + Deployment).

    Raises:
        ValueError: when `points` is empty.

    Returns:
        Dict[str, Any]: `{k_congruent, first_breach_perspective, first_breach_k, runway_congruent, k_detects, points}`.
    """
    if not points:
        _msg = "pick_congruent_point needs at least one detection point"
        raise ValueError(_msg)
    _k_detects = {_p["perspective"]: float(_p["k_detect"]) for _p in points}
    _k_breaches = {_p["perspective"]: float(_p["k_breach"]) for _p in points}

    _k_congruent = max(_k_detects.values())
    _first_breach_perspective = min(_k_breaches, key=lambda _p: _k_breaches[_p])
    _first_breach_k = _k_breaches[_first_breach_perspective]
    return {
        "k_congruent": _k_congruent,
        "first_breach_perspective": _first_breach_perspective,
        "first_breach_k": _first_breach_k,
        "runway_congruent": _first_breach_k - _k_congruent,
        "k_detects": _k_detects,
        "points": points,
    }


# ---- yoly operating points: the DASA arch coefficients at a scaled load ----

# the four architecture-level DASA coefficient names (matches src.dimensional.reshape)
_COEF_NAMES = ("theta", "sigma", "eta", "phi")


def _components_arch(scn: str, lam_scale: float,
                     mcfg: Dict[str, Any]) -> Dict[str, float]:
    """*_components_arch()* the Components architecture DASA coefficients at a scaled load.

    Propagates the scenario's external arrivals scaled by `lam_scale` (the same load ramp the detector uses), solves each station's M/M/c/K at its config knobs, and runs the shared coefficient overlay (`analyse_arch_artifact` with `chi = (1 - eps) lambda`, then `aggregate_arch_dc`) exactly as the Components dimensional perspective does, returning the architecture-level `{theta, sigma, eta, phi}` tuple.

    Args:
        scn (str): scenario whose config supplies the routing / knobs.
        lam_scale (float): multiplicative load factor on the external arrivals.
        mcfg (Dict[str, Any]): the `dimensional` method config (schema FDUs + coefficient specs).

    Returns:
        Dict[str, float]: `{theta, sigma, eta, phi}` at the scaled operating point.
    """
    _cfg = load_profile(adaptation=scn, perspective="components")
    _lams = solve_jackson_lams(_cfg.routing, lam_scale * _cfg.build_lam_z_vec())
    _sch = build_dim_schema(mcfg)
    _rows: List[Dict[str, Any]] = []
    for _i, _a in enumerate(_cfg.artifacts):
        _q = Queue(model="M/M/c/K", lamb=float(_lams[_i]), mu=_a.mu,
                   c_max=_a.c, K_max=_a.K)
        _q.calculate_metrics()
        _eps = float(_a.vars.get(f"\\epsilon_{{{_a.key}}}", {}).get("_setpoint", 0.0))
        _res = analyse_arch_artifact(
            _a.key, _a.vars, _sch, mcfg["coefficients"],
            lam=float(_lams[_i]), mu=float(_a.mu), c=float(_a.c), K=float(_a.K),
            rho=float(_q.rho), L=float(_q.avg_len), Lq=float(_q.avg_len_q),
            W=float(_q.avg_wait), Wq=float(_q.avg_wait_q), eps=_eps)
        _rows.append(_res)
    _arch = aggregate_arch_dc(_rows)
    return {_c: float(_arch[f"{_c}_arch"]) for _c in _COEF_NAMES}


def _deployment_arch(scn: str, lam_scale: float,
                     mcfg: Dict[str, Any]) -> Dict[str, float]:
    """*_deployment_arch()* the Deployment architecture DASA coefficients at a scaled load.

    Solves the four real tasks at `lam_scale * lambda_req` (visit-scaled M/M/c/K per task), then runs the shared coefficient overlay the Deployment dimensional perspective uses: the per-task family minus `phi`, `chi = lambda_t`, and the single gateway-wide `phi^system = sum(L * d) / M_buf(Proc_{GW})`, aggregated to `{theta, sigma, eta, phi}`.

    Args:
        scn (str): scenario selecting the LQN spec + task knobs.
        lam_scale (float): multiplicative load factor on the gateway workload `lambda_req`.
        mcfg (Dict[str, Any]): the `dimensional` method config.

    Returns:
        Dict[str, float]: `{theta, sigma, eta, phi}` at the scaled operating point.
    """
    _prof = load_lqn_profile(scn)
    _dep_arts = _prof["artifacts"]
    _spec, _name_map = load_lqn_spec(scn)
    _lam_req = lam_scale * float(load_deployment_workload(scn)["lambda_req"])
    _frame = solve_tasks(_spec, _lam_req)
    _sch = build_dim_schema(mcfg)
    _specs = [_s for _s in mcfg["coefficients"] if _s.get("symbol") != "phi"]
    _real = _frame[_frame["task"].isin(_REAL_TASKS)]
    _rows: List[Dict[str, Any]] = []
    _sum_m_act = 0.0
    for _, _trow in _real.iterrows():
        _cfg_key = _name_map.get(_trow["task"], _trow["task"])
        _vars = _dep_arts[_cfg_key]["vars"]
        _mu = float(_vars[f"\\mu_{{{_cfg_key}}}"]["_setpoint"])
        _c = float(_vars[f"c_{{{_cfg_key}}}"]["_setpoint"])
        _K = float(_vars[f"K_{{{_cfg_key}}}"]["_setpoint"])
        _d = float(_vars.get(f"d_{{{_cfg_key}}}", {}).get("_setpoint", 1.0))
        _lam_t = _lam_req * float(_trow["visits"])
        _q = Queue(model="M/M/c/K", lamb=_lam_t, mu=_mu, c_max=int(_c), K_max=int(_K))
        _q.calculate_metrics()
        _res = analyse_arch_artifact(
            _cfg_key, _vars, _sch, _specs,
            lam=_lam_t, mu=_mu, c=_c, K=_K, rho=float(_q.rho), L=float(_q.avg_len),
            Lq=float(_q.avg_len_q), W=float(_q.avg_wait), Wq=float(_q.avg_wait_q),
            eps=0.0, chi=_lam_t)
        _res["phi"] = float("nan")
        _rows.append(_res)
        _sum_m_act += float(_q.avg_len) * _d
    _m_buf = float(_dep_arts["Proc_{GW}"]["vars"]["M_{buf_{Proc_{GW}}}"]["_setpoint"])
    if _m_buf > 0:
        _phi_system = _sum_m_act / _m_buf
    else:
        _phi_system = float("nan")
    _arch = aggregate_arch_dc(_rows, phi_system=_phi_system)
    return {_c: float(_arch[f"{_c}_arch"]) for _c in _COEF_NAMES}


def arch_op_points(perspective: str,
                   *,
                   k_detect: float,
                   method_cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Dict[str, float]]:
    """*arch_op_points()* the four yoly operating points for one queueing perspective.

    Returns the architecture-level DASA coefficients `{theta, sigma, eta, phi}` at four operating points on ONE consistent analytic basis: the three scenarios read on their own configs (`baseline`, `E3`, `E1` at load factor 1) plus the recommended detection point `Distinct` (the baseline config scaled to `k_detect`). Insertion order is `baseline -> E3 -> Distinct -> E1` (increasing load), so the yoly trajectory reads monotonically with the detection point sitting between the recurring and unforeseen events. The returned dict is the `op_points` argument `src.view.plot_yoly_with_op_points` consumes.

    Args:
        perspective (str): `"components"` or `"deployment"`.
        k_detect (float): the perspective's recommended detection load factor (from `search_detection_point`).
        method_cfg (Optional[Dict[str, Any]]): the `dimensional` method config; None loads it.

    Raises:
        ValueError: when `perspective` is not a queueing perspective.

    Returns:
        Dict[str, Dict[str, float]]: `{"baseline", "E3", "E1", "Distinct"}` each mapping to `{theta, sigma, eta, phi}`.
    """
    if perspective not in _QUEUEING:
        _msg = (f"perspective {perspective!r} has no yoly operating points; use "
                "one of components / deployment (network is load-invariant)")
        raise ValueError(_msg)
    _mcfg = method_cfg
    if _mcfg is None:
        _mcfg = load_method_cfg("dimensional")
    if perspective == "components":
        _arch_at = _components_arch
    else:
        _arch_at = _deployment_arch
    return {
        "baseline": _arch_at("baseline", 1.0, _mcfg),
        "E3": _arch_at("E3", 1.0, _mcfg),
        "Distinct": _arch_at("baseline", float(k_detect), _mcfg),
        "E1": _arch_at("E1", 1.0, _mcfg),
    }
