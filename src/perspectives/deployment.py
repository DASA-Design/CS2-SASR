# -*- coding: utf-8 -*-
"""
Module deployment.py
====================

Hardware Deployment perspective solver for the CS-2 SASR case study.

Builds the 3-host Pi-3 Layered Queueing Network from the config
(`src.analytic.deployment.load_lqn_spec`) and solves it ANALYTICALLY as an open
queueing network via visit-ratio flow (`src.analytic.deployment.flow`): per-device utilisation is
exact from the call-graph visit ratios, `rho = lam_req * sum(V*D) / m`, and needs
no layered solve. It emits the per-task utilisation readout plus the R1 / R2
adaptation verdict (E-QS binding station `MDB_{w}`, the shared `Proc_{GW}` CPU
aggregate, and the per-request hardware time `t_deployment`). This is one of the
three perspective solvers the analytic method runner composes.

Why open-flow and not a LINE layered solve: the model is non-strictly layered
(tasks serving entries at different call depths) with a skip-level relay-miss
fan-in, which the analytic layered solvers cannot take (LN silently drops open
arrivals; lqns asserts on the cross-layer topology). The flow utilisation is the
exact open-QN reading and reproduces the notes' Table 8.14 SD-write utilisation to
the digit. The LINE `lqsim` simulation is the faithful higher-fidelity counterpart
(it captures the simultaneous-resource response-time inflation the flow omits) and
is wired as the `method="stochastic"` seam for a later session.

The `method` switch keeps the analytic / stochastic / dimensional seam: this
session implements `analytic`; the other methods raise a clear `NotImplementedError`.

Public API:
    - `run(scn, wrt, *, method)` standard perspective-solver contract.
    - `main()` CLI entry point.

CLI::

    python -m src.perspectives.deployment --scenario baseline
    python -m src.perspectives.deployment --all
"""
# native python modules
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

# scientific stack
import pandas as pd

# local modules
import pandas as pd

from src.analytic import check_reqs, v_art
from src.analytic.deployment import (aggregate_deployment, build_topology,
                                   load_deployment_workload, load_lqn_spec,
                                   proc_time, solve_tasks)
from src.dimensional.perspective import (aggregate_arch_dc,
                                         analyse_arch_artifact,
                                         build_dim_schema,
                                         arch_node_conditions)
from src.io import load_lqn_profile, load_method_cfg

_ROOT = Path(__file__).resolve().parents[2]
_RESULTS_BASE = _ROOT / "data" / "results"

_SCENARIOS = ("baseline", "E1", "E3")

# PS time quantum (s) lqsim / lqns require for the processor-sharing host Proc_{GW}
_PS_QUANTUM = 1e-3


def _solve(scn: str) -> Dict[str, Any]:
    """*_solve()* run the open-flow deployment solve for one scenario.

    Args:
        scn (str): scenario name.

    Returns:
        Dict[str, Any]: `{frame, network, t_deployment, name_map}` for the scenario.
    """
    _spec, _name_map = load_lqn_spec(scn)
    _wl = load_deployment_workload(scn)
    _frame = solve_tasks(_spec, _wl["lambda_req"])
    _t_dep = proc_time(_spec)
    _net = aggregate_deployment(_frame,
                                name_map=_name_map,
                                proc_cpu=_wl["proc_cpu"],
                                t_deployment=_t_dep)
    _routing, _topo, _topo_net = build_topology(_spec, _wl["lambda_req"],
                                                name_map=_name_map)
    # the REF source + INF delay nodes are solver-only pseudo elements -> n.a. at the plot layer
    _na = _topo[_topo["type"].isin(["REF", "INF"])]["key"].tolist()
    return {
        "frame": _frame,
        "network": _net,
        "t_deployment": _t_dep,
        "name_map": _name_map,
        "routing": _routing,
        "topology": _topo,
        "topology_net": _topo_net,
        "na_names": _na,
    }


def _lqsim_utils(table: pd.DataFrame) -> Dict[str, float]:
    """*_lqsim_utils()* per-element utilisation from the lqsim table, keyed by LINE-safe name.

    Reads the simulated `Util` for every task and processor row; the deployment readout overwrites the open-flow utilisations with these so the stochastic solve reports the simultaneous-resource contention the flow omits.

    Args:
        table (pd.DataFrame): the `src.line.solve_lqn` per-element frame (`Node`, `NodeType`, `Util`, ...).

    Returns:
        Dict[str, float]: LINE-safe element name -> simulated utilisation.
    """
    _util: Dict[str, float] = {}
    _rows = table[table["NodeType"].isin(["Task", "RefTask", "Processor"])]
    for _name, _u in zip(_rows["Node"], _rows["Util"]):
        _util[str(_name)] = float(_u)
    return _util


def _request_resp_t(table: pd.DataFrame) -> float:
    """*_request_resp_t()* the reference request's simulated response time (t_deployment).

    Reads the `RespT` of the root reference entry (the closed-model cycle time `N / X - Z`), the per-request hardware time inflated by simultaneous-resource queueing, the stochastic counterpart of the analytic contention-free `proc_time`.

    Args:
        table (pd.DataFrame): the `src.line.solve_lqn` per-element frame.

    Returns:
        float: the request entry response time in seconds.
    """
    _ent = table[(table["NodeType"] == "Entry") & (table["Node"] == "request")]
    if len(_ent) == 0:
        _msg = "lqsim table has no 'request' reference entry to read t_deployment from"
        raise ValueError(_msg)
    return float(_ent["RespT"].iloc[0])


def _solve_stochastic(scn: str, *, seed: int,
                      lqsim_opts: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """*_solve_stochastic()* run the lqsim layered simulation for one scenario.

    Builds the same closed Deployment LQN as the analytic path, solves it with LINE `lqsim` (seeded for reproducibility), and overwrites the open-flow utilisations with the simulated per-task / per-host `Util`. The per-request hardware time comes from the root request entry's response time (queue-inflated), not the contention-free demand sum. The Proc-CPU anchor stays the measured Cabrera value (the readout does not derive it).

    Args:
        scn (str): scenario name.
        seed (int): lqsim random seed (from `stochastic.json`).
        lqsim_opts (Optional[Dict[str, Any]]): extra lqsim options (e.g. `samples`, the simulation length); None uses the LINE lqsim default.

    Returns:
        Dict[str, Any]: the same envelope shape as `_solve` (`frame`, `network`, `t_deployment`, `name_map`, `routing`, `topology`, `topology_net`, `na_names`).
    """
    from src.line import solve_lqn

    _spec, _name_map = load_lqn_spec(scn)
    _wl = load_deployment_workload(scn)
    _extra = lqsim_opts or {}
    _table = solve_lqn(_spec, solver="lqsim", ps_quantum=_PS_QUANTUM, seed=seed, **_extra)
    _util = _lqsim_utils(_table)
    _t_dep = _request_resp_t(_table)

    # per-task flow frame (visits / load_s structural); overwrite rho with the simulated Util
    _frame = solve_tasks(_spec, _wl["lambda_req"])
    _frame["rho"] = _frame["task"].map(lambda _t: _util.get(str(_t), 0.0))
    _net = aggregate_deployment(_frame,
                                name_map=_name_map,
                                proc_cpu=_wl["proc_cpu"],
                                t_deployment=_t_dep)

    # topology: flow structure, recoloured by the simulated utilisations
    _routing, _topo, _topo_net = build_topology(_spec, _wl["lambda_req"],
                                                name_map=_name_map)
    _safe_of = {_cfg_key: _safe for _safe, _cfg_key in _name_map.items()}
    _topo["rho"] = [_sim_rho(str(_k), _safe_of, _util, _flow) for _k, _flow
                    in zip(_topo["key"], _topo["rho"])]
    _na = _topo[_topo["type"].isin(["REF", "INF"])]["key"].tolist()
    return {
        "frame": _frame,
        "network": _net,
        "t_deployment": _t_dep,
        "name_map": _name_map,
        "routing": _routing,
        "topology": _topo,
        "topology_net": _topo_net,
        "na_names": _na,
        "table": _table,
    }


def _sim_rho(cfg_key: str,
             safe_of: Dict[str, str],
             util: Dict[str, float],
             flow_rho: float) -> float:
    """*_sim_rho()* simulated utilisation for one topology node, falling back to the flow value.

    Args:
        cfg_key (str): the topology node's display key (LaTeX config name).
        safe_of (Dict[str, str]): config key -> LINE-safe name.
        util (Dict[str, float]): LINE-safe name -> simulated utilisation.
        flow_rho (float): the open-flow utilisation to keep when lqsim has no row (pseudo nodes).

    Returns:
        float: the simulated utilisation when available, else the flow value.
    """
    _safe = safe_of.get(cfg_key, cfg_key)
    if _safe in util:
        return float(util[_safe])
    return float(flow_rho)


def _dispatch_solve(scn: str, method: str, seed: int,
                    lqsim_opts: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """*_dispatch_solve()* run the deployment solve for the requested method.

    Args:
        scn (str): scenario name.
        method (str): `"analytic"` (open-flow), `"stochastic"` (lqsim), or `"dimensional"` (lqsim, the DASA coefficient overlay reads the simulated operating point).
        seed (int): lqsim seed (stochastic / dimensional).
        lqsim_opts (Optional[Dict[str, Any]]): extra lqsim options (stochastic / dimensional).

    Returns:
        Dict[str, Any]: the solve envelope (see `_solve` / `_solve_stochastic`).
    """
    if method in ("stochastic", "dimensional"):
        return _solve_stochastic(scn, seed=seed, lqsim_opts=lqsim_opts)
    return _solve(scn)


def run(scn: Optional[str] = None,
        wrt: bool = True,
        *,
        method: str = "analytic",
        seed: int = 42,
        lqsim_opts: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """*run()* solve the Deployment LQN for one scenario.

    The `analytic` method reads the per-device utilisation from the open visit-ratio flow (exact, contention-free); the `stochastic` method re-solves the same closed LQN with LINE `lqsim` (seeded), reporting the simulated utilisations and the queue-inflated per-request time. Both feed the shared `aggregate_deployment` readout and `check_reqs` verdict; the Proc-CPU adaptation trigger is the same measured anchor in both.

    Args:
        scn (Optional[str]): scenario name (`baseline`, `E1`, `E3`); defaults to `baseline`.
        wrt (bool): if True, write JSON artifacts to `data/results/<method>/deployment/<scenario>/`. Defaults to True.
        method (str): solution method. `"analytic"` (open-flow) or `"stochastic"` (lqsim); `"dimensional"` is a wired seam not implemented this session.
        seed (int): lqsim random seed for the stochastic method (from `stochastic.json`). Defaults to 42.
        lqsim_opts (Optional[Dict[str, Any]]): extra lqsim options (`samples`) for the stochastic method; None uses the LINE lqsim default.

    Raises:
        NotImplementedError: when `method` is `"dimensional"`.
        ValueError: when `method` is unrecognised.

    Returns:
        Dict[str, Any]: uniform perspective envelope `{scenario, frame, network, requirements, method, paths}`.
    """
    _scn = scn or "baseline"
    if method not in ("analytic", "stochastic", "dimensional"):
        _msg = f"unknown method {method!r}; allowed: analytic, stochastic, dimensional"
        raise ValueError(_msg)

    _out = _dispatch_solve(_scn, method, seed, lqsim_opts)
    _net = _out["network"]
    _row = _net.iloc[0]
    _t_dep = float(_row["t_deployment"])
    # R2 v(art): relative response-time change vs the baseline (its own reference -> 0)
    if _scn == "baseline":
        _vart: float = 0.0
    else:
        _t_base = float(_dispatch_solve("baseline", method, seed, lqsim_opts)["network"].iloc[0]["t_deployment"])
        _vart = v_art(_t_dep, _t_base)
    _metrics = {
        "binding_station": _row["binding_station"],
        "binding_rho": float(_row["binding_rho"]),
        "rho_proc": float(_row["rho_proc"]),
        "v_art": _vart,
        "rsr_pct": None,
    }
    _req = check_reqs("deployment", _scn, _metrics)
    # dimensional overlay: DASA coefficients on the simulated per-task operating point
    _dc: Optional[Dict[str, Any]] = None
    if method == "dimensional":
        _dc = _deployment_dc(_scn, _out["table"])
    _paths: Dict[str, str] = {}
    if wrt:
        _paths = _write_results(_scn, _out["frame"], _net, _req, method,
                                _out["routing"], _out["topology"], dc=_dc)

    return {
        "scenario": _scn,
        "frame": _out["frame"],
        "network": _net,
        "requirements": _req,
        "dc": _dc,
        "method": method,
        "routing": _out["routing"],
        "topology": _out["topology"],
        "topology_net": _out["topology_net"],
        "na_names": _out["na_names"],
        "name_map": _out["name_map"],
        "paths": _paths,
    }


def _deployment_dc(scn: str, table: pd.DataFrame) -> Dict[str, Any]:
    """*_deployment_dc()* build the DASA dimensionless-coefficient overlay for the Deployment LQN.

    Runs the canonical coefficient family on the four real tasks (`TGT_{RH}`, `BRK`, `MDB_{r}`, `MDB_{w}`) from the lqsim simulated operating point (Equation 8.25). The lqsim Task rows carry `QLen` / `Util` / `Tput` but not `RespT` / `ArvR`, so the per-station reading uses `lambda = chi = Tput` (no loss) and `W = L / lambda` (Little's law); the effective yield `eta = K chi / ((c|m) mu)` reads the task / host multiplicity `c|m` from the config (the two-thread `TGT_{RH}` carries `c = 2`). The memory coefficient is the single gateway-wide `phi^system = sum(M_act) / M_buf^Proc` (shared `Proc_{GW}` RAM), not per-task (Equation 8.25 deviation from the per-station pattern).

    Args:
        scn (str): scenario name.
        table (pd.DataFrame): the lqsim per-element frame (`Node`, `NodeType`, `QLen`, `Util`, `Tput`, ...).

    Returns:
        Dict[str, Any]: `{nodes, arch, conditions, phi_system, artifacts}`.
    """
    _prof = load_lqn_profile(scn)
    _dep_arts = _prof["artifacts"]
    _spec, _name_map = load_lqn_spec(scn)
    _cfg_of_safe = dict(_name_map)
    _mcfg = load_method_cfg("dimensional")
    _sch = build_dim_schema(_mcfg)
    # the canonical coefficient family minus phi: Deployment phi is the gateway-wide phi^system, not per-task
    _specs = [_s for _s in _mcfg["coefficients"] if _s.get("symbol") != "phi"]
    # the real tasks are the FCFS service tasks (REF source + INF delay are solver pseudo elements)
    _real_safe = [_t.name for _t in _spec.tasks if str(getattr(_t, "sched", "")) == "FCFS"]

    _rows: list[Dict[str, Any]] = []
    _sum_m_act = 0.0
    for _safe in _real_safe:
        _cfg_key = _cfg_of_safe.get(_safe, _safe)
        _vars = _dep_arts[_cfg_key]["vars"]
        _trow = table[(table["NodeType"] == "Task") & (table["Node"] == _safe)]
        if len(_trow) == 0:
            continue
        _L = float(_trow["QLen"].iloc[0])
        _util = float(_trow["Util"].iloc[0])
        _tput = float(_trow["Tput"].iloc[0])
        _mu = float(_vars[f"\\mu_{{{_cfg_key}}}"]["_setpoint"])
        _c = float(_vars[f"c_{{{_cfg_key}}}"]["_setpoint"])
        _K = float(_vars[f"K_{{{_cfg_key}}}"]["_setpoint"])
        _d = float(_vars.get(f"d_{{{_cfg_key}}}", {}).get("_setpoint", 1.0))
        # Little's law recovers W from the simulated L + throughput (lqsim leaves Task RespT empty)
        if _tput > 0:
            _W = _L / _tput
        else:
            _W = 0.0
        _Wq = max(_W - 1.0 / _mu, 0.0)
        _res = analyse_arch_artifact(
            _cfg_key, _vars, _sch, _specs,
            lam=_tput, mu=_mu, c=_c, K=_K, rho=_util, L=_L,
            Lq=max(_L - _util, 0.0), W=_W, Wq=_Wq, eps=0.0, chi=_tput)
        # phi is gateway-wide here, so the per-task value is not meaningful (Equation 8.25)
        _res["phi"] = float("nan")
        _rows.append(_res)
        _sum_m_act += _L * _d

    # phi^system = sum(M_act) / shared Proc-Host RAM buffer (M_buf of Proc_{GW})
    _m_buf_proc = float(_dep_arts["Proc_{GW}"]["vars"]["M_{buf_{Proc_{GW}}}"]["_setpoint"])
    if _m_buf_proc > 0:
        _phi_system = _sum_m_act / _m_buf_proc
    else:
        _phi_system = float("nan")

    _nd_cols = ("key", "theta", "sigma", "eta", "rho")
    _nd_frame = pd.DataFrame([{_k: _r[_k] for _k in _nd_cols} for _r in _rows])
    _arch = aggregate_arch_dc(_rows, phi_system=_phi_system)
    _cond = arch_node_conditions(_rows)
    _cond["phi_system"] = {"value": _phi_system, "cap": 1.0,
                           "within": _phi_system <= 1.0}
    _artifacts = {_r["key"]: _r for _r in _rows}
    return {"nodes": _nd_frame, "arch": _arch, "conditions": _cond,
            "phi_system": _phi_system, "artifacts": _artifacts}


def _dc_to_doc(dc: Dict[str, Any]) -> Dict[str, Any]:
    """*_dc_to_doc()* serialise the Deployment DC overlay for the result envelope (DataFrame -> records).

    Args:
        dc (Dict[str, Any]): the overlay from `_deployment_dc` (`nodes` is a DataFrame).

    Returns:
        Dict[str, Any]: the same blocks with `nodes` as a list of records.
    """
    return {
        "nodes": dc["nodes"].to_dict(orient="records"),
        "arch": dc["arch"],
        "conditions": dc["conditions"],
        "phi_system": dc["phi_system"],
        "artifacts": dc["artifacts"],
    }


def _write_results(scn: str,
                   frame: pd.DataFrame,
                   net: pd.DataFrame,
                   req: Dict[str, Any],
                   method: str,
                   routing: Any,
                   topology: pd.DataFrame,
                   *,
                   dc: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
    """*_write_results()* serialise the Deployment outputs in the standard result envelope.

    Mirrors the analytic envelope: `network` aggregate + per-record nodes + the `routing` matrix, so the result is loadable for cross-method comparison and the deployment topology is reconstructable without the config.

    Args:
        scn (str): scenario name.
        frame (pd.DataFrame): the per-task flow frame.
        net (pd.DataFrame): the network aggregate (one row).
        req (Dict[str, Any]): the R1 / R2 adaptation verdict.
        method (str): solution method used.
        routing (Any): the task-level routing matrix.
        topology (pd.DataFrame): the per-task topology frame (queueing-diagram schema).

    Returns:
        Dict[str, str]: on-disk paths keyed by `profile` and `requirements`, relative to the repo root.
    """
    _out_dir = _RESULTS_BASE / method / "deployment" / scn
    _out_dir.mkdir(parents=True, exist_ok=True)
    _doc = {
        "scenario": scn,
        "perspective": "deployment",
        "method": method,
        "network": net.iloc[0].to_dict(),
        "tasks": frame.to_dict(orient="records"),
        "nodes": topology.to_dict(orient="records"),
        "routing": routing.tolist(),
    }
    if dc is not None:
        _doc["dc"] = _dc_to_doc(dc)
    _profile_path = _out_dir / "deployment.json"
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
    """*_print_summary()* print a one-screen summary of one Deployment run.

    Args:
        result (Dict[str, Any]): the dict returned by `run()`.
    """
    _net = result["network"].iloc[0]
    _req = result["requirements"]
    _op = _req["operating"]
    _adapt = _req["adapt_needed"]
    print(f"scenario={result['scenario']}  method={result['method']}")
    print(f"\tbinding={_net['binding_station']} (rho={_net['binding_rho']:.4f})  "
          f"rho_bar={_net['rho_bar']:.4f}  Proc-CPU={_net['rho_proc']:.4f}  "
          f"t_deployment={_net['t_deployment']*1000:.3f} ms")
    if _op["pass"]:
        _op_status = "within ceilings"
    else:
        _op_status = "BREACH"
    _proc_txt = ""
    if "rho_proc" in _op:
        _proc_txt = f", Proc-CPU={_op['rho_proc']:.4f} vs {_op['rho_cpu']:.2f}"
    print(f"\toperating: rho_binding={_op['rho_binding']:.4f} vs rho_eqs={_op['rho_eqs']:.2f}"
          f"{_proc_txt} -> {_op_status}  adapt_needed={_adapt}")
    _r2 = _req["R2"]
    if _r2["value"] is not None:
        if _r2["pass"]:
            _r2_status = "PASS"
        else:
            _r2_status = "FAIL"
        print(f"\tR2 v(art)={_r2['value']:.4f} vs <= {_r2['threshold']} -> {_r2_status}")
    if result["paths"]:
        for _k, _p in result["paths"].items():
            print(f"\twrote {_k}: {_p}")


def main() -> None:
    """*main()* CLI entry point.

    Parses flags, runs one scenario (or all with `--all`), and prints a concise summary.
    """
    _parser = argparse.ArgumentParser(
        description="Deployment-perspective open-flow analytic solver for CS-2 SASR.",)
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
