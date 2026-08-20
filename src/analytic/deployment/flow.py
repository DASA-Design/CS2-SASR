# -*- coding: utf-8 -*-
"""
Module flow.py
==============

Analytic open-flow solver for the CS-2 SASR Hardware Deployment LQN.

The deployment is an OPEN system: requests arrive at the gateway at `lambda_req`
and fan out through the call graph to the hardware devices (CPU host, SD-read,
SD-write, network delay). Per-device utilisation is the open-queueing-network
reading and is exact from the visit ratios alone (no layered solve needed):

    rho_station = lambda_req * sum_e( V_e * D_e ) / m

where `V_e` is the visit ratio of entry `e` (mean executions per request) and
`D_e` its host demand. The visit ratios solve the call-multiplier balance
`V = b + V M` (`b` the unit arrival at the root entry, `M[i, j]` the mean calls
`i -> j`), i.e. `V = b (I - M)^-1`. Unlike a Jackson routing matrix, `M` carries
visit MULTIPLIERS (an entry can call several children deterministically, so a row
may sum above 1), which is exactly the LQN fork-to-many-calls semantics.

This handles the model's non-strict layering and skip-level fan-in cleanly, where
the analytic layered solvers (LN ignores open arrivals, lqns asserts on the
cross-layer topology) cannot. It reproduces the notes' Table 8.14 SD-write
utilisation to the digit (0.255 / 0.637 / 0.298). The simultaneous-resource
inflation an LQN would add affects response times, not utilisations, and is the
job of the stochastic (lqsim) method, not this analytic solve.

Public API:
    - `compute_visits(spec)` LqnSpec -> per-entry visit ratios.
    - `solve_tasks(spec, lam_req)` -> per-task open-flow utilisation frame.
    - `proc_time(spec, visits)` -> contention-free per-request processing time (s).
"""
# native python modules
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

# scientific stack
import numpy as np
import pandas as pd

# local modules
from src.analytic.queues import QueueMMsK
from src.line.layered import LqnSpec

# the four non-pseudo software servers (LINE-safe names); pseudo = source / network delay
_REAL_TASKS = ("TGT_RH", "BRK", "MDB_r", "MDB_w")


def compute_visits(spec: LqnSpec) -> Dict[str, float]:
    """*compute_visits()* per-entry visit ratios from the call-multiplier balance.

    Solves `V = b (I - M)^-1` where `b` places the unit arrival on the reference-task entry and `M[i, j]` is the mean number of calls from entry `i` to entry `j`. The result `V_e` is the mean number of executions of entry `e` per arriving request.

    Args:
        spec (LqnSpec): the layered model spec (hosts / tasks / entries / calls).

    Raises:
        ValueError: when the spec has no reference (`REF`) task to seat the arrival.

    Returns:
        Dict[str, float]: visit ratio keyed by entry name.
    """
    _ents = [_e.name for _e in spec.entries]
    _idx = {_n: _i for _i, _n in enumerate(_ents)}
    _n = len(_ents)
    _mat = np.zeros((_n, _n))
    for _e in spec.entries:
        for _c in _e.calls:
            _mat[_idx[_e.name], _idx[_c.target]] += _c.mean

    _ref_tasks = set()
    for _t in spec.tasks:
        if _t.sched.upper() == "REF":
            _ref_tasks.add(_t.name)
    _roots: List[str] = []
    for _e in spec.entries:
        if _e.task in _ref_tasks:
            _roots.append(_e.name)
    if len(_roots) == 0:
        _msg = "deployment spec has no reference (REF) task to seat the open arrival"
        raise ValueError(_msg)

    _b = np.zeros(_n)
    _b[_idx[_roots[0]]] = 1.0
    _v = _b @ np.linalg.inv(np.eye(_n) - _mat)
    return {_ents[_i]: float(_v[_i]) for _i in range(_n)}


def solve_tasks(spec: LqnSpec, lam_req: float) -> pd.DataFrame:
    """*solve_tasks()* per-task open-flow utilisation frame for one workload.

    Aggregates the entry visit ratios and host demands onto their tasks and computes `rho = lam_req * sum_e(V_e * D_e) / mult`. Infinite-server pseudo tasks (the request source, the network delay) carry `mult = inf` and report `rho` against `m = 1` for reference only; the real-station utilisations are the load-bearing rows.

    Args:
        spec (LqnSpec): the layered model spec.
        lam_req (float): open arrival rate in req/s.

    Returns:
        pd.DataFrame: one row per task with `task`, `host`, `sched`, `mult`, `visits`, `load_s`, `rho`.
    """
    _v = compute_visits(spec)
    _load: Dict[str, float] = {}
    _vis: Dict[str, float] = {}
    for _e in spec.entries:
        _load[_e.task] = _load.get(_e.task, 0.0) + _v[_e.name] * _e.demand
        _vis[_e.task] = _vis.get(_e.task, 0.0) + _v[_e.name]

    _rows: List[Dict[str, object]] = []
    for _t in spec.tasks:
        if _t.mult == float("inf"):
            _m = 1.0
        else:
            _m = float(_t.mult)
        _ld = _load.get(_t.name, 0.0)
        _rho = lam_req * _ld / _m
        _rows.append({
            "task": _t.name,
            "host": _t.host,
            "sched": _t.sched,
            "mult": _t.mult,
            "visits": _vis.get(_t.name, 0.0),
            "load_s": _ld,
            "rho": _rho,
        })
    return pd.DataFrame(_rows)


def _queue_metrics(sched: str, lam: float, mu: float, c: int,
                   cap: Optional[int]) -> Tuple[float, float, float, float]:
    """*_queue_metrics()* per-station M/M/c/K queue metrics for the topology readout.

    A finite-capacity station (`FCFS` / `PS` with a `cap`) is solved as M/M/c/K so the buffer limit bounds the queue; a delay / reference / unbounded element (`INF` / `REF` or no `cap`) carries no queue (`Lq = Wq = 0`, `W = 1 / mu`). The deployment flow gives the exact utilisation; this layers the per-station queueing on it, the layered counterpart of the Components M/M/c/K per-node solve.

    Args:
        sched (str): scheduling discipline (`REF` / `INF` / `FCFS` / `PS`).
        lam (float): station arrival rate in req/s.
        mu (float): station service rate in 1/s.
        c (int): server multiplicity.
        cap (Optional[int]): finite capacity `K`; `None` for a delay / unbounded element.

    Returns:
        Tuple[float, float, float, float]: `(L, Lq, W, Wq)`.
    """
    if lam <= 0.0 or mu <= 0.0:
        return 0.0, 0.0, 0.0, 0.0
    if sched.upper() in ("REF", "INF") or cap is None:
        _w = 1.0 / mu
        return lam * _w, 0.0, _w, 0.0
    _q = QueueMMsK(lamb=lam, mu=mu, c_max=int(c), K_max=int(cap))
    _q.calculate_metrics()
    _m = _q.get_metrics()
    return float(_m["L"]), float(_m["Lq"]), float(_m["W"]), float(_m["Wq"])


def _node_row(key: str, host_name: str, sched: str, mult: float,
              visits: float, load: float, lam_req: float,
              cap: Optional[int]) -> Dict[str, Any]:
    """*_node_row()* one topology-frame row in the queueing-diagram schema.

    Utilisation comes from the flow (`rho = lambda_req * load / m`); the queue metrics (`L`, `Lq`, `W`, `Wq`) come from the per-station M/M/c/K solve (`FCFS` / `PS`) or the delay reading (`REF` / `INF`). Every node carries real values so the network aggregate stays intact; the pseudo elements (the `REF` source and the `INF` network delay) are flagged as not-applicable at the plot layer (`src.view.plot_lqn_topology`), not nulled here.

    Args:
        key (str): the display key (LaTeX config name).
        host_name (str): the `name` column (host for a task, role for a host).
        sched (str): the scheduling discipline (`REF` / `INF` / `FCFS` / `PS`).
        mult (float): server multiplicity (`m`); `float("inf")` for a delay element.
        visits (float): mean executions per request.
        load (float): visit-weighted host demand per request (seconds).
        lam_req (float): open arrival rate in req/s.
        cap (Optional[int]): finite capacity `K` for the M/M/c/K queue; `None` for a delay element.

    Returns:
        Dict[str, Any]: the per-node record.
    """
    if mult == float("inf"):
        _m = 1.0
        _c = 999
    else:
        _m = float(mult)
        _c = int(mult)
    _lam = visits * lam_req
    if load > 1e-12:
        _mu = visits / load
    else:
        _mu = 1e9
    _l, _lq, _w, _wq = _queue_metrics(sched, _lam, _mu, _c, cap)
    if cap is not None:
        _k = int(cap)
    else:
        _k = 0
    return {
        "key": key,
        "name": host_name,
        "type": sched,
        "lambda": _lam,
        "mu": _mu,
        "c": _c,
        "K": _k,
        "rho": lam_req * load / _m,
        "L": _l,
        "Lq": _lq,
        "W": _w,
        "Wq": _wq,
    }


def build_topology(spec: LqnSpec, lam_req: float, *,
                   name_map: Dict[str, str]) -> Tuple[Any, pd.DataFrame, pd.DataFrame]:
    """*build_topology()* task + host routing matrix, per-node frame, and aggregate for the topology plot.

    Builds the two-tier deployment graph: the entry call graph collapsed onto the tasks (a task-to-task edge carries the visit-weighted call flow `sum V_e * mean`), plus a task-to-host "deployed-on" edge for each task (the LQN host tier). Tasks are utilisation `rho = lambda_req * load / m_task`; a host aggregates the tasks pinned to it (`rho = lambda_req * sum(load) / m_host`, so the shared `Proc_{GW}` carries `TGT + BRK`). The per-node frame is in the queueing-diagram schema so `src.view.plot_qn_topology` renders the mesh coloured by utilisation.

    Args:
        spec (LqnSpec): the layered model spec.
        lam_req (float): open arrival rate in req/s.
        name_map (Dict[str, str]): LINE-safe name -> LaTeX config key (task + host display).

    Returns:
        Tuple[Any, pd.DataFrame, pd.DataFrame]: the `(n_nodes, n_nodes)` routing matrix (node order = tasks then hosts, reference task first), the per-node frame, and the one-row network aggregate (`avg_mu`, `avg_rho`, `L_net`, `total_throughput`).
    """
    _v = compute_visits(spec)
    _vis: Dict[str, float] = {}
    _load: Dict[str, float] = {}
    for _e in spec.entries:
        _vis[_e.task] = _vis.get(_e.task, 0.0) + _v[_e.name]
        _load[_e.task] = _load.get(_e.task, 0.0) + _v[_e.name] * _e.demand

    _task_names = [_t.name for _t in spec.tasks]
    _host_names = [_h.name for _h in spec.hosts]
    _nodes = _task_names + _host_names
    _idx = {_n: _i for _i, _n in enumerate(_nodes)}
    _entry_task = {_e.name: _e.task for _e in spec.entries}

    _n = len(_nodes)
    _rout = np.zeros((_n, _n))
    for _e in spec.entries:
        for _c in _e.calls:
            _rout[_idx[_entry_task[_e.name]], _idx[_entry_task[_c.target]]] += _v[_e.name] * _c.mean
    for _t in spec.tasks:
        _rout[_idx[_t.name], _idx[_t.host]] += 1.0

    # host aggregates: sum the load + visits of the tasks pinned to each host
    _host_load: Dict[str, float] = {}
    _host_vis: Dict[str, float] = {}
    _host_cap: Dict[str, Optional[int]] = {}
    for _h in spec.hosts:
        _host_cap[_h.name] = _h.K
    for _t in spec.tasks:
        _host_load[_t.host] = _host_load.get(_t.host, 0.0) + _load.get(_t.name, 0.0)
        _host_vis[_t.host] = _host_vis.get(_t.host, 0.0) + _vis.get(_t.name, 0.0)

    _rows: List[Dict[str, Any]] = []
    for _t in spec.tasks:
        _rows.append(_node_row(name_map.get(_t.name, _t.name),
                               name_map.get(_t.host, _t.host),
                               _t.sched, _t.mult,
                               _vis.get(_t.name, 0.0), _load.get(_t.name, 0.0),
                               lam_req, _host_cap.get(_t.host)))
    for _h in spec.hosts:
        _rows.append(_node_row(name_map.get(_h.name, _h.name),
                               "processor", _h.sched, _h.mult,
                               _host_vis.get(_h.name, 0.0),
                               _host_load.get(_h.name, 0.0), lam_req, _h.K))
    _frame = pd.DataFrame(_rows)

    _finite_mu = _frame.loc[_frame["mu"] < 1e9, "mu"]
    if len(_finite_mu) > 0:
        _avg_mu = float(_finite_mu.mean())
    else:
        _avg_mu = 0.0
    _net = pd.DataFrame([{
        "nodes": int(_n),
        "total_throughput": float(lam_req),
        "avg_rho": float(_frame["rho"].mean()),
        "avg_mu": _avg_mu,
        "L_net": float(_frame["L"].sum()),
    }])
    return _rout, _frame, _net


def proc_time(spec: LqnSpec, visits: Optional[Dict[str, float]] = None) -> float:
    """*proc_time()* contention-free per-request processing time t_deployment (s).

    Sums the visit-weighted host demands over every entry, `sum_e(V_e * D_e)`, the expected service time a request accrues across the deployment devices with no queueing. Queue-wait inflation under load is the stochastic (lqsim) method's contribution, not this analytic reading.

    Args:
        spec (LqnSpec): the layered model spec.
        visits (Optional[Dict[str, float]]): precomputed visit ratios; recomputed when omitted.

    Returns:
        float: contention-free processing time in seconds.
    """
    if visits is None:
        _v = compute_visits(spec)
    else:
        _v = visits
    _t = 0.0
    for _e in spec.entries:
        _t += _v[_e.name] * _e.demand
    return _t
