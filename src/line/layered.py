# -*- coding: utf-8 -*-
"""
Module layered.py
=================

Layered-queueing-network (LQN) resources the project methods consume, the
layered counterpart to `src.line.adapter` (which covers flat / ordinary QNs).
Together they expose all four capability quadrants of the LINE engine:

    | model    | analytic                         | stochastic              |
    | -------- | -------------------------------- | ----------------------- |
    | flat QN  | solve_nodes(cfg, solver=mva/...) | solve_nodes(cfg, jmt/ssa) |
    | layered  | solve_lqn(spec, solver=ln/lqns)  | solve_lqn(spec, lqsim)  |

The LQN is described by a config-agnostic in-memory spec (`LqnSpec` and its
`HostSpec` / `TaskSpec` / `EntrySpec` / `CallSpec` parts) so a future config
loader (e.g. promoted from `dflt.json` / `opti.json`) only has to populate the
dataclasses; the builder and solver below do not care where the spec came from.

Public API:
    - `build_lqn(spec)` LqnSpec -> LINE `LayeredNetwork`.
    - `solve_lqn(spec, *, solver, **kw)` build + solve -> per-element DataFrame.
    - spec dataclasses `LqnSpec`, `HostSpec`, `TaskSpec`, `EntrySpec`, `CallSpec`.

`line_solver` is imported lazily inside the functions so importing this module
does not hard-require LINE to be installed.
"""
# native python modules
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

# scientific stack
import pandas as pd

# lowercase layered solver name -> how to dispatch it
_LQN_SOLVERS = ("ln", "lqns", "lqsim")


@dataclass(frozen=True)
class CallSpec:
    """**CallSpec** one call from an entry's activity to another task's entry.

    Attributes:
        target (str): name of the called entry.
        mean (float): mean number of calls per activity execution (`y` for sync, `z` for async).
        kind (str): `"sync"` (blocking) or `"async"` (fire-and-forget). Defaults to `"sync"`.
    """

    target: str
    mean: float
    kind: str = "sync"


@dataclass(frozen=True)
class HostSpec:
    """**HostSpec** a processor (physical host) the tasks pin to.

    Attributes:
        name (str): unique host name.
        mult (float): multiplicity `m` (core count); use `float("inf")` for a pseudo / delay host.
        sched (str): scheduling strategy name (`PS`, `FCFS`, `INF`). Defaults to `PS`.
        K (Optional[int]): finite capacity (queue + service slots) for the M/M/c/K queueing readout; `None` for an unbounded / delay host. Ignored by the LINE LQN build (LINE tasks queue unbounded). Defaults to None.
    """

    name: str
    mult: float
    sched: str = "PS"
    K: Optional[int] = None


@dataclass(frozen=True)
class TaskSpec:
    """**TaskSpec** a software server running on a host.

    Attributes:
        name (str): unique task name.
        host (str): name of the host this task pins to.
        mult (float): multiplicity `c` (thread-pool size); `float("inf")` for an infinite-server task.
        sched (str): scheduling strategy name (`FCFS`, `INF`, `REF`). `REF` marks the reference (workload-driver) task. Defaults to `FCFS`.
        think (float): think time `Z` in seconds (reference tasks). Defaults to 0.0 (no think time).
    """

    name: str
    host: str
    mult: float
    sched: str = "FCFS"
    think: float = 0.0


@dataclass(frozen=True)
class EntrySpec:
    """**EntrySpec** a class of service offered by a task.

    Attributes:
        name (str): unique entry name.
        task (str): name of the task that hosts this entry.
        demand (float): host execution demand `D` in seconds (phase-1). Use 0.0 for a pure-think reference entry.
        calls (Tuple[CallSpec, ...]): onward calls this entry issues. Defaults to no calls (a leaf entry).
    """

    name: str
    task: str
    demand: float
    calls: Tuple[CallSpec, ...] = ()


@dataclass(frozen=True)
class LqnSpec:
    """**LqnSpec** a complete layered-queueing-network model, engine-agnostic.

    Attributes:
        name (str): model name.
        hosts (Tuple[HostSpec, ...]): processors (real + pseudo).
        tasks (Tuple[TaskSpec, ...]): software servers; exactly one should carry `sched="REF"`.
        entries (Tuple[EntrySpec, ...]): service interfaces with demands + call graph.
    """

    name: str
    hosts: Tuple[HostSpec, ...]
    tasks: Tuple[TaskSpec, ...]
    entries: Tuple[EntrySpec, ...]


def _sched(name: str) -> Any:
    """*_sched()* map a scheduling-strategy name to the LINE `SchedStrategy` member.

    Args:
        name (str): one of `PS`, `FCFS`, `INF`, `REF` (case-insensitive).

    Raises:
        ValueError: when the name is not a supported strategy.

    Returns:
        Any: the matching `SchedStrategy` enum value.
    """
    from line_solver import SchedStrategy

    _table = {
        "PS": SchedStrategy.PS,
        "FCFS": SchedStrategy.FCFS,
        "INF": SchedStrategy.INF,
        "REF": SchedStrategy.REF,
    }
    _key = name.upper()
    if _key not in _table:
        _msg = f"unknown scheduling strategy {name!r}; allowed: {sorted(_table)}"
        raise ValueError(_msg)
    return _table[_key]


def _mult(value: float) -> Any:
    """*_mult()* coerce a multiplicity to the form LINE expects (int, or float inf).

    Args:
        value (float): multiplicity; `float("inf")` stays infinite, anything else becomes an int.

    Returns:
        Any: `float("inf")` or an int.
    """
    if value == float("inf"):
        return float("inf")
    return int(value)


def _async_target_entries(spec: LqnSpec) -> set[str]:
    """*_async_target_entries()* the set of entry names that are the target of an asynchronous call.

    An entry reached only by `asynch_call` (send-no-reply) accepts no rendezvous, so it must not `replies_to` its own entry; the external LQNS / lqsim backends reject the spurious reply (`invalid reply ... does not accept rendezvous requests`). Sync targets and reference entries are excluded.

    Args:
        spec (LqnSpec): the layered model spec.

    Returns:
        set[str]: entry names targeted by at least one async call.
    """
    _async: set[str] = set()
    for _e in spec.entries:
        for _c in _e.calls:
            if _c.kind == "async":
                _async.add(_c.target)
    return _async


def build_lqn(spec: LqnSpec, *, ps_quantum: Optional[float] = None) -> Any:
    """*build_lqn()* build a LINE `LayeredNetwork` from an engine-agnostic spec.

    Creates a Processor per host, a Task per task (with think time + reference role),
    an Entry per entry, and the entry's activity graph: a bound activity carrying the
    host demand, then the entry's calls. A single (or no) call sits on the bound
    activity directly; multiple calls are chained as one `Immediate` activity per call
    after the bound activity via a `Serial` precedence, because LINE does not propagate
    visit ratios when several calls share one activity. The last activity in the chain
    replies, except for a reference task or an async-target entry (which accepts no
    rendezvous and so must not reply). A zero demand becomes an `Immediate` distribution.

    Args:
        spec (LqnSpec): the layered model to build.
        ps_quantum (Optional[float]): time quantum (seconds) to set on every `PS` processor. The external LQNS / lqsim backends require a quantum for processor-sharing scheduling; the native `ln` analytic solver does not, so this defaults to None (no quantum set, byte-identical analytic build).

    Returns:
        Any: a LINE `LayeredNetwork` ready to solve.
    """
    from line_solver import (LayeredNetwork, Processor, Task, Entry, Activity,
                             ActivityPrecedence, Exp, Immediate)

    _model = LayeredNetwork(spec.name)
    _async_targets = _async_target_entries(spec)

    _procs: Dict[str, Any] = {}
    for _h in spec.hosts:
        _proc = Processor(_model, _h.name, _mult(_h.mult), _sched(_h.sched))
        if ps_quantum is not None and _h.sched.upper() == "PS":
            _proc.set_quantum(float(ps_quantum))
        _procs[_h.name] = _proc

    _tasks: Dict[str, Any] = {}
    _task_sched: Dict[str, str] = {}
    for _t in spec.tasks:
        _task = Task(_model, _t.name, _mult(_t.mult), _sched(_t.sched)).on(_procs[_t.host])
        if _t.think and _t.think > 0.0:
            _task.set_think_time(Exp.fit_mean(_t.think))
        _tasks[_t.name] = _task
        _task_sched[_t.name] = _t.sched.upper()

    _entries: Dict[str, Any] = {}
    for _e in spec.entries:
        _entries[_e.name] = Entry(_model, _e.name).on(_tasks[_e.task])

    for _e in spec.entries:
        _task = _tasks[_e.task]
        _entry = _entries[_e.name]
        _is_ref = _task_sched[_e.task] == "REF"
        # a reference entry, or one reached only by async calls, issues no reply
        _no_reply = _is_ref or (_e.name in _async_targets)
        if _e.demand and _e.demand > 0.0:
            _dist = Exp.fit_mean(_e.demand)
        else:
            _dist = Immediate()
        _bound = Activity(_model, f"{_e.name}_act", _dist).on(_task).bound_to(_entry)
        _calls = list(_e.calls)
        if len(_calls) <= 1:
            # single (or no) call sits on the bound activity directly
            for _call in _calls:
                _add_call(_bound, _entries[_call.target], _call)
            if not _no_reply:
                _bound.replies_to(_entry)
        else:
            # multiple calls: one Immediate activity per call, chained Serial,
            # so LINE propagates each call's visit ratio (a shared activity does not)
            _seq = [_bound]
            for _i, _call in enumerate(_calls):
                _ai = Activity(_model, f"{_e.name}_c{_i}", Immediate()).on(_task)
                _add_call(_ai, _entries[_call.target], _call)
                _seq.append(_ai)
            if not _no_reply:
                _seq[-1].replies_to(_entry)
            _task.add_precedence(ActivityPrecedence.Serial(*_seq))

    return _model


def _add_call(activity: Any, target_entry: Any, call: "CallSpec") -> None:
    """*_add_call()* attach one synchronous or asynchronous call to an activity.

    Args:
        activity (Any): the LINE `Activity` issuing the call.
        target_entry (Any): the called entry handle.
        call (CallSpec): the call spec (`mean` count, `kind`).
    """
    if call.kind == "async":
        activity.asynch_call(target_entry, call.mean)
    else:
        activity.synch_call(target_entry, call.mean)


def solve_lqn(spec: LqnSpec,
              *,
              solver: str = "lqns",
              ps_quantum: Optional[float] = None,
              **solver_kw: Any) -> pd.DataFrame:
    """*solve_lqn()* build a layered model and solve it with LINE, returning the per-element frame.

    Capability switch via `solver`:

        - `"ln"`: native LINE meta-solver, MVA per layer (analytic, no external tool).
        - `"lqns"`: external LQNS analytical solver (needs `lqns` on PATH).
        - `"lqsim"`: external LQNS simulator (needs `lqsim` on PATH); the stochastic-LQN path.

    Args:
        spec (LqnSpec): the layered model to solve.
        solver (str): one of `ln`, `lqns`, `lqsim`. Defaults to `lqns`.
        ps_quantum (Optional[float]): time quantum (seconds) for `PS` processors; required by the external `lqns` / `lqsim` backends, ignored by `ln`. Defaults to None.
        solver_kw (Any): extra keyword args forwarded to the solver (e.g. `seed` / `samples` for `lqsim`).

    Raises:
        ValueError: when `solver` is not recognised.

    Returns:
        pd.DataFrame: per-element metrics with columns `Node, NodeType, QLen, Util, RespT, ResidT, ArvR, Tput` (`NaN` where undefined for an element). Filter `NodeType == "Task"` for the per-task utilisations used by the deployment readout.
    """
    _key = solver.lower()
    if _key not in _LQN_SOLVERS:
        _msg = f"unknown layered solver {solver!r}; allowed: {list(_LQN_SOLVERS)}"
        raise ValueError(_msg)

    _model = build_lqn(spec, ps_quantum=ps_quantum)
    if _key == "ln":
        from line_solver import SolverLN, SolverMVA
        _table = SolverLN(_model, lambda layer: SolverMVA(layer)).get_avg_table()
    elif _key == "lqns":
        from line_solver import SolverLQNS
        _table = SolverLQNS(_model, **solver_kw).get_avg_table()
    else:
        from line_solver import SolverLQNS
        _table = SolverLQNS(_model, method="lqsim", **solver_kw).get_avg_table()

    if hasattr(_table, "data"):
        return _table.data
    return _table
