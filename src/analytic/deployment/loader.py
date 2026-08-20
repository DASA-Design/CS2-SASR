# -*- coding: utf-8 -*-
"""
Module loader.py
================

Config-to-`LqnSpec` loader for the CS-2 SASR Hardware Deployment perspective.

Reads the `deployment.line_specs` block (`hosts` / `tasks` / `entries`) plus the
per-scenario `environments.deployment` (`_workload` lambda_req + `_calls` graph)
and assembles the engine-agnostic `LqnSpec` (`HostSpec` / `TaskSpec` / `EntrySpec`
/ `CallSpec`) that `src.line.solve_lqn` consumes. The LQN is closed: the reference
task (`PEERS`) multiplicity is scaled per scenario so the emergent throughput
tracks `lambda_req` (6.06 / 20.86 / 7.05 req/s) against the baseline population.

LINE rejects `{}` in element names when it shells out to the external LQNS / lqsim
backends, so the LaTeX-subscript config keys (`TGT_{RH}`, `Proc_{GW}`, ...) are
sanitised to a LINE-safe form (`TGT_RH`, ...) at the engine boundary; the readout
maps the result rows back to the config keys via `name_map`.

Public API:
    - `load_lqn_spec(scenario)` -> `(LqnSpec, name_map)`; `name_map` is LINE-safe -> config key.
    - `safe_name(key)` the LINE-safe sanitiser (exposed for the readout).
"""
# native python modules
from __future__ import annotations

from typing import Any, Dict, List, Tuple

# local modules
from src.io import load_lqn_profile
from src.line.layered import CallSpec, EntrySpec, HostSpec, LqnSpec, TaskSpec

# baseline reference-task population + arrival rate (closed-LQN driver)
_BASE_MULT = 10
_BASE_LAMBDA_REQ = 6.06


def load_deployment_workload(scenario: str) -> Dict[str, float]:
    """*load_deployment_workload()* read the per-scenario deployment workload anchors.

    Returns the open-arrival rate `lambda_req` (req/s) that drives the visit-ratio flow solve and the measured `proc_cpu` (the Cabrera shared-CPU utilisation, an empirical anchor the model does not derive).

    Args:
        scenario (str): one of `baseline`, `E1`, `E3`.

    Returns:
        Dict[str, float]: `{"lambda_req": float, "proc_cpu": float}` for the scenario.
    """
    _dep = load_lqn_profile(scenario)
    _wl = _dep["environments"]["_workload"][scenario]
    return {
        "lambda_req": float(_wl["lambda_req"]),
        "proc_cpu": float(_wl["proc_cpu"]),
    }


def safe_name(key: str) -> str:
    """*safe_name()* map a LaTeX-subscript config key to a LINE-safe element name.

    Strips the braces of the subscript form (`TGT_{RH}` -> `TGT_RH`, `Proc_{GW}` -> `Proc_GW`) so the external LQNS / lqsim backends accept the name; the transform is reversible by lookup, not by parsing.

    Args:
        key (str): config element key (possibly LaTeX-subscript form).

    Returns:
        str: LINE-safe name with `{` / `}` removed.
    """
    return key.replace("{", "").replace("}", "")


def _mult(value: Any) -> float:
    """*_mult()* coerce a multiplicity field to a number, mapping `"inf"` to infinity.

    Args:
        value (Any): multiplicity from the config (`int` or the string `"inf"`).

    Returns:
        float: the multiplicity, `float("inf")` for an infinite-server / delay element.
    """
    if isinstance(value, str) and value.lower() in ("inf", "infinity"):
        return float("inf")
    return float(value)


def _clients_mult(scenario_env: Dict[str, Any], scenario: str) -> int:
    """*_clients_mult()* reference-task population scaled to the scenario's `lambda_req`.

    The closed LQN's throughput rises with the reference population; scaling the baseline population by `lambda_req / lambda_req_baseline` makes the emergent throughput track the scenario workload (baseline keeps the `_BASE_MULT` population).

    Args:
        scenario_env (Dict[str, Any]): the `environments.deployment` block.
        scenario (str): scenario name.

    Returns:
        int: reference-task multiplicity for the scenario (at least 1).
    """
    _workload = scenario_env.get("_workload", {}).get(scenario, {})
    _lam = float(_workload.get("lambda_req", _BASE_LAMBDA_REQ))
    _scaled = round(_BASE_MULT * _lam / _BASE_LAMBDA_REQ)
    return max(1, int(_scaled))


def load_lqn_spec(scenario: str) -> Tuple[LqnSpec, Dict[str, str]]:
    """*load_lqn_spec()* build the Deployment `LqnSpec` for one scenario from the config.

    Reads `deployment.line_specs` + `environments.deployment`, sanitises element names for LINE, scales the reference-task population to the scenario `lambda_req`, and threads the per-scenario call graph onto the entries.

    Args:
        scenario (str): one of `baseline`, `E1`, `E3`.

    Returns:
        Tuple[LqnSpec, Dict[str, str]]: the spec for `src.line.solve_lqn`, and a `name_map` of LINE-safe name -> config key (for the readout).
    """
    _dep = load_lqn_profile(scenario)
    _line = _dep["artifacts"]["line_specs"]
    _env = _dep["environments"]
    _name_map: Dict[str, str] = {}

    # hosts -> HostSpec
    _hosts: List[HostSpec] = []
    for _hkey, _h in _line["hosts"].items():
        _safe = safe_name(_hkey)
        _name_map[_safe] = _hkey
        _hk = _h.get("K")
        if _hk is not None:
            _hk = int(_hk)
        _hosts.append(HostSpec(name=_safe, mult=_mult(_h["mult"]),
                               sched=_h["sched"], K=_hk))

    # tasks -> TaskSpec (reference-task population scaled to lambda_req)
    _ref_mult = _clients_mult(_env, scenario)
    _tasks: List[TaskSpec] = []
    for _tkey, _t in _line["tasks"].items():
        _safe = safe_name(_tkey)
        _name_map[_safe] = _tkey
        _is_ref = _t["sched"].upper() == "REF"
        _tmult = _ref_mult if _is_ref else _mult(_t["mult"])
        _tasks.append(TaskSpec(name=_safe,
                               host=safe_name(_t["host"]),
                               mult=_tmult,
                               sched=_t["sched"],
                               think=float(_t.get("think", 0.0))))

    # per-scenario call graph grouped by source entry
    _calls_by_src: Dict[str, List[CallSpec]] = {}
    for _call in _env["_calls"][scenario]:
        _src = safe_name(_call["from"])
        _kind = "async" if _call.get("kind") == "async" else "sync"
        _calls_by_src.setdefault(_src, []).append(
            CallSpec(target=safe_name(_call["to"]),
                     mean=float(_call["mean"]),
                     kind=_kind))

    # entries -> EntrySpec (demand ms -> s, calls attached)
    _entries: List[EntrySpec] = []
    for _ekey, _e in _line["entries"].items():
        _safe = safe_name(_ekey)
        _name_map[_safe] = _ekey
        _entries.append(EntrySpec(name=_safe,
                                  task=safe_name(_e["task"]),
                                  demand=float(_e["demand_ms"]) / 1000.0,
                                  calls=tuple(_calls_by_src.get(_safe, ()))))

    _spec = LqnSpec(name=f"deployment/{scenario}",
                    hosts=tuple(_hosts),
                    tasks=tuple(_tasks),
                    entries=tuple(_entries))
    return _spec, _name_map
