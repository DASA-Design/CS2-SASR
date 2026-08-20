# -*- coding: utf-8 -*-
"""
Module readout.py
=================

Deployment-perspective readout: reduces the open-flow per-task frame into the network aggregate the R1 / R2 verdict consumes. The verdict itself is the shared
`src.analytic.check_reqs`; this module only computes the deployment-specific quantities (per-task utilisation, the composite mean, the E-QS binding station,
the shared Proc-CPU aggregate, and the per-request hardware time).

The SD-write / SD-read / broker / gateway-task utilisations come from the flow solve (`src.analytic.deployment.flow`); the Proc-CPU aggregate is the measured Cabrera
anchor passed in (the shared-host CPU is not derivable from the entry demands).

Public API:
    - `aggregate_deployment(task_frame, *, name_map, proc_cpu, t_deployment)` flow frame -> one-row network aggregate.
"""
# native python modules
from __future__ import annotations

from typing import Any, Dict

# scientific stack
import numpy as np
import pandas as pd

# the four real LQN software servers (LINE-safe names) the binding / rho-bar read over
_REAL_TASKS = ("TGT_RH", "BRK", "MDB_r", "MDB_w")


def aggregate_deployment(task_frame: pd.DataFrame,
                         *,
                         name_map: Dict[str, str],
                         proc_cpu: float,
                         t_deployment: float) -> pd.DataFrame:
    """*aggregate_deployment()* reduce the per-task flow frame into a single network-wide row.

    Reads the per-task utilisation over the four real stations (`TGT_{RH}`, `BRK`, `MDB_{r}`, `MDB_{w}`), the composite `rho_bar` (their mean, Eq 8.10), the E-QS binding station (highest utilisation, the SD-write `MDB_{w}` in regime), the shared `Proc_{GW}` CPU aggregate (the measured anchor), and the per-request hardware time `t_deployment`. Names are mapped back to the LaTeX config keys via `name_map`.

    Args:
        task_frame (pd.DataFrame): the `src.analytic.deployment.flow.solve_tasks` frame (`task`, `host`, `mult`, `rho`, ...).
        name_map (Dict[str, str]): LINE-safe name -> config key (for display).
        proc_cpu (float): the measured shared Proc-CPU utilisation anchor for the scenario.
        t_deployment (float): the contention-free per-request processing time in seconds.

    Returns:
        pd.DataFrame: single-row frame with `rho_bar`, `max_rho`, `binding_station`, `binding_rho`, `rho_proc`, `t_deployment`, and the per-task utilisations under `rho_<task>`.
    """
    _real = task_frame[task_frame["task"].isin(_REAL_TASKS)]
    _rhos = dict(zip(_real["task"], _real["rho"]))

    _names = list(_REAL_TASKS)
    _vals = np.array([float(_rhos.get(_n, np.nan)) for _n in _names], dtype=float)
    _binding_idx = int(np.nanargmax(_vals))
    _binding_safe = _names[_binding_idx]

    _row_out: Dict[str, Any] = {
        "rho_bar": float(np.nanmean(_vals)),
        "max_rho": float(np.nanmax(_vals)),
        "binding_station": name_map.get(_binding_safe, _binding_safe),
        "binding_rho": float(_vals[_binding_idx]),
        "rho_proc": float(proc_cpu),
        "t_deployment": float(t_deployment),
    }
    for _t in _REAL_TASKS:
        _row_out[f"rho_{name_map.get(_t, _t)}"] = float(_rhos.get(_t, np.nan))
    return pd.DataFrame([_row_out])
