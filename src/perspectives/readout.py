# -*- coding: utf-8 -*-
"""
Module readout.py
=================

Shared data layer for the CS-2 SASR perspectives: turns a solver-agnostic per-node / per-task frame into the network aggregate and the utilisation evidence the verdict reads. It is the CS-2 counterpart of the loss-network `aggregate_net`: SASR has no FAIL sink, so the loss-network columns are inert here and dropped, and the binding-station reading (highest-utilisation node) replaces absorbed leak flow.

This is the data half of the data-vs-verdict split: the R1 / R2 + operating adaptation verdict lives in `src.analytic.check_reqs` (the evaluation layer).

The aggregation reuses `src.analytic.aggregate_net`; this module holds no solver code and no disk IO, so the same readout serves the analytic and future stochastic engines.

Public API:
    - `aggregate_components(nodes, *, cfg)` per-node frame -> one-row network aggregate.
    - `rho_contributions(nodes, top_k)` -> top-utilisation stations (verdict evidence).
"""
# native python modules
from __future__ import annotations

from typing import Any, Dict, List

# scientific stack
import numpy as np
import pandas as pd

# local modules
from src.analytic import aggregate_net
from src.io import NetCfg

# loss-network columns aggregate_net carries for the loss-network FAIL model; inert (and
# meaningless) for the no-FAIL CS-2 views, so they are dropped from the aggregate.
# avg_mu is kept: it is a plain mean service rate the topology plotter reads.
_FAIL_COLS = ("eps_e2e", "chi_out", "W_e2e", "Wq_e2e")


def aggregate_components(nodes: pd.DataFrame, *, cfg: NetCfg) -> pd.DataFrame:
    """*aggregate_components()* reduce the per-node frame into a single network-wide row.

    Delegates the shared aggregation (`avg_rho`, `max_rho`, `L_net`, `Lq_net`, `W_net`) to `src.analytic.aggregate_net`, drops the loss-network columns, then adds the CS-2 fields: the binding station (highest-utilisation node, the SASR `CMW` writer in regime) and the gateway-internal per-request time `t_components = L_net / lambda_z_total` (General Response Time Law, equal to `sum_j V_j * W_j`).

    Args:
        nodes (pd.DataFrame): per-node metrics with columns `key`, `lambda`, `mu`, `rho`, `L`, `Lq`, `W`, `Wq`.
        cfg (NetCfg): resolved configuration; supplies the total external arrival rate `lambda_z_total`.

    Returns:
        pd.DataFrame: single-row frame with `nodes`, `total_throughput`, `avg_rho`, `max_rho`, `binding_station`, `binding_rho`, `L_net`, `Lq_net`, `W_net`, `t_components`.
    """
    _row = aggregate_net(nodes).iloc[0].to_dict()
    for _c in _FAIL_COLS:
        _row.pop(_c, None)
    _rhos = nodes["rho"].to_numpy(dtype=float)
    _binding_idx = int(np.argmax(_rhos))
    _lam_z_total = float(cfg.build_lam_z_vec().sum())
    _row["binding_station"] = str(nodes["key"].iloc[_binding_idx])
    _row["binding_rho"] = float(_rhos[_binding_idx]) if _rhos.size else 0.0
    if _lam_z_total > 0.0:
        _row["t_components"] = float(_row["L_net"]) / _lam_z_total
    else:
        _row["t_components"] = 0.0
    return pd.DataFrame([_row])


def rho_contributions(nodes: pd.DataFrame, top_k: int = 5) -> List[Dict[str, Any]]:
    """*rho_contributions()* top-`top_k` stations by utilisation, as verdict evidence.

    Args:
        nodes (pd.DataFrame): per-node metrics with columns `key`, `lambda`, `mu`, `rho`.
        top_k (int): number of leading stations to return.

    Returns:
        List[Dict[str, Any]]: rows `{node, rho, lambda, mu}` sorted by descending rho.
    """
    _rhos = nodes["rho"].to_numpy(dtype=float)
    _order = np.argsort(-_rhos)
    _out: List[Dict[str, Any]] = []
    for _i in _order[:top_k]:
        _out.append({
            "node": str(nodes["key"].iloc[int(_i)]),
            "rho": float(nodes["rho"].iloc[int(_i)]),
            "lambda": float(nodes["lambda"].iloc[int(_i)]),
            "mu": float(nodes["mu"].iloc[int(_i)]),
        })
    return _out
