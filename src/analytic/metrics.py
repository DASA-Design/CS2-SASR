# -*- coding: utf-8 -*-
"""
Module metrics.py
=================

Network-wide aggregates and R1 / R2 validation for the analytic method of the SASR Platform case study.

Two layers, kept separate so the aggregation math can be unit-tested independently of the validation thresholds:

    - `aggregate_net(nodes, lam_z, routing=...)` reduces the per-node DataFrame into a single network-wide row.
    - `check_reqs(nodes, ...)` evaluates the R1 / R2 targets against the thresholds declared in a reference file (default: `data/reference/baseline.json`):

        R1: failure rate <= 0.01 (1%) (Availability)
        R2: response time <= 26 ms (Performance)

Thresholds are NOT hardcoded; they live in `data/reference/<name>.json`.

**Loss-network (flow) availability.** Under the analytic model, failures are routing leaks that
terminate at an absorbing FAIL sink node (key `FAIL_{1}`). When the caller passes `routing`, the
end-to-end figures are read directly from flow:

    eps_e2e = lambda_FAIL / lambda_z              (availability: failed fraction)
    chi_out = lambda_z - lambda_FAIL              (successful-completion rate)
    W_e2e   = L_net / chi_out                     (per-request end-to-end response time)

The FAIL sink (a synthetic absorbing node with huge mu, L ~ 0) is excluded from the real-network
aggregates so it does not skew `avg_mu` / `avg_rho` / `W_net`.

**Legacy exposure path (kept for not-yet-propagated callers).** When the caller passes `eps_vec`
instead of `routing`, the older exposure estimate is used: `eps_e2e = 1 - prod((1-eps_j)^V_j)`,
`chi_out = lam_z * (1 - eps_e2e)`. Stochastic / dimensional / search still use this path until
they are migrated to the flow model; it is FAIL-masked so the added sink node does not break them.
"""
# native python modules
from __future__ import annotations

from typing import Any, Dict, List, Optional

# scientific stack
import numpy as np
import pandas as pd

# local modules
from src.io import load_reference

# absorbing failure-sink node key (loss-network model)
_FAIL_KEY = "FAIL_{1}"


def _fail_mask(nodes: pd.DataFrame) -> np.ndarray:
    """*_fail_mask()* boolean mask (positional) of rows that are the FAIL sink; all-False when absent."""
    if "key" in nodes.columns:
        return (nodes["key"] == _FAIL_KEY).to_numpy()
    return np.zeros(len(nodes), dtype=bool)


def aggregate_net(nodes: pd.DataFrame,
                  lam_z: Optional[float] = None,
                  eps_vec: Optional[np.ndarray] = None,
                  routing: Optional[np.ndarray] = None) -> pd.DataFrame:
    """*aggregate_net()* reduces the per-node metrics frame into a single network-wide row.

    `W_net` is the throughput-weighted mean of per-node `W` (per-visit average). `W_e2e` is the per-request end-to-end response time the R2 threshold gauges. End-to-end availability is computed from flow when `routing` is supplied (loss-network: `eps_e2e = lambda_FAIL/lambda_z`), or from the legacy exposure estimate when `eps_vec` is supplied. Without either, the end-to-end columns are NaN. The FAIL sink node is excluded from the real-network aggregates.

    Args:
        nodes (pd.DataFrame): per-node metrics as produced by `solve_network()`. Required columns: `lambda`, `mu`, `rho`, `L`, `Lq`, `W`, `Wq` (and `key` to locate the FAIL sink).
        lam_z (Optional[float]): external arrival rate at TAS_{1} (`cfg.build_lam_z_vec()[0]`).
        eps_vec (Optional[np.ndarray]): per-node failure rate (legacy exposure path), aligned with `nodes`.
        routing (Optional[np.ndarray]): `(n, n)` routing matrix aligned with `nodes` (flow path); availability is read from the FAIL sink's solved arrival rate.

    Returns:
        pd.DataFrame: single-row frame with `nodes`, `total_throughput`, `avg_mu`, `avg_rho`, `max_rho`, `L_net`, `Lq_net`, `W_net`, `Wq_net`, `eps_e2e`, `chi_out`, `W_e2e`, `Wq_e2e`.
    """
    _is_fail = _fail_mask(nodes)
    _keep = ~_is_fail
    # real-network aggregates exclude the synthetic FAIL sink
    _lams = nodes["lambda"].to_numpy(dtype=float)[_keep]
    _total_lam = float(_lams.sum())
    _l_net = float(nodes["L"].to_numpy(dtype=float)[_keep].sum())
    _lq_net = float(nodes["Lq"].to_numpy(dtype=float)[_keep].sum())
    if _total_lam > 0:
        _w_arr = nodes["W"].to_numpy(dtype=float)[_keep]
        _wq_arr = nodes["Wq"].to_numpy(dtype=float)[_keep]
        _w_net = float(np.sum(_w_arr * _lams) / _total_lam)
        _wq_net = float(np.sum(_wq_arr * _lams) / _total_lam)
    else:
        _w_net = 0.0
        _wq_net = 0.0
    _mu_arr = nodes["mu"].to_numpy(dtype=float)[_keep]
    _rho_arr = nodes["rho"].to_numpy(dtype=float)[_keep]
    # end-to-end figures
    _eps_e2e = float("nan")
    _chi_out = float("nan")
    _w_e2e = float("nan")
    _wq_e2e = float("nan")
    if lam_z is not None and lam_z > 0 and routing is not None and _is_fail.any():
        # loss-network: availability read from the absorbing FAIL sink's flow
        _lam_fail = float(nodes["lambda"].to_numpy(dtype=float)[_is_fail].sum())
        _chi_out = float(lam_z) - _lam_fail
        _eps_e2e = _lam_fail / float(lam_z)
        if _chi_out > 0:
            _w_e2e = _l_net / _chi_out
            _wq_e2e = _lq_net / _chi_out
    elif lam_z is not None and lam_z > 0 and eps_vec is not None:
        # legacy exposure path (not-yet-propagated callers); FAIL-masked
        _eps_arr = np.asarray(eps_vec, dtype=float)[_keep]
        _v_vec = _lams / float(lam_z)
        with np.errstate(divide="ignore", invalid="ignore"):
            _log_survival = np.where(_eps_arr < 1.0, _v_vec * np.log1p(-_eps_arr), -np.inf)
        _survival = float(np.exp(np.sum(_log_survival)))
        _eps_e2e = 1.0 - _survival
        _chi_out = float(lam_z) * _survival
        if _chi_out > 0:
            _w_e2e = _l_net / _chi_out
            _wq_e2e = _lq_net / _chi_out
    _row = {
        "nodes": int(_keep.sum()),
        "total_throughput": _total_lam,
        "avg_mu": float(_mu_arr.mean()) if _mu_arr.size else 0.0,
        "avg_rho": float(_rho_arr.mean()) if _rho_arr.size else 0.0,
        "max_rho": float(_rho_arr.max()) if _rho_arr.size else 0.0,
        "L_net": _l_net,
        "Lq_net": _lq_net,
        "W_net": _w_net,
        "Wq_net": _wq_net,
        "eps_e2e": _eps_e2e,
        "chi_out": _chi_out,
        "W_e2e": _w_e2e,
        "Wq_e2e": _wq_e2e,
    }
    return pd.DataFrame([_row])


def _node_label(nodes: pd.DataFrame, idx: int) -> str:
    """*_node_label()* returns the human-readable node key (e.g. `MAS_{3}`) at row `idx`, falling back to a string index if no `key` / `node` column is present."""
    for _col in ("key", "node", "name"):
        if _col in nodes.columns:
            return str(nodes[_col].iloc[idx])
    return f"row[{idx}]"


def _r1_flow_contributions(nodes: pd.DataFrame,
                           lam_z: float,
                           routing: np.ndarray,
                           top_k: int = 5) -> List[Dict[str, Any]]:
    """*_r1_flow_contributions()* top-`top_k` per-node contributions to the end-to-end failure rate, from flow.

    Each node j routes `lambda_j * routing[j, FAIL]` jobs to the FAIL sink; its contribution is that flow as a share of `lam_z`. Shares are additive and sum to `eps_e2e = lambda_FAIL/lam_z`. Returned sorted descending; zero rows omitted.
    """
    _is_fail = _fail_mask(nodes)
    if lam_z <= 0 or not _is_fail.any():
        return []
    _fail_idx = int(np.argmax(_is_fail))
    _R = np.asarray(routing, dtype=float)
    _lams = nodes["lambda"].to_numpy(dtype=float)
    _to_fail = _R[:, _fail_idx]
    _leak = _lams * _to_fail
    _contrib = _leak / float(lam_z)
    _order = np.argsort(-_contrib)
    _out: List[Dict[str, Any]] = []
    for _i in _order[:top_k]:
        _val = float(_contrib[_i])
        if _val <= 0.0:
            continue
        _out.append({
            "node": _node_label(nodes, int(_i)),
            "epsilon": float(_to_fail[_i]),
            "V": float(_lams[_i] / float(lam_z)),
            "contribution": _val,
        })
    return _out


def _r1_node_contributions(nodes: pd.DataFrame,
                           lam_z: float,
                           eps_vec: np.ndarray,
                           top_k: int = 5) -> List[Dict[str, Any]]:
    """*_r1_node_contributions()* legacy (exposure) top-`top_k` per-node contributions to the end-to-end failure rate.

    Each node j contributes `1 - (1 - eps_j) ** V_j` as its standalone end-to-end failure probability. Returned sorted descending; zero rows omitted. Used by the not-yet-propagated callers.
    """
    _lams = nodes["lambda"].to_numpy(dtype=float)
    _eps = np.asarray(eps_vec, dtype=float)
    if lam_z <= 0:
        return []
    _v_vec = _lams / float(lam_z)
    with np.errstate(divide="ignore", invalid="ignore"):
        _node_fail = np.where(_eps < 1.0, 1.0 - (1.0 - _eps) ** _v_vec, 1.0)
    _order = np.argsort(-_node_fail)
    _out: List[Dict[str, Any]] = []
    for _i in _order[:top_k]:
        _val = float(_node_fail[_i])
        if _val <= 0.0:
            continue
        _out.append({
            "node": _node_label(nodes, int(_i)),
            "epsilon": float(_eps[_i]),
            "V": float(_v_vec[_i]),
            "contribution": _val,
        })
    return _out


def _r2_node_contributions(nodes: pd.DataFrame,
                           lam_z: float,
                           top_k: int = 5) -> List[Dict[str, Any]]:
    """*_r2_node_contributions()* returns the top-`top_k` per-node contributions to the end-to-end response time.

    Each node j contributes `L_j / chi_out` to `W_e2e`; relative shares are `L_j / L_net` (the FAIL sink, with L ~ 0, is excluded). Returned sorted descending by contribution.
    """
    _is_fail = _fail_mask(nodes)
    _keep = ~_is_fail
    _lams = nodes["lambda"].to_numpy(dtype=float)
    _l_vec = nodes["L"].to_numpy(dtype=float)
    _w_vec = nodes["W"].to_numpy(dtype=float)
    if lam_z <= 0:
        return []
    _l_net = float(_l_vec[_keep].sum())
    if _l_net <= 0:
        return []
    _share = np.where(_keep, _l_vec / _l_net, 0.0)
    _order = np.argsort(-_share)
    _out: List[Dict[str, Any]] = []
    for _i in _order[:top_k]:
        _val = float(_share[_i])
        if _val <= 0.0:
            continue
        _out.append({
            "node": _node_label(nodes, int(_i)),
            "L": float(_l_vec[_i]),
            "W": float(_w_vec[_i]),
            "V": float(_lams[_i] / float(lam_z)),
            "share": _val,
        })
    return _out


# ---- CS-2 SASR R1 / R2 verdict (the evaluation layer) ----
#
# The verdict reconstructs the check_reqs role for the perspective model:
# it reads the perspective-nested reference bounds and judges the solved headline
# metrics (binding rho, A_net%, v_art) against them, returning the same per-requirement
# dict shape. The flow / exposure availability + the contribution helpers above are
# preserved for the loss-network callers (the future stochastic / dimensional sessions).


def v_art(t_scenario: float, t_baseline: float) -> Optional[float]:
    """*v_art()* relative response-time change `|t_scenario - t_baseline| / t_baseline`.

    The Cabrera latency-variation term: the fraction by which a scenario's per-request response time departs from the baseline. `None` (deferred) when there is no positive baseline to normalise against; 0 for the baseline scenario itself.

    Args:
        t_scenario (float): the scenario's per-request response time.
        t_baseline (float): the baseline per-request response time.

    Returns:
        Optional[float]: the relative change, or None when `t_baseline <= 0`.
    """
    if t_baseline is None or t_baseline <= 0.0:
        return None
    return abs(float(t_scenario) - float(t_baseline)) / float(t_baseline)


def _clause(value: float, threshold: float, operator: str) -> bool:
    """*_clause()* evaluate one bound `value <op> threshold`.

    Args:
        value (float): the measured quantity.
        threshold (float): the bound.
        operator (str): `"<="`, `">="`, or `">"`.

    Raises:
        ValueError: when the operator is unsupported.

    Returns:
        bool: whether the bound holds.
    """
    if operator == "<=":
        return bool(value <= threshold)
    if operator == ">":
        return bool(value > threshold)
    if operator == ">=":
        return bool(value >= threshold)
    _msg = f"unsupported operator {operator!r}; use '<=', '>=' or '>'"
    raise ValueError(_msg)


def _verdict(metric: str,
             value: Optional[float],
             threshold: Optional[float],
             operator: str,
             units: str,
             notes: str,
             *,
             contributions: Optional[List[Dict[str, Any]]] = None,
             deferred: bool = False) -> Dict[str, Any]:
    """*_verdict()* build one R1 / R2 verdict entry in the shared dict shape.

    A deferred entry (`pass=None`) marks a requirement whose inputs are not available this session (e.g. the runtime `rsr` for the queueing R1); it is reported, not failed.

    Args:
        metric (str): metric name.
        value (Optional[float]): measured value, or None when deferred.
        threshold (Optional[float]): bound, or None when deferred.
        operator (str): `"<="`, `">="`, or `">"`.
        units (str): metric units.
        notes (str): human-readable note.
        contributions (Optional[List[Dict[str, Any]]]): per-node evidence.
        deferred (bool): when True, the verdict `pass` is None.

    Returns:
        Dict[str, Any]: verdict with `metric`, `value`, `threshold`, `operator`, `units`, `pass`, `contributions`, `notes`.
    """
    if deferred or value is None or threshold is None:
        _ok: Optional[bool] = None
    else:
        _ok = _clause(value, threshold, operator)
    return {
        "metric": metric,
        "value": value,
        "threshold": threshold,
        "operator": operator,
        "units": units,
        "pass": _ok,
        "contributions": contributions or [],
        "notes": notes,
    }


def _operating_clause(perspective: str,
                      metrics: Dict[str, Any],
                      operating: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """*_operating_clause()* build the utilisation-ceiling adaptation-trigger block.

    Only the queueing perspectives carry it: `components` checks the binding station against `rho_eqs`; `deployment` adds the shared Proc-CPU aggregate against `rho_cpu`. The network perspective returns None (its trigger is the availability R1). A breach of either bound is the adaptation trigger.

    Args:
        perspective (str): one of `components`, `deployment`, `network`.
        metrics (Dict[str, Any]): computed values (`binding_rho`, optional `rho_proc`).
        operating (Dict[str, Any]): the reference `operating` block (`rho_eqs`, `rho_cpu`).

    Returns:
        Optional[Dict[str, Any]]: the operating block, or None for network.
    """
    if perspective not in ("components", "deployment"):
        return None
    _rho_eqs = float(operating["rho_eqs"])
    _binding_rho = float(metrics["binding_rho"])
    _ok = _binding_rho <= _rho_eqs
    _block: Dict[str, Any] = {
        "binding_station": metrics.get("binding_station", ""),
        "rho_binding": _binding_rho,
        "rho_eqs": _rho_eqs,
        "pass": bool(_ok),
    }
    if perspective == "deployment" and metrics.get("rho_proc") is not None:
        _rho_cpu = float(operating["rho_cpu"])
        _proc = float(metrics["rho_proc"])
        _proc_ok = _proc <= _rho_cpu
        _ok = _ok and _proc_ok
        _block["rho_proc"] = _proc
        _block["rho_cpu"] = _rho_cpu
        _block["pass"] = bool(_ok)
    return _block


def check_reqs(perspective: str,
               scenario: str,
               metrics: Dict[str, Any],
               *,
               reference: str = "baseline") -> Dict[str, Any]:
    """*check_reqs()* evaluate the R1 / R2 + operating adaptation verdict for one perspective and scenario.

    The CS-2 reconstruction of the verdict: bounds come from `data/reference/<reference>.json` (the Cabrera-grounded E-QS reference), where `requirements[perspective][scenario]` carries R1 (Availability) + R2 (Performance) and `operating` carries the utilisation ceilings. Detection rides on the Availability axis ONLY (evaluation.md Tables 8.17 / 8.18): the network detects on `A_net% >= 60` (the `alpha_trans` face), the queueing perspectives detect on the rho ceiling `rho_binding <= 0.65` (+ deployment `Proc-CPU <= 0.57`), the operational face of the effective yield `eta = K*rho <= K*0.65`. Performance is the relative response-time change `v(art) <= 0.2` (the `sigma` face); it is computed and reported as evidence but NEVER contributes detection (`performance.detect` is always False). `detected` (== `adapt_needed`) is True only when the Availability reading breaches (the expected E1 case).

    Args:
        perspective (str): one of `components`, `deployment`, `network`.
        scenario (str): one of `baseline`, `E1`, `E3`.
        metrics (Dict[str, Any]): solved headline values. Queueing: `binding_station`, `binding_rho`, `contributions`, optional `rho_proc` (deployment), optional `v_art`, optional `rsr_pct`. Network: `A_net_pct`, optional `v_art`.
        reference (str): reference file stem. Defaults to `baseline`.

    Raises:
        ValueError: when `perspective` is unrecognised.

    Returns:
        Dict[str, Any]: `{"R1", "R2", "operating", "availability", "performance", "detected", "detection_axis", "adapt_needed"}`. `availability` is `{"detect": bool, "signal": str|None}` (the DETECT / NO-DETECT verdict + the breached signal name); `performance` is `{"detect": False, "v_art": float|None, "within": bool|None}` (evidence only); `detected` == `adapt_needed`; `detection_axis` names the Availability signal (`"A_net"` / `"rho_binding"` / `"rho_proc"`) or None.
    """
    if perspective not in ("components", "deployment", "network"):
        _msg = (f"unknown perspective {perspective!r}; use "
                "components / deployment / network")
        raise ValueError(_msg)
    _ref = load_reference(reference)
    _operating = _ref["operating"]
    _spec = _ref["requirements"][perspective][scenario]
    _r1_spec = _spec["R1"]
    _r2_spec = _spec["R2"]

    # R1 Availability (%): network reads A_net%; queueing reads rsr% (runtime, usually deferred)
    if perspective == "network":
        _r1_val = metrics.get("A_net_pct")
    else:
        _r1_val = metrics.get("rsr_pct")
    _r1_deferred = bool(_r1_spec.get("deferred", False)) or _r1_val is None
    _r1 = _verdict(_r1_spec["metric"], _r1_val, float(_r1_spec["threshold"]),
                   _r1_spec["operator"], _r1_spec["units"],
                   _r1_spec.get("notes", ""), deferred=_r1_deferred)

    # R2 Performance: relative response-time change v(art) vs threshold (deferred if absent)
    _vart = metrics.get("v_art")
    _r2 = _verdict(_r2_spec["metric"], _vart, float(_r2_spec["threshold"]),
                   _r2_spec["operator"], _r2_spec["units"],
                   _r2_spec.get("notes", ""),
                   contributions=metrics.get("contributions"),
                   deferred=_vart is None)

    # operating utilisation ceiling (queueing perspectives): the Availability signal (eta = K*rho face)
    _op = _operating_clause(perspective, metrics, _operating)

    # Detection rides on Availability only (evaluation.md Tables 8.17 / 8.18): the network reads A_net
    # (the alpha_trans face), the queueing perspectives read the rho ceiling (the eta = K*rho face).
    # Performance (v_art, the sigma face) is reported evidence and can NEVER DETECT.
    _detected = False
    _axis: Optional[str] = None
    if perspective == "network":
        if _r1["pass"] is False:
            _detected = True
            _axis = "A_net"
    elif _op is not None and _op["pass"] is False:
        _detected = True
        _proc = _op.get("rho_proc")
        _cpu = _op.get("rho_cpu")
        if _proc is not None and _cpu is not None and float(_proc) > float(_cpu):
            _axis = "rho_proc"
        else:
            _axis = "rho_binding"

    _availability = {"detect": bool(_detected), "signal": _axis}
    _performance = {"detect": False, "v_art": _vart, "within": _r2["pass"]}
    return {
        "R1": _r1,
        "R2": _r2,
        "operating": _op,
        "availability": _availability,
        "performance": _performance,
        "detected": bool(_detected),
        "detection_axis": _axis,
        "adapt_needed": bool(_detected),
    }
