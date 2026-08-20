# -*- coding: utf-8 -*-
"""
Module confidence.py
====================

Replication-based confidence-interval analysis for the CS-2 stochastic method.

LINE returns point estimates only (its Python wrappers expose no per-node
confidence-interval columns; JMT computes CIs internally just to drive its
relative-error stopping rule). So the per-node CI bands are reconstructed the
classic way, in the classic replication sense: each simulator is run
`reps` times with distinct seeds (`base_seed + 0 .. reps-1`), the per-node point
estimates are collected, and the band is `mean +/- z * sigma / sqrt(reps)` (the
standard error of the mean across replications).

For every perspective the analytic reading is carried alongside as the reference
overlay so the engine-calibration check can be made (the analytic value should fall
INSIDE the stochastic CI when the two model the same thing):

    - Components: analytic `mva` vs stochastic `jmt`, same flat QN -> expected inside.
    - Deployment: analytic open-flow vs `lqsim`, which DIVERGE by design (the lqsim
      queueing inflation the flow omits), so the analytic sits outside the band -
      that is the expected physics, not a miscalibration.
    - Network: the availability is identical; only the realised hop count `N_h`
      (simulation-only, no analytic reference) and the wired fraction (analytic
      `(n_s / N)^2`) carry replication spread.

Output: a per-node CI table per perspective and scenario, saved to
`data/results/stochastic/<perspective>/<scenario>/confidence.json`. This is a helper
of the stochastic method (not a top-level method), so it has no CLI: notebook section
6 calls `run_confidence` directly and reuses `src.view.plot_node_ci` for the band
figures (`load_confidence` re-reads a saved table without recomputing).

Public API:
    - `run_confidence(scn, *, reps, confidence, method_cfg, wrt)` one scenario, three perspectives.
    - `load_confidence(scn, perspective)` read back a saved CI table.
    - `band_frame(doc)` / `reference_frame(doc)` rebuild the `plot_node_ci` frames from a saved table.
"""
# native python modules
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# scientific stack
import numpy as np
import pandas as pd

# local modules
from src.analytic.deployment import (build_topology, load_deployment_workload,
                                   load_lqn_spec)
from src.io import (load_method_cfg, load_net_params, load_profile, load_sr_hit)
from src.line import solve_nodes
from src.line.layered import LqnSpec
from src.perspectives.deployment import _solve_stochastic as _dep_solve
from src.stochastic.network import simulate_split
# reuse the single confidence -> z table the per-node CI plotter already owns
from src.view.common import _Z_SCORES

_ROOT = Path(__file__).resolve().parents[2]
_RESULTS_BASE = _ROOT / "data" / "results" / "stochastic"

# deployment task scheduling disciplines that mark a PSEUDO element (no real queue):
# REF = the client / workload driver, INF = the network-delay node. Their complement
# (the FCFS software servers) is the real-task set the band reads over, derived from the
# config-loaded spec rather than hardcoded.
_PSEUDO_SCHED = ("REF", "INF")


def _real_tasks(spec: LqnSpec) -> List[str]:
    """*_real_tasks()* the real (non-pseudo) deployment software-server names, from the config spec.

    Reads the LQN spec (loaded from `data/config/profile/*.json::deployment`) and keeps the tasks whose scheduling is not `REF` (client driver) or `INF` (network delay), i.e. the FCFS software servers the per-task utilisation band reads over.

    Args:
        spec (LqnSpec): the deployment layered spec.

    Returns:
        List[str]: the LINE-safe names of the real tasks, in spec order.
    """
    _out: List[str] = []
    for _t in spec.tasks:
        if _t.sched.upper() not in _PSEUDO_SCHED:
            _out.append(_t.name)
    return _out


def _aggregate_band(frames: List[pd.DataFrame], key_col: str,
                    metrics: List[str]) -> pd.DataFrame:
    """*_aggregate_band()* per-key mean + replication std for each metric across the rep frames.

    Args:
        frames (List[pd.DataFrame]): one per-key frame per replication; all share the same `key_col` order.
        key_col (str): the node-key column name.
        metrics (List[str]): metric columns to aggregate.

    Returns:
        pd.DataFrame: one row per key with `key` plus `<metric>` (mean) and `<metric>_std` (sample std, ddof=1) for each metric.
    """
    _base = frames[0]
    _out: Dict[str, Any] = {"key": _base[key_col].tolist()}
    for _m in metrics:
        _stack = np.array([_f[_m].to_numpy(dtype=float) for _f in frames])
        _out[_m] = _stack.mean(axis=0)
        if len(frames) > 1:
            _out[f"{_m}_std"] = _stack.std(axis=0, ddof=1)
        else:
            _out[f"{_m}_std"] = np.zeros(_stack.shape[1])
    return pd.DataFrame(_out)


def _ci_rows(band: pd.DataFrame, ref: Optional[pd.DataFrame], metrics: List[str],
             reps: int, z: float) -> List[Dict[str, Any]]:
    """*_ci_rows()* per-node CI rows for the JSON table (mean / std / half-width / bounds / reference / inside).

    The half-width is `z * sigma / sqrt(reps)` (the standard error of the mean). `inside` records whether the reference (analytic) value falls within the band; it is None when no reference is available for that metric.

    Args:
        band (pd.DataFrame): the `_aggregate_band` frame (`key` + `<m>` + `<m>_std`).
        ref (Optional[pd.DataFrame]): analytic reference frame (`key` + `<m>`); None for no overlay.
        metrics (List[str]): metric names.
        reps (int): replication count.
        z (float): the two-sided z for the confidence level.

    Returns:
        List[Dict[str, Any]]: one dict per node, carrying every metric's band + reference reading.
    """
    _ref_lookup: Dict[str, Dict[str, float]] = {}
    if ref is not None:
        for _, _r in ref.iterrows():
            _ref_lookup[str(_r["key"])] = {_m: float(_r[_m]) for _m in metrics if _m in ref.columns}

    _rows: List[Dict[str, Any]] = []
    for _, _b in band.iterrows():
        _key = str(_b["key"])
        _row: Dict[str, Any] = {"key": _key}
        for _m in metrics:
            _mean = float(_b[_m])
            _std = float(_b[f"{_m}_std"])
            _half = z * _std / np.sqrt(reps)
            _row[f"{_m}_mean"] = _mean
            _row[f"{_m}_std"] = _std
            _row[f"{_m}_ci_half"] = _half
            _row[f"{_m}_lo"] = _mean - _half
            _row[f"{_m}_hi"] = _mean + _half
            _refv = _ref_lookup.get(_key, {}).get(_m)
            if _refv is None or (isinstance(_refv, float) and np.isnan(_refv)):
                _row[f"{_m}_ref"] = None
                _row[f"{_m}_inside"] = None
            else:
                _row[f"{_m}_ref"] = float(_refv)
                _row[f"{_m}_inside"] = bool((_mean - _half) <= _refv <= (_mean + _half))
        _rows.append(_row)
    return _rows


def _replicate_components(scn: str, reps: int, base_seed: int,
                          jmt_opts: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """*_replicate_components()* JMT replications of the Components QN + the analytic mva reference.

    Args:
        scn (str): scenario name.
        reps (int): replication count.
        base_seed (int): first seed (rep i uses `base_seed + i`).
        jmt_opts (Dict[str, Any]): JMT options (`samples`, `conf_int`, `max_rel_err`).

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, List[str]]: the band frame, the analytic reference frame, and the metric list (`rho`, `L`, `W`).
    """
    _cfg = load_profile(adaptation=scn, perspective="components")
    _metrics = ["rho", "L", "W"]
    _frames: List[pd.DataFrame] = []
    for _i in range(reps):
        _nds = solve_nodes(_cfg, solver="jmt", oc_name="components",
                           seed=base_seed + _i, **jmt_opts)
        _frames.append(_nds[["key", *_metrics]].copy())
    _band = _aggregate_band(_frames, "key", _metrics)
    _ref_nds = solve_nodes(_cfg, solver="mva", oc_name="components")
    _ref = _ref_nds[["key", *_metrics]].copy()
    return _band, _ref, _metrics


def _dep_band_frame(table: pd.DataFrame, reals: List[str],
                    name_map: Dict[str, str]) -> pd.DataFrame:
    """*_dep_band_frame()* per-real-task rho / L / W from one lqsim table.

    Reads the simulated `Util` (rho), `QLen` (L), and `Tput` for each real software-server Task row and recovers `W = L / Tput` by Little's law (lqsim leaves the Task `RespT` empty), the same reading the `_deployment_dc` overlay uses. Keys are mapped back to the LaTeX config name so the plot renders `TGT_{RH}` as mathtext.

    Args:
        table (pd.DataFrame): the lqsim per-element frame (`Node`, `NodeType`, `Util`, `QLen`, `Tput`).
        reals (List[str]): the LINE-safe real-task names, in spec order.
        name_map (Dict[str, str]): LINE-safe name -> LaTeX config key.

    Returns:
        pd.DataFrame: `key` + `rho` + `L` + `W`, one row per real task in `reals` order.
    """
    _rows: List[Dict[str, Any]] = []
    for _safe in reals:
        _trow = table[(table["NodeType"] == "Task") & (table["Node"] == _safe)]
        if len(_trow) == 0:
            continue
        _util = float(_trow["Util"].iloc[0])
        _len = float(_trow["QLen"].iloc[0])
        _tput = float(_trow["Tput"].iloc[0])
        if _tput > 0:
            _w = _len / _tput
        else:
            _w = 0.0
        _rows.append({"key": name_map.get(_safe, _safe),
                      "rho": _util, "L": _len, "W": _w})
    return pd.DataFrame(_rows)


def _replicate_deployment(scn: str, reps: int, base_seed: int,
                          lqsim_opts: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """*_replicate_deployment()* lqsim replications of the Deployment LQN + the analytic flow reference.

    The band is read over the four real software servers (`TGT_RH`, `BRK`, `MDB_r`, `MDB_w`) on `rho` / `L` / `W`; the analytic open-flow reading (utilisation from visit-ratio flow, queue length + wait from the per-station M/M/c/K layer) is the reference (it diverges from lqsim by design, so it usually sits outside the band).

    Args:
        scn (str): scenario name.
        reps (int): replication count.
        base_seed (int): first seed.
        lqsim_opts (Dict[str, Any]): lqsim options (`samples`).

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, List[str]]: the band frame, the analytic reference frame, and the metric list (`rho`, `L`, `W`).
    """
    _metrics = ["rho", "L", "W"]
    # the real-task set + the name_map both come from the config-loaded spec; name_map maps
    # the LINE-safe task name back to its canonical config key so the displayed key keeps its
    # LaTeX subscript braces (TGT_RH -> TGT_{RH}) for correct mathtext rendering
    _spec, _name_map = load_lqn_spec(scn)
    _reals = _real_tasks(_spec)
    _frames: List[pd.DataFrame] = []
    for _i in range(reps):
        _table = _dep_solve(scn, seed=base_seed + _i, lqsim_opts=lqsim_opts)["table"]
        _frames.append(_dep_band_frame(_table, _reals, _name_map))
    _band = _aggregate_band(_frames, "key", _metrics)
    _wl = load_deployment_workload(scn)
    # the analytic reference is the open-flow topology readout: rho from the visit-ratio flow,
    # L / W from the per-station M/M/c/K layer, keyed by the same LaTeX config name as the band
    _, _topo, _ = build_topology(_spec, _wl["lambda_req"], name_map=_name_map)
    _real_keys = [_name_map.get(_s, _s) for _s in _reals]
    _ref = _topo[_topo["key"].isin(_real_keys)][["key", *_metrics]].reset_index(drop=True)
    return _band, _ref, _metrics


def _replicate_network(scn: str, reps: int, base_seed: int,
                       walk_opts: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """*_replicate_network()* Monte-Carlo replications of the registry walk + the analytic wired-fraction reference.

    The band is read over the five mobility compositions for the hop count `N_h` and the wired fraction. `N_h` is simulation-only (no analytic reference); the wired fraction has the closed-form `(n_s / N)^2` reference.

    Args:
        scn (str): scenario name.
        reps (int): replication count.
        base_seed (int): first seed.
        walk_opts (Dict[str, Any]): walk options (`steps`, `n_total`, `max_hops`).

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, List[str]]: the band frame, the analytic reference frame, and the metric list (`n_h`, `frac_wired`).
    """
    _metrics = ["n_h", "frac_wired"]
    _, _env = load_net_params(scn)
    _hit = load_sr_hit(scn)
    _sweep = _env["sweep"]
    _frames: List[pd.DataFrame] = []
    for _i in range(reps):
        _rows: List[Dict[str, Any]] = []
        for _label, _sp in _sweep.items():
            _split = simulate_split(int(_sp["n_s"]), int(_sp["n_m"]),
                                    hit_prob=_hit, seed=base_seed + _i, **walk_opts)
            _rows.append({"key": _label, "n_h": _split.n_h_mean,
                          "frac_wired": _split.frac_wired})
        _frames.append(pd.DataFrame(_rows))
    _band = _aggregate_band(_frames, "key", _metrics)

    _ref_rows: List[Dict[str, Any]] = []
    for _label, _sp in _sweep.items():
        _n_s = int(_sp["n_s"])
        _n_m = int(_sp["n_m"])
        _total = _n_s + _n_m
        if _total > 0:
            _f_s = _n_s / _total
            _frac_ref = _f_s * _f_s
        else:
            _frac_ref = 1.0
        _ref_rows.append({"key": _label, "n_h": float("nan"), "frac_wired": _frac_ref})
    _ref = pd.DataFrame(_ref_rows)
    return _band, _ref, _metrics


def run_confidence(scn: Optional[str] = None,
                   *,
                   reps: Optional[int] = None,
                   confidence: Optional[float] = None,
                   method_cfg: Optional[Dict[str, Any]] = None,
                   wrt: bool = True) -> Dict[str, Any]:
    """*run_confidence()* per-node confidence-interval analysis for one scenario, all three perspectives.

    Runs `reps` seeded replications of each simulator, builds the per-node band (`mean +/- z * sigma / sqrt(reps)`), records whether the analytic reference falls inside, and saves a per-perspective CI table to `data/results/stochastic/<perspective>/<scenario>/confidence.json`.

    Args:
        scn (Optional[str]): scenario name (`baseline`, `E1`, `E3`); defaults to `baseline`.
        reps (Optional[int]): replication count; None reads `confidence.replications` from `stochastic.json`.
        confidence (Optional[float]): confidence level; None reads `confidence.confidence_level` from `stochastic.json`.
        method_cfg (Optional[Dict[str, Any]]): method config override (seed + engine blocks); None loads the on-disk default.
        wrt (bool): if True, write each perspective's `confidence.json`. Defaults to True.

    Returns:
        Dict[str, Any]: `{scenario, replications, confidence_level, perspectives}`; each perspective entry carries `band` (frame), `reference` (frame), `metrics`, `table` (rows), and `path`.
    """
    _scn = scn or "baseline"
    if method_cfg is None:
        _cfg = load_method_cfg("stochastic")
    else:
        _cfg = method_cfg
    _seed = int(_cfg.get("seed", 42))
    _conf_block = _cfg.get("confidence", {})
    if reps is None:
        _reps = int(_conf_block.get("replications", 10))
    else:
        _reps = int(reps)
    if confidence is None:
        _conf = float(_conf_block.get("confidence_level", 0.95))
    else:
        _conf = float(confidence)
    if _conf not in _Z_SCORES:
        _msg = f"unsupported confidence={_conf!r}; allowed: {sorted(_Z_SCORES)}"
        raise ValueError(_msg)
    _z = _Z_SCORES[_conf]

    _jmt = dict(_cfg.get("jmt", {}))
    _lqsim = dict(_cfg.get("lqsim", {}))
    _walk = dict(_cfg.get("network_walk", {}))

    _bands = {
        "components": _replicate_components(_scn, _reps, _seed, _jmt),
        "deployment": _replicate_deployment(_scn, _reps, _seed, _lqsim),
        "network": _replicate_network(_scn, _reps, _seed, _walk),
    }

    _out: Dict[str, Any] = {}
    for _persp, (_band, _ref, _metrics) in _bands.items():
        _table = _ci_rows(_band, _ref, _metrics, _reps, _z)
        _path = ""
        if wrt:
            _path = _write_confidence(_scn, _persp, _metrics, _reps, _conf, _z, _table)
        _out[_persp] = {
            "band": _band,
            "reference": _ref,
            "metrics": _metrics,
            "table": _table,
            "path": _path,
        }
    return {
        "scenario": _scn,
        "replications": _reps,
        "confidence_level": _conf,
        "perspectives": _out,
    }


def _write_confidence(scn: str, perspective: str, metrics: List[str], reps: int,
                      confidence: float, z: float,
                      table: List[Dict[str, Any]]) -> str:
    """*_write_confidence()* serialise one perspective's CI table to disk.

    Args:
        scn (str): scenario name.
        perspective (str): perspective key.
        metrics (List[str]): metric names.
        reps (int): replication count.
        confidence (float): confidence level.
        z (float): the two-sided z.
        table (List[Dict[str, Any]]): the per-node CI rows.

    Returns:
        str: the written path, relative to the repo root.
    """
    _out_dir = _RESULTS_BASE / perspective / scn
    _out_dir.mkdir(parents=True, exist_ok=True)
    _doc = {
        "scenario": scn,
        "perspective": perspective,
        "method": "stochastic",
        "replications": reps,
        "confidence_level": confidence,
        "z": z,
        "metrics": metrics,
        "nodes": table,
    }
    _path = _out_dir / "confidence.json"
    with _path.open("w", encoding="utf-8") as _fh:
        json.dump(_doc, _fh, indent=4, ensure_ascii=False)
    return str(_path.relative_to(_ROOT))


def load_confidence(scn: str, perspective: str) -> Dict[str, Any]:
    """*load_confidence()* read back a saved per-perspective CI table.

    Args:
        scn (str): scenario name.
        perspective (str): one of `components`, `deployment`, `network`.

    Raises:
        FileNotFoundError: when the confidence file has not been generated yet.

    Returns:
        Dict[str, Any]: the parsed `confidence.json` document.
    """
    _path = _RESULTS_BASE / perspective / scn / "confidence.json"
    if not _path.exists():
        _msg = (f"no confidence table at {_path}; "
                "run src.methods.confidence.run_confidence first")
        raise FileNotFoundError(_msg)
    with _path.open(encoding="utf-8") as _fh:
        return json.load(_fh)


def band_frame(doc: Dict[str, Any]) -> pd.DataFrame:
    """*band_frame()* rebuild the `plot_node_ci` frame from a saved CI document.

    Reconstructs the `key` + `<metric>` (mean) + `<metric>_std` columns `src.view.plot_node_ci` consumes from a `confidence.json` loaded by `load_confidence`.

    Args:
        doc (Dict[str, Any]): a parsed `confidence.json`.

    Returns:
        pd.DataFrame: the stochastic band frame.
    """
    _metrics = doc["metrics"]
    _rows: List[Dict[str, Any]] = []
    for _n in doc["nodes"]:
        _row: Dict[str, Any] = {"key": _n["key"]}
        for _m in _metrics:
            _row[_m] = _n[f"{_m}_mean"]
            _row[f"{_m}_std"] = _n[f"{_m}_std"]
        _rows.append(_row)
    return pd.DataFrame(_rows)


def reference_frame(doc: Dict[str, Any]) -> pd.DataFrame:
    """*reference_frame()* rebuild the analytic reference frame from a saved CI document.

    Returns the `key` + `<metric>` columns for the reference overlay; a metric with no reference (e.g. the network `N_h`) is dropped so `plot_node_ci(reference=...)` can be passed `None` for it.

    Args:
        doc (Dict[str, Any]): a parsed `confidence.json`.

    Returns:
        pd.DataFrame: the analytic reference frame (only metrics that carry a reference).
    """
    _metrics = doc["metrics"]
    _rows: List[Dict[str, Any]] = []
    for _n in doc["nodes"]:
        _row: Dict[str, Any] = {"key": _n["key"]}
        for _m in _metrics:
            _ref = _n.get(f"{_m}_ref")
            if _ref is not None:
                _row[_m] = _ref
        _rows.append(_row)
    return pd.DataFrame(_rows)
