# -*- coding: utf-8 -*-
"""
Module adapter.py
=================

LINE-engine resources the project methods consume. This is NOT a method: it
exposes the LINE solver (`jline`) as a drop-in per-node solver that the existing
`analytic` / `stochastic` / `dimensional` orchestrators can call in place of
their homegrown solve, keeping their own aggregation and R1 / R2 verdict code
unchanged.

Primary resource:
    - `solve_nodes(cfg, *, solver, **kw)` returns the SAME per-node DataFrame
      schema as `src.analytic.solve_network` (`node, key, name, type, lambda,
      mu, c, K, rho, L, Lq, W, Wq`), in `cfg.routing` order. Pass an analytic
      LINE solver (`mva`, `ctmc`, `nc`, `mam`, `fld`) for the analytic / dimensional
      methods, or a simulation solver (`jmt`, `ssa`, `ldes`) for the stochastic
      method. The methods wrap it behind an opt-in `engine="line"` switch.

Building blocks (used by `solve_nodes`, exposed for advanced callers):
    - `build_line_net(cfg, *, name)` json/NetCfg -> open M/M/c/K Jackson `Network`.
    - `table_to_nodes_df(table, cfg)` LINE result table -> project per-node frame.

`line_solver` is imported lazily inside the functions so importing this module
(and any method that references it) does not hard-require LINE to be installed.
"""
# native python modules
from __future__ import annotations

import io
import warnings
from contextlib import contextmanager, redirect_stdout
from typing import Any, Dict, Iterator, Optional, Tuple

# scientific stack
import numpy as np
import pandas as pd

# local modules
from src.io import NetCfg

# lowercase solver name -> line_solver class attribute
_SOLVERS: Dict[str, str] = {
    "mva": "MVA",
    "ctmc": "CTMC",
    "nc": "NC",
    "mam": "MAM",
    "fld": "FLD",
    "jmt": "JMT",
    "ssa": "SSA",
    "ldes": "LDES",
    "auto": "AUTO",
}

# project per-node frame schema, column order matched to src.analytic.solve_network
_NODE_COLS = ["node", "key", "name", "type", "lambda", "mu", "c", "K",
             "rho", "L", "Lq", "W", "Wq"]


def build_line_net(cfg: NetCfg,
                   *,
                   name: Optional[str] = None,
                   oc_name: str = "JOBS") -> Tuple[Any, Dict[str, Any]]:
    """*build_line_net()* build an open M/M/c/K Jackson `Network` from a resolved config.

    Every artifact becomes a LINE `Queue` named by its artifact key, with `mu` / `c` /
    `K` from the config. External arrivals enter through a single `Source` split across
    entries by their `lambda_z` share; the inter-node routing copies `cfg.routing`
    (self-loops included); each row's success deficit (`1 - rowsum`) routes to the
    `Sink`, so a plain open Jackson network (no absorbing node) is solved directly. A
    config that carries an absorbing leak node (e.g. a `FAIL_{1}`) is handled the
    same way: it is an ordinary artifact whose flow is read downstream by the caller.

    Args:
        cfg (NetCfg): resolved (profile, scenario) config with artifacts + routing.
        name (Optional[str]): model name; defaults to `"<profile>/<scenario>"`.
        oc_name (str): open-class name for the single job class. Defaults to `"JOBS"`; pass the case-study label (e.g. `"components"`) for clearer LINE output.

    Raises:
        ValueError: when the config declares no positive external arrival.

    Returns:
        Tuple[Any, Dict[str, Any]]: the LINE `Network` and a handles dict with keys `class`, `source`, `sink`, `nodes` (key -> Queue handle).
    """
    from line_solver import (Network, Source, Sink, Queue, OpenClass, Exp,
                             SchedStrategy)

    _lam_z_vec = np.asarray(cfg.build_lam_z_vec(), dtype=float)
    _total_lam = float(_lam_z_vec.sum())
    if _total_lam <= 0.0:
        _msg = f"config {cfg.profile}/{cfg.scenario} declares no positive lambda_z"
        raise ValueError(_msg)

    _model = Network(name or f"{cfg.profile}/{cfg.scenario}")
    _source = Source(_model, "Source")
    _sink = Sink(_model, "Sink")
    _oc = OpenClass(_model, oc_name)
    _source.set_arrival(_oc, Exp(_total_lam))

    # one Queue per artifact, M/M/c/K, named by the artifact key
    _qnodes: Dict[str, Any] = {}
    for _a in cfg.artifacts:
        _q = Queue(_model, _a.key, SchedStrategy.FCFS)
        _q.set_num_servers(int(_a.c))
        _q.set_capacity(int(_a.K))
        _q.set_service(_oc, Exp(float(_a.mu)))
        _qnodes[_a.key] = _q

    # routing: Source -> entries by external-arrival share
    _P = _model.init_routing_matrix()
    for _i, _a in enumerate(cfg.artifacts):
        if _lam_z_vec[_i] > 0.0:
            _P.set(_oc, _oc, _source, _qnodes[_a.key], float(_lam_z_vec[_i]) / _total_lam)

    # inter-node routing copied from cfg.routing, success deficit -> Sink
    _R = np.asarray(cfg.routing, dtype=float)
    for _i, _a in enumerate(cfg.artifacts):
        _rowsum = 0.0
        for _j, _b in enumerate(cfg.artifacts):
            _p = float(_R[_i, _j])
            if _p > 0.0:
                _P.set(_oc, _oc, _qnodes[_a.key], _qnodes[_b.key], _p)
                _rowsum = _rowsum + _p
        _deficit = 1.0 - _rowsum
        if _deficit > 1e-9:
            _P.set(_oc, _oc, _qnodes[_a.key], _sink, _deficit)
    # LINE's link() ergodicity check flags every open network as "reducible" because the Sink is an absorbing node with no outgoing route; benign here (open Jackson QN), so the false-positive warning is suppressed
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",
                                message=r".*Reducible network topology",
                                category=UserWarning)
        _model.link(_P)

    _handles = {"class": _oc, "source": _source, "sink": _sink, "nodes": _qnodes}
    return _model, _handles


def _cell(row: pd.Series, *cols: str) -> float:
    """*_cell()* return the first finite value among `cols` of a table row, else 0.0.

    LINE leaves `ArvR` or `Tput` `NaN` depending on the solver, so callers pass both as fallbacks.

    Args:
        row (pd.Series): one row of the LINE table's `data` frame.
        cols (str): candidate column names in preference order.

    Returns:
        float: first finite cell value, or 0.0 when none is present / finite.
    """
    for _c in cols:
        if _c in row.index:
            _v = float(row[_c])
            if np.isfinite(_v):
                return _v
    return 0.0


def table_to_nodes_df(table: Any, cfg: NetCfg) -> pd.DataFrame:
    """*table_to_nodes_df()* map a LINE result table into the project per-node frame.

    Walks the artifacts in `cfg` order (so the frame aligns with `cfg.routing`),
    slices each node out of the LINE table by exact name, and translates LINE
    columns to the project schema: `Util -> rho`, `QLen -> L`, `RespT -> W`,
    `ArvR/Tput -> lambda`. `Lq = L - Util*c` (mean-in-service = Util*c) and
    `Wq = max(W - 1/mu, 0)` are derived. The FAIL node is included so
    `aggregate_net` can read the leak flow.

    Reads `table.data` (a pandas DataFrame) and matches on the `Station` / `Node`
    column with exact equality. It deliberately does NOT use `tget`, whose name
    argument is treated as a regex: an artifact key like `MDB_{w}` parses as
    `MDB_` (the `{w}` becomes a character class) and would match every `MDB_*` station.

    Args:
        table (Any): a LINE `IndexedTable` from `solver.avg_table()`.
        cfg (NetCfg): the config the model was built from.

    Raises:
        KeyError: when an artifact key is absent from the LINE result table.

    Returns:
        pd.DataFrame: columns `node, key, name, type, lambda, mu, c, K, rho, L, Lq, W, Wq`.
    """
    _df = table.data if hasattr(table, "data") else table
    _name_col = "Station"
    if _name_col not in _df.columns:
        _name_col = "Node"

    _rows = []
    for _i, _a in enumerate(cfg.artifacts):
        _match = _df[_df[_name_col] == _a.key]
        if len(_match) == 0:
            _msg = f"artifact {_a.key!r} not found in LINE result table"
            raise KeyError(_msg)
        _r = _match.iloc[0]
        _lam = _cell(_r, "ArvR", "Tput")
        _rho = _cell(_r, "Util")
        _l = _cell(_r, "QLen")
        _w = _cell(_r, "RespT")
        _c = int(_a.c)
        _mu = float(_a.mu)
        _lq = _l - _rho * _c
        if _lq < 0.0:
            _lq = 0.0
        _wq = _w - 1.0 / _mu
        if _wq < 0.0:
            _wq = 0.0
        _rows.append({
            "node": _i,
            "key": _a.key,
            "name": _a.name,
            "type": _a.type_,
            "lambda": _lam,
            "mu": _mu,
            "c": _c,
            "K": int(_a.K),
            "rho": _rho,
            "L": _l,
            "Lq": _lq,
            "W": _w,
            "Wq": _wq,
        })
    return pd.DataFrame(_rows, columns=_NODE_COLS)


# LINE banners that echo a temporary filesystem path; dropped from solver output
_LINE_PATH_BANNERS = ("JMT Model:", "LQN Model:", "SRVN Model:")


@contextmanager
def _line_quiet() -> Iterator[None]:
    """*_line_quiet()* drop the LINE banners that echo absolute temporary-file paths.

    The simulation solvers announce the temporary model file they export, one through the LINE logger and one through a bare `print`, so both routes are covered: the logger is set to `SILENT` for the duration, and stdout is captured and replayed with the path-bearing lines filtered out. Every other line the solver writes is passed through unchanged, so genuine diagnostics survive.
    """
    from line_solver.api.io.logging import VerboseLevel, get_logger

    _logger = get_logger()
    _prev = _logger.verbose
    _logger.verbose = VerboseLevel.SILENT
    _buf = io.StringIO()
    try:
        with redirect_stdout(_buf):
            yield
    finally:
        _logger.verbose = _prev
        for _line in _buf.getvalue().splitlines():
            if not _line.lstrip().startswith(_LINE_PATH_BANNERS):
                print(_line)


def solve_nodes(cfg: NetCfg,
                *,
                solver: str = "mva",
                oc_name: str = "JOBS",
                **solver_kw: Any) -> pd.DataFrame:
    """*solve_nodes()* solve a config with LINE and return the project per-node frame.

    Drop-in replacement for `src.analytic.solve_network(cfg)`: same columns, same
    row order, so the `analytic` / `stochastic` / `dimensional` methods can swap
    their per-node solve to LINE without touching their aggregation or verdict code.
    Pass an analytic LINE solver (`mva`, `ctmc`, `nc`, `mam`, `fld`) for the analytic
    or dimensional methods, or a simulation solver (`jmt`, `ssa`, `ldes`) for the
    stochastic method (the simulated frame carries no `_std` / `_ci_half` columns).

    Args:
        cfg (NetCfg): resolved (profile, scenario) config.
        solver (str): solver name; one of `mva, ctmc, nc, mam, fld, jmt, ssa, ldes, auto`.
        oc_name (str): open-class name for the LINE model. Defaults to `"JOBS"`; pass the case-study label (e.g. `"components"`) for clearer output.
        solver_kw (Any): extra keyword args forwarded to the LINE solver (e.g. `seed`, `samples`, `cutoff`).

    Raises:
        ValueError: when `solver` is not recognised.

    Returns:
        pd.DataFrame: per-node frame matching `src.analytic.solve_network`.
    """
    _key = solver.lower()
    if _key not in _SOLVERS:
        _msg = f"unknown solver {solver!r}; allowed: {sorted(_SOLVERS)}"
        raise ValueError(_msg)
    import line_solver

    with _line_quiet():
        _model, _ = build_line_net(cfg, oc_name=oc_name)
        _solver_cls = getattr(line_solver, _SOLVERS[_key])
        _table = _solver_cls(_model, **solver_kw).avg_table()
    return table_to_nodes_df(_table, cfg)
