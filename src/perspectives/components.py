# -*- coding: utf-8 -*-
"""
Module components.py
====================

Software Components perspective solver for the CS-2 SASR case study.

Solves the 13-node M/M/1/K open Jackson network for the active hotspot gateway
(handlers `EH`/`NH`/`RH`/`RB`/`UB`, processors `RP`/`UP`/`SP`/`MP`/`OP`/`WP`,
collection managers `CMR`/`CMW`) for one scenario (baseline / E1 / E3) **through
LINE** (`src.line.solve_nodes`), reduces it to a network aggregate, and emits the
R1 / R2 adaptation verdict. This is the same flat QN as the single-gateway service view;
the only new capability is the LINE solve. It is one of the three perspective
solvers the analytic method runner (`src.methods.analytic`) executes and composes.

The `method` switch keeps the analytic / stochastic / dimensional seam: this
session implements `analytic`; the other methods raise a clear `NotImplementedError`.

Public API:
    - `run(scn, wrt, *, method, solver)` standard perspective-solver contract.
    - `main()` CLI entry point.

CLI::

    python -m src.perspectives.components --scenario baseline
    python -m src.perspectives.components --all --solver mva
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
from src.analytic import check_reqs, v_art
from src.dimensional.perspective import (aggregate_arch_dc,
                                         analyse_arch_artifact,
                                         build_dim_schema,
                                         arch_node_conditions)
from src.io import NetCfg, load_method_cfg, load_profile
from src.perspectives.readout import aggregate_components, rho_contributions

_ROOT = Path(__file__).resolve().parents[2]
_RESULTS_BASE = _ROOT / "data" / "results"

# CS-2 Components scenarios in pipeline order
_SCENARIOS = ("baseline", "E1", "E3")

# method -> default LINE flat solver; the dimensional method shares the stochastic jmt solve (it overlays DASA coefficients on that simulated operating point).
_DEFAULT_SOLVER = {"analytic": "mva", "stochastic": "jmt", "dimensional": "jmt"}


def _solve_nodes(cfg: NetCfg, solver: str,
                 opts: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    """*_solve_nodes()* per-node frame from the LINE flat-QN engine.

    The Components QN is solved through LINE (`src.line.solve_nodes`, imported lazily so LINE stays an optional dependency); the returned per-node frame matches `src.analytic.solve_network`, so the readout is engine-agnostic. The same call serves the analytic (`mva` / `ctmc` / ...) and stochastic (`jmt` / `ssa`) solvers; only the solver name + options change. `opts` is forwarded as LINE solver keyword args (`seed`, `samples`, `conf_int`, `max_rel_err` for JMT); pass None for the analytic solvers (which take none).

    Args:
        cfg (NetCfg): resolved Components network configuration.
        solver (str): LINE solver name (`mva`, `ctmc`, `nc`, `mam`, `fld` analytic; `jmt`, `ssa` simulation).
        opts (Optional[Dict[str, Any]]): LINE solver keyword args (simulation solvers); None for the analytic solvers.

    Returns:
        pd.DataFrame: per-node metrics frame.
    """
    from src.line import solve_nodes as _line_solve_nodes
    if opts:
        return _line_solve_nodes(cfg, solver=solver, oc_name="components", **opts)
    return _line_solve_nodes(cfg, solver=solver, oc_name="components")


def run(scn: Optional[str] = None,
        wrt: bool = True,
        *,
        method: str = "analytic",
        solver: Optional[str] = None,
        seed: int = 42,
        jmt_opts: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """*run()* solve the Components Jackson network for one scenario via LINE.

    The `analytic` and `stochastic` methods share this one solve path: both route the per-node solve through `src.line.solve_nodes`, differing only in the LINE solver (`mva` analytic, `jmt` simulation) and the result directory. The downstream readout (`aggregate_components`), the R2 `v(art)` reading, and the verdict (`check_reqs`) are engine-agnostic, so no parallel pipeline is needed.

    Args:
        scn (Optional[str]): scenario name (`baseline`, `E1`, `E3`); defaults to `baseline`.
        wrt (bool): if True, write JSON artifacts to `data/results/<method>/components/<scenario>/`. Defaults to True.
        method (str): solution method. `"analytic"` (LINE `mva`) or `"stochastic"` (LINE `jmt` simulation); `"dimensional"` is a wired seam not implemented this session.
        solver (Optional[str]): LINE solver name; defaults to `mva` for analytic and `jmt` for stochastic.
        seed (int): random seed forwarded to the simulation solver (stochastic method); from `stochastic.json`. Defaults to 42.
        jmt_opts (Optional[Dict[str, Any]]): extra JMT options (`samples`, `conf_int`, `max_rel_err`) merged with the seed for the stochastic solve; None uses the LINE JMT defaults.

    Raises:
        NotImplementedError: when `method` is `"dimensional"`.
        ValueError: when `method` is unrecognised.

    Returns:
        Dict[str, Any]: uniform perspective envelope `{config, nodes, network, requirements, method, solver, paths}`.
    """
    _scn = scn or "baseline"
    if method not in ("analytic", "stochastic", "dimensional"):
        _msg = f"unknown method {method!r}; allowed: analytic, stochastic, dimensional"
        raise ValueError(_msg)
    if solver is None:
        _solver = _DEFAULT_SOLVER[method]
    else:
        _solver = solver
    # both the stochastic and the dimensional method read the simulated (jmt) operating point
    if method in ("stochastic", "dimensional"):
        _opts: Optional[Dict[str, Any]] = {"seed": seed}
        if jmt_opts:
            _opts.update(jmt_opts)
    else:
        _opts = None

    _cfg = load_profile(adaptation=_scn, perspective="components")
    _nds = _solve_nodes(_cfg, _solver, _opts)
    _net = aggregate_components(_nds, cfg=_cfg)
    _row = _net.iloc[0]
    _t_proc = float(_row["t_components"])
    # R2 v(art): relative response-time change vs the baseline (its own reference -> 0)
    if _scn == "baseline":
        _vart: float = 0.0
    else:
        _base_cfg = load_profile(adaptation="baseline", perspective="components")
        _base_net = aggregate_components(_solve_nodes(_base_cfg, _solver, _opts), cfg=_base_cfg)
        _t_base = float(_base_net.iloc[0]["t_components"])
        _vart = v_art(_t_proc, _t_base)
    _metrics = {
        "binding_station": _row["binding_station"],
        "binding_rho": float(_row["binding_rho"]),
        "v_art": _vart,
        "rsr_pct": None,
        "contributions": rho_contributions(_nds),
    }
    _req = check_reqs("components", _scn, _metrics)
    # dimensional overlay: DASA coefficients on the simulated per-node operating point
    _dc: Optional[Dict[str, Any]] = None
    if method == "dimensional":
        _dc = _components_dc(_cfg, _nds)
    _paths: Dict[str, str] = {}
    if wrt:
        _paths = _write_results(_cfg, _nds, _net, _req, method, _solver, dc=_dc)

    return {
        "config": _cfg,
        "nodes": _nds,
        "network": _net,
        "requirements": _req,
        "dc": _dc,
        "method": method,
        "solver": _solver,
        "paths": _paths,
    }


def _components_dc(cfg: NetCfg, nds: pd.DataFrame) -> Dict[str, Any]:
    """*_components_dc()* build the DASA dimensionless-coefficient overlay for the Components QN.

    Runs the canonical coefficient family `{theta, sigma, eta, phi}` (Equation 8.26) per station on the simulated per-node operating point, with `chi = (1 - eps) lambda` (Table 8.14, the duplicate-write filtering carried by `CMW`). Returns the per-node DC frame, the architecture-level aggregate (sum-first-divide-after), the per-station pass-condition evidence, and the per-artifact Pi-group / coefficient detail.

    Args:
        cfg (NetCfg): the resolved Components configuration (its artifact `vars` blocks are mutated with the injected operating point).
        nds (pd.DataFrame): the simulated per-node frame (`key`, `lambda`, `mu`, `c`, `K`, `rho`, `L`, `Lq`, `W`, `Wq`).

    Returns:
        Dict[str, Any]: `{nodes, arch, conditions, artifacts}`.
    """
    _mcfg = load_method_cfg("dimensional")
    _sch = build_dim_schema(_mcfg)
    _rows: list[Dict[str, Any]] = []
    for _i, _a in enumerate(cfg.artifacts):
        _r = nds.iloc[_i]
        _eps = float(_a.vars.get(f"\\epsilon_{{{_a.key}}}", {}).get("_setpoint", 0.0))
        _res = analyse_arch_artifact(
            _a.key, _a.vars, _sch, _mcfg["coefficients"],
            lam=float(_r["lambda"]), mu=float(_r["mu"]), c=float(_r["c"]),
            K=float(_r["K"]), rho=float(_r["rho"]), L=float(_r["L"]),
            Lq=float(_r["Lq"]), W=float(_r["W"]), Wq=float(_r["Wq"]), eps=_eps)
        _rows.append(_res)
    _nd_cols = ("key", "theta", "sigma", "eta", "phi", "rho")
    _nd_frame = pd.DataFrame([{_k: _r[_k] for _k in _nd_cols} for _r in _rows])
    _arch = aggregate_arch_dc(_rows)
    _cond = arch_node_conditions(_rows)
    _artifacts = {_r["key"]: _r for _r in _rows}
    return {"nodes": _nd_frame, "arch": _arch, "conditions": _cond, "artifacts": _artifacts}


def _dc_to_doc(dc: Dict[str, Any]) -> Dict[str, Any]:
    """*_dc_to_doc()* serialise the DC overlay for the result envelope (DataFrame -> records).

    Args:
        dc (Dict[str, Any]): the overlay from `_components_dc` (`nodes` is a DataFrame).

    Returns:
        Dict[str, Any]: the same blocks with `nodes` as a list of records.
    """
    return {
        "nodes": dc["nodes"].to_dict(orient="records"),
        "arch": dc["arch"],
        "conditions": dc["conditions"],
        "artifacts": dc["artifacts"],
    }


def _write_results(cfg: NetCfg,
                   nds: pd.DataFrame,
                   net: pd.DataFrame,
                   req: Dict[str, Any],
                   method: str,
                   solver: str,
                   *,
                   dc: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
    """*_write_results()* serialise the Components outputs in the standard result envelope.

    Args:
        cfg (NetCfg): resolved network configuration.
        nds (pd.DataFrame): per-node metrics frame.
        net (pd.DataFrame): network aggregate frame (one row).
        req (Dict[str, Any]): R1 / R2 adaptation verdict.
        method (str): solution method used (selects the `data/results/<method>/` subtree).
        solver (str): LINE solver used.
        dc (Optional[Dict[str, Any]]): the dimensional-coefficient overlay (`method="dimensional"` only); None omits it.

    Returns:
        Dict[str, str]: on-disk paths keyed by `profile` and `requirements`, relative to the repo root.
    """
    _out_dir = _RESULTS_BASE / method / "components" / cfg.scenario
    _out_dir.mkdir(parents=True, exist_ok=True)
    _doc = {
        "profile": cfg.profile,
        "scenario": cfg.scenario,
        "label": cfg.label,
        "perspective": "components",
        "method": method,
        "solver": solver,
        "network": net.iloc[0].to_dict(),
        "nodes": nds.to_dict(orient="records"),
        "routing": cfg.routing.tolist(),
        "lambda_z": cfg.build_lam_z_vec().tolist(),
    }
    if dc is not None:
        _doc["dc"] = _dc_to_doc(dc)
    _profile_path = _out_dir / "components.json"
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
    """*_print_summary()* print a one-screen summary of one Components run.

    Args:
        result (Dict[str, Any]): the dict returned by `run()`.
    """
    _cfg = result["config"]
    _net = result["network"].iloc[0]
    _req = result["requirements"]
    _op = _req["operating"]
    _adapt = _req["adapt_needed"]
    print(f"scenario={_cfg.scenario}  profile={_cfg.profile}  "
          f"method={result['method']}  solver={result['solver']}")
    print(f"\tnodes={int(_net['nodes'])}  "
          f"binding={_net['binding_station']} (rho={_net['binding_rho']:.4f})  "
          f"max_rho={_net['max_rho']:.4f}  "
          f"t_components={_net['t_components']*1000:.3f} ms")
    # the operating utilisation ceiling is the adaptation trigger
    _op_status = "within ceiling" if _op["pass"] else "BREACH"
    print(f"\toperating: rho_binding={_op['rho_binding']:.4f} vs "
          f"rho_eqs={_op['rho_eqs']:.2f} -> {_op_status}  "
          f"adapt_needed={_adapt}")
    # R2 performance: relative response-time change v(art) vs baseline
    _r2 = _req["R2"]
    if _r2["value"] is not None:
        _r2_status = "PASS" if _r2["pass"] else "FAIL"
        print(f"\tR2 v(art)={_r2['value']:.4f} vs <= {_r2['threshold']} -> {_r2_status}")
    if result["paths"]:
        for _k, _p in result["paths"].items():
            print(f"\twrote {_k}: {_p}")


def main() -> None:
    """*main()* CLI entry point.

    Parses flags, runs one scenario (or all with `--all`), and prints a concise summary.
    """
    _parser = argparse.ArgumentParser(
        description="Components-perspective LINE Jackson solver for CS-2 SASR.",)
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
        "--solver",
        default="mva",
        help="LINE analytic solver name (default mva)",)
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
        _result = run(scn=_scn, wrt=not _args.no_write, solver=_args.solver)
        _print_summary(_result)


if __name__ == "__main__":
    main()
