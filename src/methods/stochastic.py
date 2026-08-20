# -*- coding: utf-8 -*-
"""
Module stochastic.py
====================

Stochastic method orchestrator for the CS-2 SASR Platform case study.

The stochastic solution re-reads the same three architectural perspectives as the
analytic method, through simulation rather than closed form:

    - Components (`src.perspectives.components`): the 13-node gateway flat QN via
      the LINE JMT simulator (`solver="jmt"`).
    - Deployment (`src.perspectives.deployment`): the Pi-3 LQN via the LINE `lqsim`
      layered simulator (it captures the simultaneous-resource queueing inflation
      the analytic open-flow omits).
    - Network (`src.perspectives.network`): the Monte-Carlo mobility walk + Dijkstra
      routing (`src.stochastic.simulate_split`) for the wired / wireless path split.

This runner solves all three for one scenario and composes the same end-to-end
response-time partition `t_e2e = t_net + t_proc^req` (Equation 8.7) and the same
R1 / R2 adaptation verdict as the analytic runner, so the two methods are directly
comparable. Seeds come from `data/config/method/stochastic.json` (never the clock),
so every run is reproducible.

This module is the single facade for the stochastic method: it re-exposes the
per-node confidence-interval helper as `stochastic.run_confidence` (the logic lives
in `src.stochastic.confidence`), so the notebook and the CLI reach both the method
solve and its CI analysis through one import.

Public API:
    - `run(scn, wrt, *, method_cfg)` standard orchestrator contract.
    - `run_confidence(scn, *, ...)` re-exported confidence-interval analysis.
    - `main()` CLI entry point.

CLI::

    python -m src.methods.stochastic --scenario baseline
    python -m src.methods.stochastic --all
    python -m src.methods.stochastic --all --confidence   # per-node CI bands (slow)
"""
# native python modules
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

# local modules
from src.io import load_method_cfg
from src.perspectives import components, deployment, network
# re-exported so this runner is the single facade the notebook + CLI use for the
# stochastic method; the per-node confidence-interval analysis lives in the helper
# `src.stochastic.confidence`, exposed here as `stochastic.run_confidence`.
from src.stochastic.confidence import run_confidence

_ROOT = Path(__file__).resolve().parents[2]
_RESULTS_DIR = _ROOT / "data" / "results" / "stochastic"

_SCENARIOS = ("baseline", "E1", "E3")


def _sim_params(method_cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """*_sim_params()* resolve the per-engine simulation parameters from the method config.

    Reads `seed` plus the per-engine blocks from the supplied config, or loads `data/config/method/stochastic.json` when none is given. The seed is shared by all three simulators (so the run is reproducible); the engine blocks tune each: `jmt` (`samples` / `conf_int` / `max_rel_err`) for Components, `lqsim` (`samples`) for Deployment, `network_walk` (`steps` / `n_total` / `max_hops`) for Network. Missing blocks fall back to the solver defaults.

    Args:
        method_cfg (Optional[Dict[str, Any]]): an explicit method config (e.g. a test override); None loads the on-disk default.

    Returns:
        Dict[str, Any]: `{"seed", "jmt", "lqsim", "walk"}`; the engine values are dicts (possibly empty).
    """
    if method_cfg is None:
        _cfg = load_method_cfg("stochastic")
    else:
        _cfg = method_cfg
    return {
        "seed": int(_cfg.get("seed", 42)),
        "jmt": dict(_cfg.get("jmt", {})),
        "lqsim": dict(_cfg.get("lqsim", {})),
        "walk": dict(_cfg.get("network_walk", {})),
    }


def _compose_e2e(comp_net: Dict[str, Any],
                 dep_net: Dict[str, Any],
                 net_net: Dict[str, Any]) -> Dict[str, float]:
    """*_compose_e2e()* assemble the end-to-end response-time partition as a bracketing interval.

    `t_e2e = t_net + t_proc^req` where the gateway processing time `t_proc^req` is bracketed by two independent simulated estimates `{t_deployment, t_components}` and lies between them. Which is higher is not assumed, so the interval is `[min, max]` of the two; both labelled values are kept.

    Args:
        comp_net (Dict[str, Any]): the Components network-aggregate row (carries `t_components`).
        dep_net (Dict[str, Any]): the Deployment network-aggregate row (carries `t_deployment`).
        net_net (Dict[str, Any]): the Network aggregate row (carries `t_net`).

    Returns:
        Dict[str, float]: `t_net`, `t_deployment`, `t_components`, `t_proc_lo`, `t_proc_hi`, `t_e2e_lo`, `t_e2e_hi`.
    """
    _t_net = float(net_net["t_net"])
    _t_comp = float(comp_net["t_components"])
    _t_dep = float(dep_net["t_deployment"])
    _t_proc_lo = min(_t_dep, _t_comp)
    _t_proc_hi = max(_t_dep, _t_comp)
    return {
        "t_net": _t_net,
        "t_deployment": _t_dep,
        "t_components": _t_comp,
        "t_proc_lo": _t_proc_lo,
        "t_proc_hi": _t_proc_hi,
        "t_e2e_lo": _t_net + _t_proc_lo,
        "t_e2e_hi": _t_net + _t_proc_hi,
    }


def _cross_validation(comp_net: Dict[str, Any],
                      dep_net: Dict[str, Any]) -> Dict[str, Any]:
    """*_cross_validation()* the software-vs-hardware binding-station + processing-time comparison.

    The Components writer `CMW` and the Deployment SD-write `MDB_{w}` are the same write path read through two simulated topologies; this records both bindings and processing times so the cross-method gap (a topology difference, not an error) is visible.

    Args:
        comp_net (Dict[str, Any]): the Components network-aggregate row.
        dep_net (Dict[str, Any]): the Deployment network-aggregate row.

    Returns:
        Dict[str, Any]: `components_binding`, `components_rho`, `deployment_binding`, `deployment_rho`, `t_components`, `t_deployment`.
    """
    return {
        "components_binding": comp_net["binding_station"],
        "components_rho": float(comp_net["binding_rho"]),
        "deployment_binding": dep_net["binding_station"],
        "deployment_rho": float(dep_net["binding_rho"]),
        "t_components": float(comp_net["t_components"]),
        "t_deployment": float(dep_net["t_deployment"]),
    }


def run(scn: Optional[str] = None,
        wrt: bool = True,
        *,
        method_cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """*run()* solve the three perspectives by simulation for one scenario and compose the verdict.

    Args:
        scn (Optional[str]): scenario name (`baseline`, `E1`, `E3`); defaults to `baseline`.
        wrt (bool): if True, each perspective writes its own results and the combined stochastic envelope is written to `data/results/stochastic/<scenario>/`. Defaults to True.
        method_cfg (Optional[Dict[str, Any]]): method config override (e.g. a faster test seed); None loads `data/config/method/stochastic.json`.

    Returns:
        Dict[str, Any]: `{scenario, perspectives, e2e, cross_validation, requirements, paths}`; `perspectives` holds the three per-perspective result dicts; `requirements` aggregates the three verdicts with an overall `adapt_needed`.
    """
    _scn = scn or "baseline"
    _params = _sim_params(method_cfg)
    _seed = int(_params["seed"])
    _comp = components.run(_scn, wrt=wrt, method="stochastic", seed=_seed,
                           jmt_opts=_params["jmt"])
    _dep = deployment.run(_scn, wrt=wrt, method="stochastic", seed=_seed,
                          lqsim_opts=_params["lqsim"])
    _net = network.run(_scn, wrt=wrt, method="stochastic", seed=_seed,
                       walk_opts=_params["walk"])

    _comp_row = _comp["network"].iloc[0].to_dict()
    _dep_row = _dep["network"].iloc[0].to_dict()
    _net_row = _net["network"].iloc[0].to_dict()

    _e2e = _compose_e2e(_comp_row, _dep_row, _net_row)
    _xval = _cross_validation(_comp_row, _dep_row)

    _adapt = bool(_comp["requirements"]["adapt_needed"]
                  or _dep["requirements"]["adapt_needed"]
                  or _net["requirements"]["adapt_needed"])
    _req = {
        "components": _comp["requirements"],
        "deployment": _dep["requirements"],
        "network": _net["requirements"],
        "adapt_needed": _adapt,
    }

    _paths: Dict[str, str] = {}
    if wrt:
        _paths = _write_results(_scn, _comp_row, _dep_row, _net_row, _e2e, _xval, _req)

    return {
        "scenario": _scn,
        "perspectives": {"components": _comp, "deployment": _dep, "network": _net},
        "e2e": _e2e,
        "cross_validation": _xval,
        "requirements": _req,
        "paths": _paths,
    }


def _write_results(scn: str,
                   comp_row: Dict[str, Any],
                   dep_row: Dict[str, Any],
                   net_row: Dict[str, Any],
                   e2e: Dict[str, float],
                   xval: Dict[str, Any],
                   req: Dict[str, Any]) -> Dict[str, str]:
    """*_write_results()* serialise the composed stochastic envelope to disk.

    Args:
        scn (str): scenario name.
        comp_row (Dict[str, Any]): Components network-aggregate row.
        dep_row (Dict[str, Any]): Deployment network-aggregate row.
        net_row (Dict[str, Any]): Network aggregate row.
        e2e (Dict[str, float]): the end-to-end composition.
        xval (Dict[str, Any]): the cross-validation block.
        req (Dict[str, Any]): the aggregated R1 / R2 verdict.

    Returns:
        Dict[str, str]: on-disk path keyed by `e2e`, relative to the repo root.
    """
    _out_dir = _RESULTS_DIR
    _out_dir.mkdir(parents=True, exist_ok=True)
    _doc = {
        "scenario": scn,
        "method": "stochastic",
        "perspectives": {
            "components": comp_row,
            "deployment": dep_row,
            "network": net_row,
        },
        "e2e": e2e,
        "cross_validation": xval,
        "requirements": req,
    }
    # method-level composition is a flat file at the stochastic root, so the only
    # subfolders under data/results/stochastic/ are the three perspectives
    _e2e_path = _out_dir / f"e2e_{scn}.json"
    with _e2e_path.open("w", encoding="utf-8") as _fh:
        json.dump(_doc, _fh, indent=4, ensure_ascii=False)
    return {
        "e2e": str(_e2e_path.relative_to(_ROOT)),
    }


def _print_summary(result: Dict[str, Any]) -> None:
    """*_print_summary()* print a one-screen summary of one composed stochastic run.

    Args:
        result (Dict[str, Any]): the dict returned by `run()`.
    """
    _scn = result["scenario"]
    _e2e = result["e2e"]
    _xval = result["cross_validation"]
    _req = result["requirements"]
    print(f"scenario={_scn}  method=stochastic")
    print("  perspectives (R1 / R2 / adapt):")
    for _name in ("components", "deployment", "network"):
        _pr = _req[_name]
        _r1 = _pr["R1"]["pass"]
        _r2 = _pr["R2"]["pass"]
        print(f"    {_name:11s} R1={_status(_r1)}  R2={_status(_r2)}  "
              f"adapt={_pr['adapt_needed']}")
    print("  cross-validation (write path, two simulated topologies):")
    print(f"    components {_xval['components_binding']} rho={_xval['components_rho']:.4f}"
          f"  <->  deployment {_xval['deployment_binding']} rho={_xval['deployment_rho']:.4f}")
    print("  end-to-end interval t_e2e = t_net + t_proc, t_proc bracketed by "
          "{deployment, components}:")
    print(f"    t_proc in [{_e2e['t_proc_lo']*1000:.2f}, {_e2e['t_proc_hi']*1000:.2f}] ms "
          f"(deployment={_e2e['t_deployment']*1000:.2f} ms, "
          f"components={_e2e['t_components']*1000:.2f} ms)")
    print(f"    t_net={_e2e['t_net']:.3f} s  "
          f"t_e2e in [{_e2e['t_e2e_lo']:.3f}, {_e2e['t_e2e_hi']:.3f}] s")
    print(f"  OVERALL adapt_needed={_req['adapt_needed']}")
    if result["paths"]:
        for _k, _p in result["paths"].items():
            print(f"    wrote {_k}: {_p}")


def _status(flag: Optional[bool]) -> str:
    """*_status()* render a tri-state pass flag as PASS / FAIL / defer.

    Args:
        flag (Optional[bool]): True (pass), False (fail), or None (deferred).

    Returns:
        str: `"PASS"`, `"FAIL"`, or `"defer"`.
    """
    if flag is None:
        return "defer"
    if flag:
        return "PASS"
    return "FAIL"


def _print_confidence_summary(result: Dict[str, Any]) -> None:
    """*_print_confidence_summary()* print a one-screen summary of one confidence run.

    Args:
        result (Dict[str, Any]): the dict returned by `src.stochastic.confidence.run_confidence`.
    """
    print(f"scenario={result['scenario']}  reps={result['replications']}  "
          f"confidence={result['confidence_level']}  (per-node CI bands)")
    for _persp, _d in result["perspectives"].items():
        _inside = 0
        _checked = 0
        for _node in _d["table"]:
            for _m in _d["metrics"]:
                _flag = _node.get(f"{_m}_inside")
                if _flag is None:
                    continue
                _checked += 1
                if _flag:
                    _inside += 1
        print(f"  {_persp:11s} nodes={len(_d['table']):2d}  metrics={_d['metrics']}  "
              f"analytic-inside-CI={_inside}/{_checked}")
        if _d["path"]:
            print(f"    wrote {_d['path']}")


def main() -> None:
    """*main()* CLI entry point.

    Parses flags, runs one scenario (or all with `--all`), and prints a concise summary. With `--confidence` it instead runs the replication-based confidence-interval analysis (`src.stochastic.confidence.run_confidence`), the slow per-node CI-band pass this runner exposes for the stochastic method.
    """
    _parser = argparse.ArgumentParser(
        description="Stochastic three-perspective simulator for CS-2 SASR Platform.",)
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
        "--confidence",
        action="store_true",
        help="run the per-node confidence-interval analysis (R replications) instead "
             "of the single method solve",)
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
        if _args.confidence:
            _ci = run_confidence(_scn, wrt=not _args.no_write)
            _print_confidence_summary(_ci)
        else:
            _result = run(scn=_scn, wrt=not _args.no_write)
            _print_summary(_result)


if __name__ == "__main__":
    main()
