# -*- coding: utf-8 -*-
"""
Module analytic.py
==================

Analytic method orchestrator for the CS-2 SASR Platform case study.

The CS-2 analytic solution is the composition of three architectural perspectives,
each solved analytically and in its own module:

    - Components (`src.perspectives.components`): the 13-node gateway flat QN via LINE.
    - Deployment (`src.perspectives.deployment`): the Pi-3 LQN via open visit-ratio flow.
    - Network (`src.perspectives.network`): the P2P propagation + transfer model.

This runner solves all three for one scenario and composes the end-to-end
response-time partition `t_e2e = t_net + t_proc^req` (Equation 8.7), where the
gateway processing time `t_proc^req` is bracketed by two independent estimates
`{t_deployment, t_components}` and lies between them. The Deployment (hardware) and
Components (software) readings can each be the higher one (hardware rises with
resource contention, software with complexity), so the composition reports the
`[min, max]` interval rather than assuming an order. It aggregates the three
per-perspective R1 / R2 verdicts into one `adapt_needed` reading (any perspective
breaching is the expected E1 trigger).

Public API:
    - `run(scn, wrt, *, solver)` standard orchestrator contract.
    - `main()` CLI entry point.

CLI::

    python -m src.methods.analytic --scenario baseline
    python -m src.methods.analytic --all
"""
# native python modules
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

# local modules
from src.perspectives import components, deployment, network

_ROOT = Path(__file__).resolve().parents[2]
_RESULTS_DIR = _ROOT / "data" / "results" / "analytic"

_SCENARIOS = ("baseline", "E1", "E3")


def _compose_e2e(comp_net: Dict[str, Any],
                 dep_net: Dict[str, Any],
                 net_net: Dict[str, Any]) -> Dict[str, float]:
    """*_compose_e2e()* assemble the end-to-end response-time partition as a bracketing interval.

    `t_e2e = t_net + t_proc^req` where the gateway processing time `t_proc^req` is bracketed by two independent estimates `{t_deployment, t_components}` and lies between them. The Deployment (hardware, vertical-scaling) reading counts the device service demand; the Components (software, horizontal-scaling) reading counts the per-station response time with queueing along the gateway. Which is higher is not assumed, so the interval is `[min, max]` of the two; both labelled values are kept.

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

    The Components writer `CMW` and the Deployment SD-write `MDB_{w}` are the same write path read through two topologies; this records both bindings and processing times so the §8.4.3 cross-validation gap (a topology difference, not an error) is visible.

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
        solver: str = "mva") -> Dict[str, Any]:
    """*run()* solve the three perspectives for one scenario and compose the analytic verdict.

    Args:
        scn (Optional[str]): scenario name (`baseline`, `E1`, `E3`); defaults to `baseline`.
        wrt (bool): if True, each perspective writes its own results and the combined analytic envelope is written to `data/results/analytic/<scenario>/`. Defaults to True.
        solver (str): LINE flat solver passed to the Components perspective (`mva`, `ctmc`, ...). Defaults to `mva`.

    Returns:
        Dict[str, Any]: `{scenario, perspectives, e2e, cross_validation, requirements, paths}`; `perspectives` holds the three per-perspective result dicts; `requirements` aggregates the three verdicts with an overall `adapt_needed`.
    """
    _scn = scn or "baseline"
    _comp = components.run(_scn, wrt=wrt, solver=solver)
    _dep = deployment.run(_scn, wrt=wrt)
    _net = network.run(_scn, wrt=wrt)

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
    """*_write_results()* serialise the composed analytic envelope to disk.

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
        "method": "analytic",
        "perspectives": {
            "components": comp_row,
            "deployment": dep_row,
            "network": net_row,
        },
        "e2e": e2e,
        "cross_validation": xval,
        "requirements": req,
    }
    # method-level composition is a flat file at the analytic root, so the only
    # subfolders under data/results/analytic/ are the three perspectives
    _e2e_path = _out_dir / f"e2e_{scn}.json"
    with _e2e_path.open("w", encoding="utf-8") as _fh:
        json.dump(_doc, _fh, indent=4, ensure_ascii=False)
    return {
        "e2e": str(_e2e_path.relative_to(_ROOT)),
    }


def _print_summary(result: Dict[str, Any]) -> None:
    """*_print_summary()* print a one-screen summary of one composed analytic run.

    Args:
        result (Dict[str, Any]): the dict returned by `run()`.
    """
    _scn = result["scenario"]
    _e2e = result["e2e"]
    _xval = result["cross_validation"]
    _req = result["requirements"]
    print(f"scenario={_scn}  method=analytic")
    print("  perspectives (Availability = DETECT axis; Performance = evidence):")
    for _name in ("components", "deployment", "network"):
        _pr = _req[_name]
        if _pr["detected"]:
            _verdict = f"DETECT ({_pr['detection_axis']})"
        else:
            _verdict = "NO-DETECT"
        _vart = _pr["performance"]["v_art"]
        if _vart is None:
            _vart_txt = "n.a."
        else:
            _vart_txt = f"{_vart:.4f}"
        print(f"    {_name:11s} {_verdict:22s}  perf v(art)={_vart_txt} (evidence)")
    print("  cross-validation (write path, two topologies):")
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


def main() -> None:
    """*main()* CLI entry point.

    Parses flags, runs one scenario (or all with `--all`), and prints a concise summary.
    """
    _parser = argparse.ArgumentParser(
        description="Analytic three-perspective solver for CS-2 SASR Platform.",)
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
        help="LINE flat solver for the Components perspective; default mva",)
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
