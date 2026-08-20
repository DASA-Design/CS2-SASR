# -*- coding: utf-8 -*-
"""
Module dimensional.py
=====================

Dimensional (DASA) method orchestrator for the CS-2 SASR Platform case study.

The dimensional solution reads the same three architectural perspectives as the
analytic and stochastic methods and overlays the DASA Dimensionless-Coefficient
(DC) families (evaluation.md section 8.4.3, Equations 8.16 to 8.26):

    - Components (`src.perspectives.components`): the 13-node gateway flat QN; the
      canonical coefficient family `{theta, sigma, eta, phi}` per station (Equation 8.26).
    - Deployment (`src.perspectives.deployment`): the Pi-3 LQN; the canonical coefficient family
      with the task / host multiplicity `c|m` in `eta` and one gateway-wide
      `phi^system` (Equation 8.25).
    - Network (`src.perspectives.network`): its own coefficients on the
      propagation `{[L], [T]}` and transfer `{[S], [D], [T]}` submodels (Equations
      8.22 to 8.24), `psi_dist` consuming the simulated hop count `N_h`.

The DCs execute on the STOCHASTIC-simulated operating point: each perspective runs
the same LINE jmt / lqsim / Monte-Carlo solve the stochastic method uses (same
seed + engine parameters, so the operational layer and the R1 / R2 verdict are
congruent with the stochastic method by construction), then computes the DCs on
those metrics. The verdict stays with `src.analytic.check_reqs` (the data-vs-verdict
split); the DC pass-conditions are carried alongside as DASA evidence.

This runner solves all three for one scenario, composes the same end-to-end
response-time partition `t_e2e = t_net + t_proc^req` (Equation 8.7) and the same
adaptation verdict, and aggregates the per-perspective DC blocks. The simulation
seed comes from `data/config/method/dimensional.json`; the simulator sample counts
are read from `data/config/method/stochastic.json` so the operating point matches
the stochastic method.

Public API:
    - `run(scn, wrt, *, method_cfg)` standard orchestrator contract.
    - `main()` CLI entry point.

CLI::

    python -m src.methods.dimensional --scenario baseline
    python -m src.methods.dimensional --all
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

_ROOT = Path(__file__).resolve().parents[2]
_RESULTS_DIR = _ROOT / "data" / "results" / "dimensional"

_SCENARIOS = ("baseline", "E1", "E3")


def _sim_params(method_cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """*_sim_params()* resolve the simulation parameters for the dimensional operating point.

    The dimensional DCs run on the stochastic-simulated metrics, so the operating point must match the stochastic method: the seed comes from `dimensional.json` (the DASA method config) and the per-engine sample counts from `stochastic.json` (the simulator config). With both seeds at the project default this makes the dimensional operational layer byte-identical to the stochastic method, keeping the cross-method comparison congruent.

    Args:
        method_cfg (Optional[Dict[str, Any]]): an explicit dimensional method config (e.g. a test override); None loads the on-disk default.

    Returns:
        Dict[str, Any]: `{"seed", "jmt", "lqsim", "walk"}`; the engine values are dicts (possibly empty).
    """
    if method_cfg is None:
        _dim = load_method_cfg("dimensional")
    else:
        _dim = method_cfg
    _stoch = load_method_cfg("stochastic")
    return {
        "seed": int(_dim.get("seed", 42)),
        "jmt": dict(_stoch.get("jmt", {})),
        "lqsim": dict(_stoch.get("lqsim", {})),
        "walk": dict(_stoch.get("network_walk", {})),
    }


def _compose_e2e(comp_net: Dict[str, Any],
                 dep_net: Dict[str, Any],
                 net_net: Dict[str, Any]) -> Dict[str, float]:
    """*_compose_e2e()* assemble the end-to-end response-time partition as a bracketing interval.

    `t_e2e = t_net + t_proc^req` where the gateway processing time `t_proc^req` is bracketed by the two independent estimates `{t_deployment, t_components}` and lies between them. Which is higher is not assumed, so the interval is `[min, max]` of the two; both labelled values are kept. Identical to the analytic / stochastic runners so the three methods compose the same partition.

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


def _dc_summary(comp: Dict[str, Any],
                dep: Dict[str, Any],
                net: Dict[str, Any]) -> Dict[str, Any]:
    """*_dc_summary()* collect the architecture-level DASA coefficients across the three perspectives.

    The method-level DASA reading: the architecture aggregates for Components and Deployment (`{theta_arch, sigma_arch, eta_arch, phi_arch}`, the latter the gateway-wide `phi^system` for Deployment), the two-submodel Network coefficients (`sigma_prop`, `sigma_trans`, `A_net`), and the per-perspective pass-condition flags. This is the DASA evidence carried beside the R1 / R2 verdict.

    Args:
        comp (Dict[str, Any]): the Components perspective result (carries `dc`).
        dep (Dict[str, Any]): the Deployment perspective result (carries `dc`).
        net (Dict[str, Any]): the Network perspective result (carries `dc`).

    Returns:
        Dict[str, Any]: `{components, deployment, network}` architecture-level coefficient blocks.
    """
    _comp_dc = comp["dc"]
    _dep_dc = dep["dc"]
    _net_dc = net["dc"]
    return {
        "components": {
            "arch": _comp_dc["arch"],
            "conditions": _comp_dc["conditions"],
        },
        "deployment": {
            "arch": _dep_dc["arch"],
            "phi_system": _dep_dc["phi_system"],
            "conditions": _dep_dc["conditions"],
        },
        "network": {
            "sigma_prop": _net_dc["propagation"]["bind"]["sigma_prop"],
            "transfer": _net_dc["transfer"]["bind"],
            "conditions": _net_dc["conditions"],
        },
    }


def run(scn: Optional[str] = None,
        wrt: bool = True,
        *,
        method_cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """*run()* solve the three perspectives dimensionally for one scenario and compose the verdict.

    Args:
        scn (Optional[str]): scenario name (`baseline`, `E1`, `E3`); defaults to `baseline`.
        wrt (bool): if True, each perspective writes its own results (including the DC overlay) and the combined dimensional envelope is written to `data/results/dimensional/<scenario>/`. Defaults to True.
        method_cfg (Optional[Dict[str, Any]]): dimensional method config override (e.g. a faster test seed); None loads `data/config/method/dimensional.json`.

    Returns:
        Dict[str, Any]: `{scenario, perspectives, e2e, dc, requirements, paths}`; `perspectives` holds the three per-perspective result dicts (each with its `dc` overlay); `requirements` aggregates the three verdicts with an overall `adapt_needed`.
    """
    _scn = scn or "baseline"
    _params = _sim_params(method_cfg)
    _seed = int(_params["seed"])
    _comp = components.run(_scn, wrt=wrt, method="dimensional", seed=_seed,
                           jmt_opts=_params["jmt"])
    _dep = deployment.run(_scn, wrt=wrt, method="dimensional", seed=_seed,
                          lqsim_opts=_params["lqsim"])
    _net = network.run(_scn, wrt=wrt, method="dimensional", seed=_seed,
                       walk_opts=_params["walk"])

    _comp_row = _comp["network"].iloc[0].to_dict()
    _dep_row = _dep["network"].iloc[0].to_dict()
    _net_row = _net["network"].iloc[0].to_dict()

    _e2e = _compose_e2e(_comp_row, _dep_row, _net_row)
    _dc = _dc_summary(_comp, _dep, _net)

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
        _paths = _write_results(_scn, _comp_row, _dep_row, _net_row, _e2e, _dc, _req)

    return {
        "scenario": _scn,
        "perspectives": {"components": _comp, "deployment": _dep, "network": _net},
        "e2e": _e2e,
        "dc": _dc,
        "requirements": _req,
        "paths": _paths,
    }


def _write_results(scn: str,
                   comp_row: Dict[str, Any],
                   dep_row: Dict[str, Any],
                   net_row: Dict[str, Any],
                   e2e: Dict[str, float],
                   dc: Dict[str, Any],
                   req: Dict[str, Any]) -> Dict[str, str]:
    """*_write_results()* serialise the composed dimensional envelope to disk.

    Args:
        scn (str): scenario name.
        comp_row (Dict[str, Any]): Components network-aggregate row.
        dep_row (Dict[str, Any]): Deployment network-aggregate row.
        net_row (Dict[str, Any]): Network aggregate row.
        e2e (Dict[str, float]): the end-to-end composition.
        dc (Dict[str, Any]): the method-level DASA coefficient summary.
        req (Dict[str, Any]): the aggregated R1 / R2 verdict.

    Returns:
        Dict[str, str]: on-disk path keyed by `e2e`, relative to the repo root.
    """
    _out_dir = _RESULTS_DIR
    _out_dir.mkdir(parents=True, exist_ok=True)
    _doc = {
        "scenario": scn,
        "method": "dimensional",
        "perspectives": {
            "components": comp_row,
            "deployment": dep_row,
            "network": net_row,
        },
        "e2e": e2e,
        "dc": dc,
        "requirements": req,
    }
    # the method-level composition is a flat file at the dimensional root; the only subfolders under data/results/dimensional/ are the three perspectives.
    _e2e_path = _out_dir / f"e2e_{scn}.json"
    with _e2e_path.open("w", encoding="utf-8") as _fh:
        json.dump(_doc, _fh, indent=4, ensure_ascii=False)
    return {
        "e2e": str(_e2e_path.relative_to(_ROOT)),
    }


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


def _print_summary(result: Dict[str, Any]) -> None:
    """*_print_summary()* print a one-screen summary of one composed dimensional run.

    Args:
        result (Dict[str, Any]): the dict returned by `run()`.
    """
    _scn = result["scenario"]
    _e2e = result["e2e"]
    _dc = result["dc"]
    _req = result["requirements"]
    print(f"scenario={_scn}  method=dimensional")
    print("  perspectives (R1 / R2 / adapt):")
    for _name in ("components", "deployment", "network"):
        _pr = _req[_name]
        _r1 = _pr["R1"]["pass"]
        _r2 = _pr["R2"]["pass"]
        print(f"    {_name:11s} R1={_status(_r1)}  R2={_status(_r2)}  "
              f"adapt={_pr['adapt_needed']}")
    print("  DASA architecture coefficients:")
    _ca = _dc["components"]["arch"]
    _da = _dc["deployment"]["arch"]
    print(f"    components theta={_ca['theta_arch']:.4f} sigma={_ca['sigma_arch']:.4f} "
          f"eta={_ca['eta_arch']:.3f} phi={_ca['phi_arch']:.4f} "
          f"(within={_dc['components']['conditions']['all_within']})")
    print(f"    deployment theta={_da['theta_arch']:.4f} sigma={_da['sigma_arch']:.4f} "
          f"eta={_da['eta_arch']:.3f} phi^system={_dc['deployment']['phi_system']:.5f} "
          f"(within={_dc['deployment']['conditions']['all_within']})")
    _nt = _dc["network"]["transfer"]
    print(f"    network    sigma_prop={_dc['network']['sigma_prop']:.4f} "
          f"sigma_trans={_nt['sigma_trans']:.1f} (binds {_nt['binding']}) "
          f"A_net={_nt['a_net']:.4f}")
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
        description="Dimensional (DASA) three-perspective solver for CS-2 SASR Platform.",)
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
        "--no-write",
        action="store_true",
        help="skip writing result files",)
    _args = _parser.parse_args()
    if _args.all:
        _scenarios = list(_SCENARIOS)
    else:
        _scenarios = [_args.scenario]
    for _scn in _scenarios:
        _result = run(scn=_scn, wrt=not _args.no_write)
        _print_summary(_result)


if __name__ == "__main__":
    main()
