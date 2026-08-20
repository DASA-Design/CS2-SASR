# -*- coding: utf-8 -*-
"""
Module perspective.py
=====================

CS-2 SASR dimensional-coefficient overlay shared by the three perspective solvers.

The CS-2 dimensional method is the stochastic operational solve (LINE jmt for Components, lqsim for Deployment, Monte-Carlo walk for Network) with a DASA Dimensionless-Coefficient (DC) layer computed on top of those simulated metrics (evaluation.md section 8.4.3, Equations 8.16 to 8.26). This module holds the PyDASA glue that turns a per-station (or per-submodel) operating point into the DCs; the perspective modules (`src.perspectives.{components,deployment,network}`) call it from their `method="dimensional"` branch and the method runner (`src.methods.dimensional`) aggregates the results.

Two coefficient families:

    - Software Components + Hardware Deployment carry the canonical family `{theta, sigma, eta, phi}` (Equations 8.25 / 8.26), the same seven Pi-groups
      as the reference station basis, so the `data/config/method/dimensional.json` `coefficients` specs are reused verbatim. `analyse_arch_artifact` runs one PyDASA engine per station.
    - Network carries its own coefficients on the propagation `{[L], [T]}` and transfer `{[S], [D], [T]}` submodels (Equations 8.22 to 8.24):
      `sigma_prop = kappa_s + kappa_m`, `sigma_trans = MAX(beta_src, beta_cl,
      psi_dist)`, `A_net = R_eff / R_prov`. `analyse_net_submodel` derives the
      individual Pi-monomial coefficients via PyDASA (reusing `derive_coefs` with
      the `symbol_full` spec shape); the non-monomial binding rules (`bind_prop`,
      `bind_trans`) are applied here in Python.

Public API:
    - `build_dim_schema(method_cfg)` build the 4-FDU `{T, S, D, L}` schema.
    - `analyse_arch_artifact(key, vars_block, schema, coef_specs, ...)` per-station DCs.
    - `analyse_net_submodel(vars_block, schema, coef_specs, ...)` per-submodel DCs.
    - `bind_prop(coefs)` / `bind_trans(coefs)` apply the network binding rules.
    - `arch_node_conditions(rows)` per-station DASA pass-condition evidence.
"""
# native python modules
from __future__ import annotations

# data types
from typing import Any, Dict, List, Optional

# pydasa library
from pydasa.dimensional.vaschy import Schema

# local modules
from src.dimensional.coefficients import derive_coefs
from src.dimensional.engine import build_engine
from src.dimensional.schema import build_schema

# per-station safe-operating bounds (evaluation.md section 8.4.3.4 Environmental Properties)
_THETA_MAX = 0.3
_SIGMA_MAX = 0.3
_RHO_MAX = 0.65
_PHI_MAX = 1.0


def build_dim_schema(method_cfg: Dict[str, Any]) -> Schema:
    """*build_dim_schema()* build the 4-FDU `{T, S, D, L}` schema shared by all three perspectives.

    One schema serves every perspective because PyDASA selects the working FDUs from each artifact's relevant variables: Components / Deployment / Network-transfer use `{S, T, D}` (rank 3), Network-propagation uses `{L, T}` (rank 2); all are subsets of `{T, S, D, L}`. The `L` length FDU is added to `dimensional.json` for the propagation submodel.

    Args:
        method_cfg (Dict[str, Any]): the dimensional method config (carries the `fdus` list including `L`).

    Returns:
        Schema: the initialised PyDASA schema.
    """
    return build_schema(method_cfg["fdus"])


def mark_arch_relevance(vars_block: Dict[str, Dict[str, Any]]) -> None:
    """*mark_arch_relevance()* set the Table 8.14 / 8.12 relevance list on a architecture vars block.

    The CS-2 profile carries the full architecture variable schema with every variable `relevant=True` and four `OUT` variables (an analytic-semantics default). The dimensional matrix needs the Table 8.14 / 8.12 ten-variable relevance list with exactly one OUTPUT: IN `{lambda, c, d}` (the core / repeating triple), OUT `{W}`, CTRL `{mu, chi, K, M_act, M_buf, L}`, and `{epsilon, L_q, W_q}` excluded. This yields the seven Pi-groups of Equation 8.3 . The block is mutated in place.

    Args:
        vars_block (Dict[str, Dict[str, Any]]): one station's architecture Variable-dict block.
    """
    for _sym, _var in vars_block.items():
        # epsilon (enters only via chi = (1 - eps) lambda) + the q-variables are not in the relevance list
        if _sym.startswith("\\epsilon") or _sym.startswith("L_{q") or _sym.startswith("W_{q"):
            _var["relevant"] = False
            continue
        # the single OUTPUT is the per-station response time W; the mean number L is a residual CTRL
        if _sym.startswith("L_{") and not _sym.startswith("L_{q"):
            _var["_cat"] = "CTRL"
        if _sym.startswith("W_{") and not _sym.startswith("W_{q"):
            _var["_cat"] = "OUT"


def _set_setpoint(var: Dict[str, Any], val: float) -> None:
    """*_set_setpoint()* overwrite every setpoint / mean field of one Variable dict.

    Args:
        var (Dict[str, Any]): a single PyDASA Variable dict (mutated in place).
        val (float): replacement value written to `_setpoint`, `_std_setpoint`, `_mean`, `_std_mean`, and `_data`.
    """
    var["_setpoint"] = val
    var["_std_setpoint"] = val
    var["_mean"] = val
    var["_std_mean"] = val
    var["_data"] = [val]


def inject_arch_ops(vars_block: Dict[str, Dict[str, Any]],
                    key: str,
                    *,
                    lam: float,
                    L: float,
                    Lq: float,
                    W: float,
                    Wq: float,
                    chi: float,
                    m_act: float) -> None:
    """*inject_arch_ops()* write the simulated operating point into a architecture vars block.

    The CS-2 profile carries the operational variables (lambda, L, W, chi, M_act) as `0.0` placeholders; the dimensional DCs read the values the stochastic simulation produced, so this overwrites them before the PyDASA pass. The service rate `mu`, server count `c`, capacity `K`, buffer `M_buf`, and density `d` keep their config setpoints (static design knobs). The block is mutated in place.

    Args:
        vars_block (Dict[str, Dict[str, Any]]): one station's architecture Variable-dict block.
        key (str): station identifier in LaTeX subscript form (e.g. `"CMW"`, `"MDB_{w}"`).
        lam (float): per-station arrival rate.
        L (float): mean number in system.
        Lq (float): mean queue length.
        W (float): mean response time.
        Wq (float): mean queue wait.
        chi (float): effective throughput (Components `(1 - eps) lambda`, Deployment the simulated Tput).
        m_act (float): active memory `L * d`.
    """
    _updates = {
        f"\\lambda_{{{key}}}": lam,
        f"L_{{{key}}}": L,
        f"L_{{q, {key}}}": Lq,
        f"W_{{{key}}}": W,
        f"W_{{q, {key}}}": Wq,
        f"\\chi_{{{key}}}": chi,
        f"M_{{act_{{{key}}}}}": m_act,
    }
    for _sym, _val in _updates.items():
        if _sym in vars_block:
            _set_setpoint(vars_block[_sym], float(_val))


def _coef_setpoints(engine: Any, derived: Dict[str, Any]) -> Dict[str, float]:
    """*_coef_setpoints()* evaluate the Pi-group + derived-coefficient setpoints on an engine.

    Args:
        engine (Any): a post-`run_analysis` PyDASA engine.
        derived (Dict[str, Any]): the `{symbol: Coefficient}` dict returned by a derive helper.

    Returns:
        Dict[str, float]: `{symbol: setpoint}` for every derived coefficient.
    """
    _pi_keys = [_k for _k in engine.coefficients.keys() if _k.startswith("\\Pi_")]
    for _k in _pi_keys:
        engine.coefficients[_k].calculate_setpoint()
    _out: Dict[str, float] = {}
    for _sym, _co in derived.items():
        _co.calculate_setpoint()
        _out[_sym] = float(_co.setpoint)
    return _out


def _pi_block(engine: Any) -> Dict[str, Dict[str, Any]]:
    """*_pi_block()* serialise an engine's Pi-groups as `{key: {expr, setpoint}}` evidence.

    Args:
        engine (Any): a post-`run_analysis` PyDASA engine.

    Returns:
        Dict[str, Dict[str, Any]]: per-Pi-group expression string + numeric setpoint.
    """
    _pi_keys = [_k for _k in engine.coefficients.keys() if _k.startswith("\\Pi_")]
    _out: Dict[str, Dict[str, Any]] = {}
    for _k in _pi_keys:
        _co = engine.coefficients[_k]
        _co.calculate_setpoint()
        _out[_k] = {"expr": str(_co.pi_expr), "setpoint": float(_co.setpoint)}
    return _out


def analyse_arch_artifact(key: str,
                          vars_block: Dict[str, Dict[str, Any]],
                          schema: Schema,
                          coef_specs: List[Dict[str, Any]],
                          *,
                          lam: float,
                          mu: float,
                          c: float,
                          K: float,
                          rho: float,
                          L: float,
                          Lq: float,
                          W: float,
                          Wq: float,
                          eps: float,
                          chi: Optional[float] = None) -> Dict[str, Any]:
    """*analyse_arch_artifact()* derive the canonical coefficient family for one M/M/c/K station.

    Marks the Table 8.14 / 8.12 relevance list, injects the simulated operating point, builds a PyDASA engine, and derives `{theta, sigma, eta, phi}` (Equations 8.25 / 8.26) via the reused `dimensional.json` coefficient specs. For Components `chi = (1 - eps) lambda` (Table 8.14, duplicate-write filtering); for Deployment pass the simulated `chi` (Tput) explicitly. The memory coefficient `phi = M_act / M_buf` uses the config buffer setpoint and the active memory `L * d`.

    Args:
        key (str): station identifier in LaTeX subscript form.
        vars_block (Dict[str, Dict[str, Any]]): the station's architecture Variable-dict block (mutated in place: relevance + setpoints).
        schema (Schema): the shared 4-FDU schema.
        coef_specs (List[Dict[str, Any]]): the `{theta, sigma, eta, phi}` specs from `dimensional.json::coefficients`.
        lam (float): arrival rate.
        mu (float): service rate.
        c (float): server count (Deployment: the task / host multiplicity `c|m`).
        K (float): capacity.
        rho (float): utilisation (carried through for the pass-condition evidence).
        L (float): mean number in system.
        Lq (float): mean queue length.
        W (float): mean response time.
        Wq (float): mean queue wait.
        eps (float): per-station failure / filtering rate (used for the Components `chi` when `chi` is None).
        chi (Optional[float]): explicit effective throughput; None computes `(1 - eps) lambda`.

    Returns:
        Dict[str, Any]: `{key, theta, sigma, eta, phi, rho, pi_groups, coefficients}`; `coefficients` carries each DC's expr + setpoint + name + description.
    """
    mark_arch_relevance(vars_block)
    # density from the config block; 1.0 fallback so phi reduces to L/K cleanly when absent
    _d_sym = f"d_{{{key}}}"
    if _d_sym in vars_block:
        _d = float(vars_block[_d_sym]["_setpoint"])
    else:
        _d = 1.0
    if chi is None:
        _chi = (1.0 - eps) * lam
    else:
        _chi = chi
    _m_act = L * _d
    inject_arch_ops(vars_block, key, lam=lam, L=L, Lq=Lq, W=W, Wq=Wq,
                    chi=_chi, m_act=_m_act)
    # keep the design knobs aligned with the solved frame (mu / c / K echo the config)
    for _sym, _val in ((f"\\mu_{{{key}}}", mu), (f"c_{{{key}}}", c), (f"K_{{{key}}}", K)):
        if _sym in vars_block:
            _set_setpoint(vars_block[_sym], float(_val))

    _eng = build_engine(key, vars_block, schema)
    _eng.run_analysis()
    _der = derive_coefs(_eng, coef_specs, artifact_key=key)
    _vals = _coef_setpoints(_eng, _der)

    _co_out: Dict[str, Dict[str, Any]] = {}
    for _sym, _co in _der.items():
        _co_out[_sym] = {
            "expr": str(_co.pi_expr),
            "setpoint": float(_co.setpoint),
            "name": _co.name,
            "description": _co.description,
        }

    def _by_stem(stem: str) -> float:
        for _sym, _v in _vals.items():
            if _sym.lstrip("\\").startswith(stem):
                return _v
        return float("nan")

    # config buffer setpoint (architecture-level phi aggregates sum the raw memory terms)
    _mbuf_sym = f"M_{{buf_{{{key}}}}}"
    if _mbuf_sym in vars_block:
        _m_buf = float(vars_block[_mbuf_sym]["_setpoint"])
    else:
        _m_buf = float("nan")

    return {
        "key": key,
        "theta": _by_stem("theta"),
        "sigma": _by_stem("sigma"),
        "eta": _by_stem("eta"),
        "phi": _by_stem("phi"),
        "rho": float(rho),
        "pi_groups": _pi_block(_eng),
        "coefficients": _co_out,
        "raw": {
            "lam": float(lam), "mu": float(mu), "c": float(c), "K": float(K),
            "L": float(L), "W": float(W), "chi": float(_chi),
            "m_act": float(_m_act), "m_buf": _m_buf,
        },
    }


def aggregate_arch_dc(rows: List[Dict[str, Any]],
                        *,
                        phi_system: Optional[float] = None) -> Dict[str, float]:
    """*aggregate_arch_dc()* architecture-level coefficients by sum-first-divide-after.

    The sum-first aggregation (also used by `src.dimensional.aggregate_arch_coefs`): sum the raw per-station variables across the perspective, then form one architecture-level coefficient, answering "what is the perspective as a whole doing" rather than "what is the typical station doing". For Deployment the memory coefficient is the gateway-wide `phi^system` (shared Proc RAM), passed in via `phi_system`; for Components it is `sum(M_act) / sum(M_buf)`.

    Args:
        rows (List[Dict[str, Any]]): per-station DC dicts (each carrying a `raw` block from `analyse_arch_artifact`).
        phi_system (Optional[float]): the gateway-wide memory coefficient (Deployment); None computes `sum(M_act) / sum(M_buf)` (Components).

    Returns:
        Dict[str, float]: `{theta_arch, sigma_arch, eta_arch, phi_arch}`.
    """
    _sum_L = 0.0
    _sum_K = 0.0
    _sum_lamW = 0.0
    _sum_chiK = 0.0
    _sum_muc = 0.0
    _sum_mact = 0.0
    _sum_mbuf = 0.0
    for _r in rows:
        _raw = _r["raw"]
        _sum_L += _raw["L"]
        _sum_K += _raw["K"]
        _sum_lamW += _raw["lam"] * _raw["W"]
        _sum_chiK += _raw["chi"] * _raw["K"]
        _sum_muc += _raw["mu"] * _raw["c"]
        _sum_mact += _raw["m_act"]
        _sum_mbuf += _raw["m_buf"]

    def _div(num: float, den: float) -> float:
        if den > 0:
            return num / den
        return 0.0

    if phi_system is not None:
        _phi = float(phi_system)
    else:
        _phi = _div(_sum_mact, _sum_mbuf)
    return {
        "theta_arch": _div(_sum_L, _sum_K),
        "sigma_arch": _div(_sum_lamW, _sum_K),
        "eta_arch": _div(_sum_chiK, _sum_muc),
        "phi_arch": _phi,
    }


def analyse_net_submodel(label: str,
                         vars_block: Dict[str, Dict[str, Any]],
                         schema: Schema,
                         coef_specs: List[Dict[str, Any]],
                         *,
                         ops: Dict[str, float]) -> Dict[str, Any]:
    """*analyse_net_submodel()* derive the per-submodel Network coefficients via PyDASA.

    Injects the simulated operating point into the submodel's relevance-list variables (already correctly categorised in the config: propagation IN `{c0, l_hop}` / OUT `{t_prop}`; transfer IN `{R_eff, F, N_net}` / OUT `{t_trans}`), runs PyDASA to derive the Pi-groups (Equations 8.18 / 8.21), and derives each individual coefficient as a Pi-monomial via `derive_named_coefs` (Equations 8.22 / 8.23). The caller applies the non-monomial binding rules (`bind_prop` / `bind_trans`).

    Args:
        label (str): submodel label (`"propagation"` or `"transfer"`), for diagnostics only.
        vars_block (Dict[str, Dict[str, Any]]): the submodel's Variable-dict block (mutated in place).
        schema (Schema): the shared 4-FDU schema.
        coef_specs (List[Dict[str, Any]]): the network coefficient specs (`symbol_full` form) from `dimensional.json`.
        ops (Dict[str, float]): simulated operating values keyed by bare LaTeX symbol (e.g. `l_{s}`, `l_{m}`, `t_{prop}` for propagation; `R_{eff}`, `u_{peers}`, `t_{trans}`, `N_{h}` for transfer).

    Returns:
        Dict[str, Any]: `{label, coefficients, values, pi_groups}`; `values` is `{symbol: setpoint}`, `coefficients` carries each coefficient's expr + setpoint + name + description.
    """
    for _sym, _val in ops.items():
        if _sym in vars_block:
            _set_setpoint(vars_block[_sym], float(_val))
    _eng = build_engine(label, vars_block, schema)
    _eng.run_analysis()
    _der = derive_coefs(_eng, coef_specs)
    _vals = _coef_setpoints(_eng, _der)
    _co_out: Dict[str, Dict[str, Any]] = {}
    for _sym, _co in _der.items():
        _co_out[_sym] = {
            "expr": str(_co.pi_expr),
            "setpoint": float(_co.setpoint),
            "name": _co.name,
            "description": _co.description,
        }
    return {
        "label": label,
        "coefficients": _co_out,
        "values": _vals,
        "pi_groups": _pi_block(_eng),
    }


def bind_prop(values: Dict[str, float]) -> Dict[str, float]:
    """*bind_prop()* apply the propagation binding identity `sigma_prop = kappa_s + kappa_m`.

    Equation 8.22: the medium split decomposes the propagation slowdown into a wired contribution `kappa_s` and a wireless contribution `kappa_m` whose sum equals `sigma_prop` (a cross-check on the PyDASA-derived `\\sigma_{prop}`).

    Args:
        values (Dict[str, float]): the propagation coefficient setpoints keyed by symbol (`\\sigma_{prop}`, `\\kappa_{s}`, `\\kappa_{m}`).

    Returns:
        Dict[str, float]: `{sigma_prop, kappa_s, kappa_m, sigma_prop_sum}` where `sigma_prop_sum = kappa_s + kappa_m`.
    """
    _ks = float(values.get("\\kappa_{s}", float("nan")))
    _km = float(values.get("\\kappa_{m}", float("nan")))
    return {
        "sigma_prop": float(values.get("\\sigma_{prop}", float("nan"))),
        "kappa_s": _ks,
        "kappa_m": _km,
        "sigma_prop_sum": _ks + _km,
    }


def bind_trans(values: Dict[str, float]) -> Dict[str, float]:
    """*bind_trans()* apply the transfer binding rule `sigma_trans = MAX(beta_src, beta_cl, psi_dist)`.

    Equation 8.24: the transfer dimensionless time is set by whichever of the three independent bottlenecks binds. The availability ratio `A_net = R_eff / R_prov` is reported alongside. The `\\sigma_{trans}` derived directly from `t_trans` (Equation 8.23 Pi_1) is kept as `sigma_trans_pred` for cross-checking.

    Args:
        values (Dict[str, float]): the transfer coefficient setpoints keyed by symbol (`\\beta_{src}`, `\\beta_{cl}`, `\\psi_{dist}`, `A_{net}`, `\\sigma_{trans}`).

    Returns:
        Dict[str, float]: `{sigma_trans, sigma_trans_pred, beta_src, beta_cl, psi_dist, a_net, binding}` where `binding` names the dominant bottleneck.
    """
    _bsrc = float(values.get("\\beta_{src}", float("nan")))
    _bcl = float(values.get("\\beta_{cl}", float("nan")))
    _pdist = float(values.get("\\psi_{dist}", float("nan")))
    _cands = {"beta_src": _bsrc, "beta_cl": _bcl, "psi_dist": _pdist}
    _binding = max(_cands, key=lambda _k: _cands[_k])
    return {
        "sigma_trans": float(_cands[_binding]),
        "sigma_trans_pred": float(values.get("\\sigma_{trans}", float("nan"))),
        "beta_src": _bsrc,
        "beta_cl": _bcl,
        "psi_dist": _pdist,
        "a_net": float(values.get("A_{net}", float("nan"))),
        "binding": _binding,
    }


def arch_node_conditions(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """*arch_node_conditions()* DASA per-station pass-condition evidence for a queueing perspective.

    Reports the section 8.4.3.4 Environmental-Properties safe-operating bounds (`theta_j < 0.3`, `sigma_j < 0.3`, `rho_j <= 0.65`, `phi_j <= 1`) per station and the binding (worst) station for each. This is DASA evidence carried alongside the verdict; the R1 / R2 verdict itself stays with `src.analytic.check_reqs` (cross-method congruence), per the data-vs-verdict split.

    Args:
        rows (List[Dict[str, Any]]): per-station DC dicts with keys `key`, `theta`, `sigma`, `eta`, `phi`, `rho`.

    Returns:
        Dict[str, Any]: `{bounds, binding, all_within}`; `bounds` lists per-station bound checks, `binding` names the worst station per coefficient.
    """
    _bounds = {
        "theta_max": _THETA_MAX,
        "sigma_max": _SIGMA_MAX,
        "rho_max": _RHO_MAX,
        "phi_max": _PHI_MAX,
    }
    _within = True
    _worst: Dict[str, Dict[str, Any]] = {}
    for _metric, _cap in (("theta", _THETA_MAX), ("sigma", _SIGMA_MAX),
                          ("rho", _RHO_MAX), ("phi", _PHI_MAX)):
        # skip stations whose metric is absent / NaN (Deployment carries phi only at the system level)
        _best_node: Optional[str] = None
        _best_val = float("-inf")
        for _r in rows:
            _val = float(_r.get(_metric, float("nan")))
            if _val != _val:
                continue
            if _val > _best_val:
                _best_val = _val
                _best_node = str(_r["key"])
        if _best_node is not None:
            _ok = _best_val <= _cap
            if not _ok:
                _within = False
            _worst[_metric] = {"node": _best_node, "value": _best_val,
                               "cap": _cap, "within": _ok}
    return {"bounds": _bounds, "binding": _worst, "all_within": _within}
