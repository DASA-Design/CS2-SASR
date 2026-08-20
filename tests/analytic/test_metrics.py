# -*- coding: utf-8 -*-
"""
Module test_metrics.py
======================

Sanity checks for the network-wide aggregator and the CS-2 R1 / R2 verdict logic in `src.analytic.metrics`.

    - **TestAggregateNetwork** aggregation math on small, hand-computable per-node frames: per-visit weighted means, the flow-based end-to-end availability via the FAIL sink, the FAIL-sink exclusion from the real-network aggregates, and the legacy (exposure) path kept for not-yet-propagated callers.
    - **TestVart** the relative response-time change `v(art)` math: baseline reference, non-zero change, and the deferred (no positive baseline) case.
    - **TestCheckRequirements** the CS-2 perspective verdict: R1 (Availability) + R2 (Performance v_art) + the operating utilisation ceiling as the adaptation trigger, across components / deployment / network.
    - **TestThresholdsFromReference** verdict's threshold / operator / units come from the perspective-nested `data/reference/baseline.json` (single source of truth).
"""
# data types
from typing import Any, Dict, List

# scientific stack
import numpy as np
import pandas as pd

# testing framework
import pytest

# modules under test
from src.analytic.metrics import (aggregate_net,
                                  check_reqs,
                                  v_art)
from src.io import load_reference

_FAIL = "FAIL_{1}"


def _make_nodes(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    """*_make_nodes()* per-node DataFrame from a list of dicts; sensible defaults fill any column the caller omits.

    Args:
        rows (List[Dict[str, Any]]): per-node column overrides (include `key` to mark the FAIL sink).

    Returns:
        pd.DataFrame: per-node metrics frame ready for aggregation.
    """
    _defaults = {
        "key": "N",
        "lambda": 0.0,
        "mu": 1.0,
        "c": 1,
        "K": None,
        "rho": 0.0,
        "L": 0.0,
        "Lq": 0.0,
        "W": 0.0,
        "Wq": 0.0,
    }
    _filled = [{**_defaults, **_r} for _r in rows]
    return pd.DataFrame(_filled)


def _fail_routing(n: int, from_idx: int, leak: float) -> np.ndarray:
    """*_fail_routing()* an `n`-node routing whose row `from_idx` sends `leak` to the FAIL sink (last index); only used to trigger the flow path and feed the R1 contributions."""
    _R = np.zeros((n, n))
    _R[from_idx, n - 1] = leak
    return _R


class TestAggregateNetwork:
    """**TestAggregateNetwork** verifies that the per-node to network-wide reduction matches hand-computed expectations on small frames."""

    def test_totals_and_max(self) -> None:
        """*test_totals_and_max()* `nodes == 2`, `total_throughput == 40.0`, `avg_rho == 0.5`, `max_rho == 0.8`, `avg_mu == 50.0`, `L_net == 3.0`, `Lq_net == 1.4`."""
        _nodes = _make_nodes([
            {"lambda": 10.0, "mu": 50.0, "rho": 0.2, "L": 1.0, "Lq": 0.4},
            {"lambda": 30.0, "mu": 50.0, "rho": 0.8, "L": 2.0, "Lq": 1.0},
        ])
        _agg = aggregate_net(_nodes).iloc[0]
        assert _agg["nodes"] == 2
        assert _agg["total_throughput"] == pytest.approx(40.0)
        assert _agg["avg_rho"] == pytest.approx(0.5)
        assert _agg["max_rho"] == pytest.approx(0.8)
        assert _agg["avg_mu"] == pytest.approx(50.0)
        assert _agg["L_net"] == pytest.approx(3.0)
        assert _agg["Lq_net"] == pytest.approx(1.4)

    def test_weighted_w_net(self) -> None:
        """*test_weighted_w_net()* per-visit weighted-mean: `W_net == (10*0.1 + 30*0.5) / 40 == 0.4`; `Wq_net == 0.2`."""
        _nodes = _make_nodes([
            {"lambda": 10.0, "W": 0.1, "Wq": 0.05},
            {"lambda": 30.0, "W": 0.5, "Wq": 0.25},
        ])
        _agg = aggregate_net(_nodes).iloc[0]
        assert _agg["W_net"] == pytest.approx(0.40)
        assert _agg["Wq_net"] == pytest.approx(0.20)

    def test_zero_lambda_branch(self) -> None:
        """*test_zero_lambda_branch()* every-zero-lambda short-circuits the weighted-mean formula; no `0 / 0` raised."""
        _nodes = _make_nodes([
            {"lambda": 0.0, "W": 1.0, "Wq": 1.0},
            {"lambda": 0.0, "W": 2.0, "Wq": 2.0},
        ])
        _agg = aggregate_net(_nodes).iloc[0]
        assert _agg["total_throughput"] == pytest.approx(0.0)
        assert _agg["W_net"] == pytest.approx(0.0)
        assert _agg["Wq_net"] == pytest.approx(0.0)

    def test_e2e_columns_nan_without_inputs(self) -> None:
        """*test_e2e_columns_nan_without_inputs()* without `routing` / `eps_vec`, the end-to-end columns are NaN; per-visit columns still populated."""
        _nodes = _make_nodes([{"lambda": 10.0, "W": 0.1, "L": 1.0}])
        _agg = aggregate_net(_nodes).iloc[0]
        assert np.isnan(_agg["eps_e2e"])
        assert np.isnan(_agg["chi_out"])
        assert np.isnan(_agg["W_e2e"])
        assert _agg["W_net"] == pytest.approx(0.1)

    def test_flow_availability_from_fail_sink(self) -> None:
        """*test_flow_availability_from_fail_sink()* with `routing`, `eps_e2e == lambda_FAIL/lam_z`, `chi_out == lam_z - lambda_FAIL`, `W_e2e == L_net/chi_out`; the FAIL sink is excluded from the real-network aggregates."""
        _nodes = _make_nodes([
            {"key": "SVC", "lambda": 100.0, "mu": 100.0, "rho": 0.5, "L": 2.0, "W": 0.02},
            {"key": _FAIL, "lambda": 15.0, "mu": 1e9, "rho": 0.0, "L": 0.0, "W": 0.0},
        ])
        _routing = _fail_routing(2, from_idx=0, leak=0.15)
        _agg = aggregate_net(_nodes, lam_z=100.0, routing=_routing).iloc[0]
        assert _agg["eps_e2e"] == pytest.approx(0.15)
        assert _agg["chi_out"] == pytest.approx(85.0)
        assert _agg["W_e2e"] == pytest.approx(2.0 / 85.0)
        # FAIL sink excluded: only the real service is counted, its mu not the 1e9 sink
        assert _agg["nodes"] == 1
        assert _agg["avg_mu"] == pytest.approx(100.0)
        assert _agg["L_net"] == pytest.approx(2.0)

    def test_legacy_exposure_path(self) -> None:
        """*test_legacy_exposure_path()* with `eps_vec` (no routing), `eps_e2e == 1 - prod((1-eps_j)^V_j)` (kept for not-yet-propagated callers)."""
        _nodes = _make_nodes([
            {"lambda": 50.0, "L": 1.0, "W": 0.02},
            {"lambda": 50.0, "L": 1.0, "W": 0.02},
        ])
        _agg = aggregate_net(_nodes, lam_z=100.0, eps_vec=np.array([0.10, 0.20])).iloc[0]
        _expected = 1.0 - (0.9 ** 0.5) * (0.8 ** 0.5)
        assert _agg["eps_e2e"] == pytest.approx(_expected)


class TestVart:
    """**TestVart** the relative response-time change `v(art) = |t_scn - t_base| / t_base` math (Cabrera latency-variation term)."""

    def test_baseline_is_zero(self) -> None:
        """*test_baseline_is_zero()* the baseline scenario (`t_scn == t_base`) yields exactly 0."""
        assert v_art(20.0, 20.0) == pytest.approx(0.0)

    def test_relative_change(self) -> None:
        """*test_relative_change()* a 25 -> 30 ms shift is a 0.20 relative change; sign is dropped (absolute)."""
        assert v_art(30.0, 25.0) == pytest.approx(0.20)
        assert v_art(20.0, 25.0) == pytest.approx(0.20)

    def test_no_baseline_defers(self) -> None:
        """*test_no_baseline_defers()* a non-positive baseline returns None (deferred, nothing to normalise against)."""
        assert v_art(30.0, 0.0) is None


class TestCheckRequirements:
    """**TestCheckRequirements** the CS-2 perspective verdict: detection rides on the Availability axis only (network A_net / queueing rho ceiling), returned as DETECT / NO-DETECT; Performance (v_art) is reported evidence that never DETECTs."""

    def test_unknown_perspective_raises(self) -> None:
        """*test_unknown_perspective_raises()* an unrecognised perspective raises ValueError before any reference read."""
        with pytest.raises(ValueError, match="unknown perspective"):
            check_reqs("bogus", "baseline", {})

    def test_components_in_regime_no_adapt(self) -> None:
        """*test_components_in_regime_no_adapt()* binding rho 0.30 (<= 0.65) + v_art 0.10 (<= 0.2) -> R2 pass, operating pass, no adaptation; R1 deferred (no rsr) is None, not a failure."""
        _metrics = {"binding_station": "CMW", "binding_rho": 0.30, "v_art": 0.10}
        _req = check_reqs("components", "baseline", _metrics)
        assert _req["R1"]["pass"] is None
        assert _req["R2"]["pass"] is True
        assert _req["operating"]["pass"] is True
        assert _req["adapt_needed"] is False

    def test_components_perf_never_detects(self) -> None:
        """*test_components_perf_never_detects()* a v_art 0.50 (> 0.2) with rho 0.30 (within): Performance is evidence only, so performance.detect is False, R2 pass is False, but no detection and no adaptation."""
        _metrics = {"binding_station": "CMW", "binding_rho": 0.30, "v_art": 0.50}
        _req = check_reqs("components", "E1", _metrics)
        assert _req["R2"]["pass"] is False
        assert _req["performance"]["detect"] is False
        assert _req["detected"] is False
        assert _req["adapt_needed"] is False

    def test_operating_breach_triggers_adapt(self) -> None:
        """*test_operating_breach_triggers_adapt()* binding rho 0.78 (> 0.65) breaches the utilisation ceiling, forcing adaptation even when R2 passes."""
        _metrics = {"binding_station": "CMW", "binding_rho": 0.78, "v_art": 0.05}
        _req = check_reqs("components", "E1", _metrics)
        assert _req["operating"]["pass"] is False
        assert _req["detected"] is True
        assert _req["detection_axis"] == "rho_binding"
        assert _req["adapt_needed"] is True

    def test_deployment_proc_cpu_ceiling(self) -> None:
        """*test_deployment_proc_cpu_ceiling()* deployment adds the shared Proc-CPU aggregate: rho_proc 0.60 (> 0.57) breaches even with the binding station in band."""
        _metrics = {"binding_station": "MDB_w", "binding_rho": 0.10,
                    "rho_proc": 0.60, "v_art": 0.05}
        _req = check_reqs("deployment", "baseline", _metrics)
        assert _req["operating"]["rho_proc"] == pytest.approx(0.60)
        assert _req["operating"]["pass"] is False
        assert _req["detection_axis"] == "rho_proc"
        assert _req["adapt_needed"] is True

    def test_network_r1_from_a_net(self) -> None:
        """*test_network_r1_from_a_net()* the network R1 reads A_net%: 35 (< 60) fails; there is no operating block (its trigger is the availability R1)."""
        _metrics = {"A_net_pct": 35.0, "v_art": 0.05}
        _req = check_reqs("network", "E3", _metrics)
        assert _req["R1"]["pass"] is False
        assert _req["operating"] is None
        assert _req["availability"]["detect"] is True
        assert _req["detection_axis"] == "A_net"
        assert _req["adapt_needed"] is True

    def test_verdict_schema(self) -> None:
        """*test_verdict_schema()* every R1 / R2 verdict's keys are exactly `{metric, value, threshold, operator, units, pass, contributions, notes}`."""
        _metrics = {"binding_station": "CMW", "binding_rho": 0.30, "v_art": 0.10}
        _req = check_reqs("components", "baseline", _metrics)
        _expected_keys = {"metric", "value", "threshold", "operator",
                          "units", "pass", "contributions", "notes"}
        for _k in ("R1", "R2"):
            assert set(_req[_k].keys()) == _expected_keys


class TestThresholdsFromReference:
    """**TestThresholdsFromReference** the R1 / R2 thresholds and metadata in every verdict come from the perspective-nested `data/reference/baseline.json` (single source of truth)."""

    def _verdict(self) -> Dict[str, Dict[str, Any]]:
        """*_verdict()* a components / baseline verdict on an in-regime metrics dict."""
        _metrics = {"binding_station": "CMW", "binding_rho": 0.30, "v_art": 0.10}
        return check_reqs("components", "baseline", _metrics)

    def test_r2_threshold_matches_reference_json(self) -> None:
        """*test_r2_threshold_matches_reference_json()* R2 threshold / operator / units / notes match the nested reference JSON verbatim."""
        _spec = load_reference("baseline")["requirements"]["components"]["baseline"]
        _req = self._verdict()
        assert _req["R2"]["threshold"] == pytest.approx(_spec["R2"]["threshold"])
        assert _req["R2"]["operator"] == _spec["R2"]["operator"]
        assert _req["R2"]["units"] == _spec["R2"]["units"]
        assert _req["R2"]["notes"] == _spec["R2"]["notes"]

    def test_operating_ceilings_from_reference(self) -> None:
        """*test_operating_ceilings_from_reference()* the operating block carries the reference `rho_eqs` ceiling verbatim."""
        _operating = load_reference("baseline")["operating"]
        _req = self._verdict()
        assert _req["operating"]["rho_eqs"] == pytest.approx(_operating["rho_eqs"])

    def test_reference_nested_r1_r2(self) -> None:
        """*test_reference_nested_r1_r2()* each perspective/scenario reference cell exposes exactly `{R1, R2}`; the verdict returns those plus `operating`, the DETECT / NO-DETECT `availability` + `performance` blocks, `detected`, `detection_axis`, and `adapt_needed`."""
        _spec = load_reference("baseline")["requirements"]["components"]["baseline"]
        assert set(_spec.keys()) == {"R1", "R2"}
        _expected = {"R1", "R2", "operating", "availability", "performance",
                     "detected", "detection_axis", "adapt_needed"}
        assert set(self._verdict().keys()) == _expected
