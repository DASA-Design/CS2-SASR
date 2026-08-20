# -*- coding: utf-8 -*-
"""
Module test_confidence.py
=========================

Checks for the replication-based confidence-interval analysis in `src.stochastic.confidence`.

    - **TestBandMath**: the band aggregation (mean + sample std across reps) and the CI rows (half-width `z*sigma/sqrt(R)`, bounds, analytic-inside flag) are correct on synthetic frames.
    - **TestRunConfidence**: `run_confidence` runs all three perspectives end-to-end (a tiny `method_cfg` keeps it fast), produces JSON-serialisable per-node tables, and round-trips through `band_frame` / `reference_frame` for `plot_node_ci`.
"""
# data types
from typing import Any, Dict

# testing framework
import pytest

# scientific stack
import pandas as pd

# module under test
from src.stochastic.confidence import (_aggregate_band, _ci_rows, band_frame,
                                       reference_frame, run_confidence)

# tiny override: 2 reps + a small fast walk keep the integration test quick. JMT keeps
# samples=10000 (its precision analyzer rejects a smaller budget under the conf_int / max_rel_err stop).
_QUICK_CFG = {
    "method": "stochastic",
    "seed": 42,
    "jmt": {"samples": 10000, "conf_int": 0.95, "max_rel_err": 0.05},
    "lqsim": {"samples": 2000},
    "network_walk": {"steps": 10, "n_total": 60, "max_hops": 5},
    "confidence": {"replications": 2, "confidence_level": 0.95},
}


class TestBandMath:
    """The band aggregation + CI-row math."""

    def test_aggregate_band(self) -> None:
        """*test_aggregate_band()* mean + sample std (ddof=1) per key across rep frames."""
        _f1 = pd.DataFrame({"key": ["A", "B"], "rho": [0.2, 0.4]})
        _f2 = pd.DataFrame({"key": ["A", "B"], "rho": [0.4, 0.8]})
        _band = _aggregate_band([_f1, _f2], "key", ["rho"])
        assert _band.loc[0, "rho"] == pytest.approx(0.3)
        assert _band.loc[1, "rho"] == pytest.approx(0.6)
        # sample std of {0.2, 0.4} with ddof=1 is 0.1414...
        assert _band.loc[0, "rho_std"] == pytest.approx(0.1414, abs=1e-3)

    def test_ci_rows_inside_and_outside(self) -> None:
        """*test_ci_rows_inside_and_outside()* the half-width is z*sigma/sqrt(R); the inside flag tracks whether the reference falls in the band."""
        _band = pd.DataFrame({"key": ["A"], "rho": [0.30], "rho_std": [0.10]})
        _ref_in = pd.DataFrame({"key": ["A"], "rho": [0.32]})
        _rows = _ci_rows(_band, _ref_in, ["rho"], reps=4, z=1.96)
        _r = _rows[0]
        assert _r["rho_ci_half"] == pytest.approx(1.96 * 0.10 / 2.0)  # sqrt(4)=2
        assert _r["rho_lo"] == pytest.approx(0.30 - 0.098)
        assert _r["rho_inside"] is True
        _ref_out = pd.DataFrame({"key": ["A"], "rho": [0.9]})
        assert _ci_rows(_band, _ref_out, ["rho"], reps=4, z=1.96)[0]["rho_inside"] is False

    def test_ci_rows_no_reference(self) -> None:
        """*test_ci_rows_no_reference()* a metric with no reference (e.g. network N_h) reports ref/inside as None."""
        _band = pd.DataFrame({"key": ["s50_50"], "n_h": [3.5], "n_h_std": [0.2]})
        _rows = _ci_rows(_band, None, ["n_h"], reps=10, z=1.96)
        assert _rows[0]["n_h_ref"] is None
        assert _rows[0]["n_h_inside"] is None


class TestRunConfidence:
    """The end-to-end confidence run (tiny config for speed)."""

    @pytest.fixture(scope="class")
    def _result(self) -> Dict[str, Any]:
        """*_result()* one `run_confidence("baseline")` with `_QUICK_CFG`, shared across the class."""
        return run_confidence("baseline", method_cfg=_QUICK_CFG, wrt=False)

    def test_three_perspectives(self, _result: Dict[str, Any]) -> None:
        """*test_three_perspectives()* the run covers components / deployment / network with the expected metrics."""
        _p = _result["perspectives"]
        assert set(_p.keys()) == {"components", "deployment", "network"}
        assert _p["components"]["metrics"] == ["rho", "L", "W"]
        assert _p["deployment"]["metrics"] == ["rho", "L", "W"]
        assert _p["network"]["metrics"] == ["n_h", "frac_wired"]

    def test_node_counts(self, _result: Dict[str, Any]) -> None:
        """*test_node_counts()* 13 components stations, 4 real deployment tasks, 5 network compositions."""
        _p = _result["perspectives"]
        assert len(_p["components"]["table"]) == 13
        assert len(_p["deployment"]["table"]) == 4
        assert len(_p["network"]["table"]) == 5

    def test_table_json_serialisable(self, _result: Dict[str, Any]) -> None:
        """*test_table_json_serialisable()* every CI row is plain JSON types (the on-disk table must serialise)."""
        import json
        for _persp in _result["perspectives"].values():
            json.dumps(_persp["table"])

    def test_components_analytic_inside(self, _result: Dict[str, Any]) -> None:
        """*test_components_analytic_inside()* the components analytic mva rho falls inside the jmt CI for at least the lightly-loaded majority of stations (same model, calibrated)."""
        _rows = _result["perspectives"]["components"]["table"]
        _inside = [_r for _r in _rows if _r["rho_inside"]]
        assert len(_inside) >= 7

    def test_band_frame_roundtrip(self, _result: Dict[str, Any]) -> None:
        """*test_band_frame_roundtrip()* the saved-doc helpers rebuild the `plot_node_ci` frame (key + metric + metric_std)."""
        _doc = {
            "metrics": ["rho", "L", "W"],
            "nodes": [_r for _r in _result["perspectives"]["components"]["table"]],
        }
        _bf = band_frame(_doc)
        assert {"key", "rho", "rho_std"} <= set(_bf.columns)
        _rf = reference_frame(_doc)
        assert "rho" in _rf.columns
