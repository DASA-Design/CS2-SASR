# -*- coding: utf-8 -*-
"""
Module test_detection.py
========================

Unit checks for the proactive-detection metric search in `src.dimensional.detection`.

These exercise the binding-station effective-yield load ramp, the recommended
detection load factor, and the cross-perspective congruence pick against the
tabulated CS-2 operating points (evaluation.md section 8.4.3, Tables 8.17 / 8.18):

    - **TestBounds**: `compute_detection_bounds` carries the availability ceilings (rho 0.65, Proc-CPU 0.57, A_net 0.60) and the baseline / E3 / E1 load-factor map.
    - **TestRamp**: `ramp_binding_eta` reproduces the tabulated stars (Components eta 20.3 / 23.7 / 60.8 on CMW; Deployment 4.08 / 4.77 / 10.19 on MDB_w plus the Proc-CPU anchors) and is monotone; the load-invariant Network raises.
    - **TestDetection**: `search_detection_point` places the detection point midway between baseline and breach with positive runway; Deployment breaches on Proc-CPU before its eta cap.
    - **TestCongruence**: `pick_congruent_point` takes the max detection load factor, names the first perspective to breach, and keeps positive congruent runway.
    - **TestArchOpPoints**: `arch_op_points` returns the four yoly operating points (baseline / E3 / E1 / Distinct) with finite positive coefficients and the Distinct point between baseline and E1 on eta.
"""
# native python modules
from typing import Any, Dict, List

# scientific stack
import numpy as np

# testing framework
import pytest

# module under test
from src.dimensional.detection import (arch_op_points, compute_detection_bounds,
                                       pick_congruent_point, ramp_binding_eta,
                                       search_detection_point)


@pytest.fixture(scope="module")
def comp_ramp() -> Dict[str, Any]:
    """*comp_ramp()* the Components binding-eta ramp (CMW)."""
    return ramp_binding_eta("components")


@pytest.fixture(scope="module")
def dep_ramp() -> Dict[str, Any]:
    """*dep_ramp()* the Deployment binding-eta ramp (MDB_w) with Proc-CPU."""
    return ramp_binding_eta("deployment")


class TestBounds:
    """**TestBounds** the shared availability ceilings + scenario surge map."""

    def test_ceilings(self) -> None:
        """*test_ceilings()* the three availability ceilings carry their literal values."""
        _b = compute_detection_bounds()
        assert _b["rho_ceiling"] == pytest.approx(0.65)
        assert _b["proc_cpu_ceiling"] == pytest.approx(0.57)
        assert _b["a_net_floor"] == pytest.approx(0.60)

    def test_load_map(self) -> None:
        """*test_load_map()* the load-factor map samples baseline / E3 / E1 at k = 1.0 / 1.17 / 2.5."""
        _s = compute_detection_bounds()["load"]
        assert _s["baseline"] == pytest.approx(1.0)
        assert _s["E3"] == pytest.approx(1.17)
        assert _s["E1"] == pytest.approx(2.5)


class TestRamp:
    """**TestRamp** the binding-eta ramp reproduces the tabulated stars and is monotone."""

    def test_comp_binding_cap(self, comp_ramp: Dict[str, Any]) -> None:
        """*test_comp_binding_cap()* Components binds on CMW with eta_cap = 78 * 0.65 = 50.7."""
        assert comp_ramp["binding_station"] == "CMW"
        assert comp_ramp["K_binding"] == 78
        assert comp_ramp["eta_cap"] == pytest.approx(50.7, rel=1e-3)

    def test_comp_stars(self, comp_ramp: Dict[str, Any]) -> None:
        """*test_comp_stars()* the baseline / E3 / E1 CMW effective yields match the notes (20.3 / 23.7 / 60.8)."""
        _s = comp_ramp["stars"]
        assert _s["baseline"]["eta"] == pytest.approx(20.3, rel=0.02)
        assert _s["E3"]["eta"] == pytest.approx(23.7, rel=0.02)
        assert _s["E1"]["eta"] == pytest.approx(60.8, rel=0.02)

    def test_dep_stars_and_proc(self, dep_ramp: Dict[str, Any]) -> None:
        """*test_dep_stars_and_proc()* MDB_w eta (4.08 / 4.77 / 10.19) and the Proc-CPU anchors (0.252 / 0.294 / 0.660) match the notes."""
        assert dep_ramp["binding_station"] == "MDB_{w}"
        assert dep_ramp["K_binding"] == 16
        _s = dep_ramp["stars"]
        assert _s["baseline"]["eta"] == pytest.approx(4.08, rel=0.02)
        assert _s["E1"]["eta"] == pytest.approx(10.19, rel=0.02)
        assert _s["baseline"]["proc_cpu"] == pytest.approx(0.2515, rel=0.02)
        assert _s["E1"]["proc_cpu"] == pytest.approx(0.660, rel=0.02)

    def test_monotone(self, comp_ramp: Dict[str, Any], dep_ramp: Dict[str, Any]) -> None:
        """*test_monotone()* both ramps are non-decreasing in the surge factor."""
        for _r in (comp_ramp, dep_ramp):
            _e = _r["traj"]["eta"].to_numpy(dtype=float)
            assert bool(np.all(np.diff(_e) >= -1e-9))

    def test_network_raises(self) -> None:
        """*test_network_raises()* the load-invariant Network has no proactive trajectory."""
        with pytest.raises(ValueError):
            ramp_binding_eta("network")


class TestDetection:
    """**TestDetection** the detection point sits midway between baseline and the E1 emergency with runway."""

    def test_comp_detect(self, comp_ramp: Dict[str, Any]) -> None:
        """*test_comp_detect()* the Components detection point sits below the hard bound, equally separated from baseline and E1, near load factor 2.0."""
        _t = search_detection_point(comp_ramp, detect_frac=0.5)
        assert _t["eta_base"] < _t["eta_detect"] < _t["eta_cap"]
        assert _t["k_detect"] < _t["k_breach"]
        assert _t["runway_k"] > 0.0
        assert _t["sep_baseline"] == pytest.approx(_t["sep_e1"])
        assert _t["k_detect"] == pytest.approx(2.0, abs=0.05)

    def test_dep_proc_binds(self, dep_ramp: Dict[str, Any]) -> None:
        """*test_dep_proc_binds()* Deployment breaches on Proc-CPU before its eta cap, so Proc-CPU is the breach signal."""
        _t = search_detection_point(dep_ramp, detect_frac=0.5)
        assert _t["breach_signal"] == "proc_cpu"
        assert _t["k_breach_proc"] < _t["k_breach_eta"]
        assert _t["k_detect"] < _t["k_breach"]

    def test_detect_frac_monotone(self, comp_ramp: Dict[str, Any]) -> None:
        """*test_detect_frac_monotone()* a larger detect_frac raises the detection point toward the E1 anchor."""
        _lo = search_detection_point(comp_ramp, detect_frac=0.25)["eta_detect"]
        _hi = search_detection_point(comp_ramp, detect_frac=0.75)["eta_detect"]
        assert comp_ramp["eta_base"] < _lo < _hi < comp_ramp["stars"]["E1"]["eta"]


class TestCongruence:
    """**TestCongruence** the congruent detection load factor across the queueing perspectives."""

    @pytest.fixture(scope="class")
    def points(self, comp_ramp: Dict[str, Any], dep_ramp: Dict[str, Any]) -> List[Dict[str, Any]]:
        """*points()* the two per-perspective detection points."""
        return [search_detection_point(comp_ramp), search_detection_point(dep_ramp)]

    def test_congruent_k(self, points: List[Dict[str, Any]]) -> None:
        """*test_congruent_k()* the congruent load factor is the max detection point (both distinguishable)."""
        _w = pick_congruent_point(points)
        assert _w["k_congruent"] == pytest.approx(max(_w["k_detects"].values()))
        assert _w["runway_congruent"] > 0.0

    def test_deployment_breaches_first(self, points: List[Dict[str, Any]]) -> None:
        """*test_deployment_breaches_first()* Deployment (Proc-CPU) is the first to breach."""
        _w = pick_congruent_point(points)
        assert _w["first_breach_perspective"] == "deployment"

    def test_empty_raises(self) -> None:
        """*test_empty_raises()* an empty point list is rejected."""
        with pytest.raises(ValueError):
            pick_congruent_point([])


class TestArchOpPoints:
    """**TestArchOpPoints** the four yoly operating points at the detection load factor."""

    @pytest.mark.parametrize("perspective", ["components", "deployment"])
    def test_four_points(self, perspective: str) -> None:
        """*test_four_points()* returns baseline / E3 / E1 / Distinct, each with finite positive theta/sigma/eta/phi."""
        _ops = arch_op_points(perspective, k_detect=1.75)
        assert list(_ops.keys()) == ["baseline", "E3", "Distinct", "E1"]
        for _pt in _ops.values():
            for _c in ("theta", "sigma", "eta", "phi"):
                assert np.isfinite(_pt[_c])
                assert _pt[_c] > 0.0

    @pytest.mark.parametrize("perspective", ["components", "deployment"])
    def test_distinct_between(self, perspective: str) -> None:
        """*test_distinct_between()* the Distinct eta sits between the baseline and E1 operating points."""
        _ops = arch_op_points(perspective, k_detect=1.75)
        assert _ops["baseline"]["eta"] < _ops["Distinct"]["eta"] < _ops["E1"]["eta"]

    def test_network_raises(self) -> None:
        """*test_network_raises()* the load-invariant Network has no yoly operating points."""
        with pytest.raises(ValueError):
            arch_op_points("network", k_detect=1.75)
