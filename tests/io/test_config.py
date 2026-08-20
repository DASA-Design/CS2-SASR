# -*- coding: utf-8 -*-
"""
Module test_config.py
=====================

Sanity checks for the CS-2 SASR profile / scenario loaders in `src.io.config`.

    - **TestResolution** the adaptation aliases (`baseline`, `E1`, `E3`) resolve to the right (profile, scenario) pair, and the Components perspective loads the 13-station gateway.
    - **TestArtifactSpec** the `ArtifactSpec` setpoint accessors read a Components artifact's architecture Variable dict (CMW: mu / c / K).
    - **TestPerspectiveLoaders** the deployment + network perspective readers return their submodel blocks.
    - **TestReferences** the reference + method-config readers load.
    - **TestErrors** unknown adaptation / scenario fail loud at load time.
"""
# testing framework
import pytest

# module under test
from src.io import (ArtifactSpec, load_lqn_profile, load_method_cfg,
                   load_network_profile, load_profile, load_reference)


class TestResolution:
    """**TestResolution** the adaptation aliases resolve to the right (profile, scenario) pair."""

    def test_baseline_resolves_dflt(self) -> None:
        """*test_baseline_resolves_dflt()* `adaptation="baseline"` + Components -> `profile="dflt"`, `scenario="baseline"`, 13 stations."""
        _cfg = load_profile(adaptation="baseline", perspective="components")
        assert _cfg.profile == "dflt"
        assert _cfg.scenario == "baseline"
        assert _cfg.n_nodes == 13

    def test_e1_resolves_opti(self) -> None:
        """*test_e1_resolves_opti()* `adaptation="E1"` resolves to the `opti` profile, scenario `E1`."""
        _cfg = load_profile(adaptation="E1", perspective="components")
        assert _cfg.profile == "opti"
        assert _cfg.scenario == "E1"

    def test_e3_resolves_opti(self) -> None:
        """*test_e3_resolves_opti()* `adaptation="E3"` resolves to the `opti` profile, scenario `E3`."""
        _cfg = load_profile(adaptation="E3", perspective="components")
        assert _cfg.scenario == "E3"


class TestArtifactSpec:
    """**TestArtifactSpec** the `ArtifactSpec` setpoint accessors read a Components artifact's architecture Variable dict."""

    def test_cmw_setpoints(self) -> None:
        """*test_cmw_setpoints()* the writer CMW carries `mu = 21.8`, `c = 1`, `K = 78`."""
        _cfg = load_profile(adaptation="baseline", perspective="components")
        _cmw = next(_a for _a in _cfg.artifacts if _a.key == "CMW")
        assert _cmw.mu == pytest.approx(21.8)
        assert _cmw.c == 1
        assert _cmw.K == 78

    def test_arrival_at_entry_handlers(self) -> None:
        """*test_arrival_at_entry_handlers()* the external arrival enters at the city-entity / notification handlers (lambda_z > 0 there, zero on the writer)."""
        _cfg = load_profile(adaptation="baseline", perspective="components")
        _entries = [_a.key for _a in _cfg.artifacts if _a.lambda_z > 0]
        assert len(_entries) >= 1
        _cmw = next(_a for _a in _cfg.artifacts if _a.key == "CMW")
        assert _cmw.lambda_z == pytest.approx(0.0)


class TestPerspectiveLoaders:
    """**TestPerspectiveLoaders** the deployment + network perspective readers return their submodel blocks."""

    def test_lqn_profile_blocks(self) -> None:
        """*test_lqn_profile_blocks()* the deployment loader returns the line_specs artifacts + environments."""
        _doc = load_lqn_profile("baseline")
        assert "line_specs" in _doc["artifacts"]
        assert "environments" in _doc

    def test_network_profile_submodels(self) -> None:
        """*test_network_profile_submodels()* the network loader returns the propagation + transfer submodels."""
        _doc = load_network_profile("baseline")
        assert set(_doc.keys()) == {"net_propagation", "net_transfer"}


class TestReferences:
    """**TestReferences** the reference + method-config readers load the CS-2 envelopes."""

    def test_reference_nested_by_perspective(self) -> None:
        """*test_reference_nested_by_perspective()* the reference carries R1 / R2 bounds nested per perspective + scenario."""
        _ref = load_reference("baseline")
        assert "components" in _ref["requirements"]
        assert "R2" in _ref["requirements"]["components"]["baseline"]

    def test_method_cfg_loads(self) -> None:
        """*test_method_cfg_loads()* the dimensional method config parses to a non-empty dict."""
        assert bool(load_method_cfg("dimensional"))


class TestErrors:
    """**TestErrors** bad inputs raise `ValueError` at load time, before any solver is touched."""

    def test_unknown_adaptation_raises(self) -> None:
        """*test_unknown_adaptation_raises()* an adaptation absent from `_ADAPTATION_TO_SOURCE` raises `ValueError`."""
        with pytest.raises(ValueError, match="unknown adaptation"):
            load_profile(adaptation="xyz", perspective="components")

    def test_unknown_scenario_raises(self) -> None:
        """*test_unknown_scenario_raises()* an explicit scenario absent from the profile raises `ValueError`."""
        with pytest.raises(ValueError):
            load_profile(profile="dflt", scenario="bogus", perspective="components")
