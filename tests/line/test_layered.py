# -*- coding: utf-8 -*-
"""
Module test_layered.py
======================

Checks for the layered (LQN) resource layer in `src.line.layered`.

    - **TestBuildLqn** the spec -> LayeredNetwork builder returns a solvable model.
    - **TestSolveLqnNative** the native LN (analytic, MVA per layer) path reproduces the manual's two-tier ClientDB numbers.
    - **TestSolveLqnExternal** the external lqns / lqsim paths agree with LN when the binaries are installed (skipped otherwise).

Uses the manual tutorial-10 ClientDB model, whose LN-MVA solution is known
(DBProcessor Util ~ 0.998, ClientEntry RespT ~ 15.04). Skipped when `line_solver`
is not importable.
"""
# testing framework
import pytest

pytest.importorskip("line_solver")

# modules under test
from src.line import (CallSpec, EntrySpec, HostSpec, LqnSpec, TaskSpec,
                     build_lqn, solve_lqn)

# manual tutorial 10: two-tier client-DB LQN
_SPEC = LqnSpec(
    name="ClientDB",
    hosts=(
        HostSpec("ClientProcessor", 1, "PS"),
        HostSpec("DBProcessor", 1, "PS"),
    ),
    tasks=(
        TaskSpec("ClientTask", "ClientProcessor", 10, "REF", think=5.0),
        TaskSpec("DBTask", "DBProcessor", float("inf"), "INF"),
    ),
    entries=(
        EntrySpec("ClientEntry", "ClientTask", 1.0, (CallSpec("DBEntry", 2.5, "sync"),)),
        EntrySpec("DBEntry", "DBTask", 0.8),
    ),
)


def _cell(df, node: str, col: str) -> float:
    """*_cell()* the value of `col` for element `node` in an LQN result frame."""
    return float(df[df["Node"] == node][col].iloc[0])


class TestBuildLqn:
    """Build the LayeredNetwork from a spec."""

    def test_builds_model(self) -> None:
        """*test_builds_model()* build_lqn returns a non-None LayeredNetwork."""
        assert build_lqn(_SPEC) is not None


class TestSolveLqnNative:
    """Native LN (analytic) path, the dependency-free default."""

    def test_ln_reproduces_clientdb(self) -> None:
        """*test_ln_reproduces_clientdb()* LN-MVA gives the manual's DBProcessor Util ~0.998 and ClientEntry RespT ~15.04."""
        _df = solve_lqn(_SPEC, solver="ln")
        assert _cell(_df, "DBProcessor", "Util") == pytest.approx(0.9982, abs=5e-3)
        assert _cell(_df, "ClientEntry", "RespT") == pytest.approx(15.035, abs=0.2)

    def test_unknown_solver_raises(self) -> None:
        """*test_unknown_solver_raises()* an unrecognised layered solver raises ValueError."""
        with pytest.raises(ValueError):
            solve_lqn(_SPEC, solver="nope")


class TestSolveLqnExternal:
    """External lqns / lqsim paths, skipped when the binaries are absent."""

    def test_lqns_agrees_with_ln(self) -> None:
        """*test_lqns_agrees_with_ln()* lqns analytic agrees with LN on DBProcessor utilisation."""
        try:
            _df = solve_lqn(_SPEC, solver="lqns")
        except FileNotFoundError:
            pytest.skip("lqns not installed / not on PATH")
        assert _cell(_df, "DBProcessor", "Util") == pytest.approx(0.998, abs=0.02)

    def test_lqsim_agrees_with_ln(self) -> None:
        """*test_lqsim_agrees_with_ln()* lqsim simulation agrees with LN on DBProcessor utilisation."""
        try:
            _df = solve_lqn(_SPEC, solver="lqsim", samples=20000)
        except FileNotFoundError:
            pytest.skip("lqsim not installed / not on PATH")
        assert _cell(_df, "DBProcessor", "Util") == pytest.approx(0.998, abs=0.05)
