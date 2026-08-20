# -*- coding: utf-8 -*-
"""
Package src.line
================

LINE-engine resources the project methods consume. Exposes the LINE solver
(`jline`) across all four capability quadrants so the existing methods can
consume any of them; this is a resource layer, not a separate method.

    | model    | analytic                         | stochastic                |
    | -------- | -------------------------------- | ------------------------- |
    | flat QN  | solve_nodes(cfg, solver=mva/...) | solve_nodes(cfg, jmt/ssa) |
    | layered  | solve_lqn(spec, solver=ln/lqns)  | solve_lqn(spec, lqsim)    |

Flat resources (ordinary queueing networks, `adapter`):
    - `solve_nodes(cfg, *, solver, **kw)` LINE solve -> project per-node DataFrame
      (same schema as `src.analytic.solve_network`); the drop-in the analytic /
      stochastic / dimensional methods consume via the `engine="line"` switch.
    - `build_line_net(cfg, *, name)` json/NetCfg -> LINE open M/M/c/K Network.
    - `table_to_nodes_df(table, cfg)` LINE result table -> project per-node DataFrame.

Layered resources (LQN, `layered`):
    - `solve_lqn(spec, *, solver, **kw)` build + solve an LQN -> per-element DataFrame.
    - `build_lqn(spec)` LqnSpec -> LINE `LayeredNetwork`.
    - spec dataclasses `LqnSpec`, `HostSpec`, `TaskSpec`, `EntrySpec`, `CallSpec`.
"""
from src.line.adapter import build_line_net, solve_nodes, table_to_nodes_df
from src.line.layered import (CallSpec, EntrySpec, HostSpec, LqnSpec, TaskSpec,
                             build_lqn, solve_lqn)

__all__ = [
    "CallSpec",
    "EntrySpec",
    "HostSpec",
    "LqnSpec",
    "TaskSpec",
    "build_line_net",
    "build_lqn",
    "solve_lqn",
    "solve_nodes",
    "table_to_nodes_df",
]
