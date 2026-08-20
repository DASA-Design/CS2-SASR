# -*- coding: utf-8 -*-
"""CS-2 SASR per-perspective solvers (components / deployment / network).

Each module exposes `run(scn, ...)` solving one architectural perspective via LINE
(plus the network P2P model); the method runners in `src.methods` fan out across all
three and compose the platform result. The shared `readout` module holds the network
aggregate + utilisation evidence (data); the R1 / R2 adaptation verdict lives in
`src.analytic.check_reqs` (the evaluation layer).
"""

from src.perspectives.readout import aggregate_components, rho_contributions

__all__ = [
    "aggregate_components",
    "rho_contributions",
]
