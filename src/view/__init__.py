# -*- coding: utf-8 -*-
"""Plotting helpers for the SASR Platform case study.

Module split:

- `common.py`: shared design-contract primitives + family-private helpers.
- `charter.py`: yoly coefficient charts (theta, sigma, eta, phi).
- `diagrams.py`: queueing topology + per-node heatmaps + architecture bars.
- `network.py`: P2P propagation + transfer charters.
"""

# shared design-contract primitives + project-wide constants
from src.view.common import (
    AxisSpec,
    BodySpec,
    DIM_GLOSSARY_DEFAULT,
    FigureLayout,
    QN_GLOSSARY_DEFAULT,
    attach_axis_spec,
    build_stacked_figure,
    render_footer_legend,
    render_footer_summary,
    render_footer_table,
)
# yoly family
from src.view.charter import (
    plot_yoly_arts_behaviour,
    plot_yoly_arts_charts,
    plot_yoly_arts_hist,
    plot_yoly_chart,
    plot_yoly_detection,
    plot_yoly_space,
    plot_yoly_with_op_points,
)
# topology + heatmap + bars + CI family
from src.view.diagrams import (
    plot_arch_bars,
    plot_arch_delta,
    plot_method_metric_bars,
    plot_node_ci,
    plot_node_diffmap,
    plot_lqn_topology,
    plot_node_heatmap,
    plot_qn_topology,
    plot_verdict_grid,
)
from src.view.network import (
    plot_net_propagation,
    plot_net_propagation_coefs,
    plot_net_transfer,
    plot_net_transfer_coefs,
    plot_transfer_coefs_2d,
    plot_transfer_coefs_3d,
)

__all__ = [
    # design-contract primitives
    "AxisSpec",
    "BodySpec",
    "FigureLayout",
    "attach_axis_spec",
    "build_stacked_figure",
    "render_footer_legend",
    "render_footer_summary",
    "render_footer_table",
    # public defaults
    "DIM_GLOSSARY_DEFAULT",
    "QN_GLOSSARY_DEFAULT",
    # public plotters (family-prefixed)
    "plot_arch_bars",
    "plot_arch_delta",
    "plot_lqn_topology",
    "plot_method_metric_bars",
    "plot_net_propagation",
    "plot_net_propagation_coefs",
    "plot_net_transfer",
    "plot_net_transfer_coefs",
    "plot_transfer_coefs_2d",
    "plot_transfer_coefs_3d",
    "plot_node_ci",
    "plot_node_diffmap",
    "plot_node_heatmap",
    "plot_qn_topology",
    "plot_verdict_grid",
    "plot_yoly_arts_behaviour",
    "plot_yoly_arts_charts",
    "plot_yoly_arts_hist",
    "plot_yoly_chart",
    "plot_yoly_detection",
    "plot_yoly_space",
    "plot_yoly_with_op_points",
]
