# -*- coding: utf-8 -*-
"""
Module view/network.py
======================

Network-perspective charters for the CS-2 SASR case study, the P2P counterpart of
`src.view.diagrams` (queueing topology / heatmaps / bars). The Network perspective
is two independent submodels, so it gets two circular (polar rose) charters, each
rendered through the `src.view.common` design contract (title strip / body grid /
footer strip) with `panel_kind="polar"`:

    - `plot_net_propagation(sweep, ...)` the propagation submodel as a rose: per mobility composition, the wired / wireless path-length split (stacked bars, metres) at both the min and max hop distance, with the propagation time `t_prop` overlaid as a twin-radial ring.
    - `plot_net_transfer(sweep, ...)` the transfer submodel as a rose: per composition, the stationary / mobile node split (stacked bars, node count) with the effective channel rate `R_eff` overlaid as a twin-radial ring and the R1 availability floor drawn as a reference circle.

These render the **traditional** (dimensional) network model of §8.4.1.1: times in
microseconds, rates in bit/s, lengths in metres, node counts.

The dimensionless DASA coefficients of §8.4.3.1 get their own twin pair of roses, the
same shape over the same mobility sweep so the dimensional reading sits beside the
traditional one:

    - `plot_net_propagation_coefs(sweep, ...)` the propagation slowdown as a rose: per composition, the wired `kappa_s` plus wireless `kappa_m` contribution (stacked, their sum is `sigma_prop`).
    - `plot_net_transfer_coefs(sweep, ...)` the transfer availability as a rose: per composition, the stationary / mobile node split with the availability `A_net = R_eff/R_prov` overlaid as a twin-radial ring and the R1 availability floor as a reference circle.

Both consume the per-composition sweep frame `src.perspectives.network` produces and
follow the house cosmetics (shared `_BAR_BLUE` / `_BAR_ORANGE` palette, `_TEXT_BLACK`
text, bold mathtext labels, firebrick reference lines).
"""
# native python modules
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

# scientific stack
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3d projection)

# shared view helpers (every primitive + constant lives in common; this module orchestrates)
from src.view.common import (
    BodySpec,
    FigureLayout,
    _BAR_BLUE,
    _BAR_ORANGE,
    _GRID_PANEL,
    _GRID_PANEL_3D,
    _LBL_STY_2D_SINGLE,
    _LBL_STY_3D_SINGLE,
    _LBL_STYLE,
    _NEUTRAL_BAR,
    _SUPTITLE_STYLE,
    _TEXT_BLACK,
    _TICK_STY_3D_SINGLE,
    _TICK_STYLE,
    _apply_sci_format,
    _generate_color_map,
    _generate_marker_map,
    _pick_layout,
    _save_figure,
    _style_3d_panes,
    build_stacked_figure,
    render_footer_legend,
)

# firebrick reference line, shared convention with the queueing diagrams' threshold colour
_THRESHOLD_RED = "#B22222"
# the secondary-metric overlay ring (propagation time / throughput) on the twin radial axis
_OVERLAY_LINE = _NEUTRAL_BAR
# representative hop-distance bounds l_{hop} in metres (the sweep solves at their mean)
_HOP_MIN = 86.20
_HOP_MAX = 1609.57
# radial tick-label angles (degrees), parked in opposite wedge gaps of the 5-sector rose so
# the bars scale (metres / node count) and the overlay ring scale (us / Mbps) never collide
_BARS_RLABEL = 108.0
_RING_RLABEL = 252.0
# font size for the in-figure numbers (wedge values, ring value tags, radial ticks)
_INSIDE_FS = 12


def _fmt_2sig(value: float) -> str:
    """*_fmt_2sig()* format a value to two significant figures without scientific notation.

    Small magnitudes keep the decimals two significant figures need (e.g. `0.37`, `7.0`); integers and larger magnitudes round to the right place and print plainly (`68`, `500`).

    Args:
        value (float): the value to format.

    Returns:
        str: the two-significant-figure rendering.
    """
    if value == 0:
        return "0"
    _decimals = 1 - int(math.floor(math.log10(abs(value))))
    if _decimals > 0:
        return f"{value:.{_decimals}f}"
    return f"{round(value, _decimals):.0f}"


def _split_labels(sweep: pd.DataFrame) -> List[str]:
    """*_split_labels()* readable angular labels for the mobility-composition sweep.

    Renders each row as a `stationary / mobile` node-count pair (e.g. `250 / 250`).

    Args:
        sweep (pd.DataFrame): the network sweep frame with `n_s` and `n_m` columns.

    Returns:
        List[str]: one label per sweep row.
    """
    _labels = []
    for _, _row in sweep.iterrows():
        _labels.append(f"{int(_row['n_s'])} / {int(_row['n_m'])}")
    return _labels


def _scale_to_hop(sweep: pd.DataFrame, l_hop: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """*_scale_to_hop()* rescale the path split + propagation time to a chosen hop distance.

    The wired / wireless split fraction depends only on the node composition, not on the hop length, so `l_s`, `l_m`, and `t_prop` all scale linearly with `l_hop`. The sweep solves at the mean hop (`l_s + l_m` per row); this rescales each row to `l_hop`.

    Args:
        sweep (pd.DataFrame): the network sweep frame (`l_s`, `l_m`, `t_prop`).
        l_hop (float): the target total hop distance in metres.

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]: `(l_s, l_m, t_prop)` at the target hop.
    """
    _base = (sweep["l_s"] + sweep["l_m"]).to_numpy(dtype=float)
    _factor = l_hop / _base
    _l_s = sweep["l_s"].to_numpy(dtype=float) * _factor
    _l_m = sweep["l_m"].to_numpy(dtype=float) * _factor
    _t_prop = sweep["t_prop"].to_numpy(dtype=float) * _factor
    return _l_s, _l_m, _t_prop


def _setup_polar_axes(ax,
                      labels: List[str],
                      thetas: np.ndarray,
                      title: str,
                      r_max: float) -> None:
    """*_setup_polar_axes()* apply the clockwise-from-top rose orientation, sector labels, radial scale, and panel title.

    Caps the radial axis at `r_max`, thins the radial ticks to four, and parks the bars radial labels in a wedge gap (`_BARS_RLABEL`) so they never collide with the overlay ring's radial labels.

    Args:
        ax: the polar body axis.
        labels (List[str]): one angular label per sector (the composition split).
        thetas (np.ndarray): the sector centre angles in radians.
        title (str): the panel title.
        r_max (float): the bars radial axis upper limit (data units).
    """
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_xticks(thetas)
    ax.set_xticklabels(labels, fontweight="bold", color=_TEXT_BLACK,
                       fontsize=_INSIDE_FS)
    ax.tick_params(axis="x", pad=8)
    ax.set_ylim(0, r_max)
    ax.yaxis.set_major_locator(MaxNLocator(4, prune="lower"))
    ax.set_rlabel_position(_BARS_RLABEL)
    ax.tick_params(axis="y", colors=_TEXT_BLACK, labelsize=_INSIDE_FS)
    ax.set_title(title, fontweight="bold", color=_TEXT_BLACK, fontsize=12, pad=18)
    ax.grid(alpha=0.45, linestyle="--", linewidth=0.8)
    # lift the dashed grid above the filled wedges (zorder 4) but keep it under the
    # wedge value labels (6) and the overlay ring (10) so the radial axis stays visible
    ax.set_axisbelow(False)
    for _gl in list(ax.get_xgridlines()) + list(ax.get_ygridlines()):
        _gl.set_zorder(5)


def _overlay_polar_ring(fig: Figure,
                        ax,
                        thetas: np.ndarray,
                        values: np.ndarray,
                        *,
                        color: str,
                        rlabel_angle: float = _RING_RLABEL,
                        ref_value: Optional[float] = None) -> None:
    """*_overlay_polar_ring()* draw the secondary metric as a dashed twin-radial ring over the rose.

    Adds a transparent polar axis at the same position as the bars axis (matplotlib has no polar twinx), so the ring carries its own radial scale (microseconds / Mbps) read off radial tick labels at `rlabel_angle`, coloured to match the ring. The dashed ring closes back to its first sector and each marker carries a two-significant-figure value tag. An optional reference circle (e.g. the R1 availability floor) is drawn dashed in firebrick.

    Args:
        fig (Figure): the parent figure.
        ax: the bars polar axis whose position and orientation the ring mirrors.
        thetas (np.ndarray): the sector centre angles in radians.
        values (np.ndarray): the secondary metric per sector (overlay radial scale).
        color (str): the ring colour (line + its radial tick labels + value tags).
        rlabel_angle (float): the angle (degrees) at which the overlay radial ticks sit.
        ref_value (Optional[float]): a reference level drawn as a dashed circle, or None.
    """
    _ax2 = fig.add_axes(ax.get_position(), projection="polar", frameon=False)
    _ax2.set_theta_zero_location("N")
    _ax2.set_theta_direction(-1)
    _ax2.patch.set_alpha(0.0)
    _ax2.set_xticklabels([])
    _ax2.grid(False)

    _theta_c = np.concatenate([thetas, thetas[:1]])
    _val_c = np.concatenate([values, values[:1]])
    _ax2.plot(_theta_c, _val_c, color=color, linewidth=2.2, linestyle="--",
              marker="o", markersize=6, markerfacecolor=color,
              markeredgecolor=_TEXT_BLACK, zorder=10)

    _top = float(values.max())
    if ref_value is not None:
        _top = max(_top, float(ref_value))
    _ax2.set_ylim(0, _top * 1.22)
    for _th, _v in zip(thetas, values):
        _ax2.text(_th, _v + _top * 0.07, _fmt_2sig(_v), ha="center",
                  va="center", fontsize=_INSIDE_FS, fontweight="bold",
                  color=color, zorder=11,
                  bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                            edgecolor="none", alpha=0.75))
    if ref_value is not None:
        _ring = np.full(200, ref_value)
        _ax2.plot(np.linspace(0, 2 * np.pi, 200), _ring, color=_THRESHOLD_RED,
                  linestyle="--", linewidth=1.4, zorder=9)
    _ax2.yaxis.set_major_locator(MaxNLocator(4, prune="lower"))
    _ax2.set_rlabel_position(rlabel_angle)
    _ax2.tick_params(axis="y", colors=color, labelsize=_INSIDE_FS)


def _draw_rose(ax,
               thetas: np.ndarray,
               inner: np.ndarray,
               outer: np.ndarray,
               *,
               width: float) -> None:
    """*_draw_rose()* stack the inner (`_BAR_BLUE`) and outer (`_BAR_ORANGE`) wedges per sector.

    Args:
        ax: the polar body axis.
        thetas (np.ndarray): the sector centre angles in radians.
        inner (np.ndarray): the inner stacked component per sector (wired / stationary).
        outer (np.ndarray): the outer stacked component per sector (wireless / mobile).
        width (float): the angular wedge width in radians.
    """
    ax.bar(thetas, inner, width=width, color=_BAR_BLUE, edgecolor=_TEXT_BLACK,
           linewidth=0.6, alpha=0.7, zorder=4)
    ax.bar(thetas, outer, width=width, bottom=inner, color=_BAR_ORANGE,
           edgecolor=_TEXT_BLACK, linewidth=0.6, alpha=0.7, zorder=4)


def plot_net_propagation(sweep: pd.DataFrame,
                         *,
                         hops: Tuple[float, float] = (_HOP_MIN, _HOP_MAX),
                         layout: Optional[FigureLayout] = None,
                         title: Optional[str] = None,
                         file_path: Optional[str] = None,
                         fname: Optional[str] = None,
                         verbose: bool = False) -> Figure:
    """*plot_net_propagation()* propagation submodel as a circular rose across the mobility-composition sweep.

    Two polar panels, one per hop distance `l_{hop}` (the min and max representative hop, the sweep solving at their mean). In each panel the sectors are the mobility compositions; the stacked wedge is the wired (`l_s`, blue) plus wireless (`l_m`, orange) path length in metres (their sum is the panel's `l_{hop}`), so the wired / wireless proportion rotates around the circle. The propagation time `t_prop = l_s/v_s + l_m/v_m` (microseconds) is overlaid as a twin-radial ring on its own coloured radial scale.

    Args:
        sweep (pd.DataFrame): the network sweep frame (`n_s`, `n_m`, `l_s`, `l_m`, `t_prop`).
        hops (Tuple[float, float]): the two hop distances in metres to render. Defaults to `(86.20, 1609.57)`.
        layout (Optional[FigureLayout]): full layout override.
        title (Optional[str]): figure title.
        file_path (Optional[str]): directory to save into.
        fname (Optional[str]): filename stem; both PNG and SVG written.
        verbose (bool): if True, prints one save-path message per format.

    Returns:
        Figure: the matplotlib figure (caller owns the lifecycle).
    """
    _default_layout = FigureLayout(title=title,
                                   title_h=0.105,
                                   body=BodySpec(shape=(1, 2), panel_kind="polar",
                                                 wspace=0.30),
                                   footer_h=0.20,
                                   footer_kind="legend",
                                   figsize=(15, 9.5),
                                   outer_hspace=0.30)
    _layout = _pick_layout(layout, _default_layout)
    _fig, _regions = build_stacked_figure(_layout)
    _ax_min, _ax_max = _regions["body_axes"]

    _n = len(sweep)
    _thetas = np.linspace(0.0, 2.0 * np.pi, _n, endpoint=False)
    _width = (2.0 * np.pi / _n) * 0.82
    _labels = _split_labels(sweep)

    for _ax, _hop in zip((_ax_min, _ax_max), hops):
        _l_s, _l_m, _t_prop = _scale_to_hop(sweep, _hop)
        _draw_rose(_ax, _thetas, _l_s, _l_m, width=_width)
        _setup_polar_axes(_ax, _labels, _thetas, rf"$l_{{hop}}$ = {_hop:.2f} m",
                          _hop * 1.08)
        _overlay_polar_ring(_fig, _ax, _thetas, _t_prop * 1e6, color=_OVERLAY_LINE)

    _h_ls = mpatches.Patch(facecolor=_BAR_BLUE, edgecolor=_TEXT_BLACK,
                           label=r"$l_s$ wired (m)")
    _h_lm = mpatches.Patch(facecolor=_BAR_ORANGE, edgecolor=_TEXT_BLACK,
                           label=r"$l_m$ wireless (m)")
    _h_ring = Line2D([0], [0], color=_OVERLAY_LINE, linewidth=2.2, linestyle="--",
                     marker="o", markeredgecolor=_TEXT_BLACK,
                     label=r"$t_{prop}$ $[\mu s]$ (dashed ring)")
    # column-major fill at ncol=2: order [l_s, t_prop, l_m] -> rows (l_s, l_m) / (t_prop)
    _handles = [_h_ls, _h_ring, _h_lm]
    _labels_leg = [_h.get_label() for _h in _handles]
    render_footer_legend(_regions["footer_ax"], _handles, _labels_leg, ncol=2,
                         title="Propagation (sectors = stationary / mobile split)",
                         compact=True)

    _save_figure(_fig, file_path, fname or "propagation", verbose=verbose)
    return _fig


def plot_net_transfer(sweep: pd.DataFrame,
                      *,
                      floor_mbps: float = 60.0,
                      layout: Optional[FigureLayout] = None,
                      title: Optional[str] = None,
                      file_path: Optional[str] = None,
                      fname: Optional[str] = None,
                      verbose: bool = False) -> Figure:
    """*plot_net_transfer()* transfer submodel as a circular rose across the mobility-composition sweep.

    One polar panel: the sectors are the mobility compositions; the stacked wedge is the stationary (`n_s`, blue) plus mobile (`n_m`, orange) node count (their sum is the fixed population), so the stationary / mobile ratio rotates around the circle. The effective channel rate `R_eff` (Mbps) is overlaid as a twin-radial ring on its own coloured radial scale, with the R1 availability floor drawn as a dashed reference circle (`R_eff` clearing it is the availability pass).

    Args:
        sweep (pd.DataFrame): the network sweep frame (`n_s`, `n_m`, `r_eff`).
        floor_mbps (float): the R1 availability floor in Mbps. Defaults to 60.0.
        layout (Optional[FigureLayout]): full layout override.
        title (Optional[str]): figure title.
        file_path (Optional[str]): directory to save into.
        fname (Optional[str]): filename stem; both PNG and SVG written.
        verbose (bool): if True, prints one save-path message per format.

    Returns:
        Figure: the matplotlib figure (caller owns the lifecycle).
    """
    _default_layout = FigureLayout(title=title,
                                   title_h=0.105,
                                   body=BodySpec(shape=(1, 1), panel_kind="polar"),
                                   footer_h=0.20,
                                   footer_kind="legend",
                                   figsize=(10, 10.0),
                                   outer_hspace=0.30)
    _layout = _pick_layout(layout, _default_layout)
    _fig, _regions = build_stacked_figure(_layout)
    _ax = _regions["body_axes"][0]

    _n = len(sweep)
    _thetas = np.linspace(0.0, 2.0 * np.pi, _n, endpoint=False)
    _width = (2.0 * np.pi / _n) * 0.82
    _labels = _split_labels(sweep)

    _n_s = sweep["n_s"].to_numpy(dtype=float)
    _n_m = sweep["n_m"].to_numpy(dtype=float)
    _draw_rose(_ax, _thetas, _n_s, _n_m, width=_width)
    _setup_polar_axes(_ax, _labels, _thetas, "Stationary / mobile node split",
                      float((_n_s + _n_m).max()) * 1.08)

    _r_eff = sweep["r_eff"].to_numpy(dtype=float) / 1e6
    _overlay_polar_ring(_fig, _ax, _thetas, _r_eff, color=_OVERLAY_LINE,
                        ref_value=floor_mbps)

    _h_ns = mpatches.Patch(facecolor=_BAR_BLUE, edgecolor=_TEXT_BLACK,
                           label=r"$n_s$ stationary (node)")
    _h_nm = mpatches.Patch(facecolor=_BAR_ORANGE, edgecolor=_TEXT_BLACK,
                           label=r"$n_m$ mobile (node)")
    _h_ring = Line2D([0], [0], color=_OVERLAY_LINE, linewidth=2.2, linestyle="--",
                     marker="o", markeredgecolor=_TEXT_BLACK,
                     label=r"$R_{eff}$ [Mbps] (dashed ring)")
    _h_floor = Line2D([0], [0], color=_THRESHOLD_RED, linewidth=1.4, linestyle="--",
                      label=rf"$R1_{{floor}}$ = {floor_mbps:.0f} Mbps")
    # column-major fill at ncol=2: order [n_s, R_eff, n_m, R1] -> rows (n_s, n_m) / (R_eff, R1)
    _handles = [_h_ns, _h_ring, _h_nm, _h_floor]
    _labels_leg = [_h.get_label() for _h in _handles]
    render_footer_legend(_regions["footer_ax"], _handles, _labels_leg, ncol=2,
                         title="Transfer (sectors = stationary / mobile split)",
                         compact=True)

    _save_figure(_fig, file_path, fname or "transfer", verbose=verbose)
    return _fig


def plot_net_propagation_coefs(sweep: pd.DataFrame,
                               *,
                               layout: Optional[FigureLayout] = None,
                               title: Optional[str] = None,
                               file_path: Optional[str] = None,
                               fname: Optional[str] = None,
                               verbose: bool = False) -> Figure:
    """*plot_net_propagation_coefs()* propagation dimensionless coefficients as a circular rose across the mobility-composition sweep.

    The dimensionless counterpart of `plot_net_propagation`. One polar panel: the sectors are the mobility compositions; the stacked wedge is the wired contribution `kappa_s` (blue) plus the wireless contribution `kappa_m` (orange), whose sum is the propagation slowdown `sigma_prop` (Equation 8.22). The coefficient is hop-independent, so there is one panel (not the two hop panels of the traditional rose) and no overlay ring (the wedge total already is `sigma_prop`).

    Args:
        sweep (pd.DataFrame): the dimensionless coefficient sweep (`n_s`, `n_m`, `kappa_s`, `kappa_m`).
        layout (Optional[FigureLayout]): full layout override.
        title (Optional[str]): figure title.
        file_path (Optional[str]): directory to save into.
        fname (Optional[str]): filename stem; both PNG and SVG written.
        verbose (bool): if True, prints one save-path message per format.

    Returns:
        Figure: the matplotlib figure (caller owns the lifecycle).
    """
    _default_layout = FigureLayout(title=title,
                                   title_h=0.105,
                                   body=BodySpec(shape=(1, 1), panel_kind="polar"),
                                   footer_h=0.20,
                                   footer_kind="legend",
                                   figsize=(10, 10.0),
                                   outer_hspace=0.30)
    _layout = _pick_layout(layout, _default_layout)
    _fig, _regions = build_stacked_figure(_layout)
    _ax = _regions["body_axes"][0]

    _n = len(sweep)
    _thetas = np.linspace(0.0, 2.0 * np.pi, _n, endpoint=False)
    _width = (2.0 * np.pi / _n) * 0.82
    _labels = _split_labels(sweep)

    _k_s = sweep["kappa_s"].to_numpy(dtype=float)
    _k_m = sweep["kappa_m"].to_numpy(dtype=float)
    _draw_rose(_ax, _thetas, _k_s, _k_m, width=_width)
    _setup_polar_axes(_ax, _labels, _thetas,
                      r"$\kappa_s + \kappa_m = \sigma_{prop}$",
                      float((_k_s + _k_m).max()) * 1.15)

    _h_ks = mpatches.Patch(facecolor=_BAR_BLUE, edgecolor=_TEXT_BLACK,
                           label=r"$\kappa_s$ wired")
    _h_km = mpatches.Patch(facecolor=_BAR_ORANGE, edgecolor=_TEXT_BLACK,
                           label=r"$\kappa_m$ wireless")
    _h_tot = Line2D([0], [0], color=_TEXT_BLACK, linewidth=0.0,
                    label=r"stack total = $\sigma_{prop}$")
    _handles = [_h_ks, _h_km, _h_tot]
    _labels_leg = [_h.get_label() for _h in _handles]
    render_footer_legend(_regions["footer_ax"], _handles, _labels_leg, ncol=2,
                         title="Propagation slowdown (sectors = stationary / mobile split)",
                         compact=True)

    _save_figure(_fig, file_path, fname or "propagation_coefs", verbose=verbose)
    return _fig


def plot_net_transfer_coefs(sweep: pd.DataFrame,
                            *,
                            floor: float = 0.60,
                            layout: Optional[FigureLayout] = None,
                            title: Optional[str] = None,
                            file_path: Optional[str] = None,
                            fname: Optional[str] = None,
                            verbose: bool = False) -> Figure:
    """*plot_net_transfer_coefs()* transfer availability coefficient as a circular rose across the mobility-composition sweep.

    The dimensionless counterpart of `plot_net_transfer`. One polar panel: the sectors are the mobility compositions; the stacked wedge is the stationary (`n_s`, blue) plus mobile (`n_m`, orange) node count. The availability `A_net = R_eff/R_prov` (Equation 8.23/8.24) is overlaid as a twin-radial ring on its own coloured scale, with the R1 availability floor drawn as a dashed reference circle (`A_net` clearing it is the availability pass).

    Args:
        sweep (pd.DataFrame): the dimensionless coefficient sweep (`n_s`, `n_m`, `a_net`).
        floor (float): the R1 availability floor (fraction). Defaults to 0.60.
        layout (Optional[FigureLayout]): full layout override.
        title (Optional[str]): figure title.
        file_path (Optional[str]): directory to save into.
        fname (Optional[str]): filename stem; both PNG and SVG written.
        verbose (bool): if True, prints one save-path message per format.

    Returns:
        Figure: the matplotlib figure (caller owns the lifecycle).
    """
    _default_layout = FigureLayout(title=title,
                                   title_h=0.105,
                                   body=BodySpec(shape=(1, 1), panel_kind="polar"),
                                   footer_h=0.20,
                                   footer_kind="legend",
                                   figsize=(10, 10.0),
                                   outer_hspace=0.30)
    _layout = _pick_layout(layout, _default_layout)
    _fig, _regions = build_stacked_figure(_layout)
    _ax = _regions["body_axes"][0]

    _n = len(sweep)
    _thetas = np.linspace(0.0, 2.0 * np.pi, _n, endpoint=False)
    _width = (2.0 * np.pi / _n) * 0.82
    _labels = _split_labels(sweep)

    _n_s = sweep["n_s"].to_numpy(dtype=float)
    _n_m = sweep["n_m"].to_numpy(dtype=float)
    _draw_rose(_ax, _thetas, _n_s, _n_m, width=_width)
    _setup_polar_axes(_ax, _labels, _thetas, "Stationary / mobile node split",
                      float((_n_s + _n_m).max()) * 1.08)

    _a_net = sweep["a_net"].to_numpy(dtype=float)
    _overlay_polar_ring(_fig, _ax, _thetas, _a_net, color=_OVERLAY_LINE,
                        ref_value=floor)

    _h_ns = mpatches.Patch(facecolor=_BAR_BLUE, edgecolor=_TEXT_BLACK,
                           label=r"$n_s$ stationary (node)")
    _h_nm = mpatches.Patch(facecolor=_BAR_ORANGE, edgecolor=_TEXT_BLACK,
                           label=r"$n_m$ mobile (node)")
    _h_ring = Line2D([0], [0], color=_OVERLAY_LINE, linewidth=2.2, linestyle="--",
                     marker="o", markeredgecolor=_TEXT_BLACK,
                     label=r"$A_{net}$ (dashed ring)")
    _h_floor = Line2D([0], [0], color=_THRESHOLD_RED, linewidth=1.4, linestyle="--",
                      label=rf"$R1_{{floor}}$ = {floor:.2f}")
    _handles = [_h_ns, _h_ring, _h_nm, _h_floor]
    _labels_leg = [_h.get_label() for _h in _handles]
    render_footer_legend(_regions["footer_ax"], _handles, _labels_leg, ncol=2,
                         title="Transfer availability (sectors = stationary / mobile split)",
                         compact=True)

    _save_figure(_fig, file_path, fname or "transfer_coefs", verbose=verbose)
    return _fig


# axis labels shared by the transfer-coefficient sweep charts (name + bold-mathtext symbol,
# matching the yoly Occupancy/Stall/Effective-Yield convention). Coefficient names:
# sigma_trans = Stall, alpha_trans = Penalty, beta_* / psi_dist / their MAX = Dist-Bottleneck.
_TR_LBL_MAX = r"Dist-Bottleneck ($\mathbf{MAX(\beta_{*},\, \psi_{dist})}$)"
_TR_LBL_SIGMA = r"Stall ($\mathbf{\sigma_{trans}}$)"
_TR_LBL_ALPHA = r"Penalty ($\mathbf{\alpha_{trans}}$)"
_TR_LBL_PSI = r"Dist-Bottleneck ($\mathbf{\psi_{dist}}$)"
_TR_LBL_NH = r"Hop count ($\mathbf{N_h}$)"


def _tr_groups(sweep: pd.DataFrame, group_col: str) -> List[Any]:
    """*_tr_groups()* the distinct colour-group values for a transfer-sweep chart.

    Effective-rate groups sort descending (fastest channel first); any other grouping column (e.g. `scenario`) keeps first-seen order so an all-scenario comparison renders baseline -> E1 -> E3.

    Args:
        sweep (pd.DataFrame): a transfer-coefficient sweep.
        group_col (str): the column whose distinct values map to colours.

    Returns:
        List[Any]: the ordered group values.
    """
    if group_col == "r_eff_mbps":
        return sorted({float(_r) for _r in sweep[group_col]}, reverse=True)
    return list(dict.fromkeys(sweep[group_col].tolist()))


def _tr_legend(values: List[Any],
               colors: List[str],
               group_col: str,
               group_labels: Optional[Dict[Any, str]]) -> Tuple[List[Line2D], List[str]]:
    """*_tr_legend()* marker proxies + labels for the shared footer legend, one per colour group.

    Args:
        values (List[Any]): the ordered group values.
        colors (List[str]): the per-group colours (from `_generate_color_map`).
        group_col (str): the grouping column (drives the default label form).
        group_labels (Optional[Dict[Any, str]]): explicit legend text per group value; None uses `R_eff = x Mbps` for the rate grouping or the bare value otherwise.

    Returns:
        Tuple[List[Line2D], List[str]]: the proxy handles and their labels.
    """
    _handles: List[Line2D] = []
    _labels: List[str] = []
    for _i, _v in enumerate(values):
        if group_labels is not None and _v in group_labels:
            _lbl = group_labels[_v]
        elif group_col == "r_eff_mbps":
            _lbl = rf"$R_{{eff}}$ = {float(_v):.1f} Mbps"
        else:
            _lbl = str(_v)
        _handles.append(Line2D([0], [0], marker="o", linestyle="",
                               markerfacecolor=colors[_i % len(colors)],
                               markeredgecolor=_TEXT_BLACK,
                               label=_lbl))
        _labels.append(_lbl)
    return _handles, _labels


def _tr_pt_markers(sweep: pd.DataFrame) -> Tuple[List[float], Dict[float, str]]:
    """*_tr_pt_markers()* the distinct packet sizes and their marker map for the transfer sweep.

    Packet size `p_trans` is the transfer counterpart of the yoly `mu` axis: it selects the marker shape (colour stays the mobility group), so a single panel shows both the rate group (colour) and the packet size (marker).

    Args:
        sweep (pd.DataFrame): a transfer-coefficient sweep with a `p_trans_kb` column.

    Returns:
        Tuple[List[float], Dict[float, str]]: the ascending packet sizes (kB) and a `{p_trans_kb: marker}` map.
    """
    _pts = sorted({float(_p) for _p in sweep["p_trans_kb"]})
    _mmap = _generate_marker_map(_pts)
    return _pts, _mmap


# packet-size annotation box, mirroring the yoly K-annotation idiom
_NOTE_BBOX = dict(boxstyle="round,pad=0.2", facecolor="white",
                  edgecolor=_TEXT_BLACK, alpha=0.85, linewidth=0.6)
# neutral tendency-line colour: the markers carry the colour (group) + shape (packet), so the connecting line stays chromatically neutral even when it threads several rate colours
_TR_LINE_GREY = "#8A8A8A"


def _tr_color_map(groups: List[Any], colors: List[str]) -> Dict[Any, str]:
    """*_tr_color_map()* map each colour-group value to its palette colour.

    Args:
        groups (List[Any]): the ordered group values.
        colors (List[str]): the per-group colours from `_generate_color_map`.

    Returns:
        Dict[Any, str]: `{group_value: colour}`.
    """
    _cmap: Dict[Any, str] = {}
    for _i, _g in enumerate(groups):
        _cmap[_g] = colors[_i % len(colors)]
    return _cmap


def _tr_fixed_cols(sweep: pd.DataFrame, vary_col: str) -> List[str]:
    """*_tr_fixed_cols()* the sweep dimensions to hold constant when connecting a tendency line across `vary_col`.

    A clean tendency line varies exactly one sweep axis and fixes the rest (rate, hop count, packet, scenario), so a line never jumps across two axes at once (the cause of the origin-fan artefact in the all-scenario chart).

    Args:
        sweep (pd.DataFrame): a transfer-coefficient sweep.
        vary_col (str): the single dimension the line walks (`r_eff_mbps` or `n_h`).

    Returns:
        List[str]: the columns to group by (all sweep dimensions except `vary_col`).
    """
    _dims = ["r_eff_mbps", "n_h", "p_trans_kb"]
    if "scenario" in sweep.columns:
        _dims = _dims + ["scenario"]
    _fixed: List[str] = []
    for _c in _dims:
        if _c != vary_col:
            _fixed.append(_c)
    return _fixed


def _tr_draw_lines(ax: Any,
                   sweep: pd.DataFrame,
                   coord_keys: Tuple[str, ...],
                   vary_col: str,
                   group_col: str,
                   cmap: Dict[Any, str],
                   mmap: Dict[float, str],
                   *,
                   size: int = 55) -> None:
    """*_tr_draw_lines()* draw one neutral tendency line per fixed-subgroup, walking `vary_col`, with group-coloured packet-shaped markers.

    Works for both the 2D panels (`coord_keys` of length 2) and the 3D space (length 3). Each subgroup fixes every sweep dimension except `vary_col`, so the line is monotone in `vary_col` and never fans across two axes; NaN coordinates are dropped so a missing point cannot pull the line to the origin.

    Args:
        ax (Any): the 2D or 3D axes.
        sweep (pd.DataFrame): the transfer-coefficient sweep.
        coord_keys (Tuple[str, ...]): the 2 (x, y) or 3 (x, y, z) column names to plot.
        vary_col (str): the single sweep dimension the line walks.
        group_col (str): the colour-group column (`r_eff_mbps` or `scenario`).
        cmap (Dict[Any, str]): the group-value to colour map.
        mmap (Dict[float, str]): the packet-size to marker map.
        size (int): marker area. Defaults to 55.
    """
    _fixed = _tr_fixed_cols(sweep, vary_col)
    for _, _sub in sweep.groupby(_fixed, sort=False):
        _sub = _sub.sort_values(vary_col).dropna(subset=list(coord_keys))
        if _sub.empty:
            continue
        _pt = float(_sub["p_trans_kb"].iloc[0])
        _mk = mmap.get(_pt, "o")
        _cols = [_c for _c in coord_keys]
        _series = [_sub[_c] for _c in _cols]
        ax.plot(*_series, color=_TR_LINE_GREY, linestyle="--",
                linewidth=0.8, zorder=2)
        _cvals = [cmap.get(_v, _TEXT_BLACK) for _v in _sub[group_col]]
        ax.scatter(*_series, c=_cvals, marker=_mk, s=size,
                   edgecolors=_TEXT_BLACK, linewidths=0.4, zorder=3)


def _tr_pt_ref_rows(sweep: pd.DataFrame, pts: List[float]) -> List[pd.Series]:
    """*_tr_pt_ref_rows()* one representative row per packet size for the `p_trans` annotations.

    The representative point is the fastest rate + shortest path (highest `r_eff`, lowest `n_h`) of the first scenario, so the four packet notes sit at one legible corner of the chart.

    Args:
        sweep (pd.DataFrame): the transfer-coefficient sweep.
        pts (List[float]): the packet sizes in kB.

    Returns:
        List[pd.Series]: one row per packet size (skipping any absent size).
    """
    _sw = sweep
    if "scenario" in sweep.columns:
        _first = sweep["scenario"].iloc[0]
        _sw = sweep[sweep["scenario"] == _first]
    _rows: List[pd.Series] = []
    for _p in pts:
        _cand = _sw[_sw["p_trans_kb"] == _p]
        if _cand.empty:
            continue
        _cand = _cand.sort_values(["r_eff_mbps", "n_h"], ascending=[False, True])
        _rows.append(_cand.iloc[0])
    return _rows


def _annotate_pt(ax: Any,
                 sweep: pd.DataFrame,
                 coord_keys: Tuple[str, ...],
                 pts: List[float]) -> None:
    """*_annotate_pt()* label each packet size once at its representative point (the yoly `K`-at-tip idiom, for `p_trans`).

    Args:
        ax (Any): the 2D or 3D axes.
        sweep (pd.DataFrame): the transfer-coefficient sweep.
        coord_keys (Tuple[str, ...]): the 2 or 3 coordinate columns to place the note at.
        pts (List[float]): the packet sizes in kB.
    """
    for _row in _tr_pt_ref_rows(sweep, pts):
        _coords = [float(_row[_c]) for _c in coord_keys]
        _txt = rf"  $p_{{trans}}$={int(_row['p_trans_kb'])} kB"
        ax.text(*_coords, _txt, fontsize=9, fontweight="bold",
                color=_TEXT_BLACK, bbox=_NOTE_BBOX)


def plot_transfer_coefs_2d(sweep: pd.DataFrame,
                           *,
                           group_col: str = "r_eff_mbps",
                           group_labels: Optional[Dict[Any, str]] = None,
                           title: Optional[str] = None,
                           file_path: Optional[str] = None,
                           fname: Optional[str] = None,
                           verbose: bool = False) -> Figure:
    """*plot_transfer_coefs_2d()* the network TRANSFER coefficients as a 2x2 trade-off chart (the yoly counterpart for the transfer submodel).

    Four coefficient-pair panels over the transfer sweep (`transfer_coef_sweep`), coloured by `group_col`: (1) the binding stall `MAX(beta_src, beta_cl, psi_dist)` vs the hop count `N_h`; (2) the transfer stall `sigma_trans` vs the medium penalty `alpha_trans`; (3) `sigma_trans` vs `MAX(...)`; (4) `alpha_trans` vs `MAX(...)`. The `MAX(...)` axes are log-scaled since the binding stall spans several decades across the object-size and hop range. Colour by the effective rate (default) for one scenario, or by `scenario` for the all-scenario comparison.

    Args:
        sweep (pd.DataFrame): the transfer-coefficient sweep (`r_eff_mbps`, `n_h`, `sigma_trans`, `max_trans`, `alpha_trans`); an all-scenario comparison adds a `scenario` column.
        group_col (str): the column whose distinct values map to colours. Defaults to `r_eff_mbps`.
        group_labels (Optional[Dict[Any, str]]): explicit legend text per group value; None auto-labels.
        title (Optional[str]): figure title.
        file_path (Optional[str]): directory to save into.
        fname (Optional[str]): filename stem; both PNG and SVG written.
        verbose (bool): if True, prints one save-path message per format.

    Returns:
        Figure: the matplotlib figure (caller owns the lifecycle).
    """
    _groups = _tr_groups(sweep, group_col)
    _colors = _generate_color_map(_groups)
    _cmap = _tr_color_map(_groups, _colors)
    _pts, _mmap = _tr_pt_markers(sweep)
    # each panel walks a single sweep axis (`vary`): the hop panel walks N_h, the others walk the mobility rate; connecting one axis at a time keeps the tendency line monotone and avoids the origin-fan artefact
    _panels = [
        ("n_h", "max_trans", _TR_LBL_NH, _TR_LBL_MAX, True, "n_h",
         "Binding Stall vs hop count"),
        ("sigma_trans", "alpha_trans", _TR_LBL_SIGMA, _TR_LBL_ALPHA, False,
         "r_eff_mbps", "Stall vs medium penalty"),
        ("sigma_trans", "max_trans", _TR_LBL_SIGMA, _TR_LBL_MAX, True,
         "r_eff_mbps", "Stall vs Binding Stall"),
        ("alpha_trans", "max_trans", _TR_LBL_ALPHA, _TR_LBL_MAX, True,
         "r_eff_mbps", "Penalty vs Binding Stall"),
    ]
    # match the yoly-chart proportions (tall 2x2, generous inter-panel spacing) so the long coefficient axis labels breathe; wspace a touch wider than the yoly default for the "Dist-Bottleneck" y-labels
    _layout = FigureLayout(title=title,
                           title_h=0.045,
                           body=BodySpec(shape=(2, 2), panel_kind="2d",
                                         wspace=0.36, hspace=0.24),
                           footer_h=0.12,
                           footer_kind="legend",
                           figsize=(16, 22),
                           outer_hspace=0.025)
    _fig, _regions = build_stacked_figure(_pick_layout(None, _layout))
    _axes = _regions["body_axes"]
    for _i, (_xk, _yk, _xl, _yl, _logy, _vary, _ptitle) in enumerate(_panels):
        _ax = _axes[_i]
        _tr_draw_lines(_ax, sweep, (_xk, _yk), _vary, group_col, _cmap, _mmap)
        _annotate_pt(_ax, sweep, (_xk, _yk), _pts)
        if _logy:
            _ax.set_yscale("log")
        else:
            _apply_sci_format(_ax, axes_list=["y"])
        if _xk != "n_h":
            _apply_sci_format(_ax, axes_list=["x"])
        _ax.set_xlabel(_xl, **_LBL_STY_2D_SINGLE)
        _ax.set_ylabel(_yl, **_LBL_STY_2D_SINGLE)
        _ax.set_title(_ptitle, fontsize=17, pad=8, **_LBL_STYLE)
        _ax.grid(True, **_GRID_PANEL)
        _ax.tick_params(**_TICK_STYLE)
        for _spine in _ax.spines.values():
            _spine.set_edgecolor(_TEXT_BLACK)
    # legend carries only the colour groups; packet size is labelled by the on-plot p_trans notes (the yoly K-at-tip idiom), so it is not duplicated here
    _h_g, _l_g = _tr_legend(_groups, _colors, group_col, group_labels)
    render_footer_legend(_regions["footer_ax"], _h_g, _l_g,
                         ncol=len(_groups), compact=True)
    _save_figure(_fig, file_path, fname or "transfer_coefs_2d", verbose=verbose)
    return _fig


def plot_transfer_coefs_3d(sweep: pd.DataFrame,
                           *,
                           group_col: str = "r_eff_mbps",
                           group_labels: Optional[Dict[Any, str]] = None,
                           title: Optional[str] = None,
                           subtitle: Optional[str] = None,
                           file_path: Optional[str] = None,
                           fname: Optional[str] = None,
                           verbose: bool = False) -> Figure:
    """*plot_transfer_coefs_3d()* the network TRANSFER coefficients as a 3D trade-off cloud (the yoly-space counterpart for the transfer submodel).

    A single 3D scatter over the transfer sweep (`transfer_coef_sweep`): the medium penalty `alpha_trans` on x, the transfer stall `sigma_trans` on y, and the distribution coefficient `psi_dist` on z (raw, no log). Colour encodes `group_col` (the effective rate by default, or `scenario` for the all-scenario comparison) and marker shape encodes the packet size `p_trans`; a neutral dashed line walks the mobility rate (holding hop count + packet fixed) so the tendency reads the same way here as in the all-scenario chart, with each packet size annotated once (the yoly `K`-at-tip idiom, for `p_trans`).

    Args:
        sweep (pd.DataFrame): the transfer-coefficient sweep (`r_eff_mbps`, `n_h`, `p_trans_kb`, `alpha_trans`, `sigma_trans`, `psi_dist`); an all-scenario comparison adds a `scenario` column.
        group_col (str): the column whose distinct values map to colours. Defaults to `r_eff_mbps`.
        group_labels (Optional[Dict[Any, str]]): explicit legend text per group value; None auto-labels.
        title (Optional[str]): figure title.
        subtitle (Optional[str]): italic subtitle drawn under the title.
        file_path (Optional[str]): directory to save into.
        fname (Optional[str]): filename stem; both PNG and SVG written.
        verbose (bool): if True, prints one save-path message per format.

    Returns:
        Figure: the matplotlib figure (caller owns the lifecycle).
    """
    _groups = _tr_groups(sweep, group_col)
    _colors = _generate_color_map(_groups)
    _cmap = _tr_color_map(_groups, _colors)
    _pts, _mmap = _tr_pt_markers(sweep)
    # mirror the yoly-space proportions + two-line title strip so the long 3D axis labels + subtitle have room (subtitle drawn in the dedicated title strip, not cramped onto the 3D axis)
    _has_subtitle = bool(subtitle)
    _title_h = 0.10 if _has_subtitle else 0.05
    _layout = FigureLayout(title=None if _has_subtitle else title,
                           title_h=_title_h,
                           body=BodySpec(shape=(1, 1), panel_kind="3d"),
                           footer_h=0.12,
                           footer_kind="legend",
                           figsize=(17, 14),
                           outer_hspace=0.02)
    _fig, _regions = build_stacked_figure(_pick_layout(None, _layout))
    _ax = _regions["body_axes"][0]
    if _has_subtitle and title:
        _title_ax = _regions["title_ax"]
        _title_ax.text(0.5, 0.72, title,
                       ha="center", va="center",
                       transform=_title_ax.transAxes,
                       **_SUPTITLE_STYLE)
        _title_ax.text(0.5, 0.22, subtitle,
                       ha="center", va="center",
                       transform=_title_ax.transAxes,
                       fontsize=18,
                       fontstyle="italic",
                       **_LBL_STYLE)
    # colour = group, marker = packet size; the neutral dashed line walks the mobility rate (fixing hop + packet) so the tendency matches the 2D panels and never fans to the origin
    _tr_draw_lines(_ax, sweep, ("alpha_trans", "sigma_trans", "psi_dist"),
                   "r_eff_mbps", group_col, _cmap, _mmap, size=45)
    _annotate_pt(_ax, sweep, ("alpha_trans", "sigma_trans", "psi_dist"), _pts)
    _ax.set_xlabel(_TR_LBL_ALPHA, **_LBL_STY_3D_SINGLE)
    _ax.set_ylabel(_TR_LBL_SIGMA, **_LBL_STY_3D_SINGLE)
    _ax.set_zlabel(_TR_LBL_PSI, **_LBL_STY_3D_SINGLE)
    _ax.view_init(elev=25, azim=120)
    _style_3d_panes(_ax)
    _ax.grid(True, **_GRID_PANEL_3D)
    for _axis_name in ("x", "y", "z"):
        _ax.tick_params(axis=_axis_name, **_TICK_STY_3D_SINGLE)
    # legend carries only the colour groups; packet size is labelled by the on-plot p_trans notes (the yoly K-at-tip idiom), so it is not duplicated here
    _h_g, _l_g = _tr_legend(_groups, _colors, group_col, group_labels)
    render_footer_legend(_regions["footer_ax"], _h_g, _l_g,
                         ncol=len(_groups), compact=True)
    _save_figure(_fig, file_path, fname or "transfer_coefs_3d", verbose=verbose)
    return _fig
