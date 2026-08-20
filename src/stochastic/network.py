# -*- coding: utf-8 -*-
"""
Module network.py
=================

Monte-Carlo registry-resolution simulation for the CS-2 SASR Network perspective, the stochastic counterpart of the closed-form `src.analytic.peers`. It adapts the
mobility walk from the reference simulation (the plotting and dimensional-coefficient code is dropped) and returns, per mobility composition, the
realised hop count `N_h` a registry lookup traverses and the wired / wireless split of that path.

Peers are placed uniformly in a circular area, the mobile ones walk each step, and
a distance-cut-off graph is built. A request starts at a random gateway and is
forwarded peer to peer through the mesh: each visited peer resolves the
service-registry lookup with probability `hit_prob` (the per-node registry-hit
probability `SR%`, read from the Components `CMR` routing split), and the forwarding
stops at the first resolving peer or at the Cabrera 5-hop maximum. The number of
vertices on that path is `N_h`; lower `SR%` (the E1 unforeseen-event collapse from
0.60 to 0.10) means more peers must be asked, so the path lengthens and `N_h` rises.
This is the transfer-layer (V-dimension) quantity the dimensional `psi_dist`
coefficient consumes (the config `N_{h}` setpoint is a `0.0` placeholder).

The same forwarding path is classified hop by hop for the wired fraction (a hop is
wired only when both endpoints are stationary); the Network perspective applies that
fraction to the config hop distance `l_hop` to get `l_s` / `l_m` / `t_prop`, while
the transfer time / availability (`R_eff`, `A_net`, `t_trans`) stay closed-form.

The walk is seeded (`seed` from `data/config/method/stochastic.json`), so the result
is reproducible: same `(n_s, n_m, hit_prob, seed)` gives the same reading.

Public API:
    - `SplitResult` the realised hop-count + wired-fraction summary (immutable).
    - `simulate_split(n_s, n_m, *, hit_prob, seed, steps, n_total, max_hops)` -> `SplitResult` (cached, reproducible).
"""
# native python modules
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import List, NamedTuple, Tuple

# scientific stack
import networkx as nx
import numpy as np

# circular deployment area (Cabrera smart-city footprint, 2 km^2) and its radius
_AREA_M2 = 2_000_000.0
_RADIUS = float(np.sqrt(_AREA_M2 / np.pi))

# mobility: walk speed band (m/s) and the per-step time increment (s)
_U_MOB_MIN = 2.70
_U_MOB_MAX = 13.80
_DT = 1.0

# graph edge admission: a link exists between two peers within [_L_MIN, _MAX_DIST] m
_L_MIN = 100.0
_MAX_DIST = 400.0

# default peer population + walk length (demo setpoints)
_N_TOTAL = 500
_STEPS = 60

# Cabrera 2018 §VI.B reported maximum: a registry lookup is forwarded at most 5 hops
# before dissemination ends (the `CMW` p_dismiss terminal), so N_h tops out near 6 vertices
_MAX_HOPS = 5

_STATIONARY = "stationary"
_MOBILE = "mobile"


class SplitResult(NamedTuple):
    """**SplitResult** the realised wired / wireless path split for one composition.

    Attributes:
        frac_wired (float): mean realised wired fraction `l_s / (l_s + l_m)` over the walk.
        frac_wired_std (float): standard deviation of the per-step wired fraction.
        n_h_mean (float): mean path vertex count (hops + 1).
        n_paths (int): number of steps that produced a usable path.
    """

    frac_wired: float
    frac_wired_std: float
    n_h_mean: float
    n_paths: int


@dataclass
class _Peer:
    """**_Peer** one network node in the mobility walk.

    Attributes:
        kind (str): `stationary` or `mobile`.
        x (float): x coordinate in metres.
        y (float): y coordinate in metres.
        speed (float): walk speed in m/s (0 for a stationary peer).
        heading (np.ndarray): unit direction vector for the next step.
    """

    kind: str
    x: float
    y: float
    speed: float = 0.0
    heading: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0]))

    @property
    def pos(self) -> np.ndarray:
        """*pos()* the peer's `(x, y)` position as an array."""
        return np.array([self.x, self.y])


def _sample_in_circle(radius: float, rng: np.random.Generator) -> Tuple[float, float]:
    """*_sample_in_circle()* a uniformly random point inside a disc of the given radius.

    Args:
        radius (float): disc radius in metres.
        rng (np.random.Generator): seeded random generator.

    Returns:
        Tuple[float, float]: `(x, y)` coordinates in metres.
    """
    _angle = rng.uniform(0.0, 2.0 * np.pi)
    _r = radius * np.sqrt(rng.uniform(0.0, 1.0))
    return _r * np.cos(_angle), _r * np.sin(_angle)


def _build_peers(n_s: int, n_m: int, rng: np.random.Generator) -> List[_Peer]:
    """*_build_peers()* place `n_s` stationary and `n_m` mobile peers in the area.

    Args:
        n_s (int): stationary peer count.
        n_m (int): mobile peer count.
        rng (np.random.Generator): seeded random generator.

    Returns:
        List[_Peer]: the placed peers (stationary first, then mobile).
    """
    _peers: List[_Peer] = []
    for _i in range(n_s):
        _x, _y = _sample_in_circle(_RADIUS, rng)
        _peers.append(_Peer(_STATIONARY, _x, _y, 0.0))
    for _i in range(n_m):
        _x, _y = _sample_in_circle(_RADIUS, rng)
        _speed = rng.uniform(_U_MOB_MIN, _U_MOB_MAX)
        _angle = rng.uniform(0.0, 2.0 * np.pi)
        _heading = np.array([np.cos(_angle), np.sin(_angle)])
        _peers.append(_Peer(_MOBILE, _x, _y, _speed, _heading))
    return _peers


def _advance_peers(peers: List[_Peer], rng: np.random.Generator) -> None:
    """*_advance_peers()* move every mobile peer one step, reflecting at the area boundary.

    Args:
        peers (List[_Peer]): the peers to advance (stationary peers are untouched).
        rng (np.random.Generator): seeded random generator (new heading on a boundary hit).
    """
    for _p in peers:
        if _p.kind == _STATIONARY:
            continue
        _disp = _p.speed * _DT * _p.heading
        _nx = _p.x + _disp[0]
        _ny = _p.y + _disp[1]
        if np.sqrt(_nx * _nx + _ny * _ny) > _RADIUS:
            _angle = rng.uniform(0.0, 2.0 * np.pi)
            _p.heading = np.array([np.cos(_angle), np.sin(_angle)])
            _nx = _p.x + _p.speed * _DT * _p.heading[0]
            _ny = _p.y + _p.speed * _DT * _p.heading[1]
        _p.x = _nx
        _p.y = _ny


def _build_graph(peers: List[_Peer]) -> nx.Graph:
    """*_build_graph()* the distance-cut-off connectivity graph for the current positions.

    An edge joins two peers when their separation is within `[_L_MIN, _MAX_DIST]` metres (the cut-off keeps the path search local), weighted by the separation. The pairwise distances are computed vectorised (a broadcast over the `(N, 2)` position array) so the full population stays tractable.

    Args:
        peers (List[_Peer]): the peers at this step.

    Returns:
        nx.Graph: the weighted connectivity graph (node id = peer index).
    """
    _g = nx.Graph()
    for _i, _p in enumerate(peers):
        _g.add_node(_i, kind=_p.kind)
    _pos = np.array([[_p.x, _p.y] for _p in peers], dtype=float)
    _diff = _pos[:, None, :] - _pos[None, :, :]
    _dist = np.sqrt(np.sum(_diff * _diff, axis=2))
    _iu, _ju = np.triu_indices(len(peers), k=1)
    _du = _dist[_iu, _ju]
    _in_band = (_du >= _L_MIN) & (_du <= _MAX_DIST)
    for _i, _j, _d in zip(_iu[_in_band], _ju[_in_band], _du[_in_band]):
        _g.add_edge(int(_i), int(_j), weight=float(_d))
    return _g


def _forward_until_resolved(graph: nx.Graph, peers: List[_Peer], src: int,
                            hit_prob: float, max_hops: int,
                            rng: np.random.Generator) -> Tuple[int, float, float]:
    """*_forward_until_resolved()* forward a registry lookup peer to peer until it resolves.

    From the source gateway the request hops to a random unvisited neighbour; each newly visited peer resolves the lookup with probability `hit_prob` (the per-node registry-hit probability `SR%`). Forwarding stops at the first resolving peer, when the chain runs out of fresh neighbours, or at the `max_hops` ceiling. Each traversed edge is classified wired (both endpoints stationary) or wireless.

    Args:
        graph (nx.Graph): the connectivity graph for this step.
        peers (List[_Peer]): the peers (indexed by node id).
        src (int): the source gateway node id.
        hit_prob (float): per-peer probability the lookup resolves (`SR%`).
        max_hops (int): the forwarding ceiling (Cabrera 5-hop maximum).
        rng (np.random.Generator): seeded generator.

    Returns:
        Tuple[int, float, float]: `(n_h, l_s, l_m)` the path vertex count and its wired / wireless lengths in metres.
    """
    _visited = {src}
    _chain = [src]
    _l_s = 0.0
    _l_m = 0.0
    _current = src
    for _hop in range(max_hops):
        _fresh = [_n for _n in graph.neighbors(_current) if _n not in _visited]
        if len(_fresh) == 0:
            break
        _nxt = int(rng.choice(_fresh))
        _d = float(graph[_current][_nxt]["weight"])
        if peers[_current].kind == _STATIONARY and peers[_nxt].kind == _STATIONARY:
            _l_s += _d
        else:
            _l_m += _d
        _visited.add(_nxt)
        _chain.append(_nxt)
        if rng.random() < hit_prob:
            break
        _current = _nxt
    return len(_chain), _l_s, _l_m


@lru_cache(maxsize=None)
def simulate_split(n_s: int, n_m: int, *,
                   hit_prob: float = 0.60,
                   seed: int = 42,
                   steps: int = _STEPS,
                   n_total: int = _N_TOTAL,
                   max_hops: int = _MAX_HOPS) -> SplitResult:
    """*simulate_split()* realised hop count + wired fraction for one composition and registry-hit probability.

    Runs the seeded mobility walk for `steps` steps; at each step a registry lookup starts at a random gateway and is forwarded peer to peer until a visited peer resolves it (probability `hit_prob`) or the `max_hops` ceiling is reached (`_forward_until_resolved`). The path vertex count `N_h` and its wired fraction `l_s / (l_s + l_m)` are averaged over the steps. Lower `hit_prob` (the E1 registry collapse from 0.60 to 0.10) lengthens the forwarding chain, raising `N_h`. The composition `(n_s, n_m)` is scaled to the `n_total` population (the demo runs at 500 peers). The result is cached per `(n_s, n_m, hit_prob, seed, steps, n_total, max_hops)`.

    Args:
        n_s (int): stationary share of the composition (e.g. 70 for 70 %).
        n_m (int): mobile share of the composition (e.g. 30 for 30 %).
        hit_prob (float): per-peer registry-hit probability `SR%` (from the Components CMR split). Defaults to 0.60 (baseline).
        seed (int): random seed (reproducibility; from `stochastic.json`). Defaults to 42.
        steps (int): number of mobility / routing steps to average over. Defaults to 60.
        n_total (int): peer population the composition is scaled to. Defaults to 500.
        max_hops (int): the forwarding ceiling (Cabrera 5-hop maximum). Defaults to 5.

    Returns:
        SplitResult: the mean realised wired fraction, its spread, the mean hop count `N_h`, and the usable-step count.
    """
    _share = n_s + n_m
    if _share <= 0:
        return SplitResult(1.0, 0.0, 2.0, 0)
    _ns_scaled = int(round(n_total * n_s / _share))
    _nm_scaled = n_total - _ns_scaled

    _rng = np.random.default_rng(seed)
    _peers = _build_peers(_ns_scaled, _nm_scaled, _rng)

    _fracs: List[float] = []
    _hops: List[int] = []
    for _step in range(steps):
        _advance_peers(_peers, _rng)
        _graph = _build_graph(_peers)
        if _graph.number_of_edges() == 0:
            continue
        _ids = list(_graph.nodes)
        _src = int(_rng.choice(_ids))
        if _graph.degree(_src) == 0:
            continue
        _n_h, _l_s, _l_m = _forward_until_resolved(_graph, _peers, _src, hit_prob, max_hops, _rng)
        _total = _l_s + _l_m
        if _total <= 0.0:
            continue
        _fracs.append(_l_s / _total)
        _hops.append(_n_h)

    if len(_fracs) == 0:
        # disconnected walk: fall back to the closed-form stationary-pair fraction
        _f_s = n_s / _share
        return SplitResult(_f_s * _f_s, 0.0, 2.0, 0)
    _arr = np.array(_fracs, dtype=float)
    return SplitResult(float(_arr.mean()), float(_arr.std()),
                       float(np.mean(_hops)), int(len(_fracs)))
