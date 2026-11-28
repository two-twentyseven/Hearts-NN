"""Exact solvers on a fully known deal (ground truth for search and tests).

Two regimes, matching :mod:`hearts.perfect.regimes`:

``versus(target)``
    The target seat minimizes its own final round points; the other three
    maximize them. Two-player zero-sum, solved by alpha-beta with a
    transposition table and rank-equivalence move reduction (C code).
``self_interest``
    Every seat minimizes own points minus the table mean (MaxN). Equivalent
    integer key: ``4 p_i − sum(p)``. Ties prefer a moon (larger round sum) over
    a 26-point split, then the lexicographically smaller score vector. The
    ``seat`` argument is kept as the transposition-table root tag. Solved by
    backward induction with a transposition table.

All values are **final round points** (after the moon rule), 0..26.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from hearts.perfect import _fast
from hearts.perfect.encode import normalize_scores, relative_round_points
from hearts.perfect.fast import FastState, REGIME_SELF_INTEREST, REGIME_VERSUS, regime_id
from hearts.rules import NUM_PLAYERS

DEFAULT_NODE_LIMIT = 20_000_000


def tt_bits_for(state: FastState) -> int:
    """Transposition-table size that fits the position: tiny tables for endgames
    (allocation dominates there), large ones for long solves."""
    left = state.cards_left
    if left <= 16:
        return 12
    if left <= 24:
        return 17
    if left <= 32:
        return 21
    return 23


@dataclass
class SolveResult:
    regime: int
    seat: int  # versus target, or MaxN tie-break root
    points: np.ndarray  # (4,) final points; NaN where the regime leaves a seat undefined (versus: non-targets)
    nodes: int
    complete: bool

    @property
    def z(self) -> np.ndarray:
        """Normalized value per seat in [-1, 1] (NaN preserved)."""
        out = np.full(NUM_PLAYERS, np.nan, dtype=np.float32)
        for p in range(NUM_PLAYERS):
            if not np.isnan(self.points[p]):
                out[p] = 1.0 - 2.0 * (self.points[p] / 26.0)
        return out


@dataclass
class MoveValues:
    regime: int
    seat: int
    acting: int
    # Per legal card: the acting player's objective expressed as "cost to minimize".
    cost: dict[int, float]
    # Per legal card: raw final points vector (NaN for undefined seats under versus).
    points: dict[int, np.ndarray]
    nodes: int
    complete: bool
    optimal: set[int] = field(default_factory=set)

    def regret(self, card_id: int) -> float:
        return float(self.cost[card_id] - min(self.cost.values()))

    @property
    def best_cost(self) -> float:
        return float(min(self.cost.values()))


def _regime(regime: int | str) -> int:
    return regime_id(regime) if isinstance(regime, str) else int(regime)


def solve(
    state: FastState,
    regime: int | str,
    seat: int | None = None,
    *,
    node_limit: int = DEFAULT_NODE_LIMIT,
) -> SolveResult:
    """Exact value of ``state``. ``seat`` is the versus target (default: player to move)
    or the MaxN tie-break root (default: player to move)."""
    r = _regime(regime)
    seat = state.to_move if seat is None else seat
    if state.is_over:
        pts = np.asarray(state.final_scores(), dtype=np.float64)
        if r == REGIME_VERSUS:
            masked = np.full(NUM_PLAYERS, np.nan)
            masked[seat] = pts[seat]
            pts = masked
        return SolveResult(r, seat, pts, 0, True)
    if r == REGIME_VERSUS:
        v, nodes, complete = _fast.solve_versus(state, seat, node_limit, tt_bits_for(state))
        pts = np.full(NUM_PLAYERS, np.nan)
        pts[seat] = v
        return SolveResult(r, seat, pts, int(nodes), bool(complete))
    v, nodes, complete = _fast.solve_maxn(state, seat, node_limit, tt_bits_for(state))
    return SolveResult(r, seat, np.asarray(v, dtype=np.float64), int(nodes), bool(complete))


def solve_moves(
    state: FastState,
    regime: int | str,
    seat: int | None = None,
    *,
    node_limit: int = DEFAULT_NODE_LIMIT,
) -> MoveValues:
    """Exact value of every legal root move, plus the acting player's regret per move."""
    r = _regime(regime)
    if state.is_over:
        raise ValueError("round is over")
    acting = state.to_move
    seat = acting if seat is None else seat
    cost: dict[int, float] = {}
    points: dict[int, np.ndarray] = {}
    if r == REGIME_VERSUS:
        d, nodes, complete = _fast.solve_versus_moves(state, seat, node_limit, tt_bits_for(state))
        for card, v in d.items():
            pts = np.full(NUM_PLAYERS, np.nan)
            pts[seat] = v
            points[card] = pts
            cost[card] = float(v) if acting == seat else -float(v)
    else:
        d, nodes, complete = _fast.solve_maxn_moves(state, seat, node_limit, tt_bits_for(state))
        for card, v in d.items():
            pts = np.asarray(v, dtype=np.float64)
            points[card] = pts
            cost[card] = float(relative_round_points(pts)[acting])
    mv = MoveValues(r, seat, acting, cost, points, int(nodes), bool(complete))
    if cost:
        best = min(cost.values())
        mv.optimal = {c for c, v in cost.items() if v <= best + 1e-9}
    return mv


def solve_z(state: FastState, regime: int | str, seat: int, *, node_limit: int = DEFAULT_NODE_LIMIT) -> np.ndarray | None:
    """Normalized (4,) value for search leaves, or None when the node limit was hit.

    Under ``versus`` only the target entry is exact; the other seats are filled
    with their points-so-far (search never reads them in that regime).
    """
    res = solve(state, regime, seat, node_limit=node_limit)
    if not res.complete:
        return None
    z = res.z
    if np.isnan(z).any():
        fallback = normalize_scores(state.round_points())
        z = np.where(np.isnan(z), fallback, z).astype(np.float32)
    return z


__all__ = [
    "DEFAULT_NODE_LIMIT",
    "MoveValues",
    "REGIME_SELF_INTEREST",
    "REGIME_VERSUS",
    "SolveResult",
    "solve",
    "solve_moves",
    "solve_z",
]
