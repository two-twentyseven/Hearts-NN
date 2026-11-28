"""Strength measurement against exact solutions.

A *bank* is a fixed, seeded set of positions with ``k`` cards per hand (any
point inside the trick), each solved exactly for three views of the acting seat:

``self_interest``  everyone minimizes own points minus the table mean (MaxN)
``defend``         versus(actor): the other three gang up on the actor
``attack``         versus(other): the actor is one of three attackers of a target

For every view the oracle stores the exact cost of every legal card from the
actor's point of view, so an agent's move can be scored by **regret** (points
given away versus the best card) and by whether it was optimal. Agents may also
report a predicted final-points vector, which is scored against the exact value.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import pickle
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import torch

from hearts.perfect import fast
from hearts.perfect.fast import FastState
from hearts.perfect.regimes import Regime
from hearts.perfect.solver import solve_moves
from hearts.rules import NUM_PLAYERS

VIEWS = ("self_interest", "defend", "attack")
DEFAULT_ORACLE_DIR = Path("artifacts/perfect/oracle")
BLUNDER_POINTS = 3.0
# Bump when MaxN / self_interest cost changes; stale pickles are rebuilt.
BANK_FORMAT = 2


# ----------------------------------------------------------------------------- banks
@dataclass
class OraclePosition:
    state: FastState
    acting: int
    view: str
    regime_kind: int
    regime_target: int
    cost: dict[int, float]  # actor's cost (points, lower is better) per legal card id
    exact_points: list[float]  # (4,) final points under optimal play; NaN where undefined

    @property
    def regime(self) -> Regime:
        return Regime(self.regime_kind, self.regime_target)

    @property
    def best_cost(self) -> float:
        return min(self.cost.values())

    @property
    def optimal(self) -> set[int]:
        b = self.best_cost
        return {c for c, v in self.cost.items() if v <= b + 1e-9}

    def regret(self, card_id: int) -> float:
        return float(self.cost[card_id] - self.best_cost)

    def relevant_points(self) -> float:
        """The exact quantity a value estimate should be compared to (actor's own points, or
        the target's points in a versus view)."""
        seat = self.regime_target if self.regime.is_versus else self.acting
        return float(self.exact_points[seat])


@dataclass
class Bank:
    cards_per_hand: int
    n: int
    seed: int
    positions: list[OraclePosition]  # len = n * len(views)
    views: tuple[str, ...] = VIEWS
    solve_seconds: float = 0.0
    format_version: int = BANK_FORMAT

    @property
    def label(self) -> str:
        return f"k{self.cards_per_hand}"

    def by_view(self, view: str) -> list[OraclePosition]:
        return [p for p in self.positions if p.view == view]


def sample_positions(cards_per_hand: int, n: int, seed: int) -> list[FastState]:
    """Seeded random-play positions with ``cards_per_hand`` cards in the largest hand,
    at a random point inside the trick, and at least two legal cards."""
    rng = np.random.default_rng(seed)
    out: list[FastState] = []
    deal_seed = seed * 1_000_003
    while len(out) < n:
        offset = int(rng.integers(NUM_PLAYERS))  # 0 = trick boundary, 1..3 = mid-trick
        stop = cards_per_hand * NUM_PLAYERS - offset
        fs = fast.random_playout(fast.new_hold_round_fast(seed=deal_seed), deal_seed, stop)
        deal_seed += 1
        if fs.is_over or fs.cards_left != stop:
            continue
        if len(fs.legal_moves()) < 2:
            continue
        out.append(fs)
    return out


def _solve_views(args: tuple[FastState, int, int]) -> list[OraclePosition]:
    fs, attack_target_offset, node_limit = args
    acting = fs.to_move
    out = []
    for view in VIEWS:
        if view == "self_interest":
            regime = Regime.self_interest()
        elif view == "defend":
            regime = Regime.versus(acting)
        else:
            regime = Regime.versus((acting + attack_target_offset) % NUM_PLAYERS)
        mv = solve_moves(fs, regime.kind, regime.solver_seat(acting), node_limit=node_limit)
        if not mv.complete:
            return []  # too hard for the budget (rare MaxN blow-ups); the bank skips this position
        # Exact value under optimal play = points vector of an optimal move.
        best = min(mv.optimal)
        out.append(
            OraclePosition(
                state=fs,
                acting=acting,
                view=view,
                regime_kind=regime.kind,
                regime_target=regime.target,
                cost=dict(mv.cost),
                exact_points=[float(x) for x in mv.points[best]],
            )
        )
    return out


def build_bank(
    cards_per_hand: int,
    n: int,
    seed: int,
    *,
    workers: int = 1,
    node_limit: int = 400_000_000,
    progress: bool = False,
) -> Bank:
    # Over-sample so that positions the solver cannot finish within ``node_limit`` can be skipped
    # while the bank still holds ``n`` positions; the first ``n`` solvable ones (in sample order) are kept.
    states = sample_positions(cards_per_hand, n + max(4, n // 8), seed)
    rng = np.random.default_rng(seed + 1)
    jobs = [(fs, 1 + int(rng.integers(NUM_PLAYERS - 1)), node_limit) for fs in states]
    t0 = time.time()
    positions: list[OraclePosition] = []
    solved = skipped = 0

    def take(res: list[OraclePosition]) -> bool:
        nonlocal solved, skipped
        if not res:
            skipped += 1
            return solved < n
        positions.extend(res)
        solved += 1
        if progress and solved % 50 == 0:
            print(f"  solved {solved}/{n} positions (k={cards_per_hand})", flush=True)
        return solved < n

    if workers <= 1:
        for job in jobs:
            if not take(_solve_views(job)):
                break
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(min(workers, len(jobs))) as pool:
            for res in pool.imap(_solve_views, jobs, chunksize=1):
                if not take(res):
                    pool.terminate()
                    break
    if progress and skipped:
        print(f"  skipped {skipped} unsolvable positions (k={cards_per_hand})", flush=True)
    return Bank(cards_per_hand, len(positions) // len(VIEWS), seed, positions, VIEWS, time.time() - t0)


def bank_path(directory: Path | str, cards_per_hand: int, n: int, seed: int) -> Path:
    return Path(directory) / f"bank_k{cards_per_hand}_n{n}_seed{seed}.pkl"


def load_or_build_bank(
    cards_per_hand: int,
    n: int,
    seed: int,
    *,
    directory: Path | str = DEFAULT_ORACLE_DIR,
    workers: int = 1,
    progress: bool = False,
) -> Bank:
    path = bank_path(directory, cards_per_hand, n, seed)
    if path.exists():
        with path.open("rb") as f:
            bank = pickle.load(f)
        if getattr(bank, "format_version", 1) == BANK_FORMAT:
            return bank
    bank = build_bank(cards_per_hand, n, seed, workers=workers, progress=progress)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(bank, f)
    return bank


# ----------------------------------------------------------------------------- agents
class StrengthAgent(Protocol):
    name: str

    def act(self, state: FastState, regime: Regime) -> tuple[int, np.ndarray | None]:
        """Return ``(card_id, predicted_points)`` for the player to move; ``predicted_points``
        is an absolute-seat (4,) vector of predicted final points, or None. Return
        ``(-1, None)`` when the agent does not support this regime."""


class OracleAgent:
    """Plays an exact-optimal card; the reference point for the metrics."""

    name = "oracle"

    def act(self, state: FastState, regime: Regime) -> tuple[int, np.ndarray | None]:
        mv = solve_moves(state, regime.kind, regime.solver_seat(state.to_move))
        pts = mv.points[min(mv.optimal)]
        return min(mv.optimal), np.asarray(pts, dtype=np.float64)


class RandomStrengthAgent:
    name = "random"

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, state: FastState, regime: Regime) -> tuple[int, np.ndarray | None]:
        legal = state.legal_moves()
        return int(legal[self.rng.integers(len(legal))]), None


@dataclass(frozen=True)
class StrengthSpec:
    """Picklable agent description so worker processes can rebuild it."""

    kind: str  # "policy" | "mcts" | "oracle" | "random"
    checkpoint: str | None = None
    sims: int = 0
    options: tuple[tuple[str, object], ...] = ()

    @property
    def label(self) -> str:
        if self.kind in ("oracle", "random"):
            return self.kind
        name = Path(self.checkpoint).stem if self.checkpoint else "?"
        if self.kind == "policy":
            return f"policy[{name}]"
        opts = "".join(f",{k}={v}" for k, v in self.options)
        return f"{self.kind}{self.sims}[{name}{opts}]"

    def opts(self) -> dict:
        return dict(self.options)


def build_strength_agent(spec: StrengthSpec) -> StrengthAgent:
    if spec.kind == "oracle":
        return OracleAgent()
    if spec.kind == "random":
        return RandomStrengthAgent()
    if spec.checkpoint is None:
        raise ValueError(f"{spec.kind} needs a checkpoint")
    from hearts.perfect.agents import strength_agent_from_checkpoint

    return strength_agent_from_checkpoint(spec)


# ----------------------------------------------------------------------------- metrics
@dataclass
class ViewMetrics:
    bank: str
    view: str
    agent: str
    n: int
    optimal_rate: float
    mean_regret: float
    max_regret: float
    blunder_rate: float  # regret >= BLUNDER_POINTS
    value_mae: float | None  # points, acting seat (or target under versus); None when no values
    seconds_per_decision: float
    regrets: list[float] = field(default_factory=list)

    def row(self) -> str:
        v = "   -  " if self.value_mae is None else f"{self.value_mae:6.2f}"
        return (
            f"{self.bank:>4} {self.view:<13} {self.agent:<34} n={self.n:<4d} "
            f"opt {100 * self.optimal_rate:5.1f}%  regret {self.mean_regret:5.3f}  "
            f"max {self.max_regret:4.1f}  blunder {100 * self.blunder_rate:4.1f}%  "
            f"vmae {v}  {1e3 * self.seconds_per_decision:7.1f} ms"
        )


def _evaluate_positions(agent: StrengthAgent, positions: list[OraclePosition]) -> tuple[list[float], list[float], float, int]:
    regrets: list[float] = []
    value_errs: list[float] = []
    t0 = time.perf_counter()
    unsupported = 0
    for pos in positions:
        card, pts = agent.act(pos.state, pos.regime)
        if card < 0:
            unsupported += 1
            continue
        if card not in pos.cost:
            raise ValueError(f"{agent.name} played illegal card {card}")
        regrets.append(pos.regret(card))
        if pts is not None:
            seat = pos.regime_target if pos.regime.is_versus else pos.acting
            value_errs.append(abs(float(pts[seat]) - pos.relevant_points()))
    return regrets, value_errs, time.perf_counter() - t0, unsupported


def summarize_view(bank: str, view: str, agent_name: str, regrets: list[float], value_errs: list[float], seconds: float) -> ViewMetrics | None:
    if not regrets:
        return None
    r = np.asarray(regrets)
    return ViewMetrics(
        bank=bank,
        view=view,
        agent=agent_name,
        n=len(regrets),
        optimal_rate=float(np.mean(r <= 1e-9)),
        mean_regret=float(r.mean()),
        max_regret=float(r.max()),
        blunder_rate=float(np.mean(r >= BLUNDER_POINTS)),
        value_mae=float(np.mean(value_errs)) if value_errs else None,
        seconds_per_decision=seconds / len(regrets),
        regrets=[float(x) for x in regrets],
    )


_W_AGENT: StrengthAgent | None = None
_W_SPEC: StrengthSpec | None = None


def _eval_worker_init(spec: StrengthSpec) -> None:
    global _W_AGENT, _W_SPEC
    torch.set_num_threads(1)
    _W_SPEC = spec
    _W_AGENT = build_strength_agent(spec)


def _eval_worker(job: tuple[int, list[OraclePosition]]) -> tuple[int, list[float], list[float], float, int]:
    idx, positions = job
    assert _W_AGENT is not None
    regrets, errs, secs, unsupported = _evaluate_positions(_W_AGENT, positions)
    return idx, regrets, errs, secs, unsupported


def evaluate_bank(
    spec: StrengthSpec,
    bank: Bank,
    *,
    views: tuple[str, ...] = VIEWS,
    workers: int = 1,
    chunk: int = 16,
) -> list[ViewMetrics]:
    """Score one agent on every view of one bank; returns one ViewMetrics per supported view."""
    out: list[ViewMetrics] = []
    if workers <= 1:
        agent = build_strength_agent(spec)
        for view in views:
            regrets, errs, secs, _ = _evaluate_positions(agent, bank.by_view(view))
            m = summarize_view(bank.label, view, spec.label, regrets, errs, secs)
            if m is not None:
                out.append(m)
        return out
    jobs = []
    for vi, view in enumerate(views):
        pos = bank.by_view(view)
        for start in range(0, len(pos), chunk):
            jobs.append((vi, pos[start : start + chunk]))
    per_view: dict[int, tuple[list[float], list[float], float]] = {vi: ([], [], 0.0) for vi in range(len(views))}
    ctx = mp.get_context("spawn")
    with ctx.Pool(min(workers, len(jobs)), initializer=_eval_worker_init, initargs=(spec,)) as pool:
        for vi, regrets, errs, secs, _ in pool.imap_unordered(_eval_worker, jobs):
            per_view[vi][0].extend(regrets)
            per_view[vi][1].extend(errs)
            per_view[vi] = (per_view[vi][0], per_view[vi][1], per_view[vi][2] + secs)
    for vi, view in enumerate(views):
        regrets, errs, secs = per_view[vi]
        m = summarize_view(bank.label, view, spec.label, regrets, errs, secs)
        if m is not None:
            out.append(m)
    return out


def default_workers() -> int:
    return max(1, (os.cpu_count() or 2) - 1)


# ----------------------------------------------------------------------------- report
@dataclass
class StrengthReport:
    created: str
    banks: list[dict]
    metrics: list[ViewMetrics]
    arena: list[dict] = field(default_factory=list)
    notes: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return {
            "created": self.created,
            "banks": self.banks,
            "metrics": [{k: v for k, v in asdict(m).items() if k != "regrets"} for m in self.metrics],
            "arena": self.arena,
            "notes": self.notes,
        }

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=1))
        return path

    def table(self) -> str:
        lines = [m.row() for m in sorted(self.metrics, key=lambda m: (m.bank, m.view, m.agent))]
        return "\n".join(lines)


def monotonic_in_search(metrics: list[ViewMetrics], tolerance: float = 0.0) -> list[str]:
    """Check that for every (bank, view, family) mean regret does not increase with more simulations.
    Returns human-readable violations."""
    groups: dict[tuple[str, str, str], list[tuple[int, float]]] = {}
    for m in metrics:
        if "[" not in m.agent:
            continue
        family, rest = m.agent.split("[", 1)
        digits = "".join(ch for ch in family if ch.isdigit())
        if not digits:
            continue
        sims = int(digits)
        key = (m.bank, m.view, family.rstrip("0123456789") + "[" + rest)
        groups.setdefault(key, []).append((sims, m.mean_regret))
    violations = []
    for key, pairs in groups.items():
        pairs.sort()
        for (s0, r0), (s1, r1) in zip(pairs, pairs[1:]):
            if r1 > r0 + tolerance:
                violations.append(f"{key[0]} {key[1]} {key[2]}: regret {r0:.3f}@{s0} -> {r1:.3f}@{s1}")
    return violations


def ci95(values: list[float]) -> float:
    if len(values) < 2:
        return float("nan")
    return 1.96 * float(np.std(values, ddof=1)) / math.sqrt(len(values))


__all__ = [
    "BANK_FORMAT",
    "BLUNDER_POINTS",
    "Bank",
    "DEFAULT_ORACLE_DIR",
    "OracleAgent",
    "OraclePosition",
    "RandomStrengthAgent",
    "StrengthAgent",
    "StrengthReport",
    "StrengthSpec",
    "VIEWS",
    "ViewMetrics",
    "bank_path",
    "build_bank",
    "build_strength_agent",
    "ci95",
    "default_workers",
    "evaluate_bank",
    "load_or_build_bank",
    "monotonic_in_search",
    "sample_positions",
    "summarize_view",
]
