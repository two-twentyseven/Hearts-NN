"""Opponent regimes: who is trying to do what inside a fully known deal.

A regime is a 4x4 utility matrix ``U``: row ``p`` holds the weights that seat
``p`` puts on each seat's normalized value. Seat ``p`` picks moves that maximize
``U[p] @ values``. The value head itself stays on raw per-seat z; only the
decision rule mixes seats.

``self_interest``  U = I − (1/4) 11ᵀ. Every seat maximizes zᵢ − mean(z), i.e.
                   minimizes own points minus the table mean. That is the unique
                   linear mix of own score and table mean that makes a moon at
                   0 beat a flat 0, a moon victim at 26 beat hogging 25, and a
                   QS-stop at 13 equal a moon victim (eating the QS is never a
                   strict improvement unless the shooter already has every heart).
``versus(target)`` The target maximizes its own value; the other three
                   minimize it (a coalition against one seat). From the
                   target's chair this is the classic paranoid search.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hearts.perfect.fast import REGIME_SELF_INTEREST, REGIME_VERSUS
from hearts.rules import NUM_PLAYERS

REGIME_KIND_NAMES = {REGIME_SELF_INTEREST: "self_interest", REGIME_VERSUS: "versus"}


@dataclass(frozen=True)
class Regime:
    kind: int = REGIME_SELF_INTEREST
    target: int = 0  # absolute seat; only meaningful for versus

    @staticmethod
    def self_interest() -> "Regime":
        return Regime(REGIME_SELF_INTEREST, 0)

    @staticmethod
    def versus(target: int) -> "Regime":
        return Regime(REGIME_VERSUS, int(target) % NUM_PLAYERS)

    @staticmethod
    def from_name(name: str, root: int = 0, target: int | None = None) -> "Regime":
        """``"self_interest"``, ``"versus"`` (target defaults to ``root``), or the legacy ``"paranoid"``."""
        if name == "self_interest":
            return Regime.self_interest()
        if name in ("versus", "paranoid"):
            return Regime.versus(root if target is None else target)
        raise ValueError(f"unknown regime {name!r}")

    @property
    def name(self) -> str:
        return REGIME_KIND_NAMES[self.kind]

    @property
    def is_versus(self) -> bool:
        return self.kind == REGIME_VERSUS

    def utility_matrix(self) -> np.ndarray:
        if self.kind == REGIME_SELF_INTEREST:
            # Maximize z_i − mean(z)  ≡  U = I − (1/4) 11ᵀ.
            u = np.full((NUM_PLAYERS, NUM_PLAYERS), -0.25, dtype=np.float64)
            np.fill_diagonal(u, 0.75)
            return u
        u = np.zeros((NUM_PLAYERS, NUM_PLAYERS), dtype=np.float64)
        u[:, self.target] = -1.0
        u[self.target, self.target] = 1.0
        return u

    def objective(self, values, acting: int) -> float:
        """Scalar the acting seat maximizes, from a (4,) absolute-seat value vector."""
        return float(self.utility_matrix()[acting] @ np.asarray(values, dtype=np.float64))

    def solver_seat(self, acting: int) -> int:
        """Seat argument for :mod:`hearts.perfect.solver` (versus target, or MaxN tie-break root)."""
        return self.target if self.is_versus else acting

    def encode_args(self) -> tuple[int, int]:
        return self.kind, self.target

    def describe(self, acting: int | None = None) -> str:
        if not self.is_versus:
            return "self_interest"
        if acting is None or acting == self.target:
            return f"versus(target={self.target})"
        return f"versus(target={self.target}, attacker={acting})"


__all__ = ["REGIME_KIND_NAMES", "REGIME_SELF_INTEREST", "REGIME_VERSUS", "Regime"]
