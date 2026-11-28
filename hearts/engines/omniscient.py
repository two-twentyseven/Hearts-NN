"""Perfect-information engine: trained PerfectNet + tree search."""

from __future__ import annotations

from hearts.perfect.agent import shared_bot
from hearts.state import GameState


def omniscient_play(state: GameState, n_simulations: int | None = None):
    """Play with the shared omniscient bot.

    Reads every hand directly (no history). ``n_simulations`` overrides the
    server default for this move (0 is one network evaluation).
    """
    return shared_bot().play(state, n_simulations=n_simulations)


def omniscient_pass_cards(hand: list) -> list:
    return shared_bot().pass_cards(hand)
