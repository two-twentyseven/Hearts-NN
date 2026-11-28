"""Uniform random legal play and pass."""

from __future__ import annotations

import random

from hearts.state import GameState


def random_pass_cards(hand: list, rng: random.Random | None = None) -> list:
    rng = rng or random.Random()
    return rng.sample(hand, 3)


def random_play(state: GameState, rng: random.Random | None = None):
    rng = rng or random.Random()
    legal = state.legal_moves_for()
    if not legal:
        return None
    return rng.choice(legal)
