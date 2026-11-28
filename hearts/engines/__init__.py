"""Pluggable play engines: random, human heuristics, omniscient, puzzle."""

from __future__ import annotations

import random as py_random

from hearts.encode import encode_state
from hearts.engines.human import select_card, select_pass
from hearts.engines.kinds import (
    DEFAULT_DIFFICULTY,
    DIFFICULTIES,
    OMNISCIENT_DIFFICULTY,
    PUZZLE_DIFFICULTY,
)
from hearts.engines.omniscient import omniscient_pass_cards, omniscient_play
from hearts.engines.random import random_pass_cards, random_play
from hearts.legal import legal_mask_from_cards
from hearts.rules import NUM_PLAYERS
from hearts.state import GameState, Phase


def heuristic_play(state: GameState):
    """Pick a card with the unlearned heuristic bot from the public observation."""
    legal = state.legal_moves_for()
    if not legal:
        return None
    obs = encode_state(state, state.current_player)
    return select_card(obs, legal_mask_from_cards(legal))


def puzzle_play(state: GameState, hero: int = 0):
    """Play the card that leaves ``hero`` with as many points as this seat can give them.

    Same objective the benchmark uses. The human sits in seat 0.
    """
    from benchmarks.solve import choose_card

    legal = state.legal_moves_for()
    if not legal:
        return None
    return choose_card(state, hero)


def bot_pass_cards(
    hand: list,
    difficulty: str = DEFAULT_DIFFICULTY,
    rng: py_random.Random | None = None,
) -> list:
    if difficulty == "human":
        return select_pass(hand)
    if difficulty == OMNISCIENT_DIFFICULTY:
        return omniscient_pass_cards(hand)
    return random_pass_cards(hand, rng)


def bot_play(
    state: GameState,
    difficulty: str = DEFAULT_DIFFICULTY,
    rng: py_random.Random | None = None,
    n_simulations: int | None = None,
):
    if difficulty == "human":
        return heuristic_play(state)
    if difficulty == OMNISCIENT_DIFFICULTY:
        return omniscient_play(state, n_simulations=n_simulations)
    if difficulty == PUZZLE_DIFFICULTY:
        return puzzle_play(state, hero=0)
    return random_play(state, rng)


def advance_bots(
    state: GameState,
    human: int = 0,
    rng: py_random.Random | None = None,
    difficulty: str = DEFAULT_DIFFICULTY,
) -> GameState:
    """Advance non-human seats until the human must act."""
    rng = rng or py_random.Random()

    if state.phase is Phase.PASSING:
        for player in range(NUM_PLAYERS):
            if player == human:
                continue
            if player in state.pending_passes:
                continue
            cards = bot_pass_cards(state.hands[player], difficulty, rng)
            state = state.submit_pass(player, cards)
        return state

    if state.phase is Phase.PLAYING:
        safety = 0
        while state.phase is Phase.PLAYING and state.current_player != human:
            card = bot_play(state, difficulty, rng)
            if card is None:
                break
            state = state.play_card(state.current_player, card)
            safety += 1
            if safety > 52:
                break
        return state

    return state


def advance_one_bot(
    state: GameState,
    human: int = 0,
    rng: py_random.Random | None = None,
    difficulty: str = DEFAULT_DIFFICULTY,
    n_simulations: int | None = None,
) -> tuple[GameState, dict | None]:
    """Advance exactly one visible bot action."""
    rng = rng or py_random.Random()
    if state.phase is not Phase.PLAYING or state.current_player == human:
        return state, None

    player = state.current_player
    card = bot_play(state, difficulty, rng, n_simulations=n_simulations)
    if card is None:
        return state, None

    trick_before = list(state.current_trick)
    next_state = state.play_card(player, card)
    action = {
        "type": "play",
        "player": player,
        "card": card,
        "trick_winner": (
            next_state.trick_leader
            if len(trick_before) + 1 == NUM_PLAYERS
            else None
        ),
        "trick_cards": trick_before + [(player, card)],
    }
    return next_state, action


def advance_until_human(
    state: GameState,
    human: int = 0,
    rng: py_random.Random | None = None,
    difficulty: str = DEFAULT_DIFFICULTY,
) -> GameState:
    """Advance bots until the human must act or the phase requires user confirmation."""
    rng = rng or py_random.Random()

    if state.phase in (Phase.ROUND_OVER, Phase.GAME_OVER):
        return state

    if state.phase is Phase.PASSING:
        state = advance_bots(state, human, rng, difficulty)
        return state

    if state.phase is Phase.PLAYING:
        return advance_bots(state, human, rng, difficulty)

    return state


__all__ = [
    "DEFAULT_DIFFICULTY",
    "DIFFICULTIES",
    "OMNISCIENT_DIFFICULTY",
    "PUZZLE_DIFFICULTY",
    "advance_bots",
    "advance_one_bot",
    "advance_until_human",
    "bot_pass_cards",
    "bot_play",
    "heuristic_play",
    "omniscient_play",
    "puzzle_play",
    "random_pass_cards",
    "random_play",
    "select_card",
    "select_pass",
]
