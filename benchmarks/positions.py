"""Benchmark spots, loaded from the same position file the table plays.

Each record in ``hearts/puzzles.json`` is one endgame. Seat 0 is to move.
``taken`` lists every card already captured, so the network and the puzzle
screen are looking at one deal.
"""

from __future__ import annotations

from dataclasses import dataclass

from hearts.api.serialize import card_from_id, card_to_id
from hearts.cards import Card
from hearts.puzzles import Puzzle, load_puzzles
from hearts.state import GameState


def card(text: str) -> Card:
    """``'QS'``, ``'TH'``, ``'2C'``. Same names the puzzle file and the table use."""
    return card_from_id(text)


def label(item: Card) -> str:
    return card_to_id(item)


@dataclass(frozen=True)
class BenchmarkPosition:
    """One decision, the cards that hold the lowest score, and the score they hold it to.

    ``scores`` is the four round totals along the tie-broken line, seat 0 first,
    including points already taken. Seat 0 has not taken a point yet, so
    ``hero_points`` is what perfect play still collects. ``trap`` is a legal
    alternative that lets the other seats hand over more points.
    """

    name: str
    skill: str
    summary: str
    state: GameState
    optimal_cards: tuple[Card, ...]
    hero_points: int
    scores: tuple[int, int, int, int]
    trap: Card
    trap_points: int

    @property
    def hero(self) -> int:
        return self.state.current_player


def _position(puzzle: Puzzle) -> BenchmarkPosition:
    return BenchmarkPosition(
        name=puzzle.name,
        skill=puzzle.skill,
        summary=puzzle.summary,
        state=puzzle.state(),
        optimal_cards=tuple(card(name) for name in puzzle.optimal),
        hero_points=puzzle.hero_points,
        scores=puzzle.scores,
        trap=card(puzzle.trap),
        trap_points=puzzle.trap_points,
    )


POSITIONS: tuple[BenchmarkPosition, ...] = tuple(_position(puzzle) for puzzle in load_puzzles())
