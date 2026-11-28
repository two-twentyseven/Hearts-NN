"""One description of a Hearts position, shared by the network and the table.

``hearts/puzzles.json`` is that description (``hearts-position-v1``). Seat 0 is
the player to move. ``hands`` are the cards still held, ``trick`` is the cards
already on the current trick, and ``taken`` is every card already captured,
seat by seat. The benchmark builds a ``GameState`` from the file. The app
serves the same file and deals that state.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from hearts.api.serialize import card_from_id, card_to_id, cards_from_ids
from hearts.config import GameConfig
from hearts.rules import NUM_PLAYERS, PassDirection
from hearts.state import DECK_SIZE, GameState, Phase

FORMAT = "hearts-position-v1"
CATALOG_PATH = Path(__file__).with_name("puzzles.json")


@dataclass(frozen=True)
class Puzzle:
    name: str
    skill: str
    prompt: str
    summary: str
    hearts_broken: bool
    leader: int
    hands: tuple[tuple[str, ...], ...]
    trick: tuple[tuple[int, str], ...]
    taken: tuple[tuple[str, ...], ...]
    optimal: tuple[str, ...]
    hero_points: int
    scores: tuple[int, int, int, int]
    trap: str
    trap_points: int

    def to_dict(self) -> dict:
        """The on-disk record, with no derived fields."""
        return {
            "name": self.name,
            "skill": self.skill,
            "prompt": self.prompt,
            "summary": self.summary,
            "hearts_broken": self.hearts_broken,
            "leader": self.leader,
            "hands": [list(hand) for hand in self.hands],
            "trick": [{"seat": seat, "card": card} for seat, card in self.trick],
            "taken": [list(pile) for pile in self.taken],
            "optimal": list(self.optimal),
            "hero_points": self.hero_points,
            "scores": list(self.scores),
            "trap": self.trap,
            "trap_points": self.trap_points,
        }

    def state(self) -> GameState:
        return state_from_puzzle(self)


def _require_cards(names: list, where: str) -> tuple[str, ...]:
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise ValueError(f"{where} must be a list of card names")
    for name in names:
        card_from_id(name)
    return tuple(names)


def _parse(raw: dict) -> Puzzle:
    hands = raw["hands"]
    taken = raw["taken"]
    if len(hands) != NUM_PLAYERS or len(taken) != NUM_PLAYERS:
        raise ValueError(f"{raw.get('name')}: need four hands and four taken piles")
    trick_raw = raw["trick"]
    trick = tuple((int(play["seat"]), str(play["card"])) for play in trick_raw)
    for seat, name in trick:
        if not 0 <= seat < NUM_PLAYERS:
            raise ValueError(f"{raw.get('name')}: trick seat {seat}")
        card_from_id(name)
    return Puzzle(
        name=str(raw["name"]),
        skill=str(raw["skill"]),
        prompt=str(raw["prompt"]),
        summary=str(raw["summary"]),
        hearts_broken=bool(raw["hearts_broken"]),
        leader=int(raw["leader"]),
        hands=tuple(_require_cards(hand, "hands") for hand in hands),
        trick=trick,
        taken=tuple(_require_cards(pile, "taken") for pile in taken),
        optimal=tuple(str(name) for name in raw["optimal"]),
        hero_points=int(raw["hero_points"]),
        scores=tuple(int(score) for score in raw["scores"]),
        trap=str(raw["trap"]),
        trap_points=int(raw["trap_points"]),
    )


def state_from_puzzle(puzzle: Puzzle) -> GameState:
    """Deal the position exactly as the file lists it. Nothing is filled in."""
    hands = [list(cards_from_ids(list(hand))) for hand in puzzle.hands]
    trick = [(seat, card_from_id(name)) for seat, name in puzzle.trick]
    taken = [list(cards_from_ids(list(pile))) for pile in puzzle.taken]
    if trick and trick[0][0] != puzzle.leader:
        raise ValueError(f"{puzzle.name}: the first trick card must be the leader's")
    current = (puzzle.leader + len(trick)) % NUM_PLAYERS
    if current != 0:
        raise ValueError(f"{puzzle.name}: seat 0 must be the player to move")

    seen: dict[int, str] = {}

    def claim(card, where: str) -> None:
        previous = seen.get(card.card_id)
        if previous is not None:
            raise ValueError(f"{puzzle.name}: {card_to_id(card)} is in {where} and {previous}")
        seen[card.card_id] = where

    for seat, hand in enumerate(hands):
        for card in hand:
            claim(card, f"seat {seat}'s hand")
    for seat, card in trick:
        claim(card, "the current trick")
    for seat, pile in enumerate(taken):
        for card in pile:
            claim(card, f"seat {seat}'s taken cards")
    if len(seen) != DECK_SIZE:
        raise ValueError(f"{puzzle.name}: {len(seen)} cards listed, need {DECK_SIZE}")

    live = sum(len(hand) for hand in hands) + len(trick)
    if (DECK_SIZE - live) % NUM_PLAYERS != 0:
        raise ValueError(f"{puzzle.name}: taken cards are not whole tricks")
    return GameState(
        config=GameConfig(),
        phase=Phase.PLAYING,
        round_number=1,
        hands=hands,
        pass_direction=PassDirection.HOLD,
        trick_number=(DECK_SIZE - live) // NUM_PLAYERS + 1,
        trick_leader=puzzle.leader,
        current_player=0,
        current_trick=trick,
        hearts_broken=puzzle.hearts_broken,
        tricks_won=taken,
        scores=[0, 0, 0, 0],
    )


@lru_cache(maxsize=1)
def load_puzzles(path: str | None = None) -> tuple[Puzzle, ...]:
    catalog = Path(path) if path is not None else CATALOG_PATH
    document = json.loads(catalog.read_text())
    if document.get("format") != FORMAT:
        raise ValueError(f"{catalog} is not {FORMAT}")
    puzzles = tuple(_parse(raw) for raw in document["positions"])
    names = [puzzle.name for puzzle in puzzles]
    if len(names) != len(set(names)):
        raise ValueError("puzzle names must be unique")
    return puzzles


def puzzle_by_name(name: str) -> Puzzle | None:
    for puzzle in load_puzzles():
        if puzzle.name == name:
            return puzzle
    return None
