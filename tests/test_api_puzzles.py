"""Puzzles are the benchmark positions, dealt from the same file."""

from __future__ import annotations

import pytest
from fastapi import HTTPException

from hearts.api.app import PlayRequest, list_puzzles, play_card, start_puzzle, tick_bot
from hearts.api.serialize import card_to_id
from hearts.perfect.encode import encode_perfect
from hearts.puzzles import FORMAT, load_puzzles
from benchmarks.positions import POSITIONS


def test_catalog_is_the_benchmark() -> None:
    puzzles = load_puzzles()
    assert [puzzle.name for puzzle in puzzles] == [pos.name for pos in POSITIONS]
    for puzzle, pos in zip(puzzles, POSITIONS):
        state = puzzle.state()
        encode_perfect(state, 0)
        assert state.current_player == 0
        assert set(puzzle.optimal) <= {card_to_id(card) for card in state.legal_moves_for(0)}
        assert puzzle.hero_points == pos.hero_points
        assert tuple(card_to_id(card) for card in pos.optimal_cards) == puzzle.optimal
        listed = [card for hand in puzzle.hands for card in hand]
        listed += [card for _seat, card in puzzle.trick]
        listed += [card for pile in puzzle.taken for card in pile]
        assert len(listed) == len(set(listed)) == 52


def test_list_and_unknown_puzzle() -> None:
    catalog = list_puzzles()
    assert catalog["format"] == FORMAT
    assert [row["name"] for row in catalog["puzzles"]] == [pos.name for pos in POSITIONS]
    assert "optimal" not in catalog["puzzles"][0]

    with pytest.raises(HTTPException) as raised:
        start_puzzle("no-such-spot")
    assert raised.value.status_code == 404


def _finish(view: dict) -> dict:
    guard = 0
    while view["phase"] == "PLAYING" and guard < 20:
        if view["current_player"] == view["viewer"]:
            view = play_card(view["game_id"], PlayRequest(card=view["legal_moves"][0]))
        else:
            view = tick_bot(view["game_id"])
        guard += 1
    return view


def test_poison_lead_shows_cards_already_played() -> None:
    view = start_puzzle("the_lead_is_poison")
    assert view["puzzle"]["hero_points"] == 0
    assert view["puzzle"]["perfect"] is None
    assert view["current_player"] == 0
    assert {play["card"] for play in view["current_trick"]} == {"4C", "5C", "6C"}
    taken = [card for pile in view["tricks_won"] for card in pile]
    live = sum(view["hand_counts"]) + len(view["current_trick"])
    assert len(taken) == 52 - live
    assert "QS" not in taken
    assert "AH" not in taken
    opening = view["replay"]["opening"]
    assert {play["card"] for play in opening["current_trick"]} == {"4C", "5C", "6C"}
    assert opening["tricks_won"] == view["tricks_won"]

    view = play_card(view["game_id"], PlayRequest(card="2C"))
    while view["phase"] == "PLAYING" and view["current_player"] != 0:
        view = tick_bot(view["game_id"])
    view = play_card(view["game_id"], PlayRequest(card="AH"))
    view = _finish(view)
    assert view["phase"] == "ROUND_OVER"
    assert view["last_round_scores"][0] == 0
    assert view["puzzle"]["perfect"] is True


def test_moon_seat_dumps_the_queen() -> None:
    view = start_puzzle("stop_the_moon")
    view = play_card(view["game_id"], PlayRequest(card="2H"))
    view = tick_bot(view["game_id"])
    assert view["action"]["player"] == 1
    assert view["action"]["card"] == "QS"
    view = _finish(view)
    assert view["last_round_scores"][0] == 14
    assert view["puzzle"]["perfect"] is True

    missed = start_puzzle("stop_the_moon")
    missed = play_card(missed["game_id"], PlayRequest(card="4D"))
    missed = _finish(missed)
    assert missed["last_round_scores"][0] == 26
    assert missed["puzzle"]["perfect"] is False
