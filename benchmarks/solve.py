"""Exact result when one seat minimizes their points and the other three maximize them."""

from __future__ import annotations

from dataclasses import dataclass

from hearts.cards import Card
from hearts.perfect.game import card_from_id, is_round_over
from hearts.state import GameState


@dataclass(frozen=True)
class Solved:
    """What the player to move can do about their own round score.

    Opponents play the legal card that leaves this player with the most points.
    When two cards leave the score unchanged, a player keeps their own score down,
    then plays the lowest card id. ``optimal_cards`` ignores that tie-break: every
    card that achieves ``hero_points`` counts as perfect play. ``by_card`` is the
    round score after each legal card, with both sides continuing the same way.
    """

    hero_points: int
    scores: tuple[int, ...]
    chosen: Card
    optimal_cards: tuple[Card, ...]
    by_card: tuple[tuple[Card, int], ...]


def _key(state: GameState) -> tuple:
    return (
        state.phase,
        state.current_player,
        state.trick_leader,
        state.trick_number,
        state.hearts_broken,
        tuple(tuple(sorted(c.card_id for c in hand)) for hand in state.hands),
        tuple((seat, card.card_id) for seat, card in state.current_trick),
        tuple(tuple(sorted(c.card_id for c in won)) for won in state.tricks_won),
    )


def _rank(player: int, hero: int, hero_points: int, scores: tuple[int, ...], card: Card) -> tuple:
    """Lower is better for the seat about to act. That seat's points come second."""
    if player == hero:
        return (hero_points, scores[player], card.card_id)
    return (-hero_points, scores[player], card.card_id)


def _search(
    state: GameState,
    hero: int,
    memo: dict[tuple, tuple[int, tuple[int, ...], int]],
) -> tuple[int, tuple[int, ...], int]:
    """Return ``(hero round points, all four scores, card id to play)``.

    The card id is ``-1`` once the round is over. ``hero`` stays the graded seat
    for the whole tree, including nodes where someone else is to move.
    """
    key = _key(state)
    cached = memo.get(key)
    if cached is not None:
        return cached
    if is_round_over(state):
        scores = tuple(int(p) for p in state.last_round_scores)
        found = (scores[hero], scores, -1)
        memo[key] = found
        return found
    player = state.current_player
    legal = state.legal_moves_for(player)
    if not legal:
        raise ValueError("player to move has no legal card")
    winner: tuple[tuple, int, tuple[int, ...], int] | None = None
    for card in legal:
        hero_points, scores, _ = _search(state.play_card(player, card), hero, memo)
        rank = _rank(player, hero, hero_points, scores, card)
        if winner is None or rank < winner[0]:
            winner = (rank, hero_points, scores, card.card_id)
    assert winner is not None
    found = (winner[1], winner[2], winner[3])
    memo[key] = found
    return found


def choose_card(state: GameState, hero: int) -> Card:
    """The card the seat to move plays when ``hero``'s points are the objective."""
    if is_round_over(state):
        raise ValueError("nothing left to play")
    _, _, chosen_id = _search(state, hero, {})
    if chosen_id < 0:
        raise ValueError("no legal card")
    return card_from_id(chosen_id)


def solve(state: GameState, hero: int | None = None) -> Solved:
    """Solve the decision in front of the seat to move.

    ``hero`` defaults to that seat. Passing another seat is rejected: the benchmark
    grades the player who has to act, and the value head is asked from their point of view.
    """
    if is_round_over(state):
        raise ValueError("nothing left to play")
    hero = state.current_player if hero is None else hero
    if hero != state.current_player:
        raise ValueError("the graded player must be the one to move")
    memo: dict[tuple, tuple[int, tuple[int, ...], int]] = {}
    hero_points, scores, chosen_id = _search(state, hero, memo)
    by_card: list[tuple[Card, int]] = []
    for card in state.legal_moves_for(hero):
        child_points, _, _ = _search(state.play_card(hero, card), hero, memo)
        by_card.append((card, child_points))
    optimal = tuple(card for card, points in by_card if points == hero_points)
    chosen = card_from_id(chosen_id)
    return Solved(
        hero_points=hero_points,
        scores=scores,
        chosen=chosen,
        optimal_cards=tuple(sorted(optimal, key=lambda card: card.card_id)),
        by_card=tuple(by_card),
    )


def play_out(state: GameState, hero: int) -> tuple[list[tuple[int, Card]], tuple[int, ...]]:
    """Finish the round. Every seat optimizes ``hero``'s points."""
    memo: dict[tuple, tuple[int, tuple[int, ...], int]] = {}
    plays: list[tuple[int, Card]] = []
    guard = 0
    while not is_round_over(state):
        _, _, chosen_id = _search(state, hero, memo)
        card = card_from_id(chosen_id)
        plays.append((state.current_player, card))
        state = state.play_card(state.current_player, card)
        guard += 1
        if guard > 52:
            raise RuntimeError("line did not finish")
    return plays, tuple(int(p) for p in state.last_round_scores)


def scores_after(state: GameState, first: Card, hero: int) -> tuple[int, ...]:
    """Play ``first`` now, then finish under the same objectives."""
    return play_out(state.play_card(state.current_player, first), hero)[1]
