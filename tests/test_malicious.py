from __future__ import annotations

from hearts.cards import Card, Rank, Suit
from hearts.perfect.fast import FastState, from_game_state, mask_from_cards
from hearts.perfect.malicious import choose_malicious, malicious_heuristic, target_moon_alive
from hearts.perfect.game import card_from_id
from hearts.state import DECK_SIZE
from test_fast_engine import _endgame


def c(rank: Rank, suit: Suit) -> Card:
    return Card(rank, suit)


def test_endgame_attacker_keeps_queen() -> None:
    """Exact versus: after 2♣, seat 1 keeps QS so the target still eats it next trick."""
    fs = from_game_state(_endgame()).play(c(Rank.TWO, Suit.CLUBS).card_id)
    assert fs.to_move == 1
    seven_h, qs = c(Rank.SEVEN, Suit.HEARTS).card_id, c(Rank.QUEEN, Suit.SPADES).card_id
    assert choose_malicious(fs, target=0) == seven_h
    assert choose_malicious(fs, target=0) != qs


def test_heuristic_overtakes_to_break_moon() -> None:
    """Target is shooting and winning with KS; attacker has AS (take) and QS (paint). Take."""
    hearts = (1 << 39) - (1 << 26)  # ids 26..38
    ks, qs, ace_s = 50, 49, 51
    rest = [i for i in range(DECK_SIZE) if i not in range(26, 39) and i != ks]
    assert qs in rest and ace_s in rest
    rest.remove(qs)
    rest.remove(ace_s)
    # 36 leftover + QS + AS = 38 in hands; KS on trick; 13 hearts taken.
    h1 = [qs, ace_s] + rest[:8]
    h0 = rest[8:17]
    h2 = rest[17:27]
    h3 = rest[27:]
    assert len(h0) + len(h1) + len(h2) + len(h3) == 38
    fs = FastState(
        [mask_from_cards([card_from_id(i) for i in h]) for h in (h0, h1, h2, h3)],
        [hearts, 0, 0, 0],
        [ks],
        0,
        True,
        6,
    )
    assert fs.to_move == 1 and fs.cards_left > 24
    assert target_moon_alive(fs, 0)
    legal = set(fs.legal_moves())
    assert qs in legal and ace_s in legal
    assert malicious_heuristic(fs, 0) == ace_s
    assert choose_malicious(fs, 0) == ace_s
