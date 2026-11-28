from __future__ import annotations

import pickle

import numpy as np
import pytest

from hearts.cards import Card, Rank, Suit
from hearts.config import GameConfig
from hearts.perfect import fast
from hearts.perfect.encode import GLOBAL_DIM, encode_perfect, legal_mask_for
from hearts.perfect.fast import (
    REGIME_SELF_INTEREST,
    REGIME_VERSUS,
    FastState,
    encode_batch,
    encode_one,
    from_game_state,
    legal_mask_array,
    mask_from_cards,
    to_game_state,
)
from hearts.perfect.game import card_from_id, new_hold_round
from hearts.rules import PassDirection
from hearts.state import DECK_SIZE, GameState, Phase


def c(rank: Rank, suit: Suit) -> Card:
    return Card(rank, suit)


def _random_playout_pair(seed: int, rng: np.random.Generator, check_encode_every: int = 7):
    gs = new_hold_round(seed=seed)
    fs = from_game_state(gs)
    step = 0
    while gs.phase is Phase.PLAYING:
        legal_gs = sorted(card.card_id for card in gs.legal_moves_for(gs.current_player))
        legal_fs = fs.legal_moves()
        assert legal_gs == legal_fs, (seed, step, legal_gs, legal_fs)
        assert fs.to_move == gs.current_player
        assert fs.leader == gs.trick_leader
        assert fs.trick_number == gs.trick_number
        assert fs.hearts_broken == gs.hearts_broken
        assert [cid for _, cid in fs.trick] == [card.card_id for _, card in gs.current_trick]
        if step % check_encode_every == 0:
            obs = encode_perfect(gs, gs.current_player)
            loc, glob = encode_one(fs, gs.current_player)
            assert np.array_equal(loc.astype(np.int64), obs.locations)
            assert np.allclose(glob[:GLOBAL_DIM], obs.globals, atol=1e-6)
            assert np.array_equal(legal_mask_array(fs), legal_mask_for(gs, gs.current_player))
            back = to_game_state(fs, gs)
            assert [set(h) for h in back.hands] == [set(h) for h in gs.hands]
            assert [set(t) for t in back.tricks_won] == [set(t) for t in gs.tricks_won]
            assert back.current_trick == gs.current_trick and back.current_player == gs.current_player
            assert from_game_state(gs) == fs
        card_id = legal_gs[int(rng.integers(len(legal_gs)))]
        gs = gs.play_card(gs.current_player, card_from_id(card_id))
        fs = fs.play(card_id)
        step += 1
    assert fs.is_over
    assert fs.final_scores() == gs.last_round_scores
    back = to_game_state(fs, gs)
    assert back.last_round_scores == gs.last_round_scores
    assert back.scores == gs.scores
    return gs.last_round_scores


def test_parity_with_game_state_over_many_random_rounds() -> None:
    rng = np.random.default_rng(0)
    totals = [_random_playout_pair(seed, rng) for seed in range(60)]
    assert all(sum(t) in (26, 78) for t in totals)


def test_moon_scores_match() -> None:
    # Give seat 0 every heart and the queen; the engine must apply the moon rule.
    hearts = [card_from_id(26 + i) for i in range(13)] + [c(Rank.QUEEN, Suit.SPADES)]
    others = [card_from_id(i) for i in range(DECK_SIZE) if card_from_id(i) not in hearts]
    fs = FastState(
        [0, 0, 0, 0],
        [mask_from_cards(hearts), mask_from_cards(others[:12]), mask_from_cards(others[12:25]), mask_from_cards(others[25:])],
        [],
        0,
        True,
        14,
    )
    assert fs.is_over
    assert fs.final_scores() == [0, 26, 26, 26]
    assert fs.round_points() == [26, 0, 0, 0]


def _endgame() -> GameState:
    """Same hand-built position as tests/test_perfect_mcts.py."""
    hands = [
        [c(Rank.TWO, Suit.CLUBS), c(Rank.ACE, Suit.HEARTS)],
        [c(Rank.SEVEN, Suit.HEARTS), c(Rank.QUEEN, Suit.SPADES)],
        [c(Rank.FOUR, Suit.CLUBS), c(Rank.TWO, Suit.HEARTS)],
        [c(Rank.FIVE, Suit.CLUBS), c(Rank.THREE, Suit.HEARTS)],
    ]
    in_hand = {card for hand in hands for card in hand}
    rest = [card_from_id(i) for i in range(DECK_SIZE) if card_from_id(i) not in in_hand]
    hearts_rest = [x for x in rest if x.is_heart]
    others = [x for x in rest if not x.is_heart]
    tricks_won = [[], [], [], []]
    for i, h in enumerate(hearts_rest):
        tricks_won[1 + (i % 3)].append(h)
    for i, x in enumerate(others):
        tricks_won[2 + (i % 2)].append(x)
    return GameState(
        config=GameConfig(),
        phase=Phase.PLAYING,
        round_number=1,
        hands=hands,
        pass_direction=PassDirection.HOLD,
        trick_number=12,
        trick_leader=0,
        current_player=0,
        current_trick=[],
        hearts_broken=True,
        tricks_won=tricks_won,
        scores=[0, 0, 0, 0],
    )


def test_hand_built_endgame_lines() -> None:
    fs = from_game_state(_endgame())
    base = fs.round_points()[0]
    ah, two_c, qs, seven_h = (
        c(Rank.ACE, Suit.HEARTS).card_id,
        c(Rank.TWO, Suit.CLUBS).card_id,
        c(Rank.QUEEN, Suit.SPADES).card_id,
        c(Rank.SEVEN, Suit.HEARTS).card_id,
    )
    s = fs.play(ah).fast_forward_forced()
    assert s.is_over and s.final_scores()[0] - base == 4
    keep = fs.play(two_c).play(seven_h).fast_forward_forced()
    assert keep.is_over and keep.final_scores()[0] - base == 16
    dump = fs.play(two_c).play(qs).fast_forward_forced()
    assert dump.is_over and dump.final_scores()[0] - base == 4


def test_first_trick_rules() -> None:
    fs = fast.new_hold_round_fast(seed=1)
    assert fs.legal_moves() == [0]  # two of clubs forced
    nxt = fs.play(0)
    # Followers on trick one may not play point cards unless forced.
    for cid in nxt.legal_moves():
        card = card_from_id(cid)
        assert not (card.is_heart or card.is_queen_of_spades) or all(
            card_from_id(x).is_heart or card_from_id(x).is_queen_of_spades for x in fast.ids_from_mask(nxt.hands[nxt.to_move])
        )


def test_illegal_play_raises() -> None:
    fs = fast.new_hold_round_fast(seed=2)
    with pytest.raises(ValueError):
        fs.play(51)


def test_hashes_distinguish_and_transpose() -> None:
    fs = fast.new_hold_round_fast(seed=3)
    a = fs.play(fs.legal_moves()[0])
    assert a.hash_full() != fs.hash_full()
    assert a.hash_solver() != fs.hash_solver()
    # Equal states hash equal and compare equal; pickling round-trips.
    assert fs == fast.from_game_state(new_hold_round(seed=3))
    assert hash(fs) == hash(fast.from_game_state(new_hold_round(seed=3)))
    assert pickle.loads(pickle.dumps(a)) == a
    # Solver hash ignores which non-point cards sit in which taken pile.
    s = fast.random_playout(fs, 5, 20)
    taken = list(s.taken)
    # move a non-point taken card from one seat to another (if available)
    for p in range(4):
        non_point = taken[p] & ~(fast.HEARTS_MASK | (1 << fast.QS_ID))
        if non_point:
            low = non_point & -non_point
            taken[p] ^= low
            taken[(p + 1) % 4] |= low
            break
    s2 = FastState(s.hands, taken, s.trick_cards, s.leader, s.hearts_broken, s.trick_number, s.scores)
    assert s2.hash_solver() == s.hash_solver()
    assert s2.hash_full() != s.hash_full()


def test_encode_batch_and_v2_features() -> None:
    states = [fast.random_playout(fast.new_hold_round_fast(seed=s), s, 30) for s in range(6)]
    loc, glob = encode_batch(states, regimes=[REGIME_VERSUS] * 6, targets=[1] * 6)
    assert fast.GLOBAL_DIM_V2 == 27
    assert loc.shape == (6, DECK_SIZE) and glob.shape == (6, fast.GLOBAL_DIM_V2)
    for i, s in enumerate(states):
        l1, g1 = encode_one(s, -1, REGIME_VERSUS, 1)
        _, g_self = encode_one(s, -1, REGIME_SELF_INTEREST, 0)
        assert np.array_equal(l1, loc[i]) and np.array_equal(g1, glob[i])
        # Regime and target are search concerns. The board encoding does not change with them.
        assert np.array_equal(g1, g_self)
        led = g1[fast._fast.G_LED_SUIT : fast._fast.G_LED_SUIT + 4]
        winning = g1[fast._fast.G_WINNING : fast._fast.G_WINNING + 4]
        if len(s.trick) == 0:
            assert led.sum() == 0 and winning.sum() == 0 and g1[fast._fast.G_TRICK_POINTS] == 0
        else:
            assert led.sum() == 1 and winning.sum() == 1
            assert 0.0 <= g1[fast._fast.G_TRICK_POINTS] <= 1.0


def test_reduced_moves_subset_and_rank_equivalence() -> None:
    # Seat 0 holds 9H and JH with 10H dead -> equivalent; with 10H live -> distinct.
    nine_h, ten_h, jack_h = 26 + 7, 26 + 8, 26 + 9
    base_hands = [1 << nine_h | 1 << jack_h | 1 << 5, 1 << 7 | 1 << (26 + 1) | 1 << 40, 1 << 8 | 1 << 9 | 1 << 41, 1 << 10 | 1 << 11 | 1 << 42]
    used = 0
    for h in base_hands:
        used |= h
    rest = [i for i in range(DECK_SIZE) if not (used >> i) & 1 and i != ten_h]
    taken = [0, 0, 0, 0]
    for k, i in enumerate(rest):
        taken[k % 4] |= 1 << i
    taken[0] |= 1 << ten_h  # ten of hearts dead
    fs = FastState(base_hands, taken, [], 0, True, 11)
    red = fast.reduced_moves(fs)
    assert set(red) <= set(fs.legal_moves())
    assert nine_h in red and jack_h not in red
    # Now put the ten of hearts in seat 1's hand: both hearts must stay.
    hands2 = list(base_hands)
    hands2[1] |= 1 << ten_h
    taken2 = list(taken)
    taken2[0] &= ~(1 << ten_h)
    fs2 = FastState(hands2, taken2, [], 0, True, 11)
    red2 = fast.reduced_moves(fs2)
    assert nine_h in red2 and jack_h in red2
