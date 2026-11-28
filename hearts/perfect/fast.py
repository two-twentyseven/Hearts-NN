"""Python face of the C bitboard engine (``hearts.perfect._fast``).

``FastState`` is an immutable-by-convention round state: hands and taken piles
as 52-bit masks, the current trick, who leads, hearts broken, trick number and
the match scores (encoder only). ``play`` returns a new state.

The bridges ``from_game_state`` / ``to_game_state`` let the rest of the project
(``OmniscientBot``, the web API, the arena) keep using ``hearts.state.GameState``.
"""

from __future__ import annotations

import numpy as np

try:
    from hearts.perfect import _fast
except ImportError as exc:  # pragma: no cover - build problem
    raise ImportError(
        "hearts.perfect._fast is not built. Run `pip install -e .` (or "
        "`python setup.py build_ext --inplace`) to compile csrc/hearts_fast.c."
    ) from exc

from hearts.cards import Card
from hearts.config import GameConfig
from hearts.perfect.game import card_from_id
from hearts.rules import CARDS_PER_HAND, NUM_PLAYERS, PassDirection
from hearts.state import DECK_SIZE, GameState, Phase, _blank_card_play_tricks, _blank_trick_leaders

FastState = _fast.FastState
encode_many = _fast.encode_many
random_playout = _fast.random_playout
reduced_moves = _fast.reduced_moves
set_tt_bits = _fast.set_tt_bits

GLOBAL_DIM_V1: int = _fast.GLOBAL_DIM_V1
GLOBAL_DIM_V2: int = _fast.GLOBAL_DIM_V2
REGIME_SELF_INTEREST: int = _fast.REGIME_SELF_INTEREST
REGIME_VERSUS: int = _fast.REGIME_VERSUS
REGIME_NAMES = {"self_interest": REGIME_SELF_INTEREST, "versus": REGIME_VERSUS, "paranoid": REGIME_VERSUS}

HEARTS_MASK = 0x1FFF << 26
QS_ID = 49


def regime_id(name: str) -> int:
    try:
        return REGIME_NAMES[name]
    except KeyError:
        raise ValueError(f"unknown regime {name!r}; expected one of {sorted(REGIME_NAMES)}") from None


def mask_from_cards(cards) -> int:
    m = 0
    for card in cards:
        m |= 1 << card.card_id
    return m


def cards_from_mask(mask: int) -> list[Card]:
    out = []
    while mask:
        low = mask & -mask
        out.append(card_from_id(low.bit_length() - 1))
        mask ^= low
    return out


def ids_from_mask(mask: int) -> list[int]:
    out = []
    while mask:
        low = mask & -mask
        out.append(low.bit_length() - 1)
        mask ^= low
    return out


def legal_mask_array(state: FastState) -> np.ndarray:
    """Length-52 bool mask of legal cards for the player to move."""
    m = state.legal_mask()
    arr = np.zeros(DECK_SIZE, dtype=bool)
    for i in ids_from_mask(m):
        arr[i] = True
    return arr


def from_game_state(gs: GameState) -> FastState:
    """Build a FastState from a ``GameState`` in the PLAYING phase (or just finished)."""
    hands = [mask_from_cards(h) for h in gs.hands]
    taken = [mask_from_cards(t) for t in gs.tricks_won]
    trick = [card.card_id for _, card in gs.current_trick]
    if gs.phase in (Phase.ROUND_OVER, Phase.GAME_OVER):
        trick_number = CARDS_PER_HAND + 1
        scores = [gs.scores[p] - gs.last_round_scores[p] for p in range(NUM_PLAYERS)]
    else:
        trick_number = gs.trick_number
        scores = list(gs.scores) if gs.scores else [0] * NUM_PLAYERS
    return FastState(
        hands,
        taken,
        trick,
        gs.trick_leader,
        bool(gs.hearts_broken),
        trick_number,
        scores,
    )


def to_game_state(fs: FastState, template: GameState | None = None) -> GameState:
    """Rebuild a ``GameState`` (PLAYING or ROUND_OVER) from a FastState.

    ``template`` supplies config, round number, pass direction and match
    scores; without one a hold round with the FastState's scores is assumed.
    """
    hands = [cards_from_mask(m) for m in fs.hands]
    tricks_won = [cards_from_mask(m) for m in fs.taken]
    current_trick = [(seat, card_from_id(cid)) for seat, cid in fs.trick]
    leaders = _blank_trick_leaders()
    if 1 <= fs.trick_number <= CARDS_PER_HAND:
        leaders[fs.trick_number - 1] = fs.leader
    base = dict(
        config=template.config if template is not None else GameConfig(),
        round_number=template.round_number if template is not None else 1,
        pass_direction=template.pass_direction if template is not None else PassDirection.HOLD,
        pending_passes={},
        hands=hands,
        trick_number=min(fs.trick_number, CARDS_PER_HAND),
        trick_leader=fs.leader,
        current_player=fs.to_move,
        current_trick=current_trick,
        hearts_broken=fs.hearts_broken,
        tricks_won=tricks_won,
        history=[],
        card_play_tricks=_blank_card_play_tricks(),
        trick_leaders=leaders,
    )
    if fs.is_over:
        round_scores = fs.final_scores()
        scores = [fs.scores[p] + round_scores[p] for p in range(NUM_PLAYERS)]
        over = max(scores) >= base["config"].target_score
        return GameState(
            phase=Phase.GAME_OVER if over else Phase.ROUND_OVER,
            scores=scores,
            last_round_scores=round_scores,
            **base,
        )
    return GameState(phase=Phase.PLAYING, scores=list(fs.scores), last_round_scores=None, **base)


def new_hold_round_fast(seed: int | None = None) -> FastState:
    """Deal a hold round with the same shuffle as ``hearts.perfect.game.new_hold_round``."""
    from hearts.perfect.game import new_hold_round

    return from_game_state(new_hold_round(seed=seed))


def encode_batch(
    states: list[FastState],
    actings: list[int] | None = None,
    regimes: list[int] | list[str] | None = None,
    targets: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode many states at once: ``(locations int8 (N,52), globals float32 (N, GLOBAL_DIM_V2))``.

    ``regimes`` and ``targets`` are accepted so older callers keep working. They do not change the
    encoding: the objective is applied in search, not fed to the network.
    """
    n = len(states)
    if actings is None:
        actings = [-1] * n
    if regimes is None:
        regimes = [REGIME_SELF_INTEREST] * n
    else:
        regimes = [regime_id(r) if isinstance(r, str) else int(r) for r in regimes]
    if targets is None:
        targets = [0] * n
    bl, bg = encode_many(states, actings, regimes, targets)
    loc = np.frombuffer(bl, dtype=np.int8).reshape(n, DECK_SIZE).copy()
    glob = np.frombuffer(bg, dtype=np.float32).reshape(n, GLOBAL_DIM_V2).copy()
    return loc, glob


def encode_one(state: FastState, acting: int = -1, regime: int = REGIME_SELF_INTEREST, target: int = 0):
    bl, bg = state.encode(acting, regime, target)
    return np.frombuffer(bl, dtype=np.int8).copy(), np.frombuffer(bg, dtype=np.float32).copy()


def with_scores(fs: FastState, scores: list[int]) -> FastState:
    return FastState(fs.hands, fs.taken, fs.trick_cards, fs.leader, fs.hearts_broken, fs.trick_number, list(scores))


def describe(fs: FastState) -> str:
    """Human-readable dump for debugging."""
    lines = []
    for p in range(NUM_PLAYERS):
        hand = " ".join(_short(c) for c in sorted(cards_from_mask(fs.hands[p])))
        pts = fs.round_points()[p]
        lines.append(f"seat {p}: {hand:40s} points {pts}")
    trick = " ".join(f"{s}:{_short(card_from_id(c))}" for s, c in fs.trick)
    lines.append(f"trick {fs.trick_number} leader {fs.leader} to_move {fs.to_move} broken {fs.hearts_broken} [{trick}]")
    return "\n".join(lines)


def _short(card: Card) -> str:
    rank = {11: "J", 12: "Q", 13: "K", 14: "A"}.get(card.rank.value, str(card.rank.value))
    suit = "CDHS"[card.suit_index]
    return f"{rank}{suit}"


__all__ = [
    "FastState",
    "GLOBAL_DIM_V1",
    "GLOBAL_DIM_V2",
    "REGIME_SELF_INTEREST",
    "REGIME_VERSUS",
    "cards_from_mask",
    "describe",
    "encode_batch",
    "encode_many",
    "encode_one",
    "from_game_state",
    "ids_from_mask",
    "legal_mask_array",
    "mask_from_cards",
    "new_hold_round_fast",
    "random_playout",
    "reduced_moves",
    "regime_id",
    "set_tt_bits",
    "to_game_state",
    "with_scores",
]
