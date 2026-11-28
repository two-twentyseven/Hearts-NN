"""Non-network 'worst for you' attacker: exact versus solver in range, else a dump heuristic.

Used as table opponents in versus self-play. The network never plays these seats and
never stores their rows; this is a ruleset, not a trainable targeting policy.
"""

from __future__ import annotations

from hearts.perfect.fast import FastState, QS_ID, ids_from_mask
from hearts.perfect.solver import DEFAULT_NODE_LIMIT, REGIME_VERSUS, solve_moves
from hearts.rules import NUM_PLAYERS

HEARTS_LO, HEARTS_HI = 26, 38  # inclusive card ids
DEFAULT_SOLVER_CARDS = 24


def _suit(cid: int) -> int:
    return cid // 13


def _is_heart(cid: int) -> bool:
    return HEARTS_LO <= cid <= HEARTS_HI


def _is_point(cid: int) -> bool:
    return cid == QS_ID or _is_heart(cid)


def _hand_ids(state: FastState, seat: int) -> list[int]:
    return ids_from_mask(int(state.hands[seat]))


def _best_on_trick(plays: list[tuple[int, int]]) -> tuple[int, int]:
    led = _suit(plays[0][1])
    seat, card = plays[0]
    for s, c in plays[1:]:
        if _suit(c) == led and c > card:
            seat, card = s, c
    return seat, card


def target_moon_alive(state: FastState, target: int) -> bool:
    """Target has every point taken so far, and some points exist (a live moon attempt)."""
    pts = state.round_points()
    total = int(sum(pts))
    return total > 0 and int(pts[target]) == total


def _can_follow_overtake(state: FastState, seat: int, led: int, winning_card: int) -> bool:
    follow = [c for c in _hand_ids(state, seat) if _suit(c) == led]
    return any(c > winning_card for c in follow)


def _winner_after(state: FastState, cid: int) -> int | None:
    """Trick winner if nobody behind us can overtake; else None."""
    acting = state.to_move
    plays = list(state.trick) + [(acting, cid)]
    if not plays:
        return None
    led = _suit(plays[0][1])
    wseat, wcard = _best_on_trick(plays)
    n_left = NUM_PLAYERS - len(plays)
    seat = (acting + 1) % NUM_PLAYERS
    for _ in range(n_left):
        if _can_follow_overtake(state, seat, led, wcard):
            return None
        seat = (seat + 1) % NUM_PLAYERS
    return wseat


def _dump_key(state: FastState, cid: int, target: int) -> tuple:
    """Lower is better. Moon: take the trick off the shooter. Else: dump points on them."""
    acting = state.to_move
    moon = target_moon_alive(state, target)
    winner = _winner_after(state, cid)
    on_trick = list(state.trick)
    led = _suit(on_trick[0][1]) if on_trick else _suit(cid)
    follows = _suit(cid) == led
    point = _is_point(cid)

    if moon:
        # Prefer winning the trick ourselves (break the moon); never add points to the shooter.
        we_win = winner == acting
        target_wins = winner == target
        paints = target_wins and point
        return (0 if we_win else 1, 1 if paints else 0, 0 if point else 1, -cid if we_win else cid)

    target_gets_it = winner == target
    if target_gets_it and cid == QS_ID:
        return (0, 0, cid)
    if target_gets_it and _is_heart(cid):
        return (1, -cid, cid)  # higher heart first
    plays = on_trick + [(acting, cid)]
    _, wcard = _best_on_trick(plays)
    they_winning = bool(on_trick) and _best_on_trick(on_trick)[0] == target
    they_can_overtake = _can_follow_overtake(state, target, led, wcard)
    if follows and (they_winning or they_can_overtake):
        return (2, -cid, cid)
    return (3, cid, cid)


def malicious_heuristic(state: FastState, target: int) -> int:
    legal = state.legal_moves()
    return min(legal, key=lambda c: _dump_key(state, int(c), target))


def choose_malicious(
    state: FastState,
    target: int,
    *,
    solver_cards: int = DEFAULT_SOLVER_CARDS,
    node_limit: int = DEFAULT_NODE_LIMIT,
) -> int:
    """Card id that piles points onto ``target`` (exact in solver range)."""
    legal = state.legal_moves()
    if len(legal) == 1:
        return int(legal[0])
    if state.cards_left <= solver_cards:
        mv = solve_moves(state, REGIME_VERSUS, target, node_limit=node_limit)
        if mv.complete and mv.cost:
            best = min(mv.cost.values())
            cands = [c for c, v in mv.cost.items() if v <= best + 1e-9]
            return int(min(cands))
    return int(malicious_heuristic(state, target))


def versus_attackers(target: int) -> tuple[str | None, ...]:
    t = int(target) % NUM_PLAYERS
    return tuple(None if s == t else "malicious" for s in range(NUM_PLAYERS))


__all__ = [
    "choose_malicious",
    "malicious_heuristic",
    "target_moon_alive",
    "versus_attackers",
]
