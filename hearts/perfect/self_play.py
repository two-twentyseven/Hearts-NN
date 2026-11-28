"""Self-play data generation for the perfect-information network.

Games are played on :class:`FastState` with the Gumbel search (:mod:`hearts.perfect.search`), many
games per worker in lockstep so that one network call serves every game's current simulation.

Each game draws a *table*: who sits where and what every seat is trying to do.

* ``self_interest`` – all four seats are the current network, each minimising own points minus the table mean.
* ``versus`` – one seat (the *target*) is the network on self-preservation; the other three are a
  non-network dump ruleset (exact versus solver in range, else a paint/stop-moon heuristic) so the
  defender sees a worst-case table. Only the defender's decisions are recorded. Those moves train
  the policy. The attackers' moves are not stored.
* ``mixed`` – one or two seats are weaker players (legal-random, the hand-written bot, or an older
  checkpoint); the rest are the network under ``self_interest``. Only network seats produce rows.
* ``passed`` – the deal starts from a heuristic three-card pass instead of a hold deal (the live
  passing-round distribution); regime drawn as above.

Playout-cap randomisation (KataGo): most moves get a cheap search that is not recorded for the
policy target; a fraction get the full budget and are recorded. Positions inside solver range get
exact values and an exact optimal-move policy straight from the solver (via the search root).
"""

from __future__ import annotations

import multiprocessing as mp
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from hearts.perfect.corpus import concat_shards, make_shard
from hearts.perfect.encode import normalize_scores, rotate_to_relative
from hearts.perfect.fast import (
    GLOBAL_DIM_V2,
    FastState,
    encode_one,
    from_game_state,
    legal_mask_array,
    new_hold_round_fast,
    to_game_state,
)
from hearts.perfect.game import card_from_id
from hearts.perfect.malicious import choose_malicious, versus_attackers
from hearts.perfect.model import POINT_CARD_IDS, AnyPerfectNet, NetConfig, build_net, load_checkpoint
from hearts.perfect.regimes import Regime
from hearts.perfect.search import NetEvaluator, SearchConfig, Searcher, run_search_stream, select_action
from hearts.rules import NUM_PLAYERS
from hearts.state import DECK_SIZE

TABLE_KINDS = ("self_interest", "versus", "mixed", "passed")
WEAK_KINDS = ("random", "human")


@dataclass(frozen=True)
class SelfPlayConfig:
    # exploration
    temperature: float = 1.0  # sampling temperature over the improved policy for early tricks
    temperature_cutoff_trick: int = 7  # from this trick (1-based) on, play greedily
    final_temperature: float = 0.0
    # playout-cap randomisation
    cheap_sims: int = 100  # budget for moves that are not recorded for the policy target
    full_fraction: float = 0.25  # fraction of moves searched at the full budget and recorded
    record_cheap: bool = True  # keep cheap-move rows for the value/ownership targets (policy_weight 0)
    # table mix (normalised)
    p_self_interest: float = 0.45
    p_versus: float = 0.35
    p_mixed: float = 0.10
    p_passed: float = 0.10
    weak_checkpoints: tuple[str, ...] = ()  # older checkpoints usable as weak seats
    games_per_batch: int = 64  # games a worker plays in lockstep (the network batch size)

    def table_probs(self) -> np.ndarray:
        p = np.asarray([self.p_self_interest, self.p_versus, self.p_mixed, self.p_passed], dtype=np.float64)
        if p.sum() <= 0:
            raise ValueError("table probabilities must not all be zero")
        return p / p.sum()


@dataclass(frozen=True)
class TableSpec:
    kind: str
    regime: Regime
    weak: tuple[str | None, ...] = (None, None, None, None)  # per seat: None = network, else weak kind / ckpt path
    passed: bool = False

    def network_seats(self) -> list[int]:
        return [s for s in range(NUM_PLAYERS) if self.weak[s] is None]

    def record_seat(self, acting: int) -> bool:
        """Whether this seat's decision is a training row.

        Versus attackers are a dump ruleset (``weak="malicious"``), not the network.
        Only the defender's moves are stored: the corpus is self-preservation only.
        """
        if self.weak[acting] is not None:
            return False
        if self.regime.is_versus:
            return acting == self.regime.target
        return True


def draw_table(rng: np.random.Generator, cfg: SelfPlayConfig) -> TableSpec:
    kind = TABLE_KINDS[int(rng.choice(len(TABLE_KINDS), p=cfg.table_probs()))]
    weak: list[str | None] = [None] * NUM_PLAYERS

    def draw_regime() -> Regime:
        p_vs = cfg.p_versus / max(cfg.p_self_interest + cfg.p_versus, 1e-9)
        return Regime.versus(int(rng.integers(NUM_PLAYERS))) if rng.random() < p_vs else Regime.self_interest()

    if kind == "self_interest":
        return TableSpec(kind, Regime.self_interest())
    if kind == "versus":
        target = int(rng.integers(NUM_PLAYERS))
        return TableSpec(kind, Regime.versus(target), versus_attackers(target))
    if kind == "mixed":
        pool = list(WEAK_KINDS) + list(cfg.weak_checkpoints)
        n_weak = int(rng.integers(1, 3))
        for s in rng.choice(NUM_PLAYERS, size=n_weak, replace=False):
            weak[int(s)] = pool[int(rng.integers(len(pool)))]
        return TableSpec(kind, Regime.self_interest(), tuple(weak))
    regime = draw_regime()
    attackers = versus_attackers(regime.target) if regime.is_versus else tuple(weak)
    return TableSpec(kind, regime, attackers, passed=True)


def with_malicious_attackers(table: TableSpec) -> TableSpec:
    """Ensure versus non-targets are the dump ruleset, not the network."""
    if not table.regime.is_versus:
        return table
    return TableSpec(table.kind, table.regime, versus_attackers(table.regime.target), table.passed)


def deal(seed: int, passed: bool) -> FastState:
    if not passed:
        return new_hold_round_fast(seed=seed)
    from hearts.config import GameConfig
    from hearts.engines.human import select_pass
    from hearts.state import GameState

    gs = GameState.new_game(GameConfig(seed=seed))
    for seat in range(NUM_PLAYERS):
        gs = gs.submit_pass(seat, select_pass(gs.hands[seat]))
    return from_game_state(gs)


# ----------------------------------------------------------------------------- weak players
class WeakPlayers:
    """Lazy pool of non-network seat drivers keyed by kind (``random``, ``human``, ``malicious``, checkpoint path)."""

    def __init__(
        self,
        rng: np.random.Generator,
        *,
        solver_cards: int = 24,
        node_limit: int = 400_000,
    ) -> None:
        self.rng = rng
        self.solver_cards = solver_cards
        self.node_limit = node_limit
        self._evals: dict[str, NetEvaluator] = {}
        self._template = None

    def _gs(self, state: FastState):
        from hearts.perfect.game import new_hold_round

        if self._template is None:
            self._template = new_hold_round(seed=0)
        return to_game_state(state, self._template)

    def choose(self, kind: str, state: FastState, *, target: int = 0) -> int:
        legal = state.legal_moves()
        if len(legal) == 1:
            return int(legal[0])
        if kind == "malicious":
            return choose_malicious(state, target, solver_cards=self.solver_cards, node_limit=self.node_limit)
        if kind == "random":
            return int(legal[int(self.rng.integers(len(legal)))])
        if kind == "human":
            from hearts.encode import encode_state
            from hearts.engines.human import select_card
            from hearts.legal import legal_mask_from_cards

            gs = self._gs(state)
            seat = gs.current_player
            legal_cards = gs.legal_moves_for(seat)
            return int(select_card(encode_state(gs, seat), legal_mask_from_cards(legal_cards)).card_id)
        ev = self._evals.get(kind)
        if ev is None:
            net, _ = load_checkpoint(kind)
            ev = self._evals[kind] = NetEvaluator(net.eval(), cache_size=20_000)
        priors, _ = ev.evaluate([state], [Regime.self_interest()])
        return int(np.argmax(priors[0]))


# ----------------------------------------------------------------------------- recording
class _Game:
    __slots__ = ("seed", "table", "state", "searcher", "rows", "search", "pending", "n_sims", "full")

    def __init__(self, seed: int, table: TableSpec, state: FastState, searcher: Searcher) -> None:
        self.seed = seed
        self.table = table
        self.state = state
        self.searcher = searcher
        self.rows: list[dict] = []
        self.search = None
        self.pending = None
        self.n_sims = 0
        self.full = False


def _ownership_targets(state: FastState, acting: int) -> np.ndarray:
    """Relative seat that holds each point card in its taken pile at round end."""
    own = np.zeros(len(POINT_CARD_IDS), dtype=np.int8)
    taken = list(state.taken)
    for i, cid in enumerate(POINT_CARD_IDS):
        bit = 1 << cid
        for s in range(NUM_PLAYERS):
            if taken[s] & bit:
                own[i] = (s - acting) % NUM_PLAYERS
                break
    return own


def _finish_game(game: _Game) -> tuple[dict, list[int]]:
    scores = [int(p) for p in game.state.round_points()]
    z_abs = normalize_scores(scores)
    n = len(game.rows)
    if n == 0:
        shard = make_shard(
            np.zeros((0, DECK_SIZE), np.int8), np.zeros((0, GLOBAL_DIM_V2), np.float32), np.zeros((0, DECK_SIZE), bool),
            np.zeros((0, DECK_SIZE), np.float32), np.zeros((0, 4), np.float32),
            root_value=np.zeros((0, 4), np.float32), exact=np.zeros((0, 4), bool),
            ownership=np.zeros((0, len(POINT_CARD_IDS)), np.int8), regime=np.zeros(0, np.int8),
            target=np.zeros(0, np.int8), policy_weight=np.zeros(0, np.float32), n_sims=np.zeros(0, np.int16),
        )
        return shard, scores
    cols: dict[str, list] = {k: [] for k in ("loc", "glob", "mask", "pi", "z", "rv", "exact", "own", "regime", "target", "pw", "ns")}
    for r in game.rows:
        acting = r["acting"]
        cols["loc"].append(r["loc"])
        cols["glob"].append(r["glob"])
        cols["mask"].append(r["mask"])
        cols["pi"].append(r["pi"])
        cols["z"].append(rotate_to_relative(z_abs, acting))
        cols["rv"].append(rotate_to_relative(r["root_value"], acting))
        cols["exact"].append(rotate_to_relative(r["exact"], acting))
        cols["own"].append(_ownership_targets(game.state, acting))
        cols["regime"].append(r["regime"])
        cols["target"].append(r["target"])
        cols["pw"].append(r["policy_weight"])
        cols["ns"].append(r["n_sims"])
    shard = make_shard(
        np.stack(cols["loc"]), np.stack(cols["glob"]), np.stack(cols["mask"]), np.stack(cols["pi"]),
        np.stack(cols["z"]).astype(np.float32),
        meta={"seed": game.seed, "table": game.table.kind, "regime": game.table.regime.name, "target": game.table.regime.target, "round_scores": scores},
        root_value=np.stack(cols["rv"]).astype(np.float32), exact=np.stack(cols["exact"]),
        ownership=np.stack(cols["own"]), regime=np.asarray(cols["regime"], np.int8),
        target=np.asarray(cols["target"], np.int8), policy_weight=np.asarray(cols["pw"], np.float32),
        n_sims=np.asarray(cols["ns"], np.int16),
    )
    return shard, scores


def play_games(
    net: AnyPerfectNet,
    seeds: list[int],
    search_cfg: SearchConfig,
    play_cfg: SelfPlayConfig | None = None,
    *,
    evaluator: NetEvaluator | None = None,
    rng: np.random.Generator | None = None,
    tables: list[TableSpec] | None = None,
) -> list[tuple[dict, list[int]]]:
    """Play one lockstep batch of games; return ``(shard, round_scores)`` per game (in ``seeds`` order)."""
    play_cfg = play_cfg or SelfPlayConfig()
    rng = rng if rng is not None else np.random.default_rng(seeds[0] if seeds else 0)
    net.eval()
    evaluator = evaluator or NetEvaluator(net)
    weak = WeakPlayers(rng, solver_cards=search_cfg.solver_cards_versus, node_limit=search_cfg.solver_node_limit)
    games: list[_Game] = []
    for i, seed in enumerate(seeds):
        table = tables[i] if tables is not None else draw_table(np.random.default_rng(seed), play_cfg)
        table = with_malicious_attackers(table)
        searcher = Searcher(net, search_cfg, seed=int(rng.integers(2**31)), evaluator=evaluator)
        games.append(_Game(seed, table, deal(seed, table.passed), searcher))

    def step_weak(game: _Game) -> None:
        """Advance through weak-seat moves and forced single-card moves until a network decision or the end."""
        while not game.state.is_over:
            acting = game.state.to_move
            kind = game.table.weak[acting]
            legal = game.state.legal_moves()
            if kind is not None:
                game.state = game.state.play(weak.choose(kind, game.state, target=game.table.regime.target))
            elif len(legal) == 1 and search_cfg.skip_single_move:
                game.state = game.state.play(int(legal[0]))
            else:
                return

    def start(g: _Game):
        """Next network decision of this game as a search object, or None when the round is over."""
        step_weak(g)
        if g.state.is_over:
            return None
        g.full = rng.random() < play_cfg.full_fraction
        g.n_sims = search_cfg.n_simulations if g.full else play_cfg.cheap_sims
        g.search = g.searcher.new_search(g.state, g.table.regime, add_noise=True, n_simulations=g.n_sims)
        return g.search

    def on_done(slot: int, search):
        g = games[slot]
        res = search.result()
        state = g.state
        acting = state.to_move
        temperature = play_cfg.temperature if state.trick_number < play_cfg.temperature_cutoff_trick else play_cfg.final_temperature
        card_id = select_action(res.pi, temperature, rng)
        if (g.full or res.exact or play_cfg.record_cheap) and g.table.record_seat(acting):
            regime = g.table.regime
            loc, glob = encode_one(state, acting)
            exact = np.zeros(NUM_PLAYERS, dtype=bool)
            if res.exact:
                if regime.is_versus:
                    exact[regime.target] = True
                else:
                    exact[:] = True
            # Only recorded seats reach here. Versus attackers are omitted by record_seat; the
            # defender's moves are self-preservation and do train the prior. Cheap searches do not.
            train_policy = g.full or res.exact
            g.rows.append({
                "acting": acting, "loc": loc, "glob": glob, "mask": legal_mask_array(state),
                "pi": res.pi.astype(np.float32), "root_value": np.asarray(res.root_value, dtype=np.float32),
                "exact": exact, "regime": regime.kind,
                "target": ((regime.target - acting) % NUM_PLAYERS) if regime.is_versus else -1,
                "policy_weight": 1.0 if train_policy else 0.0,
                "n_sims": 0 if res.exact else g.n_sims,
            })
        g.state = state.play(card_id)
        return start(g)

    # Continuous batching: every game always has one search in flight, so the network batch stays
    # full even though games are at different moves and budgets.
    run_search_stream([start(g) for g in games], evaluator, on_done)
    return [_finish_game(g) for g in games]


# ----------------------------------------------------------------------------- multi-process
_W: dict = {}


def _worker_init(state_dict_np: dict, net_config: dict, net_version: int, search_cfg: dict, play_cfg: dict) -> None:
    torch.set_num_threads(1)
    net = build_net(NetConfig(**net_config), net_version)
    net.load_state_dict({k: torch.from_numpy(v) for k, v in state_dict_np.items()})
    net.eval()
    _W["net"] = net
    _W["search"] = SearchConfig(**search_cfg)
    pc = dict(play_cfg)
    pc["weak_checkpoints"] = tuple(pc.get("weak_checkpoints", ()))
    _W["play"] = SelfPlayConfig(**pc)
    _W["evaluator"] = NetEvaluator(net)


def _shard_to_numpy(shard: dict) -> dict:
    return {k: (v.numpy() if isinstance(v, torch.Tensor) else v) for k, v in shard.items()}


def _shard_from_numpy(shard: dict) -> dict:
    return {k: (torch.from_numpy(v) if isinstance(v, np.ndarray) else v) for k, v in shard.items()}


def _worker_play(seeds: list[int]) -> list[tuple[dict, list[int]]]:
    out = play_games(_W["net"], seeds, _W["search"], _W["play"], evaluator=_W["evaluator"], rng=np.random.default_rng(seeds[0] * 7919 + 1))
    return [(_shard_to_numpy(s), sc) for s, sc in out]


def generate_games(
    net: AnyPerfectNet,
    n_games: int,
    *,
    base_seed: int,
    search_cfg: SearchConfig,
    play_cfg: SelfPlayConfig | None = None,
    workers: int = 1,
    progress: bool = False,
) -> tuple[dict, list[list[int]]]:
    """Play ``n_games`` rounds and return one merged shard plus per-game round scores."""
    play_cfg = play_cfg or SelfPlayConfig()
    seeds = [base_seed + i for i in range(n_games)]
    batches = [seeds[i : i + play_cfg.games_per_batch] for i in range(0, n_games, play_cfg.games_per_batch)]
    shards: list[dict] = []
    scores: list[list[int]] = []
    done = 0
    if workers <= 1:
        evaluator = NetEvaluator(net)
        for batch in batches:
            for shard, sc in play_games(net, batch, search_cfg, play_cfg, evaluator=evaluator, rng=np.random.default_rng(batch[0] * 7919 + 1)):
                shards.append(shard)
                scores.append(sc)
            done += len(batch)
            if progress:
                print(f"  games {done}/{n_games}", flush=True)
    else:
        from hearts.perfect.model import net_version

        state_dict_np = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
        ctx = mp.get_context("spawn")
        with ctx.Pool(
            processes=min(workers, len(batches)),
            initializer=_worker_init,
            initargs=(state_dict_np, net.config.to_dict(), net_version(net), search_cfg.to_dict(), asdict(play_cfg)),
        ) as pool:
            for results in pool.imap_unordered(_worker_play, batches):
                for shard_np, sc in results:
                    shards.append(_shard_from_numpy(shard_np))
                    scores.append(sc)
                done += len(results)
                if progress:
                    print(f"  games {done}/{n_games}", flush=True)
    merged = concat_shards([s for s in shards if s["z"].shape[0] > 0])
    merged["meta"] = {
        "base_seed": base_seed,
        "n_games": n_games,
        "n_simulations": search_cfg.n_simulations,
        "round_scores": scores,
        "tables": [s.get("meta", {}).get("table") for s in shards],
    }
    return merged, scores


def default_workers() -> int:
    return max(1, (os.cpu_count() or 2) - 1)


__all__ = [
    "SelfPlayConfig",
    "TableSpec",
    "WeakPlayers",
    "deal",
    "default_workers",
    "draw_table",
    "generate_games",
    "play_games",
    "with_malicious_attackers",
]
