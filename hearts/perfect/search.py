"""Tree search on a fully known deal: Gumbel AlphaZero (default) or PUCT.

Design
------
* Nodes keep per-action numpy arrays (priors, visit counts, summed values); values
  are absolute-seat vectors in [-1, 1]. Each seat picks moves by the scalar
  ``U[seat] @ value`` given by the :class:`Regime` utility matrix, so the same
  tree serves self-interested play, paranoid defense and coalition attack.
* Leaves are scored by the network, by the true final score when the round is
  over, or by the exact solver when few enough cards remain (then the node is
  terminal: its subtree is solved).
* Root: Sequential Halving with Gumbel noise (Danihelka et al. 2022) and the
  completed-Q improved policy as the training target. Interior nodes use the
  deterministic ``argmax(pi' - N/(1+sum N))`` rule. ``algorithm="puct"`` gives
  the classic PUCT with Dirichlet noise for A/B comparison.
* Forced single-card positions are played through without a simulation, the
  network cache is keyed by Zobrist hash, and :class:`Searcher` reuses the
  subtree between consecutive decisions of the same game.
* :func:`run_searches` drives many independent searches in lockstep so that one
  ``predict`` call serves one leaf per search (used by self-play workers).
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from hearts.perfect import _fast
from hearts.perfect.encode import GLOBAL_DIM, normalize_scores
from hearts.perfect.fast import FastState, encode_batch, from_game_state
from hearts.perfect.model import PerfectNet, advantage_to_relative_z
from hearts.perfect.regimes import Regime
from hearts.perfect.solver import solve_z
from hearts.rules import NUM_PLAYERS
from hearts.state import DECK_SIZE, GameState

ALGORITHMS = ("gumbel", "puct")


@dataclass(frozen=True)
class SearchConfig:
    n_simulations: int = 200
    algorithm: str = "gumbel"
    # PUCT
    c_puct: float = 1.5
    fpu_reduction: float = 0.25
    dirichlet_alpha: float = 0.6
    dirichlet_eps: float = 0.25
    # Gumbel
    max_considered_actions: int = 16
    c_visit: float = 50.0
    c_scale: float = 1.0
    gumbel_scale: float = 1.0
    # Minimum best-to-worst spread (in value units; 1 point = 2/26) that the completed-Q transform
    # rescales to the full [0, 1] range. Below this, differences stay proportionally small instead of
    # being stretched to "always play the 5c over the 4c".
    min_value_gap: float = 4.0 / 26.0
    # Sequential Halving does not drop a card until every still-considered card has this many visits
    # from *this* search. 8 is enough that a moon-attempt's first heart is judged by several value
    # evals, not one; a 100-sim cheap search with 13 legal cards never cuts at all.
    sh_min_visits: int = 8
    # Exact solver inside the tree (cards left in all hands at or below which a node is solved).
    solver_cards_versus: int = 24
    solver_cards_self: int = 16
    solver_node_limit: int = 400_000
    collapse_forced_moves: bool = True
    tree_reuse: bool = True
    skip_single_move: bool = True

    def __post_init__(self) -> None:
        if self.algorithm not in ALGORITHMS:
            raise ValueError(f"algorithm must be one of {ALGORITHMS}")

    def to_dict(self) -> dict:
        return asdict(self)

    def solver_cards(self, regime: Regime) -> int:
        return self.solver_cards_versus if regime.is_versus else self.solver_cards_self


@dataclass
class SearchResult:
    visit_counts: np.ndarray  # (52,) int
    pi: np.ndarray  # (52,) float32 training target (Gumbel: completed-Q improved policy; PUCT: visit distribution)
    root_value: np.ndarray  # (4,) value of the recommended move (its subtree mean), absolute seats; exact when solved
    q_values: np.ndarray  # (52,) acting player's objective per visited action, NaN otherwise
    action_ids: list[int]
    chosen: int  # card id the search recommends (Gumbel: SH winner; PUCT: most visited)
    root: "Node | None" = None
    exact: bool = False  # root was solved exactly
    n_simulations: int = 0

    def mean_points(self) -> np.ndarray:
        return 13.0 * (1.0 - self.root_value)


# ----------------------------------------------------------------------------- nodes
class Node:
    __slots__ = (
        "state", "to_move", "actions", "logits", "P", "N", "W", "children", "value", "terminal",
        "value_sum", "visits",
    )

    def __init__(self, state: FastState) -> None:
        self.state = state
        self.to_move = state.to_move
        self.actions: np.ndarray | None = None
        self.logits: np.ndarray | None = None
        self.P: np.ndarray | None = None
        self.N: np.ndarray | None = None
        self.W: np.ndarray | None = None
        self.children: list[Node | None] | None = None
        self.value: np.ndarray | None = None  # own evaluation (net / exact), absolute seats
        self.terminal = False
        self.value_sum = np.zeros(NUM_PLAYERS, dtype=np.float64)
        self.visits = 0

    @property
    def expanded(self) -> bool:
        return self.actions is not None

    def set_terminal(self, value: np.ndarray) -> None:
        self.terminal = True
        self.value = np.asarray(value, dtype=np.float64)

    def expand(self, priors52: np.ndarray, value: np.ndarray, legal_ids: list[int]) -> None:
        self.actions = np.asarray(legal_ids, dtype=np.int64)
        p = priors52[self.actions].astype(np.float64)
        s = p.sum()
        p = p / s if s > 0 else np.full(len(p), 1.0 / len(p))
        self.P = p
        self.logits = np.log(np.maximum(p, 1e-12))
        self.N = np.zeros(len(p), dtype=np.int64)
        self.W = np.zeros((len(p), NUM_PLAYERS), dtype=np.float64)
        self.children = [None] * len(p)
        self.value = np.asarray(value, dtype=np.float64)

    def mean_value(self) -> np.ndarray:
        if self.visits == 0:
            return self.value.copy() if self.value is not None else np.zeros(NUM_PLAYERS)
        return self.value_sum / self.visits

    def q_for(self, u_row: np.ndarray) -> np.ndarray:
        """Per-action mean objective for the acting seat (NaN where unvisited)."""
        q = np.full(len(self.actions), np.nan)
        vis = self.N > 0
        q[vis] = (self.W[vis] @ u_row) / self.N[vis]
        return q


# ----------------------------------------------------------------------------- evaluator
class NetEvaluator:
    """Batched network evaluation with a hash-keyed cache. Works with v1 (18 globals) and v2 nets.

    The cache key is the position only. The network does not see the regime; each search applies
    its own utility matrix to the returned 4-vector.
    """

    def __init__(self, net: PerfectNet, cache_size: int = 200_000) -> None:
        self.net = net.eval()
        self.global_dim = int(getattr(net, "global_dim", GLOBAL_DIM))
        self.cache: OrderedDict[tuple, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self.cache_size = cache_size
        self.hits = 0
        self.misses = 0
        self._bit_index = np.arange(DECK_SIZE, dtype=np.uint64)

    def legal_masks(self, states: list[FastState]) -> np.ndarray:
        m = np.asarray([s.legal_mask() for s in states], dtype=np.uint64)
        return ((m[:, None] >> self._bit_index) & np.uint64(1)).astype(bool)

    @torch.inference_mode()
    def evaluate(self, states: list[FastState], regimes: list[Regime]) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Return per-state ``(priors52, value_abs4)``; priors are a softmax over legal cards."""
        n = len(states)
        priors_out: list[np.ndarray | None] = [None] * n
        values_out: list[np.ndarray | None] = [None] * n
        miss_idx: list[int] = []
        keys: list[tuple] = []
        if len(regimes) != n:
            raise ValueError(f"expected {n} regimes, got {len(regimes)}")
        for i, s in enumerate(states):
            key = (s.hash_full(),)
            keys.append(key)
            hit = self.cache.get(key)
            if hit is not None:
                priors_out[i], values_out[i] = hit
                self.hits += 1
            else:
                miss_idx.append(i)
        if miss_idx:
            self.misses += len(miss_idx)
            ms = [states[i] for i in miss_idx]
            loc, glob = encode_batch(ms)
            masks = self.legal_masks(ms)
            locs_t = torch.from_numpy(loc.astype(np.int64))
            globs_t = torch.from_numpy(np.ascontiguousarray(glob[:, : self.global_dim]))
            mask_t = torch.from_numpy(masks)
            out = self.net(locs_t, globs_t, legal_mask=mask_t)
            priors = torch.softmax(out.logits, dim=-1)
            priors = torch.nan_to_num(priors, nan=0.0).cpu().numpy()
            values_rel = self.net.expected_values(out) if hasattr(self.net, "expected_values") else out.values
            values_rel = values_rel.cpu().numpy()
            if values_rel.ndim == 1 or values_rel.shape[-1] == 1:
                # v2: one advantage for the player to move. Opponents share the rest equally.
                values_rel = advantage_to_relative_z(np.reshape(values_rel, (values_rel.shape[0],)))
            for j, i in enumerate(miss_idx):
                acting = ms[j].to_move
                v_abs = np.roll(values_rel[j].astype(np.float64), acting)  # result[abs] = rel[(abs - acting) % 4]
                p = priors[j].astype(np.float32)
                priors_out[i], values_out[i] = p, v_abs
                self.cache[keys[i]] = (p, v_abs)
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        return priors_out, values_out  # type: ignore[return-value]


# ----------------------------------------------------------------------------- gumbel helpers
def sequence_of_considered_visits(
    max_num_considered: int, num_simulations: int, min_visits: int = 0
) -> np.ndarray:
    """Visit-count schedule for Sequential Halving (as in DeepMind's mctx).

    ``min_visits`` keeps the full considered set until every card in it has been tried that many
    times, so a single unlucky value-head eval cannot eliminate a moon-attempt (or any other
    delayed-payoff line) on the first cut.
    """
    if max_num_considered <= 1:
        return np.arange(num_simulations, dtype=np.int64)
    log2max = int(math.ceil(math.log2(max_num_considered)))
    sequence: list[int] = []
    visits = [0] * max_num_considered
    num_considered = max_num_considered
    while len(sequence) < num_simulations:
        num_extra = max(1, num_simulations // (log2max * num_considered))
        for _ in range(num_extra):
            sequence.extend(visits[:num_considered])
            for i in range(num_considered):
                visits[i] += 1
        if visits[0] >= min_visits:
            num_considered = max(2, num_considered // 2)
    return np.asarray(sequence[:num_simulations], dtype=np.int64)


def completed_q_transform(
    node: Node, u_row: np.ndarray, c_visit: float, c_scale: float, min_value_gap: float = 0.0
) -> np.ndarray:
    """mctx ``qtransform_completed_by_mix_value``: fill unvisited actions with the mixed value,
    rescale to [0, 1] across actions, and scale by (c_visit + max N) * c_scale.

    ``min_value_gap`` floors the rescaling denominator so that a spread smaller than it is not
    stretched to the full range (tiny differences stay tiny)."""
    n = node.N
    q = node.q_for(u_row)
    visited = n > 0
    raw_value = float(node.value @ u_row)
    total_n = int(n.sum())
    if visited.any():
        prior_vis = node.P[visited]
        weighted_q = float((prior_vis * q[visited]).sum() / max(prior_vis.sum(), 1e-12))
    else:
        weighted_q = 0.0
    mix_value = (raw_value + total_n * weighted_q) / (total_n + 1)
    completed = np.where(visited, q, mix_value)
    lo, hi = completed.min(), completed.max()
    rescaled = (completed - lo) / max(hi - lo, min_value_gap, 1e-8)
    return (c_visit + float(n.max())) * c_scale * rescaled


def improved_policy(
    node: Node, u_row: np.ndarray, c_visit: float, c_scale: float, min_value_gap: float = 0.0
) -> np.ndarray:
    sigma = completed_q_transform(node, u_row, c_visit, c_scale, min_value_gap)
    z = node.logits + sigma
    z = z - z.max()
    p = np.exp(z)
    return p / p.sum()


# ----------------------------------------------------------------------------- one search
class Search:
    """One in-progress search over a tree. Drive it with :func:`run_searches`."""

    def __init__(
        self,
        root: Node,
        regime: Regime,
        cfg: SearchConfig,
        rng: np.random.Generator,
        *,
        add_noise: bool,
        solver_cache: dict,
        n_simulations: int | None = None,
    ) -> None:
        self.root = root
        self.regime = regime
        self.U = regime.utility_matrix()
        self.cfg = cfg
        self.rng = rng
        self.add_noise = add_noise
        self.solver_cache = solver_cache
        self.n_simulations = cfg.n_simulations if n_simulations is None else n_simulations
        self.sim = 0
        self.done = False
        self.root_player = root.to_move
        # Gumbel root plan (built after the root is expanded)
        self.gumbel: np.ndarray | None = None
        self.considered: np.ndarray | None = None
        self.schedule: np.ndarray | None = None
        # pending leaf awaiting evaluation
        self._pending: tuple[Node, list[tuple[Node, int]]] | None = None

    # -- helpers
    def _leaf_value_if_known(self, node: Node) -> np.ndarray | None:
        """True terminal or solver-solvable leaf value; marks the node terminal."""
        if node.terminal:
            return node.value
        st = node.state
        if st.is_over:
            node.set_terminal(normalize_scores(st.final_scores()).astype(np.float64))
            return node.value
        limit = 0 if self.n_simulations <= 0 else self.cfg.solver_cards(self.regime)
        if limit > 0 and st.cards_left <= limit:
            seat = self.regime.solver_seat(self.root_player)
            key = (st.hash_solver(), self.regime.kind, seat)
            z = self.solver_cache.get(key)
            if z is None and key not in self.solver_cache:
                z = solve_z(st, self.regime.kind, seat, node_limit=self.cfg.solver_node_limit)
                self.solver_cache[key] = z
            if z is not None:
                node.set_terminal(np.asarray(z, dtype=np.float64))
                return node.value
        return None

    def _make_child(self, node: Node, idx: int) -> Node:
        st = node.state.play(int(node.actions[idx]))
        if self.cfg.collapse_forced_moves:
            st = st.fast_forward_forced()
        child = Node(st)
        node.children[idx] = child
        return child

    def _prepare_root(self) -> None:
        root = self.root
        if self.cfg.algorithm == "puct":
            if self.add_noise and self.cfg.dirichlet_eps > 0 and len(root.actions) > 1:
                noise = self.rng.dirichlet([self.cfg.dirichlet_alpha] * len(root.actions))
                root.P = (1 - self.cfg.dirichlet_eps) * root.P + self.cfg.dirichlet_eps * noise
                root.logits = np.log(np.maximum(root.P, 1e-12))
            return
        a = len(root.actions)
        scale = self.cfg.gumbel_scale if self.add_noise else 0.0
        self.gumbel = scale * self.rng.gumbel(size=a) if scale > 0 else np.zeros(a)
        m = min(self.cfg.max_considered_actions, a, max(self.n_simulations, 1))
        top = np.argsort(-(self.gumbel + root.logits), kind="stable")[:m]
        self.considered = np.sort(top)
        self.schedule = sequence_of_considered_visits(m, self.n_simulations, self.cfg.sh_min_visits)
        self.N0 = root.N.copy()  # visits inherited from a reused tree do not count toward the schedule

    def _select_root(self) -> int:
        root = self.root
        u_row = self.U[root.to_move]
        if self.cfg.algorithm == "puct":
            return self._select_puct(root)
        sigma = completed_q_transform(root, u_row, self.cfg.c_visit, self.cfg.c_scale, self.cfg.min_value_gap)
        score = np.full(len(root.actions), -np.inf)
        score[self.considered] = (self.gumbel + root.logits + sigma)[self.considered]
        want = self.schedule[self.sim]
        eligible = score.copy()
        eligible[(root.N - self.N0) != want] = -np.inf
        if not np.isfinite(eligible).any():
            eligible = score  # schedule drift (should not happen); fall back to best overall
        return int(np.argmax(eligible))

    def _select_puct(self, node: Node) -> int:
        u_row = self.U[node.to_move]
        total = int(node.N.sum())
        parent_q = float(node.mean_value() @ u_row) - self.cfg.fpu_reduction
        q = np.full(len(node.actions), parent_q)
        vis = node.N > 0
        q[vis] = (node.W[vis] @ u_row) / node.N[vis]
        u = self.cfg.c_puct * node.P * math.sqrt(max(total, 1)) / (1 + node.N)
        return int(np.argmax(q + u))

    def _select_interior(self, node: Node) -> int:
        if self.cfg.algorithm == "puct":
            return self._select_puct(node)
        u_row = self.U[node.to_move]
        pi = improved_policy(node, u_row, self.cfg.c_visit, self.cfg.c_scale, self.cfg.min_value_gap)
        total = int(node.N.sum())
        return int(np.argmax(pi - node.N / (1 + total)))

    # -- protocol shared with CSearch (driven by run_searches)
    @property
    def root_state(self) -> FastState:
        return self.root.state

    def needs_root_eval(self) -> bool:
        return not self.root.expanded and not self.root.terminal

    def set_root_eval(self, priors52: np.ndarray | None, value: np.ndarray | None) -> None:
        """Expand the root (if needed), add exploration noise, and build the Gumbel plan."""
        if self.needs_root_eval():
            self.root.expand(priors52, value, self.root.state.legal_moves())
        self.sim = 0
        self.done = False
        if self.root.terminal or (len(self.root.actions) == 1 and self.cfg.skip_single_move) or self.n_simulations <= 0:
            self.done = True
            return
        self._prepare_root()

    def select_leaf(self) -> FastState | None:
        """Run simulations until one needs a network evaluation; return that leaf's state,
        or None once the budget is spent."""
        while not self.done:
            node = self.root
            path: list[tuple[Node, int]] = []
            idx = self._select_root()
            while True:
                path.append((node, idx))
                child = node.children[idx]
                if child is None:
                    child = self._make_child(node, idx)
                node = child
                known = self._leaf_value_if_known(node)
                if known is not None:
                    self._backup(path, node, known)
                    break
                if not node.expanded:
                    self._pending = (node, path)
                    return node.state
                idx = self._select_interior(node)
        return None

    def apply_eval(self, priors52: np.ndarray, value: np.ndarray) -> None:
        node, path = self._pending
        self._pending = None
        node.expand(priors52, value, node.state.legal_moves())
        self._backup(path, node, node.value)

    def _backup(self, path: list[tuple[Node, int]], leaf: Node, value: np.ndarray) -> None:
        leaf.value_sum += value
        leaf.visits += 1
        for node, idx in path:
            node.N[idx] += 1
            node.W[idx] += value
            node.value_sum += value
            node.visits += 1
        self.sim += 1
        if self.sim >= self.n_simulations:
            self.done = True

    # -- result
    def result(self) -> SearchResult:
        root = self.root
        acting = root.to_move
        u_row = self.U[acting]
        visit_counts = np.zeros(DECK_SIZE, dtype=np.int64)
        pi = np.zeros(DECK_SIZE, dtype=np.float32)
        q_values = np.full(DECK_SIZE, np.nan)
        if root.terminal:
            # Root solved exactly: distribute mass over exact-optimal moves.
            from hearts.perfect.solver import solve_moves

            mv = solve_moves(root.state, self.regime.kind, self.regime.solver_seat(acting), node_limit=self.cfg.solver_node_limit)
            best = sorted(mv.optimal)
            for c in best:
                pi[c] = 1.0 / len(best)
                visit_counts[c] = 1
            attacker = self.regime.is_versus and acting != self.regime.target
            for c, cost in mv.cost.items():
                # versus: cost is the target's points (negated for an attacker).
                # self_interest: cost is own points minus the table mean; q = z_i − mean(z).
                if self.regime.is_versus:
                    q_values[c] = -(1.0 + 2.0 * cost / 26.0) if attacker else 1.0 - 2.0 * cost / 26.0
                else:
                    q_values[c] = -2.0 * cost / 26.0
            return SearchResult(visit_counts, pi, root.mean_value(), q_values, sorted(mv.cost), best[0], root, True, 0)
        actions = root.actions
        visit_counts[actions] = root.N
        q = root.q_for(u_row)
        q_values[actions] = q
        if len(actions) == 1:
            pi[actions[0]] = 1.0
            idx = 0
        elif self.cfg.algorithm == "puct" or root.N.sum() == 0:
            total = root.N.sum()
            pi[actions] = (root.N / total) if total > 0 else root.P
            idx = int(np.argmax(root.N)) if total > 0 else int(np.argmax(root.P))
        else:
            pi[actions] = improved_policy(root, u_row, self.cfg.c_visit, self.cfg.c_scale, self.cfg.min_value_gap).astype(np.float32)
            sigma = completed_q_transform(root, u_row, self.cfg.c_visit, self.cfg.c_scale, self.cfg.min_value_gap)
            score = self.gumbel + root.logits + sigma
            cand = np.full(len(actions), -np.inf)
            cand[self.considered] = score[self.considered]
            # Only this search's visits decide who survived Sequential Halving; visits inherited
            # from a reused tree must not let an eliminated card win on leftover counts.
            fresh = root.N - self.N0
            max_visit = fresh[self.considered].max()
            cand[fresh != max_visit] = -np.inf
            idx = int(np.argmax(cand))
        chosen = int(actions[idx])
        # Position value = value of the move we recommend (not the average over every card the
        # tournament tried, which includes deliberately bad ones and understates the position).
        root_value = (root.W[idx] / root.N[idx]) if root.N[idx] > 0 else root.mean_value()
        return SearchResult(visit_counts, pi, np.asarray(root_value, dtype=np.float64), q_values, [int(a) for a in actions], chosen, root, False, self.sim)


def run_searches(searches: list, evaluator: NetEvaluator) -> None:
    """Advance every search (Python ``Search`` or ``CSearch``) to completion, batching leaf
    evaluations across searches: one ``predict`` call per lockstep round."""
    pending_root = [s for s in searches if s.needs_root_eval()]
    if pending_root:
        priors, values = evaluator.evaluate([s.root_state for s in pending_root], [s.regime for s in pending_root])
        for s, p, v in zip(pending_root, priors, values):
            s.set_root_eval(p, v)
    for s in searches:
        if s not in pending_root:
            s.set_root_eval(None, None)
    active = [s for s in searches if not s.done]
    while active:
        leaves: list = []
        states: list[FastState] = []
        for s in active:
            st = s.select_leaf()
            if st is not None:
                leaves.append(s)
                states.append(st)
        if leaves:
            priors, values = evaluator.evaluate(states, [s.regime for s in leaves])
            for s, p, v in zip(leaves, priors, values):
                s.apply_eval(p, v)
        active = [s for s in active if not s.done]


def run_search_stream(searches: list, evaluator: NetEvaluator, on_done) -> None:
    """Continuous batching over many *slots* (e.g. games): every lockstep round evaluates one leaf (or
    the root) of every active search in a single network call; whenever a search finishes,
    ``on_done(slot, search)`` consumes it and returns the slot's next search (or ``None`` to retire
    the slot). Unlike :func:`run_searches`, the batch stays full while slots are at different
    stages (cheap vs. full budgets, early solved roots, ...).

    ``searches`` holds the initial search per slot (``None`` = idle slot).
    """
    slots: list = list(searches)
    started: list[bool] = [False] * len(slots)
    while True:
        states: list[FastState] = []
        regimes: list[Regime] = []
        who: list[tuple[int, bool]] = []  # (slot, is_root_eval)
        for i, s in enumerate(slots):
            if s is None:
                continue
            if not started[i]:
                if s.needs_root_eval():
                    states.append(s.root_state)
                    regimes.append(s.regime)
                    who.append((i, True))
                    continue
                s.set_root_eval(None, None)
                started[i] = True
            if not s.done:
                st = s.select_leaf()
                if st is not None:
                    states.append(st)
                    regimes.append(s.regime)
                    who.append((i, False))
        if states:
            priors, values = evaluator.evaluate(states, regimes)
            for (i, is_root), p, v in zip(who, priors, values):
                if is_root:
                    slots[i].set_root_eval(p, v)
                    started[i] = True
                else:
                    slots[i].apply_eval(p, v)
        any_active = False
        for i, s in enumerate(slots):
            if s is None:
                continue
            if started[i] and s.done:
                nxt = on_done(i, s)
                slots[i] = nxt
                started[i] = False
                if nxt is not None:
                    any_active = True
            else:
                any_active = True
        if not any_active:
            return


class CSearch:
    """Same protocol as :class:`Search`, backed by the C ``SearchTree``."""

    def __init__(
        self,
        state: FastState,
        regime: Regime,
        cfg: SearchConfig,
        rng: np.random.Generator,
        *,
        add_noise: bool,
        n_simulations: int | None = None,
        tree: "_fast.SearchTree | None" = None,
    ) -> None:
        self.regime = regime
        self.cfg = cfg
        self.rng = rng
        self.add_noise = add_noise
        self.n_simulations = cfg.n_simulations if n_simulations is None else n_simulations
        if tree is None:
            tree = _fast.SearchTree(
                state,
                regime.utility_matrix().reshape(-1).tolist(),
                regime.kind,
                regime.target,
                -1,
                n_simulations=self.n_simulations,
                algorithm=cfg.algorithm,
                max_considered_actions=cfg.max_considered_actions,
                c_visit=cfg.c_visit,
                c_scale=cfg.c_scale,
                min_value_gap=cfg.min_value_gap,
                sh_min_visits=cfg.sh_min_visits,
                c_puct=cfg.c_puct,
                fpu_reduction=cfg.fpu_reduction,
                dirichlet_eps=cfg.dirichlet_eps,
                solver_cards=0 if self.n_simulations <= 0 else cfg.solver_cards(regime),
                solver_node_limit=cfg.solver_node_limit,
                collapse_forced_moves=cfg.collapse_forced_moves,
                skip_single_move=cfg.skip_single_move,
            )
        else:
            tree.n_simulations = self.n_simulations  # a reused tree keeps its arena, not the old budget
        self.tree = tree

    @property
    def root_state(self) -> FastState:
        return self.tree.root_state()

    @property
    def done(self) -> bool:
        return bool(self.tree.done)

    def needs_root_eval(self) -> bool:
        return bool(self.tree.needs_root_eval())

    def set_root_eval(self, priors52, value) -> None:
        noise = None
        if self.add_noise and not self.tree.root_terminal:
            n_actions = len(self.root_state.legal_moves())
            if self.cfg.algorithm == "gumbel":
                if self.cfg.gumbel_scale > 0:
                    noise = (self.cfg.gumbel_scale * self.rng.gumbel(size=n_actions)).tolist()
            elif self.cfg.dirichlet_eps > 0 and n_actions > 1:
                noise = self.rng.dirichlet([self.cfg.dirichlet_alpha] * n_actions).tolist()
        p = None if priors52 is None else np.ascontiguousarray(priors52, dtype=np.float32)
        v = None if value is None else np.ascontiguousarray(value, dtype=np.float64)
        self.tree.set_root_eval(p, v, noise)

    def select_leaf(self) -> FastState | None:
        return self.tree.select()

    def apply_eval(self, priors52, value) -> None:
        self.tree.apply(np.ascontiguousarray(priors52, dtype=np.float32), np.ascontiguousarray(value, dtype=np.float64))

    def result(self) -> SearchResult:
        visits, pi, root_value, q, actions, chosen, exact, n_sims = self.tree.result()
        return SearchResult(
            np.asarray(visits, dtype=np.int64),
            np.asarray(pi, dtype=np.float32),
            np.asarray(root_value, dtype=np.float64),
            np.asarray(q, dtype=np.float64),
            list(actions),
            int(chosen),
            None,
            bool(exact),
            int(n_sims),
        )


# ----------------------------------------------------------------------------- searcher (tree reuse)
class Searcher:
    """Stateful search for one network: caches evaluations and solver results, reuses the tree.

    ``backend="c"`` (default) uses the C ``SearchTree``; ``backend="python"`` is the reference
    implementation (same algorithm, same results, slower).
    """

    def __init__(
        self,
        net: PerfectNet,
        cfg: SearchConfig | None = None,
        *,
        seed: int | None = None,
        evaluator: NetEvaluator | None = None,
        backend: str = "c",
    ) -> None:
        if backend not in ("c", "python"):
            raise ValueError("backend must be 'c' or 'python'")
        self.cfg = cfg or SearchConfig()
        self.backend = backend
        self.net = net
        self.evaluator = evaluator or NetEvaluator(net)
        self.rng = np.random.default_rng(seed)
        self.solver_cache: dict = {}
        self._root: Node | None = None
        self._tree = None
        self._root_key: tuple | None = None

    # -- python backend tree reuse
    def _find_reusable(self, state: FastState, regime: Regime) -> Node | None:
        if not self.cfg.tree_reuse or self._root is None or self._root_key != (regime.kind, regime.target):
            return None
        target = state.hash_full()
        frontier = [self._root]
        for _ in range(NUM_PLAYERS + 1):
            nxt = []
            for node in frontier:
                if node.state.hash_full() == target and node.state == state:
                    return node
                if node.children:
                    nxt.extend(ch for ch in node.children if ch is not None)
            frontier = nxt
            if not frontier:
                break
        return None

    def _make_search(self, state: FastState, regime: Regime, add_noise: bool, n_simulations: int | None):
        key = (regime.kind, regime.target)
        if self.backend == "python":
            root = self._find_reusable(state, regime)
            if root is None:
                root = Node(state)
            s = Search(root, regime, self.cfg, self.rng, add_noise=add_noise, solver_cache=self.solver_cache, n_simulations=n_simulations)
            s._leaf_value_if_known(root)
            self._root, self._root_key = root, key
            return s
        tree = None
        if self.cfg.tree_reuse and self._tree is not None and self._root_key == key and self._tree.reroot(state):
            tree = self._tree
        s = CSearch(state, regime, self.cfg, self.rng, add_noise=add_noise, n_simulations=n_simulations, tree=tree)
        self._tree, self._root_key = s.tree, key
        return s

    def search(
        self,
        state: FastState,
        regime: Regime | None = None,
        *,
        add_noise: bool = False,
        n_simulations: int | None = None,
    ) -> SearchResult:
        if state.is_over:
            raise ValueError("Cannot search a finished round")
        regime = regime or Regime.self_interest()
        s = self._make_search(state, regime, add_noise, n_simulations)
        run_searches([s], self.evaluator)
        return s.result()

    def new_search(self, state: FastState, regime: Regime, *, add_noise: bool, n_simulations: int | None = None):
        """A search object for :func:`run_searches` (lockstep batching across games)."""
        return self._make_search(state, regime, add_noise, n_simulations)

    def reset(self) -> None:
        self._root = None
        self._tree = None
        self._root_key = None


def search_game_state(searcher: Searcher, gs: GameState, regime: Regime | None = None, **kw) -> SearchResult:
    return searcher.search(from_game_state(gs), regime, **kw)


def select_action(pi: np.ndarray, temperature: float, rng: np.random.Generator) -> int:
    """Pick a card id from a policy vector. ``temperature <= 0`` is greedy."""
    if temperature <= 0:
        return int(np.argmax(pi))
    logits = np.where(pi > 0, np.log(np.maximum(pi, 1e-12)) / temperature, -np.inf)
    logits -= logits.max()
    probs = np.exp(logits)
    probs /= probs.sum()
    return int(rng.choice(DECK_SIZE, p=probs))


# ----------------------------------------------------------------------------- strength-suite agent
class SearchStrengthAgent:
    """Adapter for :mod:`hearts.perfect.strength`: plays with :class:`Searcher` under the given regime."""

    def __init__(self, net: PerfectNet, sims: int, name: str, seed: int = 0, **options) -> None:
        cfg_kwargs = {k: v for k, v in options.items() if k in SearchConfig.__dataclass_fields__}
        if "solver" in options and not options["solver"]:
            cfg_kwargs["solver_cards_versus"] = 0
            cfg_kwargs["solver_cards_self"] = 0
        self.cfg = SearchConfig(n_simulations=sims, tree_reuse=False, **cfg_kwargs)
        self.searcher = Searcher(net, self.cfg, seed=seed, backend=options.get("backend", "c"))
        self.name = name

    def act(self, state: FastState, regime: Regime) -> tuple[int, np.ndarray | None]:
        res = self.searcher.search(state, regime, add_noise=False)
        return res.chosen, res.mean_points()


__all__ = [
    "ALGORITHMS",
    "CSearch",
    "NetEvaluator",
    "Node",
    "Search",
    "SearchConfig",
    "SearchResult",
    "SearchStrengthAgent",
    "Searcher",
    "completed_q_transform",
    "improved_policy",
    "run_search_stream",
    "run_searches",
    "search_game_state",
    "select_action",
    "sequence_of_considered_visits",
]
