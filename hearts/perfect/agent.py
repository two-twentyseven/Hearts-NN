from __future__ import annotations

import os
import threading
from pathlib import Path

import numpy as np
import torch

from hearts.cards import Card
from hearts.perfect.fast import from_game_state
from hearts.perfect.game import card_from_id
from hearts.perfect.model import PerfectNet, load_checkpoint
from hearts.perfect.regimes import Regime
from hearts.perfect.search import SearchConfig, Searcher
from hearts.state import GameState, Phase

CHECKPOINT_ENV = "HEARTS_PERFECT_CKPT"
SIMS_ENV = "HEARTS_PERFECT_SIMS"
DEFAULT_CHECKPOINT = Path("artifacts/perfect/latest.pt")
DEFAULT_SIMS = 400
MAX_LIVE_SIMULATIONS = 2000


def default_checkpoint_path() -> Path:
    return Path(os.environ.get(CHECKPOINT_ENV, str(DEFAULT_CHECKPOINT)))


def default_simulations() -> int:
    return int(os.environ.get(SIMS_ENV, DEFAULT_SIMS))


REGIME_ENV = "HEARTS_OMNISCIENT_REGIME"


def default_regime() -> str:
    """``paranoid`` (default): assume every other seat is out to get us; ``self_interest``: assume they play for themselves."""
    return os.environ.get(REGIME_ENV, "paranoid")


class OmniscientBot:
    """Perfect-information player for live games: trained PerfectNet + Gumbel search with an exact endgame solver.

    Works on any ``GameState`` in the PLAYING phase, including passing rounds and
    later rounds of a match; the encoder reads hands, the current trick, won
    tricks and match scores directly and ignores the event history.
    """

    def __init__(
        self,
        checkpoint: Path | str | None = None,
        *,
        n_simulations: int | None = None,
        net: PerfectNet | None = None,
        seed: int | None = None,
        regime: str | None = None,
    ) -> None:
        self.checkpoint = Path(checkpoint) if checkpoint is not None else default_checkpoint_path()
        self.search_cfg = SearchConfig(
            n_simulations=n_simulations if n_simulations is not None else default_simulations(),
        )
        self.regime = regime if regime is not None else default_regime()
        if self.regime not in ("paranoid", "self_interest"):
            raise ValueError("regime must be 'paranoid' or 'self_interest'")
        self._searcher: Searcher | None = None
        self._net = net
        self._net_iteration: int | None = None
        self._loaded_mtime: float | None = None
        self._lock = threading.RLock()  # play() holds it while net() may lazily load
        self._rng = np.random.default_rng(seed)

    # ----------------------------------------------------------------- loading
    def available(self) -> bool:
        return self._net is not None or self.checkpoint.exists()

    def _checkpoint_mtime(self) -> float | None:
        try:
            return self.checkpoint.stat().st_mtime
        except OSError:
            return None

    @property
    def net(self) -> PerfectNet:
        """Cached network; hot-reloads when the checkpoint file changes (e.g. training is still running)."""
        with self._lock:
            mtime = self._checkpoint_mtime()
            needs_load = self._net is None or (mtime is not None and mtime != self._loaded_mtime)
            if needs_load:
                if mtime is None:
                    if self._net is not None:
                        return self._net
                    raise FileNotFoundError(
                        f"No omniscient checkpoint at {self.checkpoint}. "
                        f"Train one with scripts/perfect_self_play.py or set ${CHECKPOINT_ENV}."
                    )
                try:
                    net, payload = load_checkpoint(self.checkpoint)
                except Exception:
                    # Likely a checkpoint mid-write by the trainer; keep the current net if we have one.
                    if self._net is not None:
                        return self._net
                    raise
                net.eval()
                self._net = net
                self._searcher = None
                self._net_iteration = payload.get("iteration")
                self._loaded_mtime = mtime
            return self._net

    @property
    def searcher(self) -> Searcher:
        with self._lock:
            net = self.net
            if self._searcher is None or self._searcher.net is not net:
                self._searcher = Searcher(net, self.search_cfg, seed=int(self._rng.integers(2**31)))
            return self._searcher

    @property
    def iteration(self) -> int | None:
        _ = self.net
        return self._net_iteration

    def reload(self) -> None:
        """Drop the cached network so the next move picks up a newer checkpoint."""
        with self._lock:
            self._net = None
            self._searcher = None
            self._net_iteration = None
            self._loaded_mtime = None

    # ------------------------------------------------------------------ acting
    @torch.inference_mode()
    def play(self, state: GameState, n_simulations: int | None = None) -> Card | None:
        if state.phase is not Phase.PLAYING:
            return None
        legal = state.legal_moves_for(state.current_player)
        if not legal:
            return None
        if len(legal) == 1:
            return legal[0]
        sims = self.search_cfg.n_simulations if n_simulations is None else int(n_simulations)
        if sims < 0 or sims > MAX_LIVE_SIMULATIONS:
            raise ValueError(f"n_simulations must be between 0 and {MAX_LIVE_SIMULATIONS}")
        acting = state.current_player
        regime = Regime.versus(acting) if self.regime == "paranoid" else Regime.self_interest()
        with self._lock:
            # A zero budget is one network evaluation of this position. A reused tree
            # would answer from visits already stored on that node.
            if sims == 0:
                self.searcher.reset()
            result = self.searcher.search(from_game_state(state), regime, add_noise=False, n_simulations=sims)
        return card_from_id(int(result.chosen))

    def pass_cards(self, hand: list[Card]) -> list[Card]:
        """Passing is outside what the network was trained on; use the hand heuristic."""
        from hearts.engines.human import select_pass

        return select_pass(list(hand))


_shared: OmniscientBot | None = None
_shared_lock = threading.Lock()


def shared_bot() -> OmniscientBot:
    """Process-wide bot instance (one loaded network per server)."""
    global _shared
    if _shared is None:
        with _shared_lock:
            if _shared is None:
                _shared = OmniscientBot()
    return _shared


def set_shared_bot(bot: OmniscientBot | None) -> None:
    global _shared
    with _shared_lock:
        _shared = bot
