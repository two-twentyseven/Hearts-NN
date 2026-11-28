from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from hearts.perfect.agent import MAX_LIVE_SIMULATIONS, shared_bot

from hearts.api.bot import advance_bots, advance_one_bot
from hearts.api.game_store import DEFAULT_DIFFICULTY, OMNISCIENT_DIFFICULTY, store
from hearts.api.replay import note_opening, note_play, payload as replay_payload, reset as reset_replay
from hearts.api.serialize import card_to_id, cards_from_ids, card_from_id, state_for_viewer
from hearts.config import GameConfig
from hearts.puzzles import load_puzzles, puzzle_by_name
from hearts.rules import NUM_PLAYERS, pass_target
from hearts.state import GameState, IllegalMoveError

WEB_DIR = Path(__file__).resolve().parents[2] / "web"

app = FastAPI(title="Hearts")

@app.middleware("http")
async def disable_static_cache(request: Request, call_next) -> Response:
    response = await call_next(request)
    if request.url.path.startswith(("/js/", "/css/", "/assets/")):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
    return response


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:8000",
        "http://localhost:8000",
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "http://127.0.0.1:3000",
        "http://localhost:3000",
        "null",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class CreateGameRequest(BaseModel):
    difficulty: Literal["random", "human", "omniscient"] = DEFAULT_DIFFICULTY


class PassRequest(BaseModel):
    cards: list[str]


class PlayRequest(BaseModel):
    card: str


class TickRequest(BaseModel):
    simulations: int | None = Field(default=None, ge=0, le=MAX_LIVE_SIMULATIONS)


def _view(game_id: str, state: GameState) -> dict:
    view = state_for_viewer(
        state,
        store.human_player,
        game_id=game_id,
        difficulty=store.difficulty(game_id),
    )
    name = store.puzzle(game_id)
    if name is None:
        return view
    puzzle = puzzle_by_name(name)
    if puzzle is None:
        return view
    perfect = None
    if state.last_round_scores is not None:
        perfect = state.last_round_scores[store.human_player] == puzzle.hero_points
    view["puzzle"] = {
        "name": puzzle.name,
        "skill": puzzle.skill,
        "prompt": puzzle.prompt,
        "hero_points": puzzle.hero_points,
        "perfect": perfect,
    }
    return view


def _bot_kwargs(game_id: str) -> dict:
    return {"human": store.human_player, "difficulty": store.difficulty(game_id)}


def _get_state(game_id: str) -> GameState:
    state = store.get(game_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Game not found")
    return state


def _serialize_action(action: dict | None) -> dict | None:
    if action is None:
        return None
    serialized = dict(action)
    if "card" in serialized:
        serialized["card"] = card_to_id(serialized["card"])
    if "cards" in serialized:
        serialized["cards"] = [card_to_id(card) for card in serialized["cards"]]
    if "incoming" in serialized:
        serialized["incoming"] = [
            card_to_id(card) for card in serialized["incoming"]
        ]
    if "trick_cards" in serialized:
        serialized["trick_cards"] = [
            {"player": player, "card": card_to_id(card)}
            for player, card in serialized["trick_cards"]
        ]
    return serialized


def _save_and_view(
    game_id: str,
    state: GameState,
    *,
    action: dict | None = None,
) -> dict:
    store.set(game_id, state)
    view = _view(game_id, state)
    view["action"] = _serialize_action(action)
    view["replay"] = replay_payload(game_id)
    return view


@app.get("/api/health")
def health() -> dict:
    bot = shared_bot()
    return {
        "status": "ok",
        "engine": "hearts",
        "omniscient_available": bot.available(),
        "omniscient_checkpoint": str(bot.checkpoint),
        "omniscient_sims": bot.search_cfg.n_simulations,
        "omniscient_sims_max": MAX_LIVE_SIMULATIONS,
    }


@app.get("/api/puzzles")
def list_puzzles() -> dict:
    """The same records the benchmark loads, without the solved line."""
    return {
        "format": "hearts-position-v1",
        "puzzles": [
            {
                "name": puzzle.name,
                "skill": puzzle.skill,
                "prompt": puzzle.prompt,
                "hero_points": puzzle.hero_points,
            }
            for puzzle in load_puzzles()
        ],
    }


@app.post("/api/puzzles/{name}")
def start_puzzle(name: str) -> dict:
    puzzle = puzzle_by_name(name)
    if puzzle is None:
        raise HTTPException(status_code=404, detail=f"Unknown puzzle: {name}")
    state = puzzle.state()
    game_id = store.create(state, difficulty="puzzle", puzzle=puzzle.name)
    reset_replay(game_id)
    note_opening(game_id, state)
    return _save_and_view(game_id, state)


@app.post("/api/games")
def create_game(body: CreateGameRequest | None = None) -> dict:
    difficulty = body.difficulty if body is not None else DEFAULT_DIFFICULTY
    if difficulty == OMNISCIENT_DIFFICULTY:
        bot = shared_bot()
        if not bot.available():
            raise HTTPException(
                status_code=503,
                detail={
                    "reason": "NO_CHECKPOINT",
                    "message": (
                        f"No trained omniscient checkpoint at {bot.checkpoint}. "
                        "Run scripts/perfect_self_play.py first."
                    ),
                },
            )
    state = GameState.new_game(GameConfig())
    game_id = store.create(state, difficulty=difficulty)
    reset_replay(game_id)
    note_opening(game_id, state)
    return _save_and_view(game_id, state)


@app.get("/api/games/{game_id}")
def get_game(game_id: str) -> dict:
    state = _get_state(game_id)
    return _save_and_view(game_id, state)


@app.post("/api/games/{game_id}/pass")
def submit_pass(game_id: str, body: PassRequest) -> dict:
    state = _get_state(game_id)
    try:
        cards = cards_from_ids(body.cards)
        state = state.submit_pass(store.human_player, cards)
        remaining_hand = list(state.hands[store.human_player])
        if state.phase.name == "PASSING":
            state = advance_bots(state, **_bot_kwargs(game_id))
        incoming = [
            card
            for card in state.hands[store.human_player]
            if card not in remaining_hand
        ]
        note_opening(game_id, state)
    except (IllegalMoveError, ValueError) as exc:
        reason = exc.reason.name if isinstance(exc, IllegalMoveError) else "INVALID_PASS"
        raise HTTPException(
            status_code=400,
            detail={"reason": reason, "message": str(exc)},
        ) from exc
    return _save_and_view(
        game_id,
        state,
        action={
            "type": "pass",
            "player": store.human_player,
            "target": pass_target(store.human_player, state.pass_direction),
            "source": next(
                player
                for player in range(NUM_PLAYERS)
                if pass_target(player, state.pass_direction) == store.human_player
            ),
            "routes": [
                {
                    "source": player,
                    "target": pass_target(player, state.pass_direction),
                }
                for player in range(NUM_PLAYERS)
            ],
            "cards": cards,
            "incoming": incoming,
        },
    )


@app.post("/api/games/{game_id}/play")
def play_card(game_id: str, body: PlayRequest) -> dict:
    state = _get_state(game_id)
    try:
        card = card_from_id(body.card)
        trick_before = list(state.current_trick)
        before = state
        state = state.play_card(store.human_player, card)
        note_play(game_id, before, state, store.human_player, card)
    except (IllegalMoveError, ValueError) as exc:
        reason = exc.reason.name if isinstance(exc, IllegalMoveError) else "ILLEGAL_CARD"
        raise HTTPException(
            status_code=400,
            detail={"reason": reason, "message": str(exc)},
        ) from exc
    trick_complete = len(trick_before) + 1 == NUM_PLAYERS
    return _save_and_view(
        game_id,
        state,
        action={
            "type": "play",
            "player": store.human_player,
            "card": card,
            "trick_winner": state.trick_leader if trick_complete else None,
            "trick_cards": trick_before + [(store.human_player, card)],
        },
    )


@app.post("/api/games/{game_id}/tick")
def tick_bot(game_id: str, body: TickRequest | None = None) -> dict:
    state = _get_state(game_id)
    before = state
    sims = None if body is None else body.simulations
    state, action = advance_one_bot(state, **_bot_kwargs(game_id), n_simulations=sims)
    if action is not None and action.get("type") == "play":
        note_play(game_id, before, state, action["player"], action["card"])
    return _save_and_view(game_id, state, action=action)


@app.post("/api/games/{game_id}/next-round")
def next_round(game_id: str) -> dict:
    if store.puzzle(game_id) is not None:
        raise HTTPException(
            status_code=400,
            detail={"reason": "PUZZLE", "message": "Puzzles do not deal another hand"},
        )
    state = _get_state(game_id)
    try:
        state = state.deal_new_round()
    except IllegalMoveError as exc:
        raise HTTPException(
            status_code=400,
            detail={"reason": exc.reason.name, "message": str(exc)},
        ) from exc
    reset_replay(game_id)
    note_opening(game_id, state)
    return _save_and_view(game_id, state)


if WEB_DIR.exists():
    app.mount("/css", StaticFiles(directory=WEB_DIR / "css"), name="css")
    app.mount("/js", StaticFiles(directory=WEB_DIR / "js"), name="js")
    assets_dir = WEB_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})
