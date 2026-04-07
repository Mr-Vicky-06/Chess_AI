"""
Chess AI Backend — FastAPI Application
=======================================
Production API for the Chess AI system.

Endpoints:
  POST /move      — Returns the AI's best move via MCTS
  POST /validate  — Validates whether a move is legal
  GET  /reset     — Returns a fresh starting position
  GET  /health    — Health check

The model is loaded at startup. If no trained weights are found,
a freshly initialized model is used (it will play poorly but functionally).
"""

import os
import sys
import chess
import torch
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from model import ChessNet
from mcts import MCTS
from utils import board_to_tensor, get_legal_move_mask

# ─── Configuration ─────────────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "models")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# MCTS configuration
MCTS_SIMULATIONS = 100       # Simulations per move (increase for stronger play)
MCTS_TEMPERATURE = 0.0       # 0 = deterministic (best move), >0 = exploratory


# ─── Global State ──────────────────────────────────────────────────────
model: ChessNet = None
mcts_engine: MCTS = None


def load_model() -> ChessNet:
    """
    Load the trained model. Tries RL model first, then supervised, then fresh.
    """
    model_files = [
        os.path.join(MODEL_DIR, "chess_model_rl.pt"),
        os.path.join(MODEL_DIR, "chess_model_supervised.pt"),
    ]

    for path in model_files:
        if os.path.exists(path):
            print(f"Loading model from: {path}")
            checkpoint = torch.load(path, map_location=DEVICE, weights_only=False)
            net = ChessNet(
                num_res_blocks=checkpoint.get("num_res_blocks", 10),
                channels=checkpoint.get("channels", 128),
            ).to(DEVICE)
            net.load_state_dict(checkpoint["model_state_dict"])
            net.eval()
            print(f"✓ Model loaded successfully ({DEVICE})")
            return net

    # No trained model found — use a fresh model
    print("⚠ No trained model found. Using freshly initialized model.")
    print(f"  Searched: {MODEL_DIR}")
    print("  Train a model with: python train.py supervised --pgn <path>")
    net = ChessNet(num_res_blocks=10, channels=128).to(DEVICE)
    net.eval()
    return net


# ─── Lifespan (startup / shutdown) ────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model and create the MCTS engine at startup."""
    global model, mcts_engine
    model = load_model()
    mcts_engine = MCTS(
        model=model,
        num_simulations=MCTS_SIMULATIONS,
        device=DEVICE,
    )
    print(f"✓ MCTS engine ready ({MCTS_SIMULATIONS} simulations/move)")
    yield
    print("Shutting down...")


# ─── App ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Chess AI API",
    description="Production Chess AI with MCTS + Deep Learning",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Request / Response Models ─────────────────────────────────────────
class MoveRequest(BaseModel):
    fen: str

class ValidateRequest(BaseModel):
    fen: str
    move: str  # UCI format, e.g. "e2e4"

class MoveResponse(BaseModel):
    move: str
    fen: str
    evaluation: float
    simulations: int

class ValidateResponse(BaseModel):
    legal: bool
    message: str


# ─── Endpoints ─────────────────────────────────────────────────────────
@app.post("/move", response_model=MoveResponse)
async def get_move(req: MoveRequest):
    """
    Get the AI's best move for the given position.

    Uses MCTS with neural network evaluation to select the strongest move.
    """
    try:
        board = chess.Board(req.fen)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid FEN string")

    if board.is_game_over():
        raise HTTPException(status_code=400, detail="Game is already over")

    if not list(board.legal_moves):
        raise HTTPException(status_code=400, detail="No legal moves available")

    # Run MCTS to find the best move
    best_move, move_probs, root_value = mcts_engine.search(
        board,
        temperature=MCTS_TEMPERATURE,
        add_noise=False,
    )

    # Apply the move
    board.push(best_move)

    return MoveResponse(
        move=best_move.uci(),
        fen=board.fen(),
        evaluation=round(root_value, 4),
        simulations=MCTS_SIMULATIONS,
    )


@app.post("/validate", response_model=ValidateResponse)
async def validate_move(req: ValidateRequest):
    """
    Check if a move is legal in the given position.
    """
    try:
        board = chess.Board(req.fen)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid FEN string")

    try:
        move = chess.Move.from_uci(req.move)
    except ValueError:
        return ValidateResponse(legal=False, message="Invalid move format")

    if move in board.legal_moves:
        return ValidateResponse(legal=True, message="Move is legal")
    else:
        return ValidateResponse(legal=False, message="Move is illegal in this position")


@app.get("/reset")
async def reset_game():
    """
    Return a fresh starting position.
    """
    board = chess.Board()
    return {"fen": board.fen()}


@app.get("/health")
async def health_check():
    """
    Health check endpoint.
    """
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "device": str(DEVICE),
        "mcts_simulations": MCTS_SIMULATIONS,
    }
