"""
Chess AI Training Pipeline
============================
Two-phase training system:

Phase 1 — Supervised Learning:
  Train the model on expert games from PGN data.
  Loss = CrossEntropy(policy) + MSE(value)

Phase 2 — Reinforcement Learning (Self-Play):
  The model plays against itself using MCTS to generate training data.
  Games are stored in a replay buffer and used for iterative improvement.
"""

import os
import sys
import time
import chess
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque
from typing import List, Tuple
from torch.utils.data import DataLoader

from model import ChessNet
from mcts import MCTS
from dataset import build_dataset, ChessDataset
from utils import (
    board_to_tensor,
    move_to_index,
    get_legal_move_mask,
    ACTION_SPACE,
)

# ─── Configuration ─────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "models")
os.makedirs(MODEL_DIR, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════
# Phase 1: Supervised Learning
# ═══════════════════════════════════════════════════════════════════════
def train_supervised(
    pgn_path: str,
    epochs: int = 10,
    batch_size: int = 256,
    lr: float = 0.001,
    min_elo: int = 1800,
    max_games: int = 5000,
    num_res_blocks: int = 10,
    channels: int = 128,
    save_name: str = "chess_model_supervised.pt",
):
    """
    Train the model using supervised learning on PGN data.

    Args:
        pgn_path:       Path to the PGN file.
        epochs:         Number of training epochs.
        batch_size:     Batch size for DataLoader.
        lr:             Learning rate.
        min_elo:        Minimum ELO filter for games.
        max_games:      Maximum number of games to load.
        num_res_blocks: Number of residual blocks in the model.
        channels:       Number of convolutional channels.
        save_name:      Filename for saved model weights.
    """
    print("=" * 60)
    print("PHASE 1: SUPERVISED LEARNING")
    print("=" * 60)
    print(f"Device: {DEVICE}")

    # ── Build dataset ──
    dataset = build_dataset(pgn_path, min_elo=min_elo, max_games=max_games)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    # ── Initialize model ──
    model = ChessNet(num_res_blocks=num_res_blocks, channels=channels).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

    # ── Loss functions ──
    policy_criterion = nn.CrossEntropyLoss()
    value_criterion = nn.MSELoss()

    # ── Training loop ──
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        policy_loss_sum = 0.0
        value_loss_sum = 0.0
        num_batches = 0
        start_time = time.time()

        for boards, policies, values in dataloader:
            boards = boards.to(DEVICE)
            policies = policies.to(DEVICE)
            values = values.to(DEVICE).unsqueeze(1)

            # Forward pass
            policy_logits, value_pred = model(boards)

            # Compute losses
            p_loss = policy_criterion(policy_logits, policies)
            v_loss = value_criterion(value_pred, values)
            loss = p_loss + v_loss

            # Backward pass
            optimizer.zero_grad()
            loss.backward()

            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            total_loss += loss.item()
            policy_loss_sum += p_loss.item()
            value_loss_sum += v_loss.item()
            num_batches += 1

        scheduler.step()

        elapsed = time.time() - start_time
        avg_loss = total_loss / max(num_batches, 1)
        avg_policy = policy_loss_sum / max(num_batches, 1)
        avg_value = value_loss_sum / max(num_batches, 1)

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Loss: {avg_loss:.4f} (P: {avg_policy:.4f}, V: {avg_value:.4f}) | "
            f"Time: {elapsed:.1f}s | "
            f"LR: {scheduler.get_last_lr()[0]:.6f}"
        )

    # ── Save model ──
    save_path = os.path.join(MODEL_DIR, save_name)
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "num_res_blocks": num_res_blocks,
        "channels": channels,
    }, save_path)
    print(f"\nModel saved to: {save_path}")

    return model


# ═══════════════════════════════════════════════════════════════════════
# Phase 2: Reinforcement Learning (Self-Play)
# ═══════════════════════════════════════════════════════════════════════
class ReplayBuffer:
    """
    Stores self-play game data for training.

    Each entry is (board_tensor, policy_target, value_target).
    """

    def __init__(self, capacity: int = 100_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, board: np.ndarray, policy: np.ndarray, value: float):
        """Add a single training sample."""
        self.buffer.append((board, policy, value))

    def sample(self, batch_size: int):
        """Sample a random batch from the buffer."""
        indices = np.random.choice(len(self.buffer), size=batch_size, replace=False)
        boards, policies, values = [], [], []
        for i in indices:
            b, p, v = self.buffer[i]
            boards.append(b)
            policies.append(p)
            values.append(v)
        return (
            torch.tensor(np.array(boards), dtype=torch.float32),
            torch.tensor(np.array(policies), dtype=torch.float32),
            torch.tensor(np.array(values), dtype=torch.float32).unsqueeze(1),
        )

    def __len__(self):
        return len(self.buffer)


def self_play_game(
    model: ChessNet,
    num_simulations: int = 100,
    temperature_threshold: int = 30,
) -> List[Tuple[np.ndarray, np.ndarray, float]]:
    """
    Play a full game of self-play using MCTS.

    For the first `temperature_threshold` moves, use temperature=1 for exploration.
    After that, use temperature=0 (deterministic).

    Args:
        model:                The neural network model.
        num_simulations:      Number of MCTS simulations per move.
        temperature_threshold: Move number after which to switch to deterministic play.

    Returns:
        List of (board_tensor, policy_vector, value) training samples.
    """
    mcts = MCTS(model, num_simulations=num_simulations, device=DEVICE)
    board = chess.Board()
    game_history = []  # (board_tensor, policy_vector, current_player)
    move_count = 0

    while not board.is_game_over() and move_count < 300:
        # Temperature scheduling
        temp = 1.0 if move_count < temperature_threshold else 0.0

        # Run MCTS
        best_move, move_probs, _ = mcts.search(
            board, temperature=temp, add_noise=True
        )

        # Create policy target vector (visit distribution)
        policy_target = np.zeros(ACTION_SPACE, dtype=np.float32)
        for move, prob in move_probs.items():
            idx = move_to_index(move)
            policy_target[idx] = prob

        # Store training data
        board_tensor = board_to_tensor(board).numpy()
        game_history.append((
            board_tensor,
            policy_target,
            board.turn,  # Store whose turn it is for value assignment
        ))

        # Apply the move
        board.push(best_move)
        move_count += 1

    # Determine game result
    result = board.result()
    if result == "1-0":
        white_value = 1.0
    elif result == "0-1":
        white_value = -1.0
    else:
        white_value = 0.0

    # Assign values from each player's perspective
    training_data = []
    for board_tensor, policy_target, turn in game_history:
        value = white_value if turn == chess.WHITE else -white_value
        training_data.append((board_tensor, policy_target, value))

    return training_data


def train_reinforcement(
    model: ChessNet = None,
    model_path: str = None,
    num_iterations: int = 10,
    games_per_iteration: int = 20,
    training_steps: int = 200,
    batch_size: int = 128,
    lr: float = 0.0005,
    num_simulations: int = 50,
    save_name: str = "chess_model_rl.pt",
):
    """
    Train the model using self-play reinforcement learning.

    Args:
        model:                Pre-trained model (or None to create new).
        model_path:           Path to load a pre-trained model.
        num_iterations:       Number of training iterations.
        games_per_iteration:  Number of self-play games per iteration.
        training_steps:       Gradient updates per iteration.
        batch_size:           Batch size for training.
        lr:                   Learning rate.
        num_simulations:      MCTS simulations per move.
        save_name:            Filename for saved model weights.
    """
    print("=" * 60)
    print("PHASE 2: REINFORCEMENT LEARNING (SELF-PLAY)")
    print("=" * 60)
    print(f"Device: {DEVICE}")

    # ── Load or create model ──
    if model is None:
        if model_path and os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=DEVICE)
            model = ChessNet(
                num_res_blocks=checkpoint.get("num_res_blocks", 10),
                channels=checkpoint.get("channels", 128),
            ).to(DEVICE)
            model.load_state_dict(checkpoint["model_state_dict"])
            print(f"Loaded model from: {model_path}")
        else:
            model = ChessNet().to(DEVICE)
            print("Starting with a fresh model.")

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    replay_buffer = ReplayBuffer(capacity=200_000)

    policy_criterion = nn.CrossEntropyLoss()
    value_criterion = nn.MSELoss()

    for iteration in range(num_iterations):
        print(f"\n{'─' * 40}")
        print(f"Iteration {iteration + 1}/{num_iterations}")
        print(f"{'─' * 40}")

        # ── Self-play phase ──
        model.eval()
        games_data = []
        start_time = time.time()

        for g in range(games_per_iteration):
            game_samples = self_play_game(
                model,
                num_simulations=num_simulations,
                temperature_threshold=30,
            )
            games_data.extend(game_samples)

            if (g + 1) % 5 == 0:
                print(f"  Self-play: {g + 1}/{games_per_iteration} games")

        # Add to replay buffer
        for board, policy, value in games_data:
            replay_buffer.push(board, policy, value)

        sp_time = time.time() - start_time
        print(f"  Generated {len(games_data)} samples in {sp_time:.1f}s")
        print(f"  Replay buffer size: {len(replay_buffer)}")

        # ── Training phase ──
        if len(replay_buffer) < batch_size:
            print("  Skipping training (not enough samples)")
            continue

        model.train()
        total_loss = 0.0
        train_start = time.time()

        for step in range(training_steps):
            boards, policies, values = replay_buffer.sample(batch_size)
            boards = boards.to(DEVICE)
            policies = policies.to(DEVICE)
            values = values.to(DEVICE)

            policy_logits, value_pred = model(boards)

            # For RL, policy target is a distribution (use KL divergence / cross entropy)
            p_loss = -(policies * torch.log_softmax(policy_logits, dim=1)).sum(dim=1).mean()
            v_loss = value_criterion(value_pred, values)
            loss = p_loss + v_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()

        train_time = time.time() - train_start
        avg_loss = total_loss / training_steps
        print(f"  Training loss: {avg_loss:.4f} ({train_time:.1f}s)")

        # ── Save checkpoint ──
        save_path = os.path.join(MODEL_DIR, save_name)
        torch.save({
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "iteration": iteration + 1,
            "num_res_blocks": 10,
            "channels": 128,
        }, save_path)
        print(f"  Checkpoint saved: {save_path}")

    print("\n✓ Reinforcement learning complete!")
    return model


# ═══════════════════════════════════════════════════════════════════════
# CLI Entry Point
# ═══════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Chess AI Training Pipeline")
    subparsers = parser.add_subparsers(dest="phase", help="Training phase")

    # Phase 1: Supervised
    sl_parser = subparsers.add_parser("supervised", help="Train on PGN data")
    sl_parser.add_argument("--pgn", required=True, help="Path to PGN file")
    sl_parser.add_argument("--epochs", type=int, default=10)
    sl_parser.add_argument("--batch-size", type=int, default=256)
    sl_parser.add_argument("--lr", type=float, default=0.001)
    sl_parser.add_argument("--min-elo", type=int, default=1800)
    sl_parser.add_argument("--max-games", type=int, default=5000)
    sl_parser.add_argument("--res-blocks", type=int, default=10)
    sl_parser.add_argument("--channels", type=int, default=128)

    # Phase 2: Reinforcement
    rl_parser = subparsers.add_parser("reinforcement", help="Self-play training")
    rl_parser.add_argument("--model", default=None, help="Path to pre-trained model")
    rl_parser.add_argument("--iterations", type=int, default=10)
    rl_parser.add_argument("--games", type=int, default=20)
    rl_parser.add_argument("--steps", type=int, default=200)
    rl_parser.add_argument("--batch-size", type=int, default=128)
    rl_parser.add_argument("--lr", type=float, default=0.0005)
    rl_parser.add_argument("--simulations", type=int, default=50)

    args = parser.parse_args()

    if args.phase == "supervised":
        train_supervised(
            pgn_path=args.pgn,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            min_elo=args.min_elo,
            max_games=args.max_games,
            num_res_blocks=args.res_blocks,
            channels=args.channels,
        )
    elif args.phase == "reinforcement":
        train_reinforcement(
            model_path=args.model,
            num_iterations=args.iterations,
            games_per_iteration=args.games,
            training_steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            num_simulations=args.simulations,
        )
    else:
        parser.print_help()
