"""
Chess Dataset Processing
========================
Parses PGN files from the Kaggle chess dataset, filters by ELO,
and converts games into training samples.

Each training sample consists of:
  - Board tensor:  (19, 8, 8)     current position encoding
  - Policy target: int             index of the move played
  - Value target:  float           game result from current player's perspective
"""

import os
import chess
import chess.pgn
import torch
import numpy as np
from typing import List, Tuple, Optional
from torch.utils.data import Dataset

from utils import board_to_tensor, move_to_index


# ─── PGN Parsing ───────────────────────────────────────────────────────
def parse_pgn_games(
    pgn_path: str,
    min_elo: int = 1800,
    max_games: Optional[int] = None,
) -> List[chess.pgn.Game]:
    """
    Parse PGN file and filter games by ELO rating.

    Args:
        pgn_path:   Path to the PGN file.
        min_elo:    Minimum ELO for both players (default 1800).
        max_games:  Maximum number of games to load (None for all).

    Returns:
        List of chess.pgn.Game objects that pass the ELO filter.
    """
    games = []
    count = 0

    with open(pgn_path, encoding="utf-8", errors="ignore") as f:
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break

            # Filter by ELO
            try:
                white_elo = int(game.headers.get("WhiteElo", "0"))
                black_elo = int(game.headers.get("BlackElo", "0"))
            except ValueError:
                continue

            if white_elo >= min_elo and black_elo >= min_elo:
                games.append(game)
                count += 1

                if count % 1000 == 0:
                    print(f"  Loaded {count} games (ELO >= {min_elo})...")

                if max_games and count >= max_games:
                    break

    print(f"Total games loaded: {count}")
    return games


def game_to_samples(game: chess.pgn.Game) -> List[Tuple[np.ndarray, int, float]]:
    """
    Convert a single game into training samples.

    For each position in the game, creates a tuple of:
      (board_tensor, move_index, game_result_for_current_player)

    Args:
        game: A chess.pgn.Game object.

    Returns:
        List of (tensor, move_idx, value) tuples.
    """
    # Determine game outcome
    result = game.headers.get("Result", "*")
    if result == "1-0":
        white_value = 1.0
    elif result == "0-1":
        white_value = -1.0
    elif result == "1/2-1/2":
        white_value = 0.0
    else:
        return []  # Skip games with unknown results

    samples = []
    board = game.board()

    for move in game.mainline_moves():
        # Value from the perspective of the current player
        value = white_value if board.turn == chess.WHITE else -white_value

        # Encode the board state
        tensor = board_to_tensor(board).numpy()

        # Encode the move
        move_idx = move_to_index(move)

        samples.append((tensor, move_idx, value))

        # Apply the move to advance the board
        board.push(move)

    return samples


# ─── PyTorch Dataset ───────────────────────────────────────────────────
class ChessDataset(Dataset):
    """
    PyTorch Dataset for chess training data.

    Stores (board_tensor, policy_target, value_target) triples.

    Args:
        samples: List of (tensor, move_idx, value) tuples.
    """

    def __init__(self, samples: List[Tuple[np.ndarray, int, float]]):
        self.boards = []
        self.policies = []
        self.values = []

        for board, policy, value in samples:
            self.boards.append(board)
            self.policies.append(policy)
            self.values.append(value)

        self.boards = np.array(self.boards, dtype=np.float32)
        self.policies = np.array(self.policies, dtype=np.int64)
        self.values = np.array(self.values, dtype=np.float32)

        print(f"Dataset created: {len(self)} samples")

    def __len__(self):
        return len(self.boards)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.boards[idx]),
            torch.tensor(self.policies[idx], dtype=torch.long),
            torch.tensor(self.values[idx], dtype=torch.float32),
        )


# ─── Build Dataset from PGN ───────────────────────────────────────────
def build_dataset(
    pgn_path: str,
    min_elo: int = 1800,
    max_games: Optional[int] = None,
) -> ChessDataset:
    """
    Build a ChessDataset from a PGN file.

    Args:
        pgn_path:   Path to the PGN file.
        min_elo:    Minimum ELO filter.
        max_games:  Max games to process.

    Returns:
        ChessDataset ready for DataLoader.
    """
    print(f"Parsing PGN: {pgn_path}")
    games = parse_pgn_games(pgn_path, min_elo=min_elo, max_games=max_games)

    print(f"Converting {len(games)} games to training samples...")
    all_samples = []
    for i, game in enumerate(games):
        samples = game_to_samples(game)
        all_samples.extend(samples)
        if (i + 1) % 500 == 0:
            print(f"  Processed {i + 1}/{len(games)} games ({len(all_samples)} samples)")

    return ChessDataset(all_samples)


# ─── Kaggle Dataset Download ──────────────────────────────────────────
def download_kaggle_dataset() -> str:
    """
    Download the chess dataset from Kaggle using kagglehub.

    Returns:
        Path to the downloaded dataset directory.
    """
    try:
        import kagglehub
        path = kagglehub.dataset_download("nuezzz/chess-dataset")
        print(f"Dataset downloaded to: {path}")
        return path
    except ImportError:
        print("kagglehub not installed. Install with: pip install kagglehub")
        raise
    except Exception as e:
        print(f"Failed to download dataset: {e}")
        raise
