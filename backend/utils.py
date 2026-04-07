"""
Chess Board Encoding Utilities
==============================
Converts chess board states (FEN) to tensors and moves to indices.

Board encoding: 8x8x19 planes
  - Planes 0-5:   White pieces (P, N, B, R, Q, K)
  - Planes 6-11:  Black pieces (p, n, b, r, q, k)
  - Plane 12:     Current player (all 1s if white to move)
  - Plane 13:     White kingside castling rights
  - Plane 14:     White queenside castling rights
  - Plane 15:     Black kingside castling rights
  - Plane 16:     Black queenside castling rights
  - Plane 17:     En passant square
  - Plane 18:     Halfmove clock (normalized)

Move encoding: Flat index from (from_sq * 64 + to_sq) with promotion offset.
  Total action space = 64 * 64 + 64 * 3 = 4288
  (4096 base moves + 192 underpromotions: knight, bishop, rook)
"""

import chess
import numpy as np
import torch

# ─── Constants ──────────────────────────────────────────────────────────
NUM_PLANES = 19
BOARD_SIZE = 8

# Action space: 64*64 regular from->to moves + 3 underpromotion types * 64 to-squares
ACTION_SPACE = 64 * 64 + 64 * 3  # 4288

# Piece to plane mapping
PIECE_TO_PLANE = {
    chess.PAWN:   0,
    chess.KNIGHT: 1,
    chess.BISHOP: 2,
    chess.ROOK:   3,
    chess.QUEEN:  4,
    chess.KING:   5,
}


def board_to_tensor(board: chess.Board) -> torch.Tensor:
    """
    Convert a chess.Board to a (19, 8, 8) float tensor.

    Args:
        board: A python-chess Board object.

    Returns:
        Tensor of shape (19, 8, 8) with float32 values.
    """
    planes = np.zeros((NUM_PLANES, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)

    # --- Piece planes (0-11) ---
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece is not None:
            row = square // 8
            col = square % 8
            plane_idx = PIECE_TO_PLANE[piece.piece_type]
            if piece.color == chess.BLACK:
                plane_idx += 6
            planes[plane_idx, row, col] = 1.0

    # --- Meta planes ---
    # Plane 12: side to move
    if board.turn == chess.WHITE:
        planes[12, :, :] = 1.0

    # Planes 13-16: castling rights
    if board.has_kingside_castling_rights(chess.WHITE):
        planes[13, :, :] = 1.0
    if board.has_queenside_castling_rights(chess.WHITE):
        planes[14, :, :] = 1.0
    if board.has_kingside_castling_rights(chess.BLACK):
        planes[15, :, :] = 1.0
    if board.has_queenside_castling_rights(chess.BLACK):
        planes[16, :, :] = 1.0

    # Plane 17: en passant
    if board.ep_square is not None:
        row = board.ep_square // 8
        col = board.ep_square % 8
        planes[17, row, col] = 1.0

    # Plane 18: halfmove clock (normalized to [0, 1])
    planes[18, :, :] = min(board.halfmove_clock / 100.0, 1.0)

    return torch.from_numpy(planes)


def move_to_index(move: chess.Move) -> int:
    """
    Convert a chess.Move to an integer index in the action space.

    Regular moves:       from_sq * 64 + to_sq  (0 .. 4095)
    Knight promotion:    4096 + to_sq           (4096 .. 4159)
    Bishop promotion:    4160 + to_sq           (4160 .. 4223)
    Rook promotion:      4224 + to_sq           (4224 .. 4287)
    Queen promotion:     treated as regular move (from_sq * 64 + to_sq)

    Args:
        move: A chess.Move object.

    Returns:
        Integer index in [0, ACTION_SPACE).
    """
    if move.promotion is not None and move.promotion != chess.QUEEN:
        if move.promotion == chess.KNIGHT:
            return 4096 + move.to_square
        elif move.promotion == chess.BISHOP:
            return 4096 + 64 + move.to_square
        elif move.promotion == chess.ROOK:
            return 4096 + 128 + move.to_square
    return move.from_square * 64 + move.to_square


def index_to_move(index: int, board: chess.Board) -> chess.Move:
    """
    Convert an action index back to a chess.Move, validating against the board.

    Args:
        index:  Integer action index.
        board:  Current board state (used to resolve promotions).

    Returns:
        A chess.Move object.
    """
    if index >= 4096:
        offset = index - 4096
        if offset < 64:
            to_sq = offset
            promotion = chess.KNIGHT
        elif offset < 128:
            to_sq = offset - 64
            promotion = chess.BISHOP
        else:
            to_sq = offset - 128
            promotion = chess.ROOK

        # Find the from_square by checking legal moves
        for legal in board.legal_moves:
            if legal.to_square == to_sq and legal.promotion == promotion:
                return legal
        # Fallback: construct the move directly
        from_sq = to_sq + (8 if board.turn == chess.WHITE else -8)
        return chess.Move(from_sq, to_sq, promotion=promotion)

    from_sq = index // 64
    to_sq = index % 64

    # Check if this is a pawn promotion (queen promotion is the default)
    piece = board.piece_at(from_sq)
    promotion = None
    if piece and piece.piece_type == chess.PAWN:
        if (board.turn == chess.WHITE and to_sq >= 56) or \
           (board.turn == chess.BLACK and to_sq <= 7):
            promotion = chess.QUEEN

    return chess.Move(from_sq, to_sq, promotion=promotion)


def get_legal_move_mask(board: chess.Board) -> torch.Tensor:
    """
    Return a binary mask of shape (ACTION_SPACE,) where legal moves are 1.

    Args:
        board: Current board state.

    Returns:
        Float tensor of shape (ACTION_SPACE,).
    """
    mask = torch.zeros(ACTION_SPACE, dtype=torch.float32)
    for move in board.legal_moves:
        idx = move_to_index(move)
        mask[idx] = 1.0
    return mask


def get_game_result(board: chess.Board) -> float:
    """
    Get the game result from the perspective of the side that just moved.

    Returns:
        +1.0 for win, -1.0 for loss, 0.0 for draw/ongoing.
    """
    result = board.result()
    if result == "1-0":
        return 1.0 if board.turn == chess.BLACK else -1.0
    elif result == "0-1":
        return 1.0 if board.turn == chess.WHITE else -1.0
    elif result == "1/2-1/2":
        return 0.0
    return 0.0
