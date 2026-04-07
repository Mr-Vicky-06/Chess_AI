"""
Monte Carlo Tree Search (MCTS)
===============================
AlphaZero-style MCTS using the neural network for node evaluation.

Key components:
  - PUCT selection formula for balancing exploration/exploitation
  - Neural network evaluation instead of random rollouts
  - Dirichlet noise at root for exploration during self-play
  - Temperature-based move selection

The search builds a tree of MCTSNode objects. Each node stores:
  - Visit count N
  - Total value W
  - Mean value Q = W / N
  - Prior probability P (from the neural network)
"""

import math
import chess
import torch
import numpy as np
from typing import Optional, Dict

from utils import board_to_tensor, get_legal_move_mask, move_to_index, index_to_move
from model import ChessNet


# ─── MCTS Node ─────────────────────────────────────────────────────────
class MCTSNode:
    """
    A single node in the MCTS tree.

    Attributes:
        board:    The chess position at this node.
        parent:   Parent node (None for root).
        move:     The move that led to this node.
        children: Dict mapping move → child MCTSNode.
        N:        Visit count.
        W:        Total action value.
        Q:        Mean action value (W/N).
        P:        Prior probability from the neural network.
    """

    def __init__(
        self,
        board: chess.Board,
        parent: Optional["MCTSNode"] = None,
        move: Optional[chess.Move] = None,
        prior: float = 0.0,
    ):
        self.board = board.copy()
        self.parent = parent
        self.move = move
        self.children: Dict[chess.Move, "MCTSNode"] = {}
        self.N = 0        # visit count
        self.W = 0.0      # total value
        self.Q = 0.0      # mean value
        self.P = prior    # prior probability

    @property
    def is_expanded(self) -> bool:
        return len(self.children) > 0

    @property
    def is_terminal(self) -> bool:
        return self.board.is_game_over()


# ─── MCTS Search ───────────────────────────────────────────────────────
class MCTS:
    """
    Monte Carlo Tree Search with neural network guidance.

    Args:
        model:          The ChessNet model for position evaluation.
        num_simulations: Number of MCTS simulations per move.
        c_puct:         Exploration constant for PUCT formula.
        dirichlet_alpha: Alpha parameter for Dirichlet noise at root.
        noise_fraction:  Fraction of noise mixed into root priors.
        device:         Torch device for inference.
    """

    def __init__(
        self,
        model: ChessNet,
        num_simulations: int = 100,
        c_puct: float = 1.5,
        dirichlet_alpha: float = 0.3,
        noise_fraction: float = 0.25,
        device: torch.device = torch.device("cpu"),
    ):
        self.model = model
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.noise_fraction = noise_fraction
        self.device = device

    def search(self, board: chess.Board, temperature: float = 1.0, add_noise: bool = True):
        """
        Perform MCTS from the given position.

        Args:
            board:       The root position for search.
            temperature: Controls exploration in move selection.
                         0 = deterministic (pick best), 1 = proportional to visits.
            add_noise:   Whether to add Dirichlet noise at root (for self-play).

        Returns:
            best_move:     The selected chess.Move.
            move_probs:    Dict of {move: probability} for all legal moves.
            root_value:    The value estimate of the root position.
        """
        root = MCTSNode(board)

        # Expand root node
        self._expand(root)

        # Add Dirichlet noise to root priors for exploration
        if add_noise and root.children:
            noise = np.random.dirichlet(
                [self.dirichlet_alpha] * len(root.children)
            )
            for i, child in enumerate(root.children.values()):
                child.P = (1 - self.noise_fraction) * child.P + \
                          self.noise_fraction * noise[i]

        # Run simulations
        for _ in range(self.num_simulations):
            node = root

            # ── Selection: traverse tree using PUCT ──
            while node.is_expanded and not node.is_terminal:
                node = self._select_child(node)

            # ── Evaluation ──
            if node.is_terminal:
                # Terminal node: use actual game result
                result = node.board.result()
                if result == "1-0":
                    value = 1.0 if node.board.turn == chess.BLACK else -1.0
                elif result == "0-1":
                    value = 1.0 if node.board.turn == chess.WHITE else -1.0
                else:
                    value = 0.0
            else:
                # Expand and evaluate with neural network
                value = self._expand(node)

            # ── Backpropagation ──
            self._backpropagate(node, value)

        # ── Move selection ──
        return self._select_move(root, temperature)

    def _expand(self, node: MCTSNode) -> float:
        """
        Expand a leaf node using the neural network.

        Creates child nodes for all legal moves and returns the value estimate.

        Args:
            node: The leaf node to expand.

        Returns:
            value: Neural network's evaluation of the position.
        """
        board_tensor = board_to_tensor(node.board).to(self.device)
        legal_mask = get_legal_move_mask(node.board).to(self.device)

        move_probs, value = self.model.predict(board_tensor, legal_mask)
        move_probs = move_probs.cpu().numpy()

        # Create child nodes for each legal move
        for move in node.board.legal_moves:
            idx = move_to_index(move)
            child_board = node.board.copy()
            child_board.push(move)
            child = MCTSNode(
                board=child_board,
                parent=node,
                move=move,
                prior=float(move_probs[idx]),
            )
            node.children[move] = child

        return value

    def _select_child(self, node: MCTSNode) -> MCTSNode:
        """
        Select the child with the highest PUCT score.

        PUCT(s, a) = Q(s, a) + c_puct * P(s, a) * sqrt(N(s)) / (1 + N(s, a))

        Args:
            node: The parent node.

        Returns:
            The child MCTSNode with the highest PUCT score.
        """
        total_visits = sum(child.N for child in node.children.values())
        sqrt_total = math.sqrt(total_visits + 1)

        best_score = -float("inf")
        best_child = None

        for child in node.children.values():
            # Q is from the perspective of the child's parent (current player)
            # We negate because the child stores value from the opponent's perspective
            q_value = -child.Q if child.N > 0 else 0.0

            # PUCT exploration bonus
            exploration = self.c_puct * child.P * sqrt_total / (1 + child.N)

            score = q_value + exploration

            if score > best_score:
                best_score = score
                best_child = child

        return best_child

    def _backpropagate(self, node: MCTSNode, value: float):
        """
        Backpropagate the evaluation value up the tree.
        The value alternates sign at each level (zero-sum game).

        Args:
            node:  The leaf node where evaluation occurred.
            value: The evaluation from the neural network.
        """
        current = node
        while current is not None:
            current.N += 1
            current.W += value
            current.Q = current.W / current.N
            value = -value  # Flip for opponent
            current = current.parent

    def _select_move(self, root: MCTSNode, temperature: float):
        """
        Select a move from the root based on visit counts and temperature.

        Args:
            root:        The root MCTSNode after search.
            temperature: 0 = pick most visited, 1 = sample proportionally.

        Returns:
            best_move:   Selected chess.Move.
            move_probs:  Dict of {move: probability}.
            root_value:  Value estimate of the root.
        """
        visits = {move: child.N for move, child in root.children.items()}
        total = sum(visits.values())

        if total == 0:
            # Fallback: shouldn't happen but pick first legal move
            moves = list(root.board.legal_moves)
            return moves[0], {m: 1.0 / len(moves) for m in moves}, 0.0

        if temperature == 0:
            # Deterministic: pick the most visited move
            best_move = max(visits, key=visits.get)
            move_probs = {m: (1.0 if m == best_move else 0.0) for m in visits}
        else:
            # Temperature-scaled sampling
            counts = np.array([visits[m] for m in visits], dtype=np.float64)
            if temperature != 1.0:
                counts = counts ** (1.0 / temperature)
            probs = counts / counts.sum()
            moves = list(visits.keys())
            move_probs = {m: float(p) for m, p in zip(moves, probs)}

            # Sample a move
            chosen_idx = np.random.choice(len(moves), p=probs)
            best_move = moves[chosen_idx]

        root_value = root.Q
        return best_move, move_probs, root_value
