"""
Chess Neural Network Model
===========================
ResNet-based dual-head architecture inspired by AlphaZero.

Architecture:
  - Input:  (batch, 19, 8, 8) board tensor
  - Body:   Initial conv + N residual blocks
  - Policy Head: Conv → FC → softmax over ACTION_SPACE
  - Value Head:  Conv → FC → tanh scalar

The model outputs both a move probability distribution (policy)
and a scalar board evaluation (value) from a single forward pass.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import NUM_PLANES, ACTION_SPACE


# ─── Residual Block ────────────────────────────────────────────────────
class ResidualBlock(nn.Module):
    """
    A single residual block with two convolutions and batch norm.
    Uses a skip connection (identity shortcut).
    """

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = F.relu(out + residual)
        return out


# ─── Chess Network ─────────────────────────────────────────────────────
class ChessNet(nn.Module):
    """
    Dual-head neural network for chess position evaluation.

    Args:
        num_res_blocks:  Number of residual blocks in the body (default: 10).
        channels:        Number of convolutional filters (default: 128).
    """

    def __init__(self, num_res_blocks: int = 10, channels: int = 128):
        super().__init__()

        # ── Initial convolution ──
        self.input_conv = nn.Sequential(
            nn.Conv2d(NUM_PLANES, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        # ── Residual tower ──
        self.res_blocks = nn.Sequential(
            *[ResidualBlock(channels) for _ in range(num_res_blocks)]
        )

        # ── Policy head ──
        self.policy_head = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, ACTION_SPACE),
        )

        # ── Value head ──
        self.value_head = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(1 * 8 * 8, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor):
        """
        Forward pass.

        Args:
            x: Tensor of shape (batch, 19, 8, 8).

        Returns:
            policy_logits: (batch, ACTION_SPACE)  raw logits (before softmax)
            value:         (batch, 1)             evaluation in [-1, 1]
        """
        body = self.input_conv(x)
        body = self.res_blocks(body)

        policy_logits = self.policy_head(body)
        value = self.value_head(body)

        return policy_logits, value

    def predict(self, board_tensor: torch.Tensor, legal_mask: torch.Tensor):
        """
        Get move probabilities and value for a single position.
        Masks illegal moves and applies softmax.

        Args:
            board_tensor: (19, 8, 8) tensor for one position.
            legal_mask:   (ACTION_SPACE,) binary mask of legal moves.

        Returns:
            move_probs: (ACTION_SPACE,) probability distribution over legal moves.
            value:      scalar float evaluation.
        """
        self.eval()
        with torch.no_grad():
            x = board_tensor.unsqueeze(0)  # Add batch dimension
            policy_logits, value = self.forward(x)

            # Mask illegal moves with large negative value
            policy_logits = policy_logits.squeeze(0)
            policy_logits[legal_mask == 0] = -1e9

            # Softmax over legal moves
            move_probs = F.softmax(policy_logits, dim=0)

            return move_probs, value.item()
