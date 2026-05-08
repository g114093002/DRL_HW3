from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


Position = Tuple[int, int]


@dataclass
class Piece:
    name: str
    code: str
    pos: Position


def rand_pair(low: int, high: int) -> Position:
    return int(np.random.randint(low, high)), int(np.random.randint(low, high))


class Gridworld:
    """4x4 GridWorld adapted from DRL in Action Chapter 3.

    Modes:
    - static: all objects fixed.
    - player: only player starts randomly.
    - random: player, goal, pit, and wall all start randomly.
    """

    actions = ("u", "d", "l", "r")
    action_delta: Dict[str, Position] = {
        "u": (-1, 0),
        "d": (1, 0),
        "l": (0, -1),
        "r": (0, 1),
    }

    def __init__(self, size: int = 4, mode: str = "static"):
        self.size = max(4, size)
        self.mode = mode
        self.components: Dict[str, Piece] = {
            "Player": Piece("Player", "P", (0, 0)),
            "Goal": Piece("Goal", "+", (1, 0)),
            "Pit": Piece("Pit", "-", (2, 0)),
            "Wall": Piece("Wall", "W", (3, 0)),
        }
        self.reset(mode)

    def reset(self, mode: str | None = None) -> np.ndarray:
        if mode is not None:
            self.mode = mode
        if self.mode == "static":
            self._init_static()
        elif self.mode == "player":
            self._init_player()
        elif self.mode == "random":
            self._init_random()
        else:
            raise ValueError(f"Unknown Gridworld mode: {self.mode}")
        return self.state()

    def _init_static(self) -> None:
        self.components["Player"].pos = (0, 3)
        self.components["Goal"].pos = (0, 0)
        self.components["Pit"].pos = (0, 1)
        self.components["Wall"].pos = (1, 1)

    def _init_player(self) -> None:
        self._init_static()
        while True:
            self.components["Player"].pos = rand_pair(0, self.size)
            if self._valid_board():
                return

    def _init_random(self) -> None:
        while True:
            for piece in self.components.values():
                piece.pos = rand_pair(0, self.size)
            if self._valid_board():
                return

    def _valid_board(self) -> bool:
        positions = [piece.pos for piece in self.components.values()]
        if len(positions) != len(set(positions)):
            return False

        player = self.components["Player"].pos
        goal = self.components["Goal"].pos
        corners = {(0, 0), (0, self.size - 1), (self.size - 1, 0), (self.size - 1, self.size - 1)}
        if player in corners and not self._has_valid_neighbor(player):
            return False
        if goal in corners and not self._has_valid_neighbor(goal):
            return False
        return True

    def _has_valid_neighbor(self, pos: Position) -> bool:
        return any(self._move_status(pos, delta) == 0 for delta in self.action_delta.values())

    def _move_status(self, pos: Position, delta: Position) -> int:
        new_pos = (pos[0] + delta[0], pos[1] + delta[1])
        if new_pos == self.components["Wall"].pos:
            return 1
        if not (0 <= new_pos[0] < self.size and 0 <= new_pos[1] < self.size):
            return 1
        if new_pos == self.components["Pit"].pos:
            return 2
        return 0

    def step(self, action_index: int) -> tuple[np.ndarray, float, bool, dict]:
        action = self.actions[action_index]
        status = self._move_status(self.components["Player"].pos, self.action_delta[action])
        if status in (0, 2):
            delta = self.action_delta[action]
            row, col = self.components["Player"].pos
            self.components["Player"].pos = (row + delta[0], col + delta[1])

        reward = self.reward()
        done = reward in (10, -10)
        return self.state(), float(reward), done, {"action": action}

    def reward(self) -> int:
        player = self.components["Player"].pos
        if player == self.components["Pit"].pos:
            return -10
        if player == self.components["Goal"].pos:
            return 10
        return -1

    def render(self) -> np.ndarray:
        board = np.full((self.size, self.size), " ", dtype="<U2")
        for piece in self.components.values():
            board[piece.pos] = piece.code
        return board

    def state(self) -> np.ndarray:
        layers = np.zeros((4, self.size, self.size), dtype=np.float32)
        order = ["Player", "Goal", "Pit", "Wall"]
        for i, name in enumerate(order):
            layers[(i,) + self.components[name].pos] = 1.0
        return layers.reshape(-1)


def board_to_text(board: np.ndarray) -> str:
    lines = []
    for row in board:
        lines.append("|" + "|".join(str(cell) if str(cell).strip() else " " for cell in row) + "|")
    return "\n".join(lines)
