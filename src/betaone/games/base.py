from abc import ABC, abstractmethod
import numpy as np


class Game(ABC):

    @abstractmethod
    def get_init_state(self) -> np.ndarray:
        pass

    @abstractmethod
    def get_next_state(self, state: np.ndarray, action: int, player: int) -> np.ndarray:
        pass

    @abstractmethod
    def get_legal_moves(self, state: np.ndarray) -> np.ndarray:
        """Return binary mask of legal actions."""
        pass

    @abstractmethod
    def is_terminal(self, state: np.ndarray, action: int) -> tuple[bool, float]:
        """Return (done, reward) where reward is from the perspective of the
        player who just moved. Only meaningful when done=True."""
        pass

    @abstractmethod
    def encode_state(self, state: np.ndarray, player: int) -> np.ndarray:
        """Canonical board from current player's POV. Shape: (C, H, W)."""
        pass

    @abstractmethod
    def get_action_size(self) -> int:
        pass

    @abstractmethod
    def get_board_size(self) -> tuple[int, int]:
        pass

    @abstractmethod
    def get_opponent(self, player: int) -> int:
        pass
