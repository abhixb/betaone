import numpy as np
from .base import Game


class TicTacToe(Game):

    def get_init_state(self):
        return np.zeros((3, 3), dtype=np.float32)

    def get_next_state(self, state, action, player):
        state = state.copy()
        row, col = action // 3, action % 3
        state[row, col] = player
        return state

    def get_legal_moves(self, state):
        return (state.flatten() == 0).astype(np.float32)

    def is_terminal(self, state, action):
        if action is None:
            return False, 0.0

        row, col = action // 3, action % 3
        player = state[row, col]

        # check row, col, diags
        if (np.all(state[row, :] == player) or
            np.all(state[:, col] == player) or
            np.all(np.diag(state) == player) or
            np.all(np.diag(np.fliplr(state)) == player)):
            return True, 1.0

        if np.all(state != 0):
            return True, 0.0

        return False, 0.0

    def encode_state(self, state, player):
        # 3 channels: current player pieces, opponent pieces, whose turn
        encoded = np.zeros((3, 3, 3), dtype=np.float32)
        encoded[0] = (state == player)
        encoded[1] = (state == -player)
        encoded[2] = player
        return encoded

    def get_action_size(self):
        return 9

    def get_board_size(self):
        return (3, 3)

    def get_opponent(self, player):
        return -player
