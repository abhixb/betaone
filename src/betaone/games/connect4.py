import numpy as np
from .base import Game


class Connect4(Game):

    ROWS = 6
    COLS = 7

    def get_init_state(self):
        return np.zeros((self.ROWS, self.COLS), dtype=np.float32)

    def get_next_state(self, state, action, player):
        state = state.copy()
        # drop piece into the lowest empty row in column `action`
        for row in range(self.ROWS - 1, -1, -1):
            if state[row, action] == 0:
                state[row, action] = player
                break
        return state

    def get_legal_moves(self, state):
        return (state[0] == 0).astype(np.float32)

    def is_terminal(self, state, action):
        if action is None:
            return False, 0.0

        # find the row where the last piece landed
        col = action
        row = -1
        for r in range(self.ROWS):
            if state[r, col] != 0:
                row = r
                break

        if row == -1:
            return False, 0.0

        player = state[row, col]

        # check 4 directions: horizontal, vertical, two diagonals
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
        for dr, dc in directions:
            count = 1
            for sign in [1, -1]:
                r, c = row + sign * dr, col + sign * dc
                while 0 <= r < self.ROWS and 0 <= c < self.COLS and state[r, c] == player:
                    count += 1
                    r += sign * dr
                    c += sign * dc
            if count >= 4:
                return True, 1.0

        if np.all(state[0] != 0):
            return True, 0.0

        return False, 0.0

    def encode_state(self, state, player):
        encoded = np.zeros((3, self.ROWS, self.COLS), dtype=np.float32)
        encoded[0] = (state == player)
        encoded[1] = (state == -player)
        encoded[2] = player
        return encoded

    def get_action_size(self):
        return self.COLS

    def get_board_size(self):
        return (self.ROWS, self.COLS)

    def get_opponent(self, player):
        return -player
