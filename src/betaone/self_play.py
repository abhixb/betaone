import numpy as np
from collections import deque
from .mcts import MCTS


class ReplayBuffer:
    def __init__(self, max_size=100_000):
        self.buffer = deque(maxlen=max_size)

    def push(self, examples):
        self.buffer.extend(examples)

    def sample(self, batch_size):
        indices = np.random.choice(len(self.buffer), size=batch_size, replace=False)
        states, policies, values = [], [], []
        for i in indices:
            s, p, v = self.buffer[i]
            states.append(s)
            policies.append(p)
            values.append(v)
        return np.array(states), np.array(policies), np.array(values, dtype=np.float32)

    def __len__(self):
        return len(self.buffer)


def self_play_game(game, mcts: MCTS, temp_threshold=15):
    state = game.get_init_state()
    player = 1
    history = []
    move_count = 0

    while True:
        encoded = game.encode_state(state, player)
        visit_counts = mcts.search(state, player)

        # normalize to get policy target
        pi = visit_counts / visit_counts.sum()

        history.append((encoded, pi, player))

        temperature = 1.0 if move_count < temp_threshold else 0.0
        action = MCTS.sample_action(visit_counts, temperature)

        state = game.get_next_state(state, action, player)
        move_count += 1

        done, reward = game.is_terminal(state, action)
        if done:
            # reward is from perspective of the player who just moved (player)
            examples = []
            for encoded_state, pi_target, hist_player in history:
                # if hist_player == player (the winner's move), z = reward
                # if hist_player != player, z = -reward
                if hist_player == player:
                    z = reward
                else:
                    z = -reward
                examples.append((encoded_state, pi_target, z))
            return examples

        player = game.get_opponent(player)


def run_self_play(game, mcts, n_games, temp_threshold=15):
    all_examples = []
    for _ in range(n_games):
        examples = self_play_game(game, mcts, temp_threshold)
        all_examples.extend(examples)
    return all_examples
