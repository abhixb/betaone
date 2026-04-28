import numpy as np
import math


class Node:
    def __init__(self, prior, parent=None, action=None):
        self.prior = prior
        self.parent = parent
        self.action = action
        self.visit_count = 0
        self.value_sum = 0.0
        self.children = {}

    @property
    def q_value(self):
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def ucb_score(self, c_puct):
        parent_n = self.parent.visit_count if self.parent else 1
        exploration = c_puct * self.prior * math.sqrt(parent_n) / (1 + self.visit_count)
        # negate Q: child stores value from child's player perspective,
        # but parent wants value from its own perspective
        return -self.q_value + exploration

    def is_leaf(self):
        return len(self.children) == 0

    def select_child(self, c_puct):
        return max(self.children.values(), key=lambda c: c.ucb_score(c_puct))

    def expand(self, policy, legal_mask):
        policy = policy * legal_mask
        policy_sum = policy.sum()
        if policy_sum > 0:
            policy /= policy_sum
        else:
            # uniform over legal moves if network gives zero everywhere
            policy = legal_mask / legal_mask.sum()

        for action in range(len(policy)):
            if legal_mask[action] > 0:
                self.children[action] = Node(prior=policy[action], parent=self, action=action)

    def backpropagate(self, value):
        node = self
        while node is not None:
            node.visit_count += 1
            node.value_sum += value
            value = -value  # flip for opponent
            node = node.parent


class MCTS:
    def __init__(self, game, net, n_sims=200, c_puct=1.0,
                 dirichlet_alpha=0.3, dirichlet_eps=0.25, device="cpu"):
        self.game = game
        self.net = net
        self.n_sims = n_sims
        self.c_puct = c_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_eps = dirichlet_eps
        self.device = device

    def search(self, state, player):
        root = Node(prior=0.0)

        # expand root
        encoded = self.game.encode_state(state, player)
        policy, value = self.net.predict(encoded, self.device)
        legal = self.game.get_legal_moves(state)
        root.expand(policy, legal)

        # add dirichlet noise at root
        if self.dirichlet_eps > 0:
            noise = np.random.dirichlet([self.dirichlet_alpha] * len(root.children))
            for i, child in enumerate(root.children.values()):
                child.prior = (1 - self.dirichlet_eps) * child.prior + self.dirichlet_eps * noise[i]

        for _ in range(self.n_sims):
            node = root
            sim_state = state.copy()
            sim_player = player

            # SELECT: traverse until we hit a leaf
            while not node.is_leaf():
                node = node.select_child(self.c_puct)
                sim_state = self.game.get_next_state(sim_state, node.action, sim_player)
                sim_player = self.game.get_opponent(sim_player)

            # check terminal
            done, reward = self.game.is_terminal(sim_state, node.action)
            if done:
                # reward is from perspective of the player who just moved,
                # which is the opponent of sim_player. We need value from
                # sim_player's perspective for backprop, so negate.
                node.backpropagate(-reward)
                continue

            # EXPAND + EVALUATE
            encoded = self.game.encode_state(sim_state, sim_player)
            policy, value = self.net.predict(encoded, self.device)
            legal = self.game.get_legal_moves(sim_state)
            node.expand(policy, legal)

            # BACKUP: value is from sim_player's perspective
            node.backpropagate(value)

        # build visit count distribution
        action_size = self.game.get_action_size()
        visit_counts = np.zeros(action_size, dtype=np.float32)
        for action, child in root.children.items():
            visit_counts[action] = child.visit_count

        return visit_counts

    @staticmethod
    def sample_action(visit_counts, temperature=1.0):
        if temperature == 0:
            return np.argmax(visit_counts)
        counts = visit_counts ** (1.0 / temperature)
        probs = counts / counts.sum()
        return np.random.choice(len(probs), p=probs)
