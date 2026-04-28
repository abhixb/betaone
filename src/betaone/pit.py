import numpy as np
from .mcts import MCTS


def pit(game, net_new, net_old, n_games=40, n_sims=200, c_puct=1.0, device="cpu"):
    """Play n_games between net_new and net_old. Returns win rate of net_new."""
    mcts_new = MCTS(game, net_new, n_sims=n_sims, c_puct=c_puct,
                    dirichlet_eps=0.0, device=device)
    mcts_old = MCTS(game, net_old, n_sims=n_sims, c_puct=c_puct,
                    dirichlet_eps=0.0, device=device)

    wins, draws, losses = 0, 0, 0

    for i in range(n_games):
        # alternate who plays first
        if i % 2 == 0:
            result = _play_game(game, mcts_new, mcts_old)
        else:
            result = -_play_game(game, mcts_old, mcts_new)

        if result > 0:
            wins += 1
        elif result == 0:
            draws += 1
        else:
            losses += 1

    total = wins + draws + losses
    win_rate = (wins + 0.5 * draws) / total
    return win_rate, {"wins": wins, "draws": draws, "losses": losses}


def _play_game(game, mcts_p1, mcts_p2):
    """Returns +1 if p1 wins, -1 if p2 wins, 0 for draw."""
    state = game.get_init_state()
    player = 1
    action = None

    while True:
        if player == 1:
            visit_counts = mcts_p1.search(state, player)
        else:
            visit_counts = mcts_p2.search(state, player)

        action = MCTS.sample_action(visit_counts, temperature=0)
        state = game.get_next_state(state, action, player)

        done, reward = game.is_terminal(state, action)
        if done:
            # reward is from perspective of the player who just moved
            return reward * player  # +1 if player 1 won, -1 if player -1 won

        player = game.get_opponent(player)
