"""Smoke tests for all AlphaZero components."""
import sys
import numpy as np
import torch

from betaone.games.tictactoe import TicTacToe
from betaone.games.connect4 import Connect4
from betaone.net import AlphaZeroNet
from betaone.mcts import MCTS
from betaone.self_play import self_play_game, ReplayBuffer
from betaone.train import train_epoch


def test_tictactoe():
    g = TicTacToe()
    s = g.get_init_state()
    assert s.shape == (3, 3)
    assert g.get_legal_moves(s).sum() == 9

    # play a winning game: player 1 takes top row
    s = g.get_next_state(s, 0, 1)   # (0,0)
    s = g.get_next_state(s, 3, -1)  # (1,0)
    s = g.get_next_state(s, 1, 1)   # (0,1)
    s = g.get_next_state(s, 4, -1)  # (1,1)
    s = g.get_next_state(s, 2, 1)   # (0,2)

    done, reward = g.is_terminal(s, 2)
    assert done and reward == 1.0

    enc = g.encode_state(s, 1)
    assert enc.shape == (3, 3, 3)
    print("  TicTacToe: OK")


def test_connect4():
    g = Connect4()
    s = g.get_init_state()
    assert s.shape == (6, 7)
    assert g.get_legal_moves(s).sum() == 7

    # vertical win: player 1 drops 4 in column 0
    for i in range(3):
        s = g.get_next_state(s, 0, 1)
        s = g.get_next_state(s, 1, -1)
    s = g.get_next_state(s, 0, 1)

    done, reward = g.is_terminal(s, 0)
    assert done and reward == 1.0

    enc = g.encode_state(s, 1)
    assert enc.shape == (3, 6, 7)
    print("  Connect4: OK")


def test_net():
    for game_cls, name in [(TicTacToe, "TicTacToe"), (Connect4, "Connect4")]:
        g = game_cls()
        net = AlphaZeroNet(g.get_board_size(), g.get_action_size(),
                           num_res_blocks=2, channels=32)
        s = g.get_init_state()
        enc = g.encode_state(s, 1)

        p, v = net.predict(enc)
        assert p.shape == (g.get_action_size(),), f"Expected {g.get_action_size()}, got {p.shape}"
        assert abs(p.sum() - 1.0) < 1e-5
        assert -1.0 <= v <= 1.0
        print(f"  Net ({name}): OK, policy_sum={p.sum():.4f}, value={v:.4f}")


def test_mcts():
    g = TicTacToe()
    net = AlphaZeroNet(g.get_board_size(), g.get_action_size(),
                       num_res_blocks=2, channels=32)
    mcts = MCTS(g, net, n_sims=50, c_puct=1.0)

    s = g.get_init_state()
    visits = mcts.search(s, 1)
    assert visits.shape == (9,)
    assert visits.sum() > 0

    legal = g.get_legal_moves(s)
    assert np.all((visits > 0) <= (legal > 0)), "MCTS visited illegal moves"
    print(f"  MCTS: OK, visit distribution: {visits}")


def test_self_play():
    g = TicTacToe()
    net = AlphaZeroNet(g.get_board_size(), g.get_action_size(),
                       num_res_blocks=2, channels=32)
    mcts = MCTS(g, net, n_sims=25, c_puct=1.0)

    examples = self_play_game(g, mcts, temp_threshold=5)
    assert len(examples) > 0

    for enc, pi, z in examples:
        assert enc.shape == (3, 3, 3)
        assert abs(pi.sum() - 1.0) < 1e-5
        assert z in [-1.0, 0.0, 1.0]

    print(f"  Self-play: OK, generated {len(examples)} positions")


def test_training():
    g = TicTacToe()
    net = AlphaZeroNet(g.get_board_size(), g.get_action_size(),
                       num_res_blocks=2, channels=32)
    mcts = MCTS(g, net, n_sims=25, c_puct=1.0)

    buf = ReplayBuffer(1000)
    examples = self_play_game(g, mcts, temp_threshold=5)
    buf.push(examples)

    optimizer = torch.optim.SGD(net.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)

    losses = []
    for _ in range(5):
        metrics = train_epoch(net, buf, optimizer, batch_size=min(len(buf), 32))
        losses.append(metrics["loss"])

    print(f"  Training: OK, loss trajectory: {[f'{l:.3f}' for l in losses]}")


if __name__ == "__main__":
    print("Running tests...")
    test_tictactoe()
    test_connect4()
    test_net()
    test_mcts()
    test_self_play()
    test_training()
    print("\nAll tests passed.")
