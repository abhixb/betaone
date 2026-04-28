import argparse
import torch
import numpy as np

from betaone.games.connect4 import Connect4
from betaone.games.tictactoe import TicTacToe
from betaone.net import AlphaZeroNet
from betaone.mcts import MCTS


def make_game(name):
    if name == "connect4":
        return Connect4()
    elif name == "tictactoe":
        return TicTacToe()
    raise ValueError(f"Unknown game: {name}")


def render_tictactoe(state):
    symbols = {0: ".", 1: "X", -1: "O"}
    print()
    for r in range(3):
        row = " ".join(symbols[int(state[r, c])] for c in range(3))
        print(f"  {r*3} {r*3+1} {r*3+2}    {row}")
    print()


def render_connect4(state):
    symbols = {0: ".", 1: "X", -1: "O"}
    print()
    print("  " + " ".join(str(c) for c in range(7)))
    for r in range(6):
        row = " ".join(symbols[int(state[r, c])] for c in range(7))
        print(f"  {row}")
    print()


def render(game, state):
    if isinstance(game, TicTacToe):
        render_tictactoe(state)
    else:
        render_connect4(state)


def play(game_name, checkpoint, n_sims=200, channels=128, res_blocks=5,
         human_first=True, device="cpu"):
    game = make_game(game_name)
    net = AlphaZeroNet(game.get_board_size(), game.get_action_size(),
                       num_res_blocks=res_blocks, channels=channels).to(device)

    if checkpoint:
        ckpt = torch.load(checkpoint, map_location=device, weights_only=True)
        net.load_state_dict(ckpt["model_state_dict"])
        print(f"Loaded checkpoint: {checkpoint}")

    net.eval()
    mcts = MCTS(game, net, n_sims=n_sims, c_puct=1.0,
                dirichlet_eps=0.0, device=device)

    human_player = 1 if human_first else -1
    ai_player = -human_player
    symbols = {human_player: "You", ai_player: "AI"}

    state = game.get_init_state()
    player = 1
    action = None

    print(f"\nYou are {'X' if human_player == 1 else 'O'} ({'first' if human_first else 'second'})")

    while True:
        render(game, state)
        legal = game.get_legal_moves(state)
        legal_actions = np.where(legal > 0)[0]

        if player == human_player:
            while True:
                try:
                    action = int(input(f"Your move {list(legal_actions)}: "))
                    if legal[action] > 0:
                        break
                    print("Illegal move.")
                except (ValueError, IndexError):
                    print("Enter a valid number.")
        else:
            visit_counts = mcts.search(state, player)
            action = MCTS.sample_action(visit_counts, temperature=0)
            pi = visit_counts / visit_counts.sum()
            top3 = np.argsort(pi)[-3:][::-1]
            evals = ", ".join(f"{a}:{pi[a]:.0%}" for a in top3)
            print(f"AI plays: {action}  (top moves: {evals})")

        state = game.get_next_state(state, action, player)

        done, reward = game.is_terminal(state, action)
        if done:
            render(game, state)
            if reward == 0:
                print("Draw.")
            elif player == human_player:
                print("You win!")
            else:
                print("AI wins.")
            return

        player = game.get_opponent(player)


def main():
    parser = argparse.ArgumentParser(description="Play against AlphaZero")
    parser.add_argument("--game", default="tictactoe", choices=["connect4", "tictactoe"])
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--n-sims", type=int, default=200)
    parser.add_argument("--channels", type=int, default=128)
    parser.add_argument("--res-blocks", type=int, default=5)
    parser.add_argument("--ai-first", action="store_true")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    play(args.game, args.checkpoint, args.n_sims, args.channels,
         args.res_blocks, human_first=not args.ai_first, device=args.device)


if __name__ == "__main__":
    main()
