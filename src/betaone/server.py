import json
import argparse

import torch
import numpy as np
from flask import Flask, request, jsonify, send_from_directory

from betaone.games.tictactoe import TicTacToe
from betaone.games.connect4 import Connect4
from betaone.net import AlphaZeroNet
from betaone.mcts import MCTS

app = Flask(__name__, static_folder="web")

games = {}
nets = {}
mcts_engines = {}


def load_model(game_name, checkpoint, channels, res_blocks, n_sims, device):
    if game_name == "tictactoe":
        game = TicTacToe()
    else:
        game = Connect4()

    net = AlphaZeroNet(game.get_board_size(), game.get_action_size(),
                       num_res_blocks=res_blocks, channels=channels).to(device)

    if checkpoint:
        ckpt = torch.load(checkpoint, map_location=device, weights_only=True)
        net.load_state_dict(ckpt["model_state_dict"])

    net.eval()
    mcts = MCTS(game, net, n_sims=n_sims, c_puct=1.0,
                dirichlet_eps=0.0, device=device)

    games[game_name] = game
    nets[game_name] = net
    mcts_engines[game_name] = mcts


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/new", methods=["POST"])
def new_game():
    data = request.json
    game_name = data.get("game", "tictactoe")
    human_first = data.get("human_first", True)

    game = games[game_name]
    state = game.get_init_state()

    response = {
        "state": state.tolist(),
        "game": game_name,
        "current_player": 1,
        "human_player": 1 if human_first else -1,
        "done": False,
        "result": None,
    }

    if not human_first:
        player = 1
        mcts = mcts_engines[game_name]
        visits = mcts.search(state, player)
        action = MCTS.sample_action(visits, temperature=0)
        pi = visits / visits.sum()
        state = game.get_next_state(state, action, player)
        done, reward = game.is_terminal(state, action)

        response["state"] = state.tolist()
        response["current_player"] = -1
        response["ai_action"] = int(action)
        response["ai_confidence"] = {str(a): float(f"{pi[a]:.3f}") for a in range(len(pi)) if pi[a] > 0.01}
        response["done"] = done
        if done:
            response["result"] = "ai_win" if reward == 1 else "draw"

    return jsonify(response)


@app.route("/api/move", methods=["POST"])
def make_move():
    data = request.json
    game_name = data["game"]
    state = np.array(data["state"], dtype=np.float32)
    human_action = data["action"]
    human_player = data["human_player"]

    game = games[game_name]
    ai_player = -human_player

    state = game.get_next_state(state, human_action, human_player)
    done, reward = game.is_terminal(state, human_action)

    response = {
        "state": state.tolist(),
        "done": done,
        "result": None,
        "ai_action": None,
        "ai_confidence": None,
    }

    if done:
        response["result"] = "human_win" if reward == 1 else "draw"
        return jsonify(response)

    mcts = mcts_engines[game_name]
    visits = mcts.search(state, ai_player)
    action = MCTS.sample_action(visits, temperature=0)
    pi = visits / visits.sum()

    state = game.get_next_state(state, action, ai_player)
    done, reward = game.is_terminal(state, action)

    response["state"] = state.tolist()
    response["ai_action"] = int(action)
    response["ai_confidence"] = {str(a): float(f"{pi[a]:.3f}") for a in range(len(pi)) if pi[a] > 0.01}
    response["done"] = done
    if done:
        response["result"] = "ai_win" if reward == 1 else "draw"

    return jsonify(response)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", default="tictactoe", choices=["tictactoe", "connect4"])
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--res-blocks", type=int, default=3)
    parser.add_argument("--n-sims", type=int, default=200)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()

    load_model(args.game, args.checkpoint, args.channels, args.res_blocks,
               args.n_sims, args.device)

    print(f"Starting server on http://localhost:{args.port}")
    print(f"Game: {args.game}, Checkpoint: {args.checkpoint or 'none (random)'}")
    app.run(host="0.0.0.0", port=args.port, debug=False)


if __name__ == "__main__":
    main()
