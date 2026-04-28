import os
import copy
import argparse
from dataclasses import dataclass

import torch
import numpy as np

from betaone.games.connect4 import Connect4
from betaone.games.tictactoe import TicTacToe
from betaone.net import AlphaZeroNet
from betaone.mcts import MCTS
from betaone.self_play import ReplayBuffer, run_self_play
from betaone.train import train_epoch
from betaone.pit import pit
from betaone.utils import save_checkpoint, load_checkpoint


@dataclass
class Config:
    game: str = "connect4"
    num_iterations: int = 50
    num_self_play_games: int = 100
    num_epochs: int = 10
    batch_size: int = 512
    n_sims: int = 200
    c_puct: float = 1.0
    dirichlet_alpha: float = 0.3
    dirichlet_eps: float = 0.25
    temp_threshold: int = 15
    lr: float = 0.01
    weight_decay: float = 1e-4
    num_res_blocks: int = 5
    channels: int = 128
    buffer_size: int = 100_000
    pit_games: int = 40
    win_threshold: float = 0.55
    checkpoint_dir: str = "checkpoints"
    resume: str = ""
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def make_game(name):
    if name == "connect4":
        return Connect4()
    elif name == "tictactoe":
        return TicTacToe()
    else:
        raise ValueError(f"Unknown game: {name}")


def run(cfg: Config):
    game = make_game(cfg.game)
    board_size = game.get_board_size()
    action_size = game.get_action_size()

    net = AlphaZeroNet(board_size, action_size,
                       num_res_blocks=cfg.num_res_blocks,
                       channels=cfg.channels).to(cfg.device)

    optimizer = torch.optim.SGD(net.parameters(), lr=cfg.lr,
                                momentum=0.9, weight_decay=cfg.weight_decay)

    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[20, 35], gamma=0.1
    )

    buffer = ReplayBuffer(cfg.buffer_size)

    start_iter = 0
    if cfg.resume:
        start_iter = load_checkpoint(net, optimizer, cfg.resume, cfg.device)
        print(f"Resumed from iteration {start_iter}")

    best_net = copy.deepcopy(net)

    os.makedirs(cfg.checkpoint_dir, exist_ok=True)

    for iteration in range(start_iter, cfg.num_iterations):
        print(f"\n--- Iteration {iteration + 1}/{cfg.num_iterations} ---")

        # self-play
        net.eval()
        mcts = MCTS(game, net, n_sims=cfg.n_sims, c_puct=cfg.c_puct,
                     dirichlet_alpha=cfg.dirichlet_alpha,
                     dirichlet_eps=cfg.dirichlet_eps, device=cfg.device)

        examples = run_self_play(game, mcts, cfg.num_self_play_games, cfg.temp_threshold)
        buffer.push(examples)
        print(f"Self-play: {cfg.num_self_play_games} games, "
              f"{len(examples)} positions, buffer size: {len(buffer)}")

        # training
        net.train()
        for epoch in range(cfg.num_epochs):
            metrics = train_epoch(net, buffer, optimizer, cfg.batch_size, cfg.device)
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"  Epoch {epoch+1}: loss={metrics['loss']:.4f} "
                      f"(policy={metrics['policy_loss']:.4f}, value={metrics['value_loss']:.4f})")

        scheduler.step()

        # evaluation against previous iteration
        net.eval()
        win_rate, stats = pit(game, net, best_net,
                              n_games=cfg.pit_games, n_sims=cfg.n_sims,
                              c_puct=cfg.c_puct, device=cfg.device)
        print(f"Pit vs prev: win_rate={win_rate:.3f} "
              f"(W:{stats['wins']} D:{stats['draws']} L:{stats['losses']})")

        best_net = copy.deepcopy(net)
        save_checkpoint(net, optimizer, iteration + 1,
                       os.path.join(cfg.checkpoint_dir, f"checkpoint_{iteration+1}.pt"))

    print("\nTraining complete.")


def main():
    parser = argparse.ArgumentParser(description="AlphaZero Training")
    parser.add_argument("--game", default="connect4", choices=["connect4", "tictactoe"])
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--self-play-games", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--n-sims", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--res-blocks", type=int, default=5)
    parser.add_argument("--channels", type=int, default=128)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--device", type=str, default="")
    args = parser.parse_args()

    cfg = Config(
        game=args.game,
        num_iterations=args.iterations,
        num_self_play_games=args.self_play_games,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        n_sims=args.n_sims,
        lr=args.lr,
        num_res_blocks=args.res_blocks,
        channels=args.channels,
        resume=args.resume,
        checkpoint_dir=args.checkpoint_dir,
    )
    if args.device:
        cfg.device = args.device

    run(cfg)


if __name__ == "__main__":
    main()
