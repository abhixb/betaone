---
title: betaone
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# betaone

AlphaZero from scratch in PyTorch. Self-play reinforcement learning for two-player zero-sum games with no human data, no opening books, no tablebases. The network learns the game purely by playing itself, guided by Monte Carlo Tree Search.

Currently implemented for TicTacToe and Connect4. The architecture is game-agnostic, so adding a new game means writing one file.

## How it works

Three things in a loop:

1. **Self-play**: the current network plays games against itself. At every move, MCTS uses the network as a prior to expand a search tree. The visit counts at the root form an improved policy. The eventual game outcome becomes the value target.
2. **Train**: the network learns to mimic MCTS in one forward pass. Two losses: cross-entropy on the policy (match MCTS's visit distribution) and MSE on the value (match the game outcome).
3. **Repeat**: the better network produces better self-play data, which trains an even better network.

MCTS uses the network to search smarter; the network trains on MCTS to predict smarter. That's the entire idea.

## Setup

```bash
python -m venv ~/betaone-venv
source ~/betaone-venv/bin/activate
pip install -e .
```

## Training

```bash
# TicTacToe (fast, converges in ~30 iterations)
python -m betaone.main --game tictactoe --n-sims 200 --self-play-games 50 --iterations 30 --channels 64 --res-blocks 3

# Connect4 (much heavier)
python -m betaone.main --game connect4
```

Checkpoints save to `checkpoints/checkpoint_N.pt`.

### Key hyperparameters

| Flag | Meaning | TicTacToe | Connect4 |
|------|---------|-----------|----------|
| `--n-sims` | MCTS simulations per move | 200 | 200-800 |
| `--self-play-games` | games per iteration | 50 | 100+ |
| `--iterations` | full self-play+train cycles | 30 | 50+ |
| `--channels` | conv channels in ResNet | 64 | 128 |
| `--res-blocks` | residual blocks | 3 | 5 |

`--n-sims` matters more than `--self-play-games`. Each sim deepens the search and produces a sharper policy target. Doubling sims gives you better training signal than doubling games.

## Playing

Terminal:

```bash
python -m betaone.play --game tictactoe --checkpoint checkpoints/checkpoint_30.pt --channels 64 --res-blocks 3
```

Browser:

```bash
python -m betaone.server --game tictactoe --checkpoint checkpoints/checkpoint_30.pt --channels 64 --res-blocks 3
# then open http://localhost:5000
```

The web UI shows the AI's confidence distribution over each move so you can see what it's thinking.

## File map

```
src/betaone/
├── games/
│   ├── base.py          abstract Game interface
│   ├── tictactoe.py     3x3 game logic + 3-channel encoding
│   └── connect4.py      6x7 with gravity, 4-direction win check
├── net.py               ResNet with policy + value heads
├── mcts.py              Node + MCTS (UCB selection, value backup)
├── self_play.py         game generation + replay buffer
├── train.py             one-epoch gradient descent
├── pit.py               head-to-head model evaluation
├── main.py              full self-play -> train -> evaluate loop
├── play.py              terminal play interface
├── server.py            Flask backend for the web UI
├── web/index.html       browser UI
├── utils.py             checkpointing
└── tests.py             smoke tests for every module
```

## Adding a new game

Implement the `Game` interface in `games/base.py`. You need:

- `get_init_state()`, `get_next_state(state, action, player)`, `get_legal_moves(state)`
- `is_terminal(state, action)` returning `(done, reward)` from the moving player's POV
- `encode_state(state, player)` returning a `(C, H, W)` tensor in canonical (current player) form
- `get_action_size()`, `get_board_size()`, `get_opponent(player)`

That's it. The network, MCTS, self-play, and training are all generic.

## Notes

- **Canonical encoding matters.** The network only ever sees the board from the current player's perspective. This halves the symmetry the network has to learn.
- **Sign conventions in MCTS are subtle.** The child's Q is stored from the child's player's perspective; the parent negates it during UCB selection. Get this wrong and the search picks the worst moves instead of the best.
- **Model gating (accept new model only if it beats the previous one) is overkill at small scales.** With 50 self-play games, no version reliably beats the prior, so progress stalls. Removed in favor of always-keep-training.
