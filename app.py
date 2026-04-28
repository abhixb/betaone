import os
from betaone.server import app, load_model

CHECKPOINT = os.environ.get("CHECKPOINT", "checkpoints/checkpoint_30.pt")
CHANNELS = int(os.environ.get("CHANNELS", "64"))
RES_BLOCKS = int(os.environ.get("RES_BLOCKS", "3"))
N_SIMS = int(os.environ.get("N_SIMS", "200"))
DEVICE = os.environ.get("DEVICE", "cpu")
PORT = int(os.environ.get("PORT", "7860"))

load_model("tictactoe", CHECKPOINT, CHANNELS, RES_BLOCKS, N_SIMS, DEVICE)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=PORT)
