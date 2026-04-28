import torch
import torch.nn.functional as F
import numpy as np


def train_epoch(net, buffer, optimizer, batch_size=512, device="cpu"):
    net.train()
    n_batches = max(1, len(buffer) // batch_size)

    total_loss, total_pi, total_v = 0.0, 0.0, 0.0

    for _ in range(n_batches):
        bs = min(batch_size, len(buffer))
        states, target_pis, target_vs = buffer.sample(bs)
        states = torch.tensor(states, dtype=torch.float32, device=device)
        target_pis = torch.tensor(target_pis, dtype=torch.float32, device=device)
        target_vs = torch.tensor(target_vs, dtype=torch.float32, device=device).unsqueeze(1)

        log_ps, vs = net(states)

        value_loss = F.mse_loss(vs, target_vs)
        policy_loss = -torch.mean(torch.sum(target_pis * F.log_softmax(log_ps, dim=1), dim=1))
        loss = value_loss + policy_loss

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        total_pi += policy_loss.item()
        total_v += value_loss.item()

    return {
        "loss": total_loss / n_batches,
        "policy_loss": total_pi / n_batches,
        "value_loss": total_v / n_batches,
    }
