"""Isolated optional CPU training. Transmit only numerical weights as JSON."""

import json
import sys


def train(data):
    import torch
    from torch import nn

    torch.manual_seed(data["seed"])
    torch.set_num_threads(1)
    model = nn.Sequential(nn.Linear(1, 12), nn.Tanh(), nn.Linear(12, 8), nn.Tanh(), nn.Linear(8, 1))
    x, y, w = [
        torch.tensor(data[key], dtype=torch.float32).reshape(-1, 1) for key in ("x", "y", "w")
    ]
    optimizer = torch.optim.Adam(model.parameters(), lr=data["lr"])
    for _ in range(data["epochs"]):
        optimizer.zero_grad()
        loss = ((model(x) - y).square() * w).sum() / w.sum()
        loss.backward()
        optimizer.step()
    model.eval()
    return {
        "layers": [
            [layer.weight.detach().tolist(), layer.bias.detach().tolist()]
            for layer in model
            if isinstance(layer, nn.Linear)
        ],
        "torch_version": torch.__version__,
        "reference": model(x).detach().flatten().clamp_min(0).tolist(),
    }


if __name__ == "__main__":
    json.dump(train(json.load(sys.stdin)), sys.stdout, allow_nan=False)
