"""Isolated optional CPU training. Transmit only numerical weights as JSON."""

import json
import sys


def train(data):
    import torch
    from torch import nn

    torch.manual_seed(data["seed"])
    torch.set_num_threads(1)
    x = torch.tensor(data["x"], dtype=torch.float32).reshape(len(data["y"]), -1)
    y = torch.tensor(data["y"], dtype=torch.float32).reshape(-1, 1)
    w = torch.tensor(data["w"], dtype=torch.float32).reshape(-1, 1)
    model = nn.Sequential(
        nn.Linear(x.shape[1], 12), nn.Tanh(), nn.Linear(12, 8), nn.Tanh(), nn.Linear(8, 1)
    )
    parameters = list(model.parameters())
    ordered = "cells" in data
    if ordered:
        # Learn the force scale jointly with the history network. Positive
        # increments guarantee that the piecewise-linear response cannot fall.
        cells = torch.tensor(data["cells"], dtype=x.dtype)
        initial = torch.linspace(y.min(), y.max(), cells.size(-1))
        steps = torch.diff(initial, prepend=y.new_zeros(1)).clamp_min(0.01)
        increments = nn.Parameter(steps + torch.log(-torch.expm1(-steps)))
        parameters.append(increments)

    def forward():
        logits = model(x)
        if not ordered:
            return logits, None
        heights = nn.functional.softplus(increments).cumsum(0)
        bounds = cells @ heights
        estimate = torch.lerp(bounds[:, :1], bounds[:, 1:], logits.sigmoid())
        return estimate, heights

    optimizer = torch.optim.Adam(parameters, lr=data["lr"])
    for _ in range(data["epochs"]):
        optimizer.zero_grad()
        estimate, _ = forward()
        loss = ((estimate - y).square() * w).sum() / w.sum()
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        estimate, heights = forward()
    return {
        "layers": [
            [layer.weight.detach().tolist(), layer.bias.detach().tolist()]
            for layer in model
            if isinstance(layer, nn.Linear)
        ],
        "torch_version": torch.__version__,
        "reference": estimate.flatten().clamp_min(0).tolist(),
        "force_knots": heights.tolist() if ordered else None,
    }


if __name__ == "__main__":
    request = json.load(sys.stdin)
    # Each train call resets the seed and constructs its own network and optimizer.
    result = [train(fold) for fold in request] if isinstance(request, list) else train(request)
    json.dump(result, sys.stdout, allow_nan=False)
