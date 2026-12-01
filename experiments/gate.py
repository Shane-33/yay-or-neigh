"""Train a small CPU gate on detector outputs while keeping detectors frozen."""

import numpy as np
import torch
from scipy.special import expit
from torch import nn


def fit_gate(train, valid, use_local=False):
    torch.manual_seed(543)
    torch.set_num_threads(2)
    model = nn.Sequential(nn.Linear(train[0].shape[1], 16), nn.ReLU(), nn.Linear(16, 1))
    opt = torch.optim.Adam(model.parameters(), lr=0.015, weight_decay=0.003)
    (x, b, d, y), (vx, vb, vd, vy) = [[torch.tensor(a, dtype=torch.float32) for a in part] for part in (train, valid)]
    standard = x.mean(0), x.std(0).clamp(min=0.03)
    x = (x - standard[0]) / standard[1]
    vx = (vx - standard[0]) / standard[1]
    best = None
    for epoch in range(12):
        model.train()
        for block in torch.randperm(len(y)).split(512):
            weight = model(x[block]).squeeze(-1).sigmoid()
            prediction = b[block] + weight * d[block]
            loss = nn.functional.binary_cross_entropy_with_logits(prediction, y[block])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            weights = model(vx).squeeze(-1).sigmoid()
            loss = nn.functional.binary_cross_entropy_with_logits(vb + weights * vd, vy).item()
        if best is None or loss < best['validation_bce']:
            best = {'validation_bce': loss, 'epoch': epoch + 1, 'use_local': use_local,
                    'mean': standard[0].numpy(), 'scale': standard[1].numpy(),
                    'weights': [param.detach().numpy().copy() for param in model.parameters()]}
    return best


def apply_gate(fit, features):
    w_1, b_1, w_2, b_2 = fit['weights']
    x = (features - fit['mean']) / fit['scale']
    return expit((np.maximum(x @ w_1.T + b_1, 0) @ w_2.T + b_2).ravel())
