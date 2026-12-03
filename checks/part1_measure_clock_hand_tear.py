"""Fact-check helper (not part of the post): reproduce cell 7's AE(d=1) and describe its tear and fold
precisely, plus a few closed-form numbers the prose quotes."""
import math

import numpy as np
import torch
import torch.nn as nn

H = W = 28
xs, ys = np.meshgrid(np.arange(W), np.arange(H))


def blob(cx, cy, s=2.0):
    return np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * s**2)).astype(np.float32)


def clock_hand(theta, length=9.0):
    bar = [blob(14 + r * np.cos(theta), 14 + r * np.sin(theta), 0.9) for r in np.linspace(0, length, 12)]
    return np.max(bar + [blob(14 + length * np.cos(theta), 14 + length * np.sin(theta), 1.8)], axis=0)


class AE(nn.Module):
    def __init__(self, d, D=784):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(D, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, d))
        self.dec = nn.Sequential(nn.Linear(d, 128), nn.ELU(), nn.Linear(128, 256), nn.ELU(), nn.Linear(256, D))

    def forward(self, x):
        return self.dec(self.enc(x))


def train_ae(X, d, epochs=60, seed=0):
    torch.manual_seed(seed)
    model, Xt = AE(d), torch.from_numpy(X)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        for idx in torch.randperm(len(Xt)).split(128):
            loss = ((model(Xt[idx]) - Xt[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        Z = model.enc(Xt)
        mse = ((model.dec(Z) - Xt) ** 2).mean().item()
    return Z.numpy(), mse


print("closed form: sqrt(pi)*2 =", round(math.sqrt(math.pi) * 2, 3), "| cos at 3s =", round(math.exp(-9 / 4), 4),
      "deg", round(math.degrees(math.acos(math.exp(-9 / 4))), 2), "| sqrt(pi/2) =", round(math.sqrt(math.pi / 2), 4))
print("ratios: 14.92/0.56 =", round(14.92 / 0.56, 1), "| 784/13.35 =", round(784 / 13.35, 1),
      "| 786432/16384 =", 786432 / 16384, "| 0.00593/0.00031 =", round(0.00593 / 0.00031, 1),
      "| 24.672/25.133 =", round(24.672 / 25.133, 4))

theta = np.random.default_rng(2).uniform(0, 2 * np.pi, 1500)
X = np.stack([clock_hand(t) for t in theta]).reshape(1500, -1)
order = np.argsort(theta)
gaps = np.diff(np.r_[theta[order], theta[order][0] + 2 * np.pi])
Z1, mse1 = train_ae(X, 1)
z = Z1[order, 0]
deg = np.degrees(theta[order])
speed = np.abs(np.diff(np.r_[z, z[0]])) / gaps
i = int(np.argmax(speed))
print(f"AE(d=1) mse {mse1:.5f} | peak speed {speed[i] / np.median(speed):.1f}x between {deg[i]:.1f} and {deg[(i + 1) % 1500]:.1f} deg")
print(f"  code at those two angles: {z[i]:.2f} -> {z[(i + 1) % 1500]:.2f}")
fast = np.where(speed > 10 * np.median(speed))[0]
print("  steps faster than 10x median:", [(round(deg[k], 1), round(z[k], 2), round(z[(k + 1) % 1500], 2)) for k in fast])
for a in (0, 5, 10, 20, 40, 90, 180, 250, 260, 265, 270, 272, 274, 276, 280, 300, 320, 340, 350, 355, 359.9):
    k = int(np.argmin(np.abs(deg - a)))
    print(f"  z({deg[k]:6.1f} deg) = {z[k]:7.2f}")
print(f"  z range {z.min():.2f} at {deg[np.argmin(z)]:.1f} deg, max {z.max():.2f} at {deg[np.argmax(z)]:.1f} deg")
# Fold check: pairs of angles >= 30 deg apart (on the circle) whose codes are within 0.05 of each other.
ang = np.radians(deg)
pairs = []
for a_idx in range(0, 1500, 5):
    close = np.where(np.abs(z - z[a_idx]) < 0.05)[0]
    for b_idx in close:
        dtheta = abs((ang[a_idx] - ang[b_idx] + np.pi) % (2 * np.pi) - np.pi)
        if dtheta > np.radians(30):
            pairs.append((round(deg[a_idx], 1), round(deg[b_idx], 1), round(z[a_idx], 2)))
            break
print(f"  fold: {len(pairs)} sampled angles share a code with an angle >= 30 deg away; examples: {pairs[:: max(1, len(pairs) // 12)][:12]}")
