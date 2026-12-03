"""Exploration only (not part of the post): does AE(d=2) on Blob World give an untangled chart under other settings?"""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

H = W = 28
xs, ys = np.meshgrid(np.arange(W), np.arange(H))

def blob(cx, cy, s=2.0):
    return np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * s**2)).astype(np.float32)

class AE(nn.Module):
    def __init__(self, d, act=nn.ReLU):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(784, 256), act(), nn.Linear(256, 128), act(), nn.Linear(128, d))
        self.dec = nn.Sequential(nn.Linear(d, 128), act(), nn.Linear(128, 256), act(), nn.Linear(256, 784))
    def forward(self, x):
        return self.dec(self.enc(x))

def train(X, epochs, lr, seed, act=nn.ReLU, bs=128):
    torch.manual_seed(seed)
    m = AE(2, act); Xt = torch.from_numpy(X)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    for _ in range(epochs):
        for idx in torch.randperm(len(Xt)).split(bs):
            loss = ((m(Xt[idx]) - Xt[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        Z = m.enc(Xt); mse = ((m.dec(Z) - Xt) ** 2).mean().item()
    return Z.numpy(), mse

C = np.random.default_rng(0).uniform(4, 24, size=(5000, 2))
X = np.stack([blob(*c) for c in C]).reshape(5000, -1)
configs = [(f"elu e60 s{s}", dict(epochs=60, lr=1e-3, seed=s, act=nn.ELU)) for s in (1, 2, 3, 4)]
fig, axes = plt.subplots(1, len(configs), figsize=(4 * len(configs), 4))
for ax, (name, kw) in zip(axes, configs):
    t0 = time.time(); Z, mse = train(X, **kw)
    print(f"{name:18s} mse {mse:.5f}  {time.time() - t0:.0f}s", flush=True)
    ax.scatter(Z[:, 0], Z[:, 1], c=C[:, 0], s=2); ax.set_title(f"{name} mse {mse:.4f}")
plt.tight_layout(); plt.savefig(Path(__file__).with_name("part1_autoencoder_seeds.png"), dpi=70)

# Clock Hand with ELU: does d=2 close the ring?
def clock_hand(theta, length=9.0):
    bar = [blob(14 + r * np.cos(theta), 14 + r * np.sin(theta), 0.9) for r in np.linspace(0, length, 12)]
    return np.max(bar + [blob(14 + length * np.cos(theta), 14 + length * np.sin(theta), 1.8)], axis=0)

class AEd(AE):
    def __init__(self, d, act):
        nn.Module.__init__(self)
        self.enc = nn.Sequential(nn.Linear(784, 256), act(), nn.Linear(256, 128), act(), nn.Linear(128, d))
        self.dec = nn.Sequential(nn.Linear(d, 128), act(), nn.Linear(128, 256), act(), nn.Linear(256, 784))

th = np.random.default_rng(2).uniform(0, 2 * np.pi, 1500)
Xc = np.stack([clock_hand(t) for t in th]).reshape(1500, -1); o = np.argsort(th)
gaps = np.diff(np.r_[th[o], th[o][0] + 2 * np.pi])
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, (d, seed) in zip(axes, [(1, 0), (2, 0), (2, 1), (2, 2)]):
    torch.manual_seed(seed); m = AEd(d, nn.ELU); Xt = torch.from_numpy(Xc)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    for _ in range(60):
        for idx in torch.randperm(1500).split(128):
            loss = ((m(Xt[idx]) - Xt[idx]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): Z = m.enc(Xt).numpy(); mse = ((m(Xt) - Xt) ** 2).mean().item()
    Zs = Z[o]; speed = np.linalg.norm(np.diff(np.vstack([Zs, Zs[:1]]), axis=0), axis=1) / gaps
    print(f"clock elu d={d} s{seed}: max/median speed {speed.max() / np.median(speed):.1f} mse {mse:.5f}", flush=True)
    if d == 1: ax.scatter(th, Z[:, 0], c=th, cmap="twilight", s=2)
    else: ax.scatter(Z[:, 0], Z[:, 1], c=th, cmap="twilight", s=2)
    ax.set_title(f"d={d} s{seed}")
plt.tight_layout(); plt.savefig(Path(__file__).with_name("part1_clock_hand_ring.png"), dpi=70)
