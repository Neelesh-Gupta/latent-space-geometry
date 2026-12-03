# %% Setup: pinned installs, seeds, Blob World and Holey Blob World, MNIST, Part 1's AE verbatim, VAE with switches
%pip install -q "numpy==2.3.3" "torch==2.13.0" "torchvision==0.28.0" "scikit-learn==1.6.1" "matplotlib==3.10.8"
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Circle, Ellipse
from sklearn.neighbors import NearestNeighbors

SEED = 0
np.random.seed(SEED); torch.manual_seed(SEED)
TEAL, CORAL, SLATE = "#14b8a6", "#f97362", "#64748b"  # series colours: teal = data, coral = void
HOLE_CMAP = LinearSegmentedColormap.from_list("hole", ["#f8fafc", CORAL, "#7f1d1d"])
H = W = 28
xs, ys = np.meshgrid(np.arange(W), np.arange(H))

def blob(cx: float, cy: float, s: float = 2.0) -> np.ndarray:
    """A 28x28 Gaussian blob of width s centred at (cx, cy), peak intensity 1."""
    return np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * s**2)).astype(np.float32)

def blob_world(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """n blob images with centres uniform in [4, 24]^2. Returns images and the true chart (centres)."""
    C = rng.uniform(4, 24, size=(n, 2))
    return np.stack([blob(cx, cy) for cx, cy in C]), C

def holey_blob_world(n: int, rng: np.random.Generator, r0: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    """Blob World with no centres within r0 of the image centre (14, 14): the manifold is an annulus."""
    C = rng.uniform(4, 24, size=(4 * n, 2))
    C = C[np.linalg.norm(C - 14, axis=1) >= r0][:n]
    return np.stack([blob(cx, cy) for cx, cy in C]), C

def flat(X: np.ndarray) -> np.ndarray:
    """(n, 28, 28) images -> (n, 784) points in pixel space."""
    return X.reshape(len(X), -1)

def montage(imgs: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Tile (rows*cols, 28, 28) images into one (rows*28, cols*28) picture."""
    return imgs.reshape(rows, cols, H, W).transpose(0, 2, 1, 3).reshape(rows * H, cols * W)

# ---- Part 1's autoencoder, copied verbatim -------------------------------------------------
class AE(nn.Module):
    """MLP autoencoder 784 -> 256 -> 128 -> d -> 128 -> 256 -> 784.

    Smooth ELU activations: with ReLU, this AE tends to cut Blob World's square into separate flaps.
    """
    def __init__(self, d: int, D: int = H * W):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(D, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, d))
        self.dec = nn.Sequential(nn.Linear(d, 128), nn.ELU(), nn.Linear(128, 256), nn.ELU(), nn.Linear(256, D))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dec(self.enc(x))

def train_ae(X: np.ndarray, d: int, epochs: int = 60, seed: int = SEED) -> tuple[AE, np.ndarray, float]:
    """Train AE(d) with MSE + Adam. Returns the model, the codes z = e(x) and the final MSE."""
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
    return model, Z.numpy(), mse

# ---- The VAE: same body, a Gaussian encoder head, and switches for the ablation -------------
class VAE(nn.Module):
    """Part 1's AE body with an encoder head q(z|x) = N(mu, diag sigma^2). The decoder outputs pixel logits."""
    def __init__(self, d: int, D: int = H * W):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(D, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU())
        self.mu, self.logvar = nn.Linear(128, d), nn.Linear(128, d)
        self.dec = nn.Sequential(nn.Linear(d, 128), nn.ELU(), nn.Linear(128, 256), nn.ELU(), nn.Linear(256, D))

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.body(x)
        return self.mu(h), self.logvar(h)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.dec(z))

def vae_loss(model: VAE, x: torch.Tensor, beta: float = 1.0, sample: bool = True,
             sigma_x: float | None = None) -> torch.Tensor:
    """Negative ELBO per image, summed over pixels. sigma_x=None: Bernoulli likelihood; else Gaussian with fixed sigma_x."""
    mu, logvar = model.encode(x)
    z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if sample else mu  # reparameterisation (or no noise)
    logits = model.dec(z)
    if sigma_x is None:
        recon = F.binary_cross_entropy_with_logits(logits, x, reduction="none").sum(1)
    else:
        recon = ((torch.sigmoid(logits) - x) ** 2).sum(1) / (2 * sigma_x**2)
    kl = 0.5 * (mu**2 + logvar.exp() - logvar - 1).sum(1)  # closed-form KL(N(mu, sigma^2) || N(0, I))
    return (recon + beta * kl).mean()

def spread_ratio(mu: torch.Tensor, logvar: torch.Tensor) -> float:
    """Ball spacing / ball radius: spread of the centres over the RMS ball radius. Unchanged by z -> c z."""
    return (mu.var(0).sum().sqrt() / logvar.exp().sum(1).mean().sqrt()).item()

def train_vae(X: np.ndarray, d: int = 2, beta: float = 1.0, sample: bool = True, sigma_x: float | None = None,
              epochs: int = 60, seed: int = SEED, log_every: int = 0) -> tuple[VAE, list[tuple[int, float, float]]]:
    """Train a VAE with Adam (lr 1e-3, batch 128). Optionally log (epoch, centre spread, spacing/radius)."""
    torch.manual_seed(seed)
    model, Xt = VAE(d), torch.from_numpy(X)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    history = []
    for epoch in range(1, epochs + 1):
        for idx in torch.randperm(len(Xt)).split(128):
            loss = vae_loss(model, Xt[idx], beta, sample, sigma_x)
            opt.zero_grad(); loss.backward(); opt.step()
        if log_every and epoch % log_every == 0:
            with torch.no_grad():
                mu, logvar = model.encode(Xt)
                history.append((epoch, mu.var(0).sum().sqrt().item(), spread_ratio(mu, logvar)))
    return model, history

mnist = torchvision.datasets.MNIST(root="./data", train=True, download=True)
X_mnist = mnist.data[:10000].numpy().reshape(-1, H * W).astype(np.float32) / 255  # same 10k images as Part 1
y_mnist = mnist.targets[:10000].numpy()
print(f"numpy {np.__version__} | torch {torch.__version__} | torchvision {torchvision.__version__}")
print(f"MNIST subset: {X_mnist.shape}, pixels in [{X_mnist.min():.0f}, {X_mnist.max():.0f}]")

# %% Ghost vs hybrid on Blob World
X_blob, C_blob = blob_world(5000, np.random.default_rng(SEED))
ae_blob, Z_blob, mse_blob = train_ae(flat(X_blob), d=2)

# The true manifold, densely sampled: a real blob image for every centre on a 0.25-pixel grid
grid_c = np.stack(np.meshgrid(np.arange(2, 26.01, 0.25), np.arange(2, 26.01, 0.25)), -1).reshape(-1, 2)
manifold_index = NearestNeighbors(n_neighbors=1).fit(flat(np.stack([blob(cx, cy) for cx, cy in grid_c])))

def dist2_to_manifold(frames: np.ndarray) -> np.ndarray:
    """Squared pixel distance from each frame to the nearest real Blob World image."""
    return manifold_index.kneighbors(flat(frames))[0][:, 0] ** 2

def centre_of_mass(frames: np.ndarray) -> np.ndarray:
    """Intensity-weighted centre (x, y) of each frame: where the blob is."""
    w = np.clip(frames, 0, None)
    return np.column_stack([(w * xs).sum((1, 2)), (w * ys).sum((1, 2))]) / w.sum((1, 2))[:, None]

s, a, b = 2.0, (6.0, 6.0), (22.0, 22.0)  # opposite corners: delta = 22.6 pixels, far beyond 3s
delta = np.hypot(b[0] - a[0], b[1] - a[1])
t = np.linspace(0, 1, 101)
ghost = (1 - t)[:, None, None] * blob(*a) + t[:, None, None] * blob(*b)  # straight chord in pixel space
with torch.no_grad():
    z_a, z_b = ae_blob.enc(torch.from_numpy(flat(np.stack([blob(*a), blob(*b)]))))
    T = torch.from_numpy(t.astype(np.float32))[:, None]
    hybrid = ae_blob.dec((1 - T) * z_a + T * z_b).numpy().reshape(-1, H, W)  # straight line in the latent

d2_ghost, d2_hybrid = dist2_to_manifold(ghost), dist2_to_manifold(hybrid)
d2_formula = np.minimum(t, 1 - t) ** 2 * 2 * np.pi * s**2 * (1 - np.exp(-delta**2 / (4 * s**2)))
com = centre_of_mass(hybrid)
speed = np.linalg.norm(np.diff(com, axis=0), axis=1) / np.diff(t)
print(f"AE(d=2) on Blob World: recon MSE {mse_blob:.5f}")
print(f"ghost  (pixel average): peak at t=0.5 = {ghost[50].max():.3f} | d^2 to nearest real image = {d2_ghost[50]:.3f}"
      f" (pi s^2 / 2 = {np.pi * s**2 / 2:.3f})")
print(f"hybrid (latent average): peak at t=0.5 = {hybrid[50].max():.3f} | max d^2 along the path = {d2_hybrid.max():.3f}")
print(f"hybrid blob centre: t=0 {com[0].round(2)}, t=0.5 {com[50].round(2)}, t=1 {com[-1].round(2)}")
print(f"hybrid blob speed (pixels per unit t): min {speed.min():.1f}, max {speed.max():.1f}, "
      f"straight-line constant speed would be {delta:.1f}")

fig = plt.figure(figsize=(13, 7.4))
gs = fig.add_gridspec(3, 9, height_ratios=[1, 1, 2.4], hspace=0.45)
show = np.linspace(0, 100, 9).astype(int)
for j, k in enumerate(show):
    for row, frames, name, color in [(0, ghost, "pixel average: ghost", CORAL), (1, hybrid, "latent average: hybrid", TEAL)]:
        ax = fig.add_subplot(gs[row, j])
        ax.imshow(frames[k], cmap="gray", vmin=0, vmax=1)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel(f"t={t[k]:.2f}", fontsize=8)
        if j == 0:
            ax.set_title(name, loc="left", fontsize=10, color=color)
ax1, ax2, ax3 = fig.add_subplot(gs[2, 0:3]), fig.add_subplot(gs[2, 3:6]), fig.add_subplot(gs[2, 6:9])
ax1.plot(t, ghost.max((1, 2)), color=CORAL, lw=2.5, label="ghost")
ax1.plot(t, hybrid.max((1, 2)), color=TEAL, lw=2.5, label="hybrid")
ax1.set_xlabel("t"); ax1.set_ylabel("peak intensity"); ax1.set_ylim(0, 1.15); ax1.legend()
ax1.set_title("Every real image has peak 1")
ax2.plot(t, d2_ghost, color=CORAL, lw=2.5, label="ghost (measured)")
ax2.plot(t, d2_formula, "k--", lw=1.2, label=r"$\min(t,1-t)^2\,\|I_a-I_b\|^2$")
ax2.plot(t, d2_hybrid, color=TEAL, lw=2.5, label="hybrid")
ax2.axhline(np.pi * s**2 / 2, color=SLATE, ls=":", lw=1)
ax2.text(0.02, np.pi * s**2 / 2 + 0.2, r"$\pi s^2/2$", color=SLATE)
ax2.set_xlabel("t"); ax2.set_ylabel(r"$d^2$ to nearest real image"); ax2.legend(fontsize=8, loc="center right")
ax2.set_title("Distance from the manifold")
ax3.plot([a[0], b[0]], [a[1], b[1]], color=SLATE, ls="--", lw=1, label="straight, constant speed")
ax3.plot(com[:, 0], com[:, 1], color=TEAL, lw=1.5)
ax3.plot(com[::5, 0], com[::5, 1], "o", color=TEAL, ms=4, label="hybrid centre, every 0.05 in t")
ax3.set_xlim(0, 27); ax3.set_ylim(27, 0); ax3.set_aspect("equal")
ax3.set_xlabel("x (pixels)"); ax3.set_ylabel("y (pixels)"); ax3.legend(fontsize=8, loc="lower left")
ax3.set_title("Where the hybrid's blob is")
plt.show()

# %% MNIST AE(d=2): crossing the void + hole maps
ae_mnist, Z_ae, mse_ae = train_ae(X_mnist, d=2)

def hole_maps(encode, decode, Z: np.ndarray, lim: np.ndarray, n: int = 150) -> tuple[np.ndarray, np.ndarray]:
    """Nearest-training-code distance and cycle error ||e(g(z)) - z|| on an n x n latent grid.

    Both are divided by the code cloud's RMS radius, so models with different latent scales share one colour scale.
    """
    scale = np.sqrt(((Z - Z.mean(0)) ** 2).sum(1).mean())
    g1, g2 = np.meshgrid(np.linspace(*lim[0], n), np.linspace(*lim[1], n))
    grid = np.column_stack([g1.ravel(), g2.ravel()]).astype(np.float32)
    nearest = NearestNeighbors(n_neighbors=1).fit(Z).kneighbors(grid)[0][:, 0]
    with torch.no_grad():
        G = torch.from_numpy(grid)
        cycle = (encode(decode(G)) - G).norm(dim=1).numpy()
    return nearest.reshape(n, n) / scale, cycle.reshape(n, n) / scale

def hole_threshold(Z: np.ndarray) -> float:
    """99th percentile of each code's distance to its nearest other code, in RMS-radius units."""
    scale = np.sqrt(((Z - Z.mean(0)) ** 2).sum(1).mean())
    return np.quantile(NearestNeighbors(n_neighbors=2).fit(Z).kneighbors(Z)[0][:, 1], 0.99) / scale

def padded_box(Z: np.ndarray, pad: float = 0.1) -> np.ndarray:
    lo, hi = Z.min(0), Z.max(0)
    return np.stack([lo - pad * (hi - lo), hi + pad * (hi - lo)], axis=1)

def walk(Z: np.ndarray, i: int, j: int, n: int = 10) -> np.ndarray:
    """n evenly spaced points on the straight latent line from code i to code j."""
    tt = np.linspace(0, 1, n)[:, None]
    return ((1 - tt) * Z[i] + tt * Z[j]).astype(np.float32)

def gaps_along(Z: np.ndarray, path: np.ndarray) -> np.ndarray:
    """Distance from each point of a path to the nearest training code, in RMS-radius units."""
    scale = np.sqrt(((Z - Z.mean(0)) ** 2).sum(1).mean())
    return NearestNeighbors(n_neighbors=1).fit(Z).kneighbors(path)[0][:, 0] / scale

scale_ae, tau_ae = np.sqrt(((Z_ae - Z_ae.mean(0)) ** 2).sum(1).mean()), hole_threshold(Z_ae)
box_ae = padded_box(Z_ae)
near_ae, cycle_ae = hole_maps(ae_mnist.enc, ae_mnist.dec, Z_ae, box_ae)

# Base rate: how often does a walk between two random images of different digits cross a gap wider than tau?
rng = np.random.default_rng(7)
pairs = [(i, j) for i, j in rng.integers(0, len(X_mnist), (600, 2)) if y_mnist[i] != y_mnist[j]][:500]
crosses = lambda Z, tau: np.mean([gaps_along(Z, walk(Z, i, j, 41)).max() > tau for i, j in pairs])

# Walk 1: the two classes whose code centroids are farthest apart, each represented by its most central image
centroids = np.stack([Z_ae[y_mnist == k].mean(0) for k in range(10)])
c0, c1 = np.unravel_index(np.linalg.norm(centroids[:, None] - centroids[None], axis=-1).argmax(), (10, 10))
i0, i1 = [np.flatnonzero(y_mnist == k)[np.linalg.norm(Z_ae[y_mnist == k] - centroids[k], axis=1).argmin()] for k in (c0, c1)]
# Walk 2: between the tips of two arms (each digit's code at its 99th-percentile radius), the pair crossing the most void
radius = np.linalg.norm(Z_ae - Z_ae.mean(0), axis=1)
tips = [np.flatnonzero(y_mnist == k)[np.argsort(radius[y_mnist == k])[int(0.99 * (y_mnist == k).sum())]] for k in range(10)]
j0, j1 = max(((p, q) for p in tips for q in tips if p < q), key=lambda pq: gaps_along(Z_ae, walk(Z_ae, *pq, 41)).max())
walks = {"walk 1": (i0, i1), "walk 2": (j0, j1)}

with torch.no_grad():
    frames_ae = {w: ae_mnist.dec(torch.from_numpy(walk(Z_ae, *ij))).numpy().reshape(-1, H, W) for w, ij in walks.items()}
gaps_ae = {w: gaps_along(Z_ae, walk(Z_ae, *ij)) for w, ij in walks.items()}
print(f"AE(d=2) on MNIST: recon MSE {mse_ae:.4f} | code cloud RMS radius {scale_ae:.2f}")
print(f"hole threshold tau = {tau_ae:.3f} RMS radii (99% of codes have a neighbour closer than this)")
print(f"latent bounding box farther than tau from every code: {(near_ae > tau_ae).mean():.0%}")
print(f"random walks between different digits that cross a gap wider than tau: {crosses(Z_ae, tau_ae):.0%} of {len(pairs)}")
for w, (i, j) in walks.items():
    print(f"{w}: digit {y_mnist[i]} -> digit {y_mnist[j]} | frames past tau {(gaps_ae[w] > tau_ae).sum()}/10 "
          f"| widest gap {gaps_ae[w].max() / tau_ae:.1f} tau")

HOLE_NORM = LogNorm(vmin=1e-3, vmax=2.0)  # shared with the VAE hole maps in a later cell
STYLE = {"walk 1": dict(color="k", ls="--", lw=1), "walk 2": dict(color="k", ls="-", lw=1.5)}
fig = plt.figure(figsize=(14, 7.6))
gs = fig.add_gridspec(3, 10, height_ratios=[3.2, 1, 1], hspace=0.35)
axs = [fig.add_subplot(gs[0, 0:3]), fig.add_subplot(gs[0, 3:6]), fig.add_subplot(gs[0, 6:9])]
sc = axs[0].scatter(Z_ae[:, 0], Z_ae[:, 1], c=y_mnist, cmap="tab10", s=2, alpha=0.6)
axs[0].legend(*sc.legend_elements(), fontsize=6, ncol=2, loc="lower left", markerscale=0.7)
axs[0].set_title("AE codes by digit class")
for ax, M, title in [(axs[1], near_ae, "nearest-code distance"), (axs[2], cycle_ae, r"cycle error $\|e(g(z))-z\|$")]:
    im = ax.imshow(M, origin="lower", extent=box_ae.ravel(), aspect="auto", cmap=HOLE_CMAP, norm=HOLE_NORM)
    ax.scatter(Z_ae[:, 0], Z_ae[:, 1], s=0.3, color=TEAL, alpha=0.25)
    ax.set_title(title + " / RMS radius")
fig.colorbar(im, cax=fig.add_subplot(gs[0, 9]))
for ax in axs:
    for w, ij in walks.items():
        path = walk(Z_ae, *ij)
        ax.plot(path[:, 0], path[:, 1], marker="o", ms=3, label=w, **STYLE[w])
    ax.set_xlim(box_ae[0]); ax.set_ylim(box_ae[1]); ax.set_xlabel(r"$z_1$"); ax.set_ylabel(r"$z_2$")
axs[1].legend(fontsize=8, loc="lower left")
for row, w in enumerate(walks, start=1):
    for j in range(10):
        ax = fig.add_subplot(gs[row, j])
        ax.imshow(np.clip(frames_ae[w][j], 0, 1), cmap="gray", vmin=0, vmax=1)
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(CORAL if gaps_ae[w][j] > tau_ae else TEAL); spine.set_linewidth(3)
        if j == 0:
            ax.set_ylabel(w, fontsize=10)
plt.show()

# %% Holey Blob World
X_holey, C_holey = holey_blob_world(5000, np.random.default_rng(SEED))
ae_holey, Z_holey, mse_holey = train_ae(flat(X_holey), d=2)
train_index = NearestNeighbors(n_neighbors=1).fit(flat(X_holey))

def bright_spots(img: np.ndarray, level: float = 0.25) -> int:
    """Number of local maxima above `level`: how many blobs a frame shows."""
    p = np.pad(img, 1, constant_values=-np.inf)
    neighbours = np.stack([p[1 + dy:H + 1 + dy, 1 + dx:W + 1 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx])
    return int(((img > neighbours.max(0)) & (img > level)).sum())

a, b = (6.0, 14.0), (22.0, 14.0)  # opposite sides of the hole; in the image, the straight slide crosses the centre
t = np.linspace(0, 1, 101)
with torch.no_grad():
    z_a, z_b = ae_holey.enc(torch.from_numpy(flat(np.stack([blob(*a), blob(*b)]))))
    T = torch.from_numpy(t.astype(np.float32))[:, None]
    walk_holey = ((1 - T) * z_a + T * z_b).numpy()
    frames_holey = ae_holey.dec(torch.from_numpy(walk_holey)).numpy().reshape(-1, H, W)

brightest = np.array([np.unravel_index(f.argmax(), f.shape)[::-1] for f in frames_holey])  # (x, y) of the peak pixel
d2_holey = dist2_to_manifold(frames_holey)
worst = int(d2_holey.argmax())  # the frame farthest from every real Blob World image
spots = np.array([bright_spots(f) for f in frames_holey])
print(f"AE(d=2) on Holey Blob World: {len(X_holey)} images, no centre within 5 px of (14, 14); recon MSE {mse_holey:.5f}")
print(f"brightest pixel inside the hole (r < 5) in {(np.linalg.norm(brightest - 14, axis=1) < 5).sum()} of {len(t)} frames")
two = t[spots >= 2]
print(f"frames showing two blobs at once: {len(two)} of {len(t)}" + (f", from t={two.min():.2f} to t={two.max():.2f}" if len(two) else ""))
print(f"frame farthest from the manifold: t={t[worst]:.2f}, peak {frames_holey[worst].max():.3f}, {spots[worst]} blobs")
print(f"  d^2 to nearest real Blob World image: {d2_holey[worst]:.3f} (the pixel ghost's midpoint: pi s^2 / 2 = {np.pi * s**2 / 2:.3f})")
print(f"  d^2 to nearest training image       : {train_index.kneighbors(flat(frames_holey[[worst]]))[0][0, 0] ** 2:.3f}")

fig = plt.figure(figsize=(13, 6.4))
gs = fig.add_gridspec(2, 9, height_ratios=[3, 1], hspace=0.3)
ax1, ax2 = fig.add_subplot(gs[0, 0:4]), fig.add_subplot(gs[0, 5:9])
angle = np.arctan2(C_holey[:, 1] - 14, C_holey[:, 0] - 14)
ax1.scatter(Z_holey[:, 0], Z_holey[:, 1], c=angle, cmap="twilight", s=2)
ax1.plot(walk_holey[:, 0], walk_holey[:, 1], "k--", lw=1.2)
ax1.plot(walk_holey[worst, 0], walk_holey[worst, 1], "o", mfc="none", mec=CORAL, ms=12, mew=2)
ax1.set_title("AE codes (colour = true angle around the hole)"); ax1.set_xlabel(r"$z_1$"); ax1.set_ylabel(r"$z_2$")
ax2.scatter(C_holey[:, 0], C_holey[:, 1], s=1, color=TEAL, alpha=0.3)
ax2.add_patch(Circle((14, 14), 5, color=CORAL, alpha=0.25))
ax2.plot(brightest[:, 0], brightest[:, 1], "k.-", lw=0.8, ms=4, label="brightest pixel of each decoded frame")
ax2.plot(*brightest[worst], "o", mfc="none", mec=CORAL, ms=12, mew=2)
ax2.set_xlim(0, 27); ax2.set_ylim(27, 0); ax2.set_aspect("equal"); ax2.legend(fontsize=8, loc="lower left")
ax2.set_title("Image plane: training centres (teal), the hole (coral)")
for j, k in enumerate(np.linspace(0, 100, 9).astype(int)):
    ax = fig.add_subplot(gs[1, j])
    ax.imshow(np.clip(frames_holey[k], 0, 1), cmap="gray", vmin=0, vmax=1)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(f"t={t[k]:.2f}", fontsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor(CORAL if spots[k] >= 2 else TEAL); spine.set_linewidth(3)
plt.show()

# %% Noise alone, KL alone, both
Xt_mnist = torch.from_numpy(X_mnist)
recipes = {  # (beta, sample): which ingredients of the VAE are switched on
    "noise only": (0.0, True),   # decoder sees noise balls, no KL
    "KL only": (1.0, False),     # KL on the encoder, decoder sees only the centres
    "VAE": (1.0, True),          # both: Bernoulli likelihood, beta = 1
}
models, logs = {}, {}
for name, (beta, sample) in recipes.items():
    models[name], logs[name] = train_vae(X_mnist, beta=beta, sample=sample, log_every=10)

# A small digit classifier as the judge: confident on real digits, unsure on ghostly overlays
torch.manual_seed(SEED)
judge = nn.Sequential(nn.Linear(H * W, 128), nn.ReLU(), nn.Linear(128, 10))
opt = torch.optim.Adam(judge.parameters(), lr=1e-3)
y_t = torch.from_numpy(y_mnist).long()
for _ in range(5):
    for idx in torch.randperm(len(Xt_mnist)).split(128):
        loss = F.cross_entropy(judge(Xt_mnist[idx]), y_t[idx])
        opt.zero_grad(); loss.backward(); opt.step()
X_held = torch.from_numpy(mnist.data[10000:12000].numpy().reshape(-1, H * W).astype(np.float32) / 255)

def judge_samples(images: np.ndarray) -> tuple[float, int]:
    """Mean classifier confidence, and how many digit classes get at least 2% of the samples."""
    with torch.no_grad():
        p = judge(torch.from_numpy(np.ascontiguousarray(images, dtype=np.float32))).softmax(1)
    counts = np.bincount(p.argmax(1).numpy(), minlength=10)
    return p.max(1).values.mean().item(), int((counts >= 0.02 * len(images)).sum())

with torch.no_grad():
    held_acc = (judge(X_held).argmax(1).numpy() == mnist.targets[10000:12000].numpy()).mean()
held_conf, held_classes = judge_samples(X_held.numpy())
z_prior = torch.from_numpy(np.random.default_rng(1).standard_normal((1000, 2)).astype(np.float32))
rows = {}
with torch.no_grad():
    rows["AE"] = dict(mu=Z_ae, sigma=None, prior=ae_mnist.dec(z_prior).clamp(0, 1).numpy(), mse=mse_ae)
    for name, m in models.items():
        mu, logvar = m.encode(Xt_mnist)
        rows[name] = dict(mu=mu.numpy(), sigma=(0.5 * logvar).exp().numpy(), prior=m.decode(z_prior).numpy(),
                          mse=((m.decode(mu) - Xt_mnist) ** 2).mean().item())

print(f"judge: {held_acc:.1%} accuracy on 2,000 held-out real digits")
print(f"{'model':10s} {'recon MSE':>9s} {'centre spread':>13s} {'mean sigma':>10s} {'spacing/radius':>14s}"
      f" {'judge confidence on prior samples':>33s} {'digits covered':>14s}")
for name, r in rows.items():
    conf, classes = judge_samples(r["prior"])
    spread = np.sqrt(r["mu"].var(0).sum())
    sig = "-" if r["sigma"] is None else f"{r['sigma'].mean():.4f}"
    ratio = "-" if name in ("AE", "KL only") else f"{spread / np.sqrt((r['sigma'] ** 2).sum(1).mean()):.1f}"
    print(f"{name:10s} {r['mse']:9.4f} {spread:13.3f} {sig:>10s} {ratio:>14s} {conf:33.2f} {classes:>11d}/10")
print(f"{'real digits':10s} {'':>9s} {'':>13s} {'':>10s} {'':>14s} {held_conf:33.2f} {held_classes:>11d}/10")
for name in recipes:
    print(f"centre spread during training, {name:10s}: " + ", ".join(f"ep{e} {sp:.3f}" for e, sp, _ in logs[name]))

fig, axes = plt.subplots(2, 4, figsize=(15, 7.6))
pick = np.random.default_rng(3).choice(len(X_mnist), 300, replace=False)
for j, (name, r) in enumerate(rows.items()):
    ax = axes[0, j]
    ax.scatter(r["mu"][:, 0], r["mu"][:, 1], c=y_mnist, cmap="tab10", s=1, alpha=0.4)
    if name in ("noise only", "VAE"):  # only these decoders were trained on the balls
        for i in pick:
            ax.add_patch(Ellipse(r["mu"][i], 2 * r["sigma"][i, 0], 2 * r["sigma"][i, 1], color=TEAL, alpha=0.12, lw=0))
    for rad in (1, 2):
        ax.add_patch(Circle((0, 0), rad, fill=False, ls="--", color=CORAL, lw=1.2))
    span = max(np.abs(r["mu"]).max(), 2.3) * 1.05
    ax.set_xlim(-span, span); ax.set_ylim(-span, span); ax.set_aspect("equal")
    note = {"AE": "no balls", "noise only": "1-sigma balls (teal)", "KL only": "no balls: decoder never sees noise",
            "VAE": "1-sigma balls (teal)"}[name]
    ax.set_title(f"{name}: codes, {note}\nprior 1- and 2-sigma circles (coral)", fontsize=9)
    axes[1, j].imshow(montage(r["prior"][:64].reshape(-1, H, W), 8, 8), cmap="gray", vmin=0, vmax=1)
    axes[1, j].set_title(f"{name}: decoded from z ~ N(0, I)", fontsize=9); axes[1, j].axis("off")
plt.tight_layout()
plt.show()

# %% The same walks, VAE
vae = models["VAE"]
with torch.no_grad():
    Z_vae = vae.encode(Xt_mnist)[0].numpy()
    frames_vae = {w: vae.decode(torch.from_numpy(walk(Z_vae, *ij))).numpy().reshape(-1, H, W) for w, ij in walks.items()}
tau_vae, box_vae = hole_threshold(Z_vae), padded_box(Z_vae)
gaps_vae = {w: gaps_along(Z_vae, walk(Z_vae, *ij)) for w, ij in walks.items()}
near_vae, cycle_vae = hole_maps(lambda x: vae.encode(x)[0], vae.decode, Z_vae, box_vae)
with torch.no_grad():
    mu_vae, sd_vae = Z_vae, (0.5 * vae.encode(Xt_mnist)[1]).exp().numpy()

def outside_balls(points: np.ndarray, k: float = 2.0) -> np.ndarray:
    """True where a latent point lies outside every k-sigma ball: a hole for a decoder that was trained on balls."""
    mu, sd = torch.from_numpy(mu_vae), torch.from_numpy(sd_vae)
    out = [((((pc[:, None] - mu[None]) / sd[None]) ** 2).sum(-1).min(1).values > k**2)
           for pc in torch.from_numpy(points).split(1024)]
    return torch.cat(out).numpy()

walk_points = np.concatenate([walk(Z_vae, i, j, 41) for i, j in pairs])

print(f"same images as before: walk 1 = digit {y_mnist[i0]} -> {y_mnist[i1]}, walk 2 = digit {y_mnist[j0]} -> {y_mnist[j1]}")
print(f"{'':4s} {'tau':>6s} {'walk 1 past tau':>15s} {'walk 2 past tau':>15s} {'random walks past tau':>21s}"
      f" {'box past tau':>12s} {'median cycle error':>18s}")
for name, Z, gaps, tau, near, cyc in [("AE", Z_ae, gaps_ae, tau_ae, near_ae, cycle_ae),
                                      ("VAE", Z_vae, gaps_vae, tau_vae, near_vae, cycle_vae)]:
    print(f"{name:4s} {tau:6.3f} {(gaps['walk 1'] > tau).sum():>12d}/10 {(gaps['walk 2'] > tau).sum():>12d}/10"
          f" {crosses(Z, tau):21.0%} {(near > tau).mean():12.0%} {np.median(cyc):18.3f}")
print("The VAE's decoder was trained on balls, not points, so its real holes are outside every 2-sigma ball:")
print(f"  random-walk points outside every ball: {outside_balls(walk_points).mean():.1%} | "
      f"walk 2 frames outside every ball: {outside_balls(walk(Z_vae, j0, j1)).sum()}/10")

fig = plt.figure(figsize=(14, 7.6))
gs = fig.add_gridspec(3, 10, height_ratios=[1, 1, 2.6], hspace=0.35)
for row, (name, frames, gaps, tau) in enumerate([("AE", frames_ae, gaps_ae, tau_ae), ("VAE", frames_vae, gaps_vae, tau_vae)]):
    for j in range(10):
        ax = fig.add_subplot(gs[row, j])
        ax.imshow(np.clip(frames["walk 2"][j], 0, 1), cmap="gray", vmin=0, vmax=1)
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(CORAL if gaps["walk 2"][j] > tau else TEAL); spine.set_linewidth(3)
        if j == 0:
            ax.set_ylabel(f"{name}\nwalk 2", fontsize=10)
maps = [("AE", near_ae, box_ae, Z_ae, "nearest code"), ("AE", cycle_ae, box_ae, Z_ae, "cycle error"),
        ("VAE", near_vae, box_vae, Z_vae, "nearest code"), ("VAE", cycle_vae, box_vae, Z_vae, "cycle error")]
for j, (name, M, box, Z, label) in enumerate(maps):
    ax = fig.add_subplot(gs[2, 2 * j + (j > 1): 2 * j + 2 + (j > 1)])
    ax.imshow(M, origin="lower", extent=box.ravel(), aspect="auto", cmap=HOLE_CMAP, norm=HOLE_NORM)
    ax.scatter(Z[:, 0], Z[:, 1], s=0.2, color=TEAL, alpha=0.2)
    for w, ij in walks.items():
        path = walk(Z, *ij)
        ax.plot(path[:, 0], path[:, 1], **STYLE[w])
    ax.set_title(f"{name}: {label}", fontsize=9); ax.set_xticks([]); ax.set_yticks([])
plt.show()

# %% The beta dial is a noise dial
sigmas = [0.05, 0.2, 0.5, 1.0]
show_idx = np.random.default_rng(4).choice(len(X_mnist), 8, replace=False)
dial = {}
for sx in sigmas:
    m, _ = train_vae(X_mnist, sigma_x=sx, epochs=40)  # 40 epochs keeps four models inside the 2-minute budget
    with torch.no_grad():
        mu, logvar = m.encode(Xt_mnist)
        kl = 0.5 * (mu**2 + logvar.exp() - logvar - 1).sum(1).mean().item()
        dial[sx] = dict(mu=mu.numpy(), sigma=(0.5 * logvar).exp().numpy(), kl=kl,
                        mse=((m.decode(mu) - Xt_mnist) ** 2).mean().item(), recon=m.decode(mu[show_idx]).numpy())

print(f"{'sigma_x':>7s} {'KL weight vs SSE (2 sigma_x^2)':>30s} {'mean KL (nats)':>14s} {'recon MSE':>9s} {'mean sigma':>10s}")
for sx, r in dial.items():
    print(f"{sx:7.2f} {2 * sx**2:30.4f} {r['kl']:14.2f} {r['mse']:9.4f} {r['sigma'].mean():10.3f}")
print(f"reference: the plain AE (no KL at all) reaches recon MSE {mse_ae:.4f}")

fig = plt.figure(figsize=(15, 7.4))
gs = fig.add_gridspec(2, 4, height_ratios=[1.25, 1])
pick = np.random.default_rng(3).choice(len(X_mnist), 300, replace=False)
for j, (sx, r) in enumerate(dial.items()):
    ax = fig.add_subplot(gs[0, j])
    ax.scatter(r["mu"][:, 0], r["mu"][:, 1], c=y_mnist, cmap="tab10", s=1, alpha=0.4)
    for i in pick:
        ax.add_patch(Ellipse(r["mu"][i], 2 * r["sigma"][i, 0], 2 * r["sigma"][i, 1], color=TEAL, alpha=0.12, lw=0))
    ax.add_patch(Circle((0, 0), 2, fill=False, ls="--", color=CORAL, lw=1.2))
    span = max(np.quantile(np.abs(r["mu"]), 0.995), 2.3) * 1.1
    ax.set_xlim(-span, span); ax.set_ylim(-span, span); ax.set_aspect("equal")
    ax.set_title(rf"$\sigma_x$ = {sx}: KL weight {2 * sx**2:.3f}, {r['kl']:.1f} nats", fontsize=10)
strip = np.concatenate([X_mnist[show_idx]] + [r["recon"] for r in dial.values()]).reshape(-1, H, W)
ax = fig.add_subplot(gs[1, :])
ax.imshow(montage(strip, 1 + len(sigmas), 8), cmap="gray", vmin=0, vmax=1)
ax.set_yticks([H * (k + 0.5) for k in range(1 + len(sigmas))], ["data"] + [rf"$\sigma_x$={sx}" for sx in sigmas])
ax.set_xticks([])
plt.tight_layout()
plt.show()

# %% Holes that survive: ELBO surgery
with torch.no_grad():
    mu, logvar = vae.encode(Xt_mnist)
    var = logvar.exp()
    mean_kl = (0.5 * (mu**2 + var - logvar - 1).sum(1)).mean().item()  # exact, closed form

    def log_q_mix(z: torch.Tensor) -> torch.Tensor:
        """log q(z) for the aggregate posterior q(z) = (1/N) sum_i N(z; mu_i, diag sigma_i^2), in chunks."""
        out = []
        for zc in z.split(2048):
            lp = -0.5 * (((zc[:, None] - mu[None]) ** 2) / var[None] + logvar[None] + np.log(2 * np.pi)).sum(-1)
            out.append(torch.logsumexp(lp, dim=1) - np.log(len(mu)))
        return torch.cat(out)

    # I_q(x; z) by Monte Carlo: z ~ q(z|x_i), average log q(z|x_i) - log q(z)
    gen = torch.Generator().manual_seed(5)
    eps = torch.randn((3,) + mu.shape, generator=gen)
    z_s = (mu + var.sqrt() * eps).reshape(-1, 2)
    log_q_cond = (-0.5 * (eps**2 + logvar + np.log(2 * np.pi)).sum(-1)).reshape(-1)
    mi = (log_q_cond - log_q_mix(z_s)).mean().item()

    # KL(q(z) || p(z)) by integrating on a grid
    n, L = 241, 4.5
    g = torch.linspace(-L, L, n)
    G = torch.stack(torch.meshgrid(g, g, indexing="xy"), -1).reshape(-1, 2)
    log_q = log_q_mix(G)
    log_p = -0.5 * (G**2).sum(1) - np.log(2 * np.pi)
    cell = (2 * L / (n - 1)) ** 2
    q, p = log_q.exp(), log_p.exp()
    kl_agg = (q * (log_q - log_p)).sum().item() * cell
    hole_mass = (p * (q < 0.1 * p)).sum().item() * cell

print(f"mean KL(q(z|x) || p(z))   = {mean_kl:.3f} nats   (closed form)")
print(f"I_q(x; z)                 = {mi:.3f} nats   (Monte Carlo; bounded by log N = {np.log(len(mu)):.3f})")
print(f"KL(q(z) || p(z))          = {kl_agg:.3f} nats   (grid integral; q integrates to {q.sum().item() * cell:.4f})")
print(f"I_q + KL(q || p)          = {mi + kl_agg:.3f} nats   vs mean KL {mean_kl:.3f}")
print(f"prior mass where q(z) < p(z)/10: {hole_mass:.1%}")

fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
ext = [-L, L, -L, L]
for ax, M, title in [(axes[0], q, "aggregate posterior q(z)"), (axes[1], p, "prior p(z) = N(0, I)")]:
    im = ax.imshow(M.reshape(n, n).numpy(), origin="lower", extent=ext, cmap="Greys")
    ax.set_title(title); fig.colorbar(im, ax=ax, shrink=0.8)
diff = (q - p).reshape(n, n).numpy()
vmax = np.abs(diff).max()
im = axes[2].imshow(diff, origin="lower", extent=ext, cmap=LinearSegmentedColormap.from_list("qp", [CORAL, "#f8fafc", TEAL]),
                    vmin=-vmax, vmax=vmax)
axes[2].contour(g.numpy(), g.numpy(), (q < 0.1 * p).reshape(n, n).numpy().astype(float), levels=[0.5], colors="k", linewidths=0.8)
axes[2].set_title("q(z) - p(z): coral = prior mass the decoder rarely saw"); fig.colorbar(im, ax=axes[2], shrink=0.8)
for ax in axes:
    for radius in (1, 2):
        ax.add_patch(Circle((0, 0), radius, fill=False, ls="--", color=SLATE, lw=0.8))
    ax.set_xlabel(r"$z_1$"); ax.set_ylabel(r"$z_2$")
plt.tight_layout()
plt.show()
