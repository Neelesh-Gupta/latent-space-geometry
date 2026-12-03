# %% Setup: pinned installs, imports, seeds, Blob World generators, AE class
%pip install -q "numpy==2.3.3" "torch==2.13.0" "torchvision==0.28.0" "scikit-learn==1.6.1" "matplotlib==3.10.8"
import numpy as np
import torch
import torch.nn as nn
import torchvision
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors

SEED = 0
np.random.seed(SEED); torch.manual_seed(SEED)
TEAL, CORAL, SLATE = "#14b8a6", "#f97362", "#64748b"  # series colours: teal = data, coral = void
H = W = 28
xs, ys = np.meshgrid(np.arange(W), np.arange(H))

def blob(cx: float, cy: float, s: float = 2.0) -> np.ndarray:
    """A 28x28 Gaussian blob of width s centred at (cx, cy), peak intensity 1."""
    return np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * s**2)).astype(np.float32)

def blob_world(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """n blob images with centres uniform in [4, 24]^2. Returns images and the true chart (centres)."""
    C = rng.uniform(4, 24, size=(n, 2))
    return np.stack([blob(cx, cy) for cx, cy in C]), C

def sized_blob_world(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Blob World with a third knob: the width s in [1.5, 3]."""
    P = np.column_stack([rng.uniform(4, 24, size=(n, 2)), rng.uniform(1.5, 3.0, size=n)])
    return np.stack([blob(cx, cy, s) for cx, cy, s in P]), P

def clock_hand(theta: float, length: float = 9.0) -> np.ndarray:
    """Asymmetric clock hand: thin bar from the centre plus a fat dot at the tip (period 2*pi, not pi)."""
    bar = [blob(14 + r * np.cos(theta), 14 + r * np.sin(theta), 0.9) for r in np.linspace(0, length, 12)]
    tip = blob(14 + length * np.cos(theta), 14 + length * np.sin(theta), 1.8)
    return np.max(bar + [tip], axis=0)

def flat(X: np.ndarray) -> np.ndarray:
    """(n, 28, 28) images -> (n, 784) points in pixel space."""
    return X.reshape(len(X), -1)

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

print(f"numpy {np.__version__} | torch {torch.__version__} | torchvision {torchvision.__version__}")

# %% Static vs Blob World: two kinds of point in the same 784-D space
X_blob, C_blob = blob_world(5000, np.random.default_rng(SEED))  # C_blob is the true chart
static = np.random.default_rng(1).uniform(0, 1, size=(500, H * W)).astype(np.float32)

# How far is a random image from the nearest Blob World image, compared with blob-to-blob gaps?
index = NearestNeighbors(n_neighbors=2).fit(flat(X_blob))
d_static = index.kneighbors(static, n_neighbors=1)[0][:, 0]
d_blob = index.kneighbors(flat(X_blob[:500]))[0][:, 1]  # column 0 is the point itself
print(f"ambient dimension D = {X_blob[0].size}; Blob World knobs = 2 (blob centre x, y)")
print(f"static image -> nearest blob image : {d_static.mean():6.2f} (min {d_static.min():.2f})")
print(f"blob image   -> nearest other blob : {d_blob.mean():6.2f} (max {d_blob.max():.2f})")

fig, axes = plt.subplots(2, 8, figsize=(12, 3.4))
for i in range(8):
    axes[0, i].imshow(static[i].reshape(H, W), cmap="gray", vmin=0, vmax=1)
    axes[1, i].imshow(X_blob[i], cmap="gray", vmin=0, vmax=1)
for ax in axes.flat:
    ax.axis("off")
axes[0, 0].set_title("random pixels (static)", loc="left", fontsize=10)
axes[1, 0].set_title("Blob World", loc="left", fontsize=10)
plt.tight_layout()
plt.show()

# %% Ambient distance saturates: pixel distance vs blob separation
s = 2.0
deltas = np.linspace(0, 16, 161)
start = np.array([6.0, 14.0])  # slide right along y = 14, staying >= 3s from both borders
measured = np.array([((blob(*start) - blob(start[0] + d, start[1])) ** 2).sum() for d in deltas])
formula = 2 * np.pi * s**2 * (1 - np.exp(-(deltas**2) / (4 * s**2)))

for d in (1, 4, 8, 16):
    i = int(np.argmin(np.abs(deltas - d)))
    print(f"delta = {d:>2}: measured {measured[i]:6.3f} | formula {formula[i]:6.3f}")
print(f"limit 2*pi*s^2 = {2 * np.pi * s**2:.3f} | max |measured - formula| = {np.abs(measured - formula).max():.1e}")

fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.plot(deltas, measured, color=TEAL, lw=3, label="measured on the 28x28 grid")
ax.plot(deltas, formula, "k--", lw=1.2, label=r"$2\pi s^2(1-e^{-\delta^2/4s^2})$")
ax.axvline(3 * s, color=SLATE, ls=":", lw=1)
ax.text(3 * s + 0.2, 3, r"$\delta = 3s$", color=SLATE)
ax.set_xlabel(r"blob separation $\delta$ (pixels)")
ax.set_ylabel(r"$\|I_a - I_b\|_2^2$")
ax.set_title("Pixel distance stops growing after ~3 blob widths")
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()

# %% TwoNN counts the knobs: intrinsic dimension of Blob World, Sized Blob and MNIST
def twonn(X: np.ndarray) -> tuple[float, np.ndarray]:
    """TwoNN (Facco et al. 2017): mu = r2/r1 ~ Pareto(k), so the MLE is k = N / sum(log mu)."""
    dist, _ = NearestNeighbors(n_neighbors=3).fit(X).kneighbors(X)
    mu = dist[:, 2] / dist[:, 1]  # column 0 is the point itself
    mu = mu[np.isfinite(mu) & (mu > 1)]  # drop exact duplicates
    return len(mu) / np.log(mu).sum(), np.sort(mu)

mnist = torchvision.datasets.MNIST(root="./data", train=True, download=True)
X_mnist = mnist.data[:10000].numpy().reshape(-1, H * W).astype(np.float32) / 255
X_sized, _ = sized_blob_world(5000, np.random.default_rng(3))
datasets = {"Blob World": flat(X_blob), "Sized Blob": flat(X_sized), "MNIST (10k)": X_mnist}

fig, ax = plt.subplots(figsize=(6.5, 4.2))
for (name, X), color in zip(datasets.items(), [TEAL, "#0e7490", SLATE]):
    k_hat, mu = twonn(X)
    F = np.arange(1, len(mu) + 1) / (len(mu) + 1)  # empirical CDF of mu
    keep = F < 0.9  # Facco et al. drop the top 10% of ratios (noisiest tail)
    ax.plot(np.log(mu[keep]), -np.log(1 - F[keep]), ".", ms=2, color=color, alpha=0.5)
    ax.plot([0, np.log(mu[keep]).max()], [0, k_hat * np.log(mu[keep]).max()], color=color, lw=2, label=f"{name}: k = {k_hat:.2f}")
    print(f"{name:12s} D = {X.shape[1]}  N = {len(X):5d}  TwoNN k = {k_hat:.2f}")
ax.set_xlabel(r"$\log \mu$  ($\mu = r_2 / r_1$)")
ax.set_ylabel(r"$-\log(1 - F(\mu))$")
ax.set_title("TwoNN: the slope of each line is the intrinsic dimension")
ax.legend()
plt.tight_layout()
plt.show()

# %% PCA, the linear chart: how many flat directions does curved data need?
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
for name, X, color in [("Blob World (k = 2)", flat(X_blob), TEAL), ("MNIST", X_mnist, SLATE)]:
    cum = np.cumsum(PCA().fit(X).explained_variance_ratio_)
    need = [int(np.searchsorted(cum, q)) + 1 for q in (0.90, 0.95, 0.99)]
    print(f"{name:18s} components for 90 / 95 / 99% variance: {need[0]:3d} / {need[1]:3d} / {need[2]:3d}")
    ax1.plot(np.arange(1, len(cum) + 1), cum, color=color, lw=2, label=name)

# PCA = truncated SVD: the reconstruction error is exactly the sum of the discarded sigma_i^2.
Xc = flat(X_blob) - flat(X_blob).mean(axis=0)
_, S, Vt = np.linalg.svd(Xc, full_matrices=False)
Z_pca = Xc @ Vt[:2].T  # the linear chart: coordinates on the best-fitting plane
err = ((Xc - Z_pca @ Vt[:2]) ** 2).sum()
print(f"PCA-2 squared error {err:.1f} = sum of discarded sigma_i^2 {(S[2:] ** 2).sum():.1f}")

ax1.axhline(0.95, color="k", ls=":", lw=1)
ax1.set_xscale("log")
ax1.set_xlabel("number of principal components")
ax1.set_ylabel("cumulative explained variance")
ax1.legend(loc="lower right")
sc = ax2.scatter(Z_pca[:, 0], Z_pca[:, 1], c=C_blob[:, 0], cmap="viridis", s=3)
plt.colorbar(sc, ax=ax2, label="true blob x")
ax2.set_title("Blob World in its top-2 PCA coordinates")
ax2.set_xlabel("PC 1"); ax2.set_ylabel("PC 2")
plt.tight_layout()
plt.show()

# %% The AE recovers the chart: AE(d=2) on Blob World vs PCA-2
_, Z_ae, mse_ae = train_ae(flat(X_blob), d=2, epochs=60)

def chart_scores(Z: np.ndarray, C: np.ndarray) -> tuple[float, float]:
    """R^2 of predicting the true centre from z: linearly, and with 10-NN (any smooth function)."""
    linear = LinearRegression().fit(Z, C).score(Z, C)
    smooth = cross_val_score(KNeighborsRegressor(n_neighbors=10), Z, C, cv=5, scoring="r2").mean()
    return linear, smooth

print(f"AE(d=2) reconstruction MSE: {mse_ae:.5f}")
for name, Z in [("AE z", Z_ae), ("PCA-2", Z_pca)]:
    linear, smooth = chart_scores(Z, C_blob)
    print(f"{name:6s} -> true (x, y):  linear R^2 = {linear:.3f} | 10-NN R^2 = {smooth:.3f}")

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
panels = [(Z_ae, 0, "AE latent, coloured by true x"), (Z_ae, 1, "AE latent, coloured by true y"), (Z_pca, 0, "PCA-2, coloured by true x")]
for ax, (Z, j, title) in zip(axes, panels):
    ax.scatter(Z[:, 0], Z[:, 1], c=C_blob[:, j], cmap="viridis", s=3)
    ax.set_title(title)
    ax.set_xlabel(r"$z_1$"); ax.set_ylabel(r"$z_2$")
plt.tight_layout()
plt.show()

# %% The circle must tear: Clock Hand with AE(d=1), AE(d=2) and PCA-2
theta = np.random.default_rng(2).uniform(0, 2 * np.pi, 1500)
X_clock = flat(np.stack([clock_hand(t) for t in theta]))
order = np.argsort(theta)
gaps = np.diff(np.r_[theta[order], theta[order][0] + 2 * np.pi])  # angle between neighbours, loop closed

def tear_ratio(Z: np.ndarray) -> tuple[float, int]:
    """Fastest speed |dz/dtheta| around the circle / the median speed. A tear shows up as a huge spike."""
    Zs = Z[order]
    speed = np.linalg.norm(np.diff(np.vstack([Zs, Zs[:1]]), axis=0), axis=1) / gaps
    return speed.max() / np.median(speed), int(np.argmax(speed))

_, Z1, mse1 = train_ae(X_clock, d=1, epochs=60)
_, Z2, mse2 = train_ae(X_clock, d=2, epochs=60)
Zp = PCA(n_components=2).fit_transform(X_clock)
for name, Z, mse in [("AE(d=1)", Z1, mse1), ("AE(d=2)", Z2, mse2), ("PCA-2", Zp, None)]:
    ratio, i = tear_ratio(Z)
    a, b = np.degrees(theta[order][i]), np.degrees(theta[order][(i + 1) % len(theta)])
    extra = f" | recon MSE {mse:.5f}" if mse is not None else ""
    print(f"{name:8s} max speed = {ratio:6.1f} x median, between angles {a:5.1f} and {b:5.1f} deg{extra}")

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
axes[0].scatter(np.degrees(theta), Z1[:, 0], c=theta, cmap="twilight", s=3)
axes[0].set_xlabel(r"true angle $\theta$ (deg)"); axes[0].set_ylabel("z"); axes[0].set_title("AE(d=1): z vs angle")
for ax, Z, title in [(axes[1], Z2, "AE(d=2) latent"), (axes[2], Zp, "PCA-2 of Clock Hand")]:
    ax.scatter(Z[:, 0], Z[:, 1], c=theta, cmap="twilight", s=3)
    _, i = tear_ratio(Z)
    ends = Z[order][[i, (i + 1) % len(theta)]]
    ax.plot(ends[:, 0], ends[:, 1], "o", mfc="none", mec=CORAL, ms=12, mew=2)  # where the chart moves fastest
    ax.set_title(title); ax.set_xlabel(r"$z_1$"); ax.set_ylabel(r"$z_2$")
plt.tight_layout()
plt.show()
