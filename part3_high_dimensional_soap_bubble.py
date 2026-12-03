# %% Setup: Part 2's setup and digit judge verbatim, plus lerp, slerp and active units
# New in Part 3: transformers for the GPT-2 bonus cell, scipy for exact chi-squared tails
%pip install -q "transformers==5.22.2" "scipy==1.16.2"
# ---- Part 2's setup cell, copied verbatim ---------------------------------------------------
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

# ---- Part 2's digit judge, copied verbatim (Part 2, cell 5) ----------------------------------
Xt_mnist = torch.from_numpy(X_mnist)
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

# ---- New in Part 3 ----------------------------------------------------------------------------
from pathlib import Path
from scipy.stats import chi2

ORANGE, BLUE = "#f97316", "#3b82f6"  # series colours: orange = LERP, blue = SLERP

def lerp(z0: np.ndarray, z1: np.ndarray, t) -> np.ndarray:
    """Straight line. z0, z1: (..., d); t: (T,). Returns (T, ..., d)."""
    t = np.asarray(t, dtype=np.float64).reshape(-1, *([1] * z0.ndim))
    return (1 - t) * z0 + t * z1

def slerp(z0: np.ndarray, z1: np.ndarray, t) -> np.ndarray:
    """Great-circle arc (White 2016). z0, z1: (..., d); t: (T,). Returns (T, ..., d)."""
    t = np.asarray(t, dtype=np.float64).reshape(-1, *([1] * z0.ndim))
    cos_omega = (z0 * z1).sum(-1, keepdims=True) / (np.linalg.norm(z0, axis=-1, keepdims=True)
                                                     * np.linalg.norm(z1, axis=-1, keepdims=True))
    omega = np.arccos(np.clip(cos_omega, -1.0, 1.0))
    return (np.sin((1 - t) * omega) * z0 + np.sin(t * omega) * z1) / np.sin(omega)

def active_units(mu: np.ndarray, threshold: float = 0.01) -> np.ndarray:
    """Burda et al. (2016): latent j is active if the encoder mean moves with the input, Var_x(mu_j) > 0.01."""
    return mu.var(0) > threshold

def contrast(images: np.ndarray) -> np.ndarray:
    """Pixel standard deviation of each image: low for flat, washed-out frames."""
    return images.reshape(len(images), -1).std(1)

print(f"judge: {held_acc:.1%} held-out accuracy, mean confidence on real digits {held_conf:.3f}")

# %% The quiz and the soap bubble
rng = np.random.default_rng(SEED)
d = 512
norms = np.concatenate([np.linalg.norm(rng.standard_normal((10_000, d)), axis=1) for _ in range(10)])
print(f"d = {d}: {(norms < 10).sum()} of {len(norms):,} samples lie within distance 10 of the origin, the density's peak")
print(f"||z||: mean {norms.mean():.2f} vs sqrt(d) = {np.sqrt(d):.2f} | std {norms.std():.3f} vs 1/sqrt(2) = "
      f"{1 / np.sqrt(2):.3f} | smallest of 100,000: {norms.min():.2f}")

dims = [1, 2, 10, 100, 512]
radius = {k: np.linalg.norm(rng.standard_normal((20_000, k)), axis=1) for k in dims}
for k in dims:
    print(f"  d = {k:>3}: mean ||z|| {radius[k].mean():6.2f} (sqrt(d) = {np.sqrt(k):6.2f}), std {radius[k].std():.3f}")

# Mass at radius r = density e^{-r^2/2} x shell area r^{d-1}. Work in logs: r^{d-1} overflows.
r = np.linspace(1e-3, 13, 4000)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.3))
colours = plt.cm.viridis(np.linspace(0.0, 0.85, len(dims)))
for k, c in zip(dims, colours):
    ax1.hist(radius[k], bins=260, range=(0, 26), density=True, histtype="stepfilled", alpha=0.6, color=c, label=f"d = {k}")
    ax1.axvline(np.sqrt(k), color=c, ls=":", lw=1)
ax1.set_xlabel(r"distance from the origin $\|z\|$"); ax1.set_ylabel("density of samples")
ax1.set_title(r"The peak slides to $\sqrt{d}$; its width stays about 0.7"); ax1.legend()
ax2.plot(r, np.exp(-r**2 / 2), color="k", ls="--", lw=1.5, label=r"density $e^{-r^2/2}$ (same for every d)")
for k, c in zip([2, 10, 100], colours[1:4]):
    log_area = (k - 1) * np.log(r)
    log_mass = log_area - r**2 / 2
    ax2.plot(r, np.exp(log_area - log_area.max()), color=c, lw=1, ls=":")
    ax2.plot(r, np.exp(log_mass - log_mass.max()), color=c, lw=2.5, label=f"mass, d = {k}")
    print(f"mass peak for d = {k:>3}: r = {r[np.argmax(log_mass)]:.3f} vs sqrt(d - 1) = {np.sqrt(k - 1):.3f}")
ax2.plot([], [], color="grey", ls=":", label=r"shell area $r^{d-1}$ (dotted)")
ax2.set_xlabel("radius r"); ax2.set_ylabel("scaled to peak 1")
ax2.set_title("Density falls, area grows: mass peaks far out"); ax2.legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% Perpendicular seeds and the LERP sag
rng = np.random.default_rng(1)
cosines = {}
for k in [2, 10, 100, 512]:
    a, b = rng.standard_normal((2, 20_000, k))
    cosines[k] = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    print(f"d = {k:>3}: cos(angle) std {cosines[k].std():.4f} vs 1/sqrt(d) = {1 / np.sqrt(k):.4f} | "
          f"angles within 90 +- 10 deg: {(np.abs(np.degrees(np.arccos(cosines[k])) - 90) < 10).mean():.1%}")

d = 512
z0, z1 = rng.standard_normal((2, d))           # the pair drawn in this cell and the next
t = np.linspace(0, 1, 101)
line = lerp(z0, z1, t)
pairs = rng.standard_normal((2, 10_000, d))    # 10,000 more pairs for the averages
mids = lerp(pairs[0], pairs[1], [0.5])[0]
shell = np.linalg.norm(pairs[0], axis=1)
mid_norm = np.linalg.norm(mids, axis=1)
print(f"\nLERP midpoint, 10,000 pairs at d = {d}: per-coordinate variance {mids.var():.4f} (exact: 0.5)")
print(f"  ||midpoint|| {mid_norm.mean():.2f} vs sqrt(d/2) = {np.sqrt(d / 2):.2f}; shell {shell.mean():.2f} +- {shell.std():.3f}"
      f" -> {(shell.mean() - mid_norm.mean()) / shell.std():.1f} shell standard deviations inside")
print(f"  P(a real sample is that short) = P(chi2_{d} <= {d // 2}) = 10^{chi2.logcdf(d / 2, d) / np.log(10):.1f}")
log_p = lambda z: -0.5 * (z**2).sum(-1) - 0.5 * z.shape[-1] * np.log(2 * np.pi)  # log N(z; 0, I)
gain = log_p(mids) - 0.5 * (log_p(pairs[0]) + log_p(pairs[1]))
print(f"  log p(midpoint) - log p(endpoints): {gain.mean():+.1f} nats on average (d/4 = {d / 4:.0f})")

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.2))
for k, c in zip([10, 100, 512], plt.cm.viridis([0.25, 0.55, 0.85])):
    ax1.hist(cosines[k], bins=120, range=(-1, 1), density=True, histtype="step", lw=2, color=c, label=f"d = {k}")
    u = np.linspace(-1, 1, 400)
    ax1.plot(u, np.exp(-u**2 * k / 2) * np.sqrt(k / (2 * np.pi)), color=c, ls="--", lw=1)
ax1.set_xlabel("cosine of the angle between two samples"); ax1.set_ylabel("density")
ax1.set_title(r"Random pairs are nearly perpendicular (dashed: $\mathcal{N}(0, 1/d)$)", fontsize=10); ax1.legend()
lo, hi = np.percentile(shell, [0.5, 99.5])
ax2.axhspan(lo, hi, color=TEAL, alpha=0.25, label="shell: 99% of samples")
ax2.plot(t, np.linalg.norm(line, axis=1), color=ORANGE, lw=2.5, label="LERP, one pair")
ax2.plot(t, np.sqrt(((1 - t)**2 + t**2) * d), "k--", lw=1, label=r"$\sqrt{((1-t)^2+t^2)\,d}$")
ax2.set_xlabel("t"); ax2.set_ylabel(r"$\|z(t)\|$"); ax2.set_ylim(0, 26); ax2.legend(loc="lower left", fontsize=8)
ax2.set_title("The straight line sags into the core")
ax3.plot(t, log_p(line), color=ORANGE, lw=2.5, label="LERP, one pair")
ax3.axhline(log_p(pairs[0]).mean(), color=TEAL, lw=1.5, ls="--", label="typical sample")
ax3.set_xlabel("t"); ax3.set_ylabel(r"$\log p(z(t))$ (nats)"); ax3.legend(fontsize=8)
ax3.set_title("...and climbs in likelihood on the way")
plt.tight_layout(); plt.show()

# %% The exact 2-D slice
# Both paths are combinations of z0 and z1, so they lie in span(z0, z1): this plane is exact, not a projection.
e1 = z0 / np.linalg.norm(z0)
e2 = z1 - (z1 @ e1) * e1
e2 /= np.linalg.norm(e2)
basis = np.stack([e1, e2])                       # Gram-Schmidt: an orthonormal basis of the plane
arc = slerp(z0, z1, t)
vp = np.cos(np.pi * t / 2)[:, None] * z0 + np.sin(np.pi * t / 2)[:, None] * z1  # cos/sin, variance-preserving
xy_line, xy_arc = line @ basis.T, arc @ basis.T
residual = max(np.abs(line - xy_line @ basis).max(), np.abs(arc - xy_arc @ basis).max())
omega = np.degrees(np.arccos(z0 @ z1 / (np.linalg.norm(z0) * np.linalg.norm(z1))))
print(f"angle between the endpoints: {omega:.1f} deg | largest coordinate off the plane: {residual:.1e}")
print(f"||z(t)|| along LERP:  min {np.linalg.norm(line, axis=1).min():.2f} = "
      f"{np.linalg.norm(line, axis=1).min() / np.sqrt(d):.3f} sqrt(d)")
print(f"||z(t)|| along SLERP: from {np.linalg.norm(arc, axis=1).min():.2f} to {np.linalg.norm(arc, axis=1).max():.2f}")
print(f"SLERP vs cos/sin form: largest gap {np.linalg.norm(arc - vp, axis=1).max():.2f} "
      f"({np.linalg.norm(arc - vp, axis=1).max() / np.sqrt(d):.1%} of the radius; exactly 0 at 90 deg)")
for s_t in [0.3, 0.5]:
    vp_batch = np.cos(np.pi * s_t / 2) * pairs[0] + np.sin(np.pi * s_t / 2) * pairs[1]
    print(f"per-coordinate variance at t = {s_t}: cos/sin {vp_batch.var():.4f} | LERP {lerp(pairs[0], pairs[1], [s_t])[0].var():.4f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1.15, 1]})
shell_sd = shell.std()
theta = np.linspace(0, 2 * np.pi, 400)
core = shell.mean() - 3 * shell_sd
ax1.fill(core * np.cos(theta), core * np.sin(theta), color=CORAL, alpha=0.08)  # the hollow core
for k, alpha in [(3, 0.18), (1, 0.4)]:
    outer, inner = shell.mean() + k * shell_sd, shell.mean() - k * shell_sd
    ax1.fill(np.r_[outer * np.cos(theta), inner * np.cos(theta[::-1])],
             np.r_[outer * np.sin(theta), inner * np.sin(theta[::-1])], color=TEAL, alpha=alpha, lw=0)
ax1.plot(*xy_line.T, color=ORANGE, lw=2.5, label="LERP: the chord")
ax1.plot(*xy_arc.T, color=BLUE, lw=2.5, label="SLERP: the arc")
ax1.plot(*xy_line[[0, -1]].T, "o", color="k", ms=6)
ax1.plot(*xy_line[50], "o", color=ORANGE, ms=8)
ax1.plot(0, 0, "+", color=CORAL, ms=12, mew=2)
ax1.text(1, -2.5, "origin: highest density,\nno samples", color=CORAL, fontsize=9)
ax1.text(*(xy_line[0] + [0.6, 0.6]), r"$z_0$"); ax1.text(*(xy_line[-1] + [0.6, 0.3]), r"$z_1$")
ax1.set_aspect("equal"); ax1.set_xlim(-26, 26); ax1.set_ylim(-26, 26)
ax1.set_xlabel(r"coordinate along $z_0$"); ax1.set_ylabel("perpendicular coordinate in span$(z_0, z_1)$")
ax1.set_title(f"The plane through two samples (d = {d}); teal = the shell", fontsize=10); ax1.legend(loc="lower left")
ax2.axhspan(*np.percentile(shell, [0.5, 99.5]), color=TEAL, alpha=0.25, label="shell: 99% of samples")
ax2.plot(t, np.linalg.norm(line, axis=1), color=ORANGE, lw=2.5, label="LERP")
ax2.plot(t, np.linalg.norm(arc, axis=1), color=BLUE, lw=2.5, label="SLERP")
ax2.set_xlabel("t"); ax2.set_ylabel(r"$\|z(t)\|$"); ax2.set_ylim(0, 26); ax2.legend(loc="lower left")
ax2.set_title("SLERP stays on the shell the whole way")
plt.tight_layout(); plt.show()

# %% What the decoder does with a short vector
d = 64
vae64, _ = train_vae(X_mnist, d=d)  # Part 2's VAE, unchanged except d: Bernoulli, beta = 1, seed 0, 60 epochs
with torch.no_grad():
    mu, logvar = vae64.encode(Xt_mnist)
mu, sigma = mu.numpy(), (0.5 * logvar).exp().numpy()
active = active_units(mu)
z_q = mu + sigma * np.random.default_rng(2).standard_normal(mu.shape)  # codes the decoder trained on
print(f"active units: {active.sum()} of {d}; the other {(~active).sum()} have Var(mu) < 0.01 and mean sigma {sigma[:, ~active].mean():.2f}")
print(f"||mu|| {np.linalg.norm(mu, axis=1).mean():.2f} | ||z ~ q(z|x)|| {np.linalg.norm(z_q, axis=1).mean():.2f} | "
      f"prior shell sqrt(d) = {np.sqrt(d):.2f} | active part of mu: {np.linalg.norm(mu[:, active], axis=1).mean():.2f}")

def decode(z: np.ndarray) -> np.ndarray:
    """Decode a batch of latent codes with the d = 64 VAE; returns (n, 28, 28) images in [0, 1]."""
    with torch.no_grad():
        return vae64.decode(torch.from_numpy(np.asarray(z, dtype=np.float32))).numpy().reshape(-1, H, W)

# The radius dial: the same 1,000 directions decoded at radius 0 ... 1.5 sqrt(d)
rng = np.random.default_rng(3)
directions = rng.standard_normal((1000, d))
directions /= np.linalg.norm(directions, axis=1, keepdims=True)
radii = np.linspace(0, 1.5 * np.sqrt(d), 13)
dial = np.array([(contrast(decode(rad * directions)).mean(), judge_samples(flat(decode(rad * directions)))[0])
                 for rad in radii])
for rad, (con, conf) in zip(radii, dial):
    if rad in radii[[0, 4, 6, 8, 12]]:
        print(f"  radius {rad:5.2f} ({rad / np.sqrt(d):.2f} sqrt(d)): contrast {con:.3f}, judge confidence {conf:.3f}")

# LERP vs SLERP midpoints, averaged over 1,000 pairs of each kind
i, j = rng.choice(len(mu), 1000), rng.choice(len(mu), 1000)
endpoint_pairs = {"prior samples": tuple(rng.standard_normal((2, 1000, d))), "encoded digits (mu)": (mu[i], mu[j])}
for name, (za, zb) in endpoint_pairs.items():
    frames = {"endpoints": decode(np.concatenate([za, zb])), "LERP mid": decode(lerp(za, zb, [0.5])[0]),
              "SLERP mid": decode(slerp(za, zb, [0.5])[0])}
    norms_ = {"endpoints": np.linalg.norm(za, axis=1).mean(), "LERP mid": np.linalg.norm(lerp(za, zb, [0.5])[0], axis=1).mean(),
              "SLERP mid": np.linalg.norm(slerp(za, zb, [0.5])[0], axis=1).mean()}
    print(f"{name}:")
    for key, imgs in frames.items():
        print(f"  {key:<9}  ||z|| {norms_[key]:5.2f} | judge {judge_samples(flat(imgs))[0]:.3f} | contrast {contrast(imgs).mean():.3f}")

# One pair of each kind as frame strips: prior samples, and Part 2's walk-2 digits (a 2 and a 7)
t9 = np.linspace(0, 1, 9)
pa, pb = rng.standard_normal((2, d))
da, db = mu[np.flatnonzero(y_mnist == 2)[0]], mu[np.flatnonzero(y_mnist == 7)[0]]
strips = [("prior samples, LERP", lerp(pa, pb, t9), ORANGE), ("prior samples, SLERP", slerp(pa, pb, t9), BLUE),
          ("digits 2 -> 7, LERP", lerp(da, db, t9), ORANGE), ("digits 2 -> 7, SLERP", slerp(da, db, t9), BLUE)]
fig = plt.figure(figsize=(13, 10.5))
gs = fig.add_gridspec(6, 1, height_ratios=[2.2, 1.2, 1, 1, 1, 1], hspace=0.75)
ax = fig.add_subplot(gs[0])
ax.plot(radii, dial[:, 0] / dial[:, 0].max(), color=SLATE, lw=2.5, marker="o", label="pixel contrast (scaled to max 1)")
ax.plot(radii, dial[:, 1], color="k", lw=2.5, marker="s", label="judge confidence")
ax.axvline(np.sqrt(d / 2), color=ORANGE, ls="--", label=r"LERP midpoint $\sqrt{d/2}$")
ax.axvline(np.sqrt(d), color=TEAL, ls="--", label=r"prior shell $\sqrt{d}$")
ax.set_xlabel(r"radius $\|z\|$ along 1,000 random directions"); ax.set_ylim(0, 1.05); ax.legend(fontsize=8, ncol=2)
ax.set_title("The radius dial: same direction, shorter vector")
ax = fig.add_subplot(gs[1])
ax.imshow(montage(decode(radii[:, None] * directions[0]), 1, len(radii)), cmap="gray", vmin=0, vmax=1)
ax.set_xticks(np.arange(len(radii)) * W + W / 2, [f"{rad:.1f}" for rad in radii], fontsize=8); ax.set_yticks([])
ax.set_title("one direction, radius 0 to 1.5 sqrt(d)", loc="left", fontsize=10)
for row, (name, path, colour) in enumerate(strips, start=2):
    ax = fig.add_subplot(gs[row])
    ax.imshow(montage(decode(path), 1, len(t9)), cmap="gray", vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(t9)) * W + W / 2, [f"|z|={v:.1f}" for v in np.linalg.norm(path, axis=1)], fontsize=8)
    ax.set_yticks([]); ax.set_title(name, loc="left", fontsize=10, color=colour)
plt.show()

# %% Blob World: a decoder that uses a few dimensions
X_blob, C_blob = blob_world(5000, np.random.default_rng(SEED))  # Part 2's Blob World, same seed
vae_blob, _ = train_vae(flat(X_blob), d=16)                      # the same VAE class, d = 16
with torch.no_grad():
    mu_b = vae_blob.encode(torch.from_numpy(flat(X_blob)))[0].numpy()
active_b = active_units(mu_b)
print(f"Blob World VAE(d = 16): {active_b.sum()} active units; Var(mu_j) by dimension: "
      f"{np.sort(mu_b.var(0))[::-1][:4].round(3)} ... smallest {mu_b.var(0).min():.1e}")

# ---- Part 2's off-manifold test, copied verbatim (Part 2, cell 2) ----
grid_c = np.stack(np.meshgrid(np.arange(2, 26.01, 0.25), np.arange(2, 26.01, 0.25)), -1).reshape(-1, 2)
manifold_index = NearestNeighbors(n_neighbors=1).fit(flat(np.stack([blob(cx, cy) for cx, cy in grid_c])))

def dist2_to_manifold(frames: np.ndarray) -> np.ndarray:
    """Squared pixel distance from each frame to the nearest real Blob World image."""
    return manifold_index.kneighbors(flat(frames))[0][:, 0] ** 2

def centre_of_mass(frames: np.ndarray) -> np.ndarray:
    """Intensity-weighted centre (x, y) of each frame: where the blob is."""
    w = np.clip(frames, 0, None)
    return np.column_stack([(w * xs).sum((1, 2)), (w * ys).sum((1, 2))]) / w.sum((1, 2))[:, None]
# ----

def decode_blob(z: np.ndarray) -> np.ndarray:
    """Decode latent codes with the Blob World VAE; returns (n, 28, 28) images."""
    with torch.no_grad():
        return vae_blob.decode(torch.from_numpy(np.asarray(z, dtype=np.float32))).numpy().reshape(-1, H, W)

rng = np.random.default_rng(4)
za, zb = rng.standard_normal((2, 300, 16))
t11 = np.linspace(0, 1, 11)
d2 = {name: np.array([dist2_to_manifold(decode_blob(p)).mean() for p in path(za, zb, t11)])
      for name, path in [("LERP", lerp), ("SLERP", slerp)]}
print(f"300 prior pairs, d^2 to the nearest real blob image: endpoints {d2['LERP'][[0, -1]].mean():.3f} | "
      f"midpoint LERP {d2['LERP'][5]:.3f}, SLERP {d2['SLERP'][5]:.3f} (Part 2's pixel ghost: 6.283)")
act_norm = lambda z: np.linalg.norm(z[..., active_b], axis=-1).mean()
print(f"in the active dims: ||z|| endpoints {act_norm(za):.2f}, LERP midpoint {act_norm(lerp(za, zb, [0.5])[0]):.2f}"
      f" -- inside a {active_b.sum()}-D Gaussian's bulk, not a hollow core")

# Where the blob goes along one SLERP path: equal steps in t, unequal steps in the image
t41 = np.linspace(0, 1, 41)
track = centre_of_mass(decode_blob(slerp(za[0], zb[0], t41)))
steps = np.linalg.norm(np.diff(track, axis=0), axis=1)
print(f"one SLERP path, 40 equal steps in t: blob moves {steps.min():.2f} to {steps.max():.2f} pixels per step "
      f"(std / mean = {steps.std() / steps.mean():.2f}; 0 would be constant speed)")

fig, (ax1, ax2, ax3, ax4) = plt.subplots(1, 4, figsize=(16, 3.9))
order = np.argsort(mu_b.var(0))[::-1]
ax1.bar(np.arange(16), mu_b.var(0)[order], color=np.where(active_b[order], TEAL, SLATE))
ax1.axhline(0.01, color=CORAL, ls="--", lw=1); ax1.set_yscale("log")
ax1.set_xlabel("latent dimension (sorted)"); ax1.set_ylabel(r"Var$_x(\mu_j)$"); ax1.set_title("Active units (teal)")
ax2.plot(t11, d2["LERP"], color=ORANGE, lw=2.5, marker="o", label="LERP")
ax2.plot(t11, d2["SLERP"], color=BLUE, lw=2.5, marker="s", label="SLERP")
ax2.set_ylim(0, None); ax2.set_xlabel("t"); ax2.set_ylabel(r"mean $d^2$ to nearest real image"); ax2.legend()
ax2.set_title("LERP drifts off a little; SLERP does not")
ax3.plot(track[:, 0], track[:, 1], color=BLUE, lw=1)
ax3.plot(track[:, 0], track[:, 1], "o", color=BLUE, ms=4)
ax3.set_xlim(0, 27); ax3.set_ylim(27, 0); ax3.set_aspect("equal")
ax3.set_xlabel("x (pixels)"); ax3.set_ylabel("y (pixels)"); ax3.set_title("Blob centre, every 0.025 in t")
ax4.plot(t41[1:] - 0.0125, steps, color=BLUE, lw=2.5)
ax4.set_xlabel("t"); ax4.set_ylabel("pixels moved per step"); ax4.set_title("Equal steps in z, unequal in the image")
plt.tight_layout(); plt.show()

# %% Where every dimension counts: SD-Turbo noise (optional, precomputed)
# Optional cell. Recomputing needs: %pip install -q "diffusers==0.43.0" "accelerate==1.16.0"
# and downloads stabilityai/sd-turbo (~2.5 GB, Stability AI Community License) once; about 5 minutes on a laptop CPU.
# The results are saved to ./assets/sd/, and later runs just load them.
cache = Path("assets/sd/sd_turbo_strips.npz")
if not cache.exists():
    from diffusers import AutoPipelineForText2Image
    pipe = AutoPipelineForText2Image.from_pretrained("stabilityai/sd-turbo", variant="fp16", torch_dtype=torch.float32)
    pipe.set_progress_bar_config(disable=True)
    shape = (4, 64, 64)                                   # SD's noise latent for a 512 x 512 image: 16,384 numbers
    seeds = [torch.randn(shape, generator=torch.Generator().manual_seed(s)).numpy() for s in (11, 42)]
    t7 = np.linspace(0, 1, 7)
    paths = np.stack([lerp(*[s.ravel() for s in seeds], t7), slerp(*[s.ravel() for s in seeds], t7)])
    images = []
    for path in paths:                                    # one step, no guidance: a fixed map from noise to image
        out = pipe(["a photo of a lighthouse on a rocky coast at sunset"] * len(path),
                   latents=torch.from_numpy(path.reshape(-1, *shape).astype(np.float32)),
                   num_inference_steps=1, guidance_scale=0.0, output_type="np").images
        images.append((torch.nn.functional.interpolate(torch.from_numpy(out).permute(0, 3, 1, 2), size=256,
                                                       mode="area").permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, images=np.stack(images), norms=np.linalg.norm(paths, axis=-1), t=t7)

sd = np.load(cache)
images, latent_norms, t7 = sd["images"], sd["norms"], sd["t"]   # images: (2 paths, 7 frames, 256, 256, 3)
dim = 4 * 64 * 64
print(f"SD noise latent: d = {dim:,} | shell sqrt(d) = {np.sqrt(dim):.1f} | LERP midpoint sqrt(d/2) = {np.sqrt(dim / 2):.1f}")
for name, k in [("LERP", 0), ("SLERP", 1)]:
    rough = np.abs(np.diff(images[k].astype(np.float64), axis=2)).mean((1, 2, 3)) / 255  # jumps between neighbouring pixels
    print(f"{name:<5} ||z||     {' '.join(f'{v:6.1f}' for v in latent_norms[k])}")
    print(f"{'':<5} roughness {' '.join(f'{v:6.3f}' for v in rough)}")

fig, axes = plt.subplots(2, len(t7), figsize=(15, 4.9))
for k, (name, colour) in enumerate([("LERP", ORANGE), ("SLERP", BLUE)]):
    for j in range(len(t7)):
        axes[k, j].imshow(images[k, j]); axes[k, j].set_xticks([]); axes[k, j].set_yticks([])
        axes[k, j].set_xlabel(f"t={t7[j]:.2f}, |z|={latent_norms[k, j]:.0f}", fontsize=8)
    axes[k, 0].set_ylabel(name, color=colour, fontsize=12)
plt.suptitle("SD-Turbo, one step: the same prompt from noise interpolated two ways", fontsize=11)
plt.tight_layout(); plt.show()

# %% Bonus: GPT-2 resets to the shell
import os
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
from huggingface_hub.utils import logging as hub_logging
from transformers import AutoTokenizer, GPT2Model, logging as tf_logging
hub_logging.set_verbosity_error(); tf_logging.set_verbosity_error(); tf_logging.disable_progress_bar()
tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = GPT2Model.from_pretrained("gpt2").eval()   # GPT-2 small, 124M parameters, d_model = 768
text = "Draw a sample from a Gaussian in five hundred dimensions and it lands on a thin shell, far from the origin."
layer_norms = [block.ln_1 for block in gpt2.h] + [gpt2.ln_f]   # the LayerNorm in front of every block, and the last one
seen = []
hooks = [ln.register_forward_hook(lambda m, inp, out: seen.append((inp[0][0], out[0]))) for ln in layer_norms]
with torch.no_grad():
    gpt2(**tokenizer(text, return_tensors="pt"))
for h in hooks:
    h.remove()

d_model = 768
residual = torch.stack([x.norm(dim=-1) for x, _ in seen])            # (13 LayerNorms, tokens): what flows in
pre_gain = torch.stack([((x - x.mean(-1, keepdim=True)) / torch.sqrt(x.var(-1, unbiased=False, keepdim=True) + ln.eps)).norm(dim=-1)
                        for (x, _), ln in zip(seen, layer_norms)])  # LayerNorm before its learned gain
post_gain = torch.stack([y.norm(dim=-1) for _, y in seen])          # after gain and bias
print(f"{residual.shape[1]} tokens, {len(layer_norms)} LayerNorms | sqrt(d_model) = {np.sqrt(d_model):.4f}")
print(f"residual-stream norm, median over tokens 2..: block 0 {residual[0, 1:].median():.1f} -> final {residual[-1, 1:].median():.1f}"
      f" | first token: {residual[0, 0]:.1f} -> {residual[-1, 0]:.1f}")
print(f"after normalising, before the gain: min {pre_gain.min():.4f}, max {pre_gain.max():.4f} over every token and layer")
print(f"after the gain and bias: norms range from {post_gain.min():.1f} to {post_gain.max():.1f}")
x = torch.randn(d_model) * 3 + 1
print(f"RMSNorm check on a random vector: ||x / RMS(x)|| = {(x / x.pow(2).mean().sqrt()).norm():.4f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.2))
layers = np.arange(len(layer_norms))
labels = [str(i) for i in range(12)] + ["final"]
ax1.plot(layers, residual[:, 1:].median(1).values, color=SLATE, lw=2.5, marker="o", label="median token")
ax1.plot(layers, residual[:, 0], color=CORAL, lw=1.5, marker="s", label="first token")
ax1.set_yscale("log"); ax1.set_xticks(layers, labels); ax1.set_xlabel("block")
ax1.set_ylabel(r"$\|x\|$ entering LayerNorm"); ax1.legend(); ax1.set_title("The residual stream grows with depth")
ax2.axhline(np.sqrt(d_model), color=TEAL, lw=2.5, label=r"before the gain: $\sqrt{768} = 27.71$")
ax2.plot(layers, post_gain[:, 1:].median(1).values, color="k", lw=2, marker="o", label="after the gain, median token")
ax2.fill_between(layers, post_gain[:, 1:].min(1).values, post_gain[:, 1:].max(1).values, color="k", alpha=0.12,
                 label="after the gain, all tokens")
ax2.set_yscale("log"); ax2.set_xticks(layers, labels); ax2.set_xlabel("LayerNorm in front of block")
ax2.set_ylabel(r"$\|\mathrm{LN}(x)\|$"); ax2.legend(fontsize=8); ax2.set_title("Every block starts on the same sphere")
plt.tight_layout(); plt.show()
