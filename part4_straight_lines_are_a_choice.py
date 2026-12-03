# %% Setup: Part 3's setup cell verbatim, plus pullback_metric, geodesic, path_length, tissot
# ---- Parts 2-3's setup cell, copied verbatim (Part 3 adds transformers and scipy; Part 4 needs neither) ----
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

# ---- Part 3's helpers, copied verbatim (Part 3, cell 1) ----------------------------------------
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

# ---- Part 2's off-manifold tests, copied verbatim (Part 2, cells 2 and 4) -----------------------
grid_c = np.stack(np.meshgrid(np.arange(2, 26.01, 0.25), np.arange(2, 26.01, 0.25)), -1).reshape(-1, 2)
manifold_index = NearestNeighbors(n_neighbors=1).fit(flat(np.stack([blob(cx, cy) for cx, cy in grid_c])))

def dist2_to_manifold(frames: np.ndarray) -> np.ndarray:
    """Squared pixel distance from each frame to the nearest real Blob World image."""
    return manifold_index.kneighbors(flat(frames))[0][:, 0] ** 2

def centre_of_mass(frames: np.ndarray) -> np.ndarray:
    """Intensity-weighted centre (x, y) of each frame: where the blob is."""
    w = np.clip(frames, 0, None)
    return np.column_stack([(w * xs).sum((1, 2)), (w * ys).sum((1, 2))]) / w.sum((1, 2))[:, None]

def bright_spots(img: np.ndarray, level: float = 0.25) -> int:
    """Number of local maxima above `level`: how many blobs a frame shows."""
    p = np.pad(img, 1, constant_values=-np.inf)
    neighbours = np.stack([p[1 + dy:H + 1 + dy, 1 + dx:W + 1 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx])
    return int(((img > neighbours.max(0)) & (img > level)).sum())

# ---- New in Part 4: the decoder's ruler and the rubber band ------------------------------------
from typing import Callable
GREEN = "#22c55e"  # series colour: geodesic
Decoder = Callable[[torch.Tensor], torch.Tensor]  # (n, d) codes -> (n, D) images

def as_tensor(z) -> torch.Tensor:
    return torch.as_tensor(np.asarray(z, dtype=np.float32))

def jacobian(g: Decoder, z: np.ndarray) -> np.ndarray:
    """J(z) = dg/dz for a batch of codes, exact, by forward-mode autograd: one pass per latent direction. (n, D, d)."""
    z = as_tensor(z)
    columns = [torch.func.jvp(g, (z,), (torch.eye(z.shape[1])[i].expand_as(z),))[1] for i in range(z.shape[1])]
    return torch.stack(columns, -1).detach().numpy()

def pullback_metric(g: Decoder, z: np.ndarray) -> np.ndarray:
    """G(z) = J^T J: the decoder's ruler. A latent step dz moves the image by sqrt(dz^T G dz)."""
    J = jacobian(g, z)
    return np.einsum("nDi,nDj->nij", J, J)

def decoded_steps(g: Decoder, path: np.ndarray) -> np.ndarray:
    """Pixel distance between consecutive decoded points of a latent path."""
    with torch.no_grad():
        x = g(as_tensor(path))
    return (x[1:] - x[:-1]).norm(dim=1).numpy()

def path_length(g: Decoder, path: np.ndarray) -> float:
    """Data-space length of a latent path: the length of its decoded image path."""
    return float(decoded_steps(g, path).sum())

def geodesic(g: Decoder, z0: np.ndarray, z1: np.ndarray, n: int = 32, iters: int = 1500,
             ridge: float = 0.0, init: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The rubber band: fix both ends, move the n - 1 interior points to minimise the discrete energy
    E = (n/2) sum_i ||g(z_{i+1}) - g(z_i)||^2. Minimisers are constant-speed geodesics; autograd does the Jacobians.
    `ridge` adds ridge * (n/2) sum ||z_{i+1} - z_i||^2, so latent directions the decoder ignores stay put."""
    a, b = as_tensor(z0), as_tensor(z1)
    start = as_tensor(lerp(z0, z1, np.linspace(0, 1, n + 1)) if init is None else init)[1:-1]
    inner = start.clone().requires_grad_(True)
    opt = torch.optim.Adam([inner], lr=0.02 * (b - a).norm().item())
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    energy_log = []
    for _ in range(iters):
        path = torch.cat([a[None], inner, b[None]])
        x = g(path)
        energy = 0.5 * n * ((x[1:] - x[:-1]) ** 2).sum() + 0.5 * n * ridge * ((path[1:] - path[:-1]) ** 2).sum()
        opt.zero_grad(); energy.backward(); opt.step(); sched.step()
        energy_log.append(energy.item())
    return torch.cat([a[None], inner.detach(), b[None]]).numpy(), np.array(energy_log)

def tissot(ax, centre: np.ndarray, G: np.ndarray, r: float, **style) -> None:
    """Draw {centre + v : v^T G v = r^2}: semi-axes r / sqrt(lambda_i) along G's eigenvectors."""
    lam, vec = np.linalg.eigh(G)
    angle = np.degrees(np.arctan2(vec[1, 0], vec[0, 0]))
    ax.add_patch(Ellipse(centre, 2 * r / np.sqrt(lam[0]), 2 * r / np.sqrt(lam[1]), angle=angle, **style))

def blob_position(frames: np.ndarray, floor: float = 0.1) -> np.ndarray:
    """Where the blob is: centre of mass of the intensity above `floor`. Part 3's centre_of_mass weighs every pixel,
    so a decoder's faint background (~0.02 per pixel) drags it toward the image centre by up to 1.5 px."""
    w = np.clip(frames - floor, 0, None)
    return np.column_stack([(w * xs).sum((1, 2)), (w * ys).sum((1, 2))]) / w.sum((1, 2))[:, None]

def speed_report(track: np.ndarray) -> str:
    """How evenly a blob moves: pixel step sizes along a track, and their std / mean (0 = constant speed)."""
    steps = np.linalg.norm(np.diff(track, axis=0), axis=1)
    return f"steps {steps.min():.2f}-{steps.max():.2f} px, std/mean {steps.std() / steps.mean():.2f}"

print(f"judge: {held_acc:.1%} held-out accuracy | Part 4 helpers ready: pullback_metric, geodesic, path_length, tissot")

# %% The renderer's true ruler
def render_jacobian(c: np.ndarray, s: float = 2.0, h: float = 1e-3) -> np.ndarray:
    """dI/dc of the true renderer c -> blob(c) by central differences: (784, 2)."""
    return np.stack([(flat(blob(*(c + h * e), s=s)[None]) - flat(blob(*(c - h * e), s=s)[None]))[0] / (2 * h)
                     for e in np.eye(2)], axis=1)

for s_ in (1.5, 2.0, 3.0):
    G_true = render_jacobian(np.array([14.0, 14.0]), s=s_).T @ render_jacobian(np.array([14.0, 14.0]), s=s_)
    print(f"s = {s_}: J^T J at the centre = [[{G_true[0, 0]:.4f}, {abs(G_true[0, 1]):.4f}], "
          f"[{abs(G_true[1, 0]):.4f}, {G_true[1, 1]:.4f}]]   (pi/2 = {np.pi / 2:.4f})")

centres = np.arange(-1, 28.01, 0.5)
mag_true = np.array([[np.sqrt(np.linalg.det(render_jacobian(np.array([cx, cy])).T @ render_jacobian(np.array([cx, cy]))))
                      for cx in centres] for cy in centres])
inside = (centres >= 4) & (centres <= 24)
print(f"sqrt(det G) over the training square [4, 24]^2: {mag_true[np.ix_(inside, inside)].min():.4f} to "
      f"{mag_true[np.ix_(inside, inside)].max():.4f} (pi/2 = {np.pi / 2:.4f}); at a corner of the image: {mag_true[0, 0]:.3f}")

# Two ways from blob a to blob b, delta pixels apart: slide the blob (on the manifold) or cross-fade (the pixel chord)
print("delta | slide length (on M) | sqrt(pi/2) delta | cross-fade length ||I_a - I_b||")
deltas = np.linspace(0.25, 20, 80)
slide, chord = [], []
for delta in deltas:
    track_c = np.column_stack([np.linspace(14 - delta / 2, 14 + delta / 2, 401), np.full(401, 14.0)])
    frames = flat(np.stack([blob(cx, cy) for cx, cy in track_c]))
    slide.append(np.linalg.norm(np.diff(frames, axis=0), axis=1).sum())
    chord.append(np.linalg.norm(frames[-1] - frames[0]))
for delta in (1, 4, 8, 16):
    k = np.argmin(np.abs(deltas - delta))
    print(f"{deltas[k]:5.1f} | {slide[k]:19.2f} | {np.sqrt(np.pi / 2) * deltas[k]:16.2f} | {chord[k]:.2f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
im = ax1.imshow(mag_true, origin="upper", extent=[centres[0] - 0.25, centres[-1] + 0.25, centres[-1] + 0.25, centres[0] - 0.25],
                cmap="viridis", vmin=0, vmax=1.7)
ax1.add_patch(plt.Rectangle((4, 4), 20, 20, fill=False, ec=TEAL, lw=2, ls="--"))
ax1.set_xlabel("blob centre x (pixels)"); ax1.set_ylabel("blob centre y (pixels)")
ax1.set_title(r"True magnification $\sqrt{\det G}$: flat ($\pi/2$) inside the training square", fontsize=10)
plt.colorbar(im, ax=ax1, fraction=0.046)
ax2.plot(deltas, slide, color=TEAL, lw=2.5, label="slide the blob (stays on the manifold)")
ax2.plot(deltas, np.sqrt(np.pi / 2) * deltas, "k--", lw=1, label=r"$\sqrt{\pi/2}\,\delta$")
ax2.plot(deltas, chord, color=CORAL, lw=2.5, label=r"cross-fade (straight line in pixels)")
ax2.axhline(np.sqrt(2 * np.pi * 2.0**2), color=CORAL, ls=":", lw=1, label=r"$\sqrt{2\pi s^2}$")
ax2.set_xlabel(r"distance between blob centres $\delta$ (pixels)"); ax2.set_ylabel("length in pixel space")
ax2.set_title("The ghost route is always shorter", fontsize=10); ax2.legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% The decoder's ruler
X_blob, C_blob = blob_world(5000, np.random.default_rng(SEED))  # Part 1's and Part 2's Blob World, same seed
ae_blob, Z_blob, mse_blob = train_ae(flat(X_blob), d=2)          # Part 1's AE(d = 2), same seed
g_blob = ae_blob.dec
print(f"AE(d=2) on Blob World: recon MSE {mse_blob:.5f} (Parts 1 and 2: 0.00039)")

# The learned ruler on a grid over the codes
lo, hi = Z_blob.min(0), Z_blob.max(0)
pad = 0.08 * (hi - lo)
g1, g2 = np.meshgrid(np.linspace(lo[0] - pad[0], hi[0] + pad[0], 90), np.linspace(lo[1] - pad[1], hi[1] + pad[1], 90))
grid = np.column_stack([g1.ravel(), g2.ravel()])
mag = np.sqrt(np.linalg.det(pullback_metric(g_blob, grid))).reshape(g1.shape)
code_index = NearestNeighbors(n_neighbors=1).fit(Z_blob)
spacing = np.median(NearestNeighbors(n_neighbors=2).fit(Z_blob).kneighbors(Z_blob)[0][:, 1])
on_data = (code_index.kneighbors(grid)[0][:, 0] < 6 * spacing).reshape(g1.shape)
print(f"learned sqrt(det G) over the codes: 5th-95th percentile {np.percentile(mag[on_data], 5):.3f} to "
      f"{np.percentile(mag[on_data], 95):.3f} (ratio {np.percentile(mag[on_data], 95) / np.percentile(mag[on_data], 5):.1f}x)")

# Chart, not manifold: predict G from where the decoded blob sits, h(z), using the true metric (pi/2) I
xs_t, ys_t = torch.from_numpy(xs.ravel().astype(np.float32)), torch.from_numpy(ys.ravel().astype(np.float32))
def blob_centre(z: torch.Tensor) -> torch.Tensor:
    """h(z): blob_position of the decoded image, differentiable. (n, 2) codes -> (n, 2) pixel coordinates."""
    w = F.relu(g_blob(z) - 0.1)
    return torch.stack([(w * xs_t).sum(1), (w * ys_t).sum(1)], 1) / w.sum(1, keepdim=True)

interior = np.flatnonzero(np.all((C_blob > 6) & (C_blob < 22), axis=1))[:1000]  # away from the clipped borders
G_learned = pullback_metric(g_blob, Z_blob[interior])
J_h = jacobian(blob_centre, Z_blob[interior])
G_pred = (np.pi / 2) * np.einsum("nci,ncj->nij", J_h, J_h)
rel_err = np.linalg.norm(G_learned - G_pred, axis=(1, 2)) / np.linalg.norm(G_learned, axis=(1, 2))
sd_learned, sd_pred = np.sqrt(np.linalg.det(G_learned)), np.sqrt(np.linalg.det(G_pred))
print(f"G_learned vs (pi/2) J_h^T J_h on {len(interior)} interior codes: median relative error {np.median(rel_err):.1%}, "
      f"90th percentile {np.percentile(rel_err, 90):.1%}")
print(f"  sqrt(det G): learned / predicted = {np.median(sd_learned / sd_pred):.3f} (median; 5th-95th percentile "
      f"{np.percentile(sd_learned / sd_pred, 5):.3f}-{np.percentile(sd_learned / sd_pred, 95):.3f}) | "
      f"correlation of the logs {np.corrcoef(np.log(sd_learned), np.log(sd_pred))[0, 1]:.3f}")

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 5))
extent = [g1.min(), g1.max(), g2.min(), g2.max()]
im = ax1.imshow(np.where(on_data, mag, np.nan), origin="lower", extent=extent, cmap="viridis", norm=LogNorm(), aspect="auto")
ax1.scatter(*Z_blob[::10].T, s=1, color="white", alpha=0.5)
plt.colorbar(im, ax=ax1, fraction=0.046, label=r"$\sqrt{\det G(z)}$")
ax1.set_title("Magnification: how fast the image changes", fontsize=10); ax1.set_xlabel("$z_1$"); ax1.set_ylabel("$z_2$")
ax2.scatter(*Z_blob.T, s=1, color=TEAL, alpha=0.15)
cg1, cg2 = np.meshgrid(np.linspace(lo[0], hi[0], 13), np.linspace(lo[1], hi[1], 13))
cgrid = np.column_stack([cg1.ravel(), cg2.ravel()])
cgrid = cgrid[code_index.kneighbors(cgrid)[0][:, 0] < spacing * 2]
G_c = pullback_metric(g_blob, cgrid)
r_t = 0.35 * (hi - lo).min() / 13 * np.median(np.sqrt(np.linalg.eigvalsh(G_c)[:, 0]))  # ellipse size: one image change r
for c_, G_ in zip(cgrid, G_c):
    tissot(ax2, c_, G_, r_t, fc="none", ec="k", lw=1)
ax2.set_xlim(extent[:2]); ax2.set_ylim(extent[2:]); ax2.set_aspect("auto")
ax2.set_title("Tissot ellipses: latent steps that change the image equally", fontsize=10); ax2.set_xlabel("$z_1$")
ax3.loglog(sd_pred, sd_learned, ".", color=TEAL, ms=3, alpha=0.6)
lim = [min(sd_pred.min(), sd_learned.min()) * 0.8, max(sd_pred.max(), sd_learned.max()) * 1.2]
ax3.plot(lim, lim, "k--", lw=1, label="learned = predicted")
ax3.set_xlabel(r"predicted from the blob's motion: $\sqrt{\det(\frac{\pi}{2} J_h^\top J_h)}$")
ax3.set_ylabel(r"learned $\sqrt{\det G}$"); ax3.legend(); ax3.set_title("Flat manifold, distorted chart", fontsize=10)
plt.tight_layout(); plt.show()

# %% Geodesics as rubber bands
pairs_blob = {"Part 2's pair": ((6.0, 6.0), (22.0, 22.0)),   # opposite corners, along the chart's diagonal
              "off-axis pair": ((5.0, 6.0), (23.0, 12.0))}   # no symmetry to keep the band straight
n = 64
runs = {}
for label, (a, b) in pairs_blob.items():
    with torch.no_grad():
        z_a, z_b = ae_blob.enc(torch.from_numpy(flat(np.stack([blob(*a), blob(*b)])))).numpy()
    paths = {"LERP": lerp(z_a, z_b, np.linspace(0, 1, n + 1))}
    paths["geodesic"], energy_log = geodesic(g_blob, z_a, z_b, n=n, iters=1500)
    delta = np.hypot(b[0] - a[0], b[1] - a[1])
    print(f"{label}: blob {a} -> {b}, delta = {delta:.1f} px | true slide length sqrt(pi/2) delta = {np.sqrt(np.pi / 2) * delta:.2f}"
          f" | energy {energy_log[0]:.0f} -> {energy_log[-1]:.0f}")
    tracks = {}
    for name, path in paths.items():
        with torch.no_grad():
            frames = g_blob(as_tensor(path)).numpy().reshape(-1, H, W)
        tracks[name] = blob_position(frames)
        L, E = path_length(g_blob, path), 0.5 * n * (decoded_steps(g_blob, path) ** 2).sum()
        u, rel = np.subtract(b, a) / delta, tracks[name] - np.array(a)
        stray = np.abs(u[0] * rel[:, 1] - u[1] * rel[:, 0]).max()   # distance from the straight segment's line
        print(f"  {name:8s}: data-space length {L:5.2f} | L^2/2E {L**2 / (2 * E):.3f} | blob {speed_report(tracks[name])}"
              f" | strays {stray:.2f} px off the straight line")
    runs[label] = (paths, tracks, energy_log, a, b)

fig, axes = plt.subplots(1, 4, figsize=(17, 4.3))
for label, ls in [("Part 2's pair", "-"), ("off-axis pair", ":")]:
    axes[0].semilogy(runs[label][2], color=GREEN, lw=2, ls=ls, label=label)
axes[0].set_xlabel("Adam iteration"); axes[0].set_ylabel("discrete energy"); axes[0].legend(fontsize=8)
axes[0].set_title("The band relaxes", fontsize=10)
axes[1].imshow(np.where(on_data, mag, np.nan), origin="lower", extent=extent, cmap="viridis", norm=LogNorm(), aspect="auto")
for label, (paths, tracks, _, a, b) in runs.items():
    for name, colour in [("LERP", ORANGE), ("geodesic", GREEN)]:
        axes[1].plot(*paths[name].T, color=colour, lw=2.5, label=name if label == "off-axis pair" else None)
        axes[2].plot(*tracks[name].T, "o-", color=colour, ms=2.5, lw=1, label=name if label == "off-axis pair" else None)
    axes[2].plot(*np.array([a, b]).T, "k--", lw=0.8)
axes[1].legend(fontsize=8); axes[1].set_xlabel("$z_1$"); axes[1].set_title("In the latent: the band bends off-axis", fontsize=10)
axes[2].set_xlim(0, 27); axes[2].set_ylim(27, 0); axes[2].set_aspect("equal"); axes[2].legend(fontsize=8)
axes[2].set_xlabel("x (pixels)"); axes[2].set_ylabel("y (pixels)"); axes[2].set_title("In the image: the blob goes straight", fontsize=10)
paths, tracks, _, a, b = runs["Part 2's pair"]
for name, colour in [("LERP", ORANGE), ("geodesic", GREEN)]:
    axes[3].plot(np.linspace(0, 1, n), np.linalg.norm(np.diff(tracks[name], axis=0), axis=1), color=colour, lw=2.5, label=name)
axes[3].axhline(np.hypot(b[0] - a[0], b[1] - a[1]) / n, color="k", ls="--", lw=1, label="constant speed")
axes[3].set_xlabel("t"); axes[3].set_ylabel("pixels moved per step"); axes[3].legend(fontsize=8)
axes[3].set_title("Part 2's pair: same route, even pace", fontsize=10)
plt.tight_layout(); plt.show()

# %% Part 3's cliffhanger, solved
vae_blob, _ = train_vae(flat(X_blob), d=16)        # Part 3's Blob World VAE(d = 16): same class, seed and epochs
g_vae16 = vae_blob.decode
with torch.no_grad():
    mu_b = vae_blob.encode(torch.from_numpy(flat(X_blob)))[0].numpy()
active_b = active_units(mu_b)
za, zb = np.random.default_rng(4).standard_normal((2, 300, 16))   # Part 3's prior pairs; its path ran za[0] -> zb[0]
t41 = np.linspace(0, 1, 41)
part3 = {"SLERP": slerp(za[0], zb[0], t41)}
# The 12 switched-off dimensions cost nothing in G; a tiny ridge keeps the band from wandering along them
part3["geodesic"], _ = geodesic(g_vae16, za[0], zb[0], n=40, iters=2000, ridge=1e-3)
with torch.no_grad():
    frames3 = {k: g_vae16(as_tensor(v)).numpy().reshape(-1, H, W) for k, v in part3.items()}
print(f"Part 3's VAE(d = 16): {active_b.sum()} active units (Part 3: 4)")
print(f"Part 3's SLERP, Part 3's estimator: blob {speed_report(centre_of_mass(frames3['SLERP']))}  (Part 3: 0.08-0.61, 0.40)")
track3 = blob_position(frames3["SLERP"])
print(f"  what it was walking between: start peak {frames3['SLERP'][0].max():.2f}, d^2 to M {dist2_to_manifold(frames3['SLERP'][:1])[0]:.2f}"
      f" (the pixel ghost: 6.28) | end peak {frames3['SLERP'][-1].max():.2f} | blob x goes {track3[0, 0]:.1f} -> "
      f"{track3[:, 0].max():.1f} -> {track3[-1, 0]:.1f} (overshoot)")
for name, fr in frames3.items():
    print(f"  {name:8s} in Part 3's VAE: data-space length {path_length(g_vae16, part3[name]):.2f} | faintest frame peak "
          f"{fr.max((1, 2)).min():.2f} | blob {speed_report(blob_position(fr))}")

# The same two blob positions, drawn by a decoder that renders sharp blobs: Part 1's AE from cell 3
pa, pb = track3[0], track3[-1]
with torch.no_grad():
    z_a, z_b = ae_blob.enc(torch.from_numpy(flat(np.stack([blob(*pa), blob(*pb)])))).numpy()
sharp = {"LERP": lerp(z_a, z_b, t41)}
sharp["geodesic"], _ = geodesic(g_blob, z_a, z_b, n=40, iters=1500)
with torch.no_grad():
    frames_s = {k: g_blob(as_tensor(v)).numpy().reshape(-1, H, W) for k, v in sharp.items()}
gap = np.linalg.norm(pb - pa)
for name, fr in frames_s.items():
    tr = blob_position(fr)
    print(f"  {name:8s} in Part 1's AE: data-space length {path_length(g_blob, sharp[name]):5.2f} (sqrt(pi/2) x {gap:.1f} px = "
          f"{np.sqrt(np.pi / 2) * gap:.2f}) | faintest frame peak {fr.max((1, 2)).min():.2f} | blob {speed_report(tr)}")

fig = plt.figure(figsize=(16, 7.6))
gs = fig.add_gridspec(4, 9, height_ratios=[3.2, 1, 1, 1], hspace=0.45)
axes = [fig.add_subplot(gs[0, 0:3]), fig.add_subplot(gs[0, 3:6]), fig.add_subplot(gs[0, 6:9])]
rows = [("Part 3's VAE, SLERP", frames3["SLERP"], BLUE, "-"), ("Part 3's VAE, geodesic", frames3["geodesic"], GREEN, ":"),
        ("sharp AE, geodesic", frames_s["geodesic"], GREEN, "-")]
for name, fr, colour, ls in rows:
    tr = blob_position(fr)
    axes[0].plot(*tr.T, color=colour, ls=ls, lw=2, marker="o", ms=2.5, label=name)
    axes[1].plot(t41, fr.max((1, 2)), color=colour, ls=ls, lw=2.5, label=name)
    axes[2].plot(t41[1:] - 0.0125, np.linalg.norm(np.diff(tr, axis=0), axis=1), color=colour, ls=ls, lw=2.5, label=name)
axes[0].set_xlim(0, 27); axes[0].set_ylim(27, 0); axes[0].set_aspect("equal"); axes[0].legend(fontsize=8)
axes[0].set_xlabel("x (pixels)"); axes[0].set_ylabel("y (pixels)"); axes[0].set_title("Where the blob goes", fontsize=10)
axes[1].axhline(1, color=TEAL, ls="--", lw=1, label="every real blob")
axes[1].set_ylim(0, 1.1); axes[1].set_xlabel("t"); axes[1].set_ylabel("peak intensity of the frame"); axes[1].legend(fontsize=8)
axes[1].set_title("Part 3's decoder draws faint blobs; its geodesic fades further", fontsize=10)
axes[2].set_xlabel("t"); axes[2].set_ylabel("pixels moved per step"); axes[2].legend(fontsize=8)
axes[2].set_title("Only a sharp decoder's geodesic moves evenly", fontsize=10)
for row, (name, fr, colour, _) in enumerate(rows, start=1):
    for j, k in enumerate(np.linspace(0, 40, 9).astype(int)):
        ax = fig.add_subplot(gs[row, j]); ax.imshow(fr[k], cmap="gray", vmin=0, vmax=1)
        ax.set_xticks([]); ax.set_yticks([])
        if j == 0:
            ax.set_ylabel(name.replace(", ", "\n"), color=colour, fontsize=8)
plt.show()

# %% Holes become mountains
X_holey, C_holey = holey_blob_world(5000, np.random.default_rng(SEED))  # Part 2's Holey Blob World, same seed
ae_holey, Z_holey, mse_holey = train_ae(flat(X_holey), d=2)
g_holey = ae_holey.dec
a, b = (6.0, 14.0), (22.0, 14.0)  # Part 2's walk: opposite sides of the hole
with torch.no_grad():
    z_a, z_b = ae_holey.enc(torch.from_numpy(flat(np.stack([blob(*a), blob(*b)])))).numpy()
print(f"AE(d=2) on Holey Blob World: recon MSE {mse_holey:.5f} (Part 2: 0.00053)")

# Decoder uncertainty (Arvanitidis et al. 2018): a precision that is high near the codes and falls to zeta far away.
# beta(z) = W v(z) + zeta with RBF features v_k(z) = exp(-lambda ||z - c_k||^2); sigma(z) = beta(z)^(-1/2)
from sklearn.cluster import KMeans
km = KMeans(256, n_init=4, random_state=SEED).fit(Z_holey)
rbf_c = torch.from_numpy(km.cluster_centers_.astype(np.float32))
h_k = np.array([np.linalg.norm(Z_holey[km.labels_ == k] - km.cluster_centers_[k], axis=1).mean() for k in range(256)])
lam = torch.from_numpy((0.5 / h_k**2).astype(np.float32))   # each bump as wide as its cluster
zeta = 1.0                                                   # far from every code, sigma -> 1 per pixel: "no idea"
rbf = lambda z: torch.exp(-lam * torch.cdist(z, rbf_c) ** 2)
log_W = torch.full((256, H * W), 5.0, requires_grad=True)
sigma_net = lambda z: (rbf(z) @ log_W.exp() + zeta) ** -0.5
Zt, Xt_h = torch.from_numpy(Z_holey), torch.from_numpy(flat(X_holey))
with torch.no_grad():
    resid2 = (g_holey(Zt) - Xt_h) ** 2                  # the decoder mean is frozen; only the variance is fitted
fit = torch.from_numpy(np.random.default_rng(SEED).choice(len(Zt), 2000, replace=False))  # 2,000 codes are plenty
opt = torch.optim.Adam([log_W], lr=0.05)
for _ in range(300):                                   # Gaussian negative log-likelihood of the residuals
    prec = rbf(Zt[fit]) @ log_W.exp() + zeta
    nll = 0.5 * (prec * resid2[fit] - torch.log(prec)).sum(1).mean()
    opt.zero_grad(); nll.backward(); opt.step()
log_W.requires_grad_(False)
g_stoch = lambda z: torch.cat([g_holey(z), sigma_net(z)], 1)   # E[G] = J_mu^T J_mu + J_sigma^T J_sigma
with torch.no_grad():
    along = sigma_net(as_tensor(lerp(z_a, z_b, np.linspace(0, 1, 65)))).mean(1)
    print(f"fitted sigma: {sigma_net(Zt).mean():.4f} per pixel on the codes (residual RMS {resid2.mean().sqrt():.4f}) | "
          f"up to {along.max():.3f} where the straight line crosses the latent hole")

# The band starts from three places: straight across, and bowed over the top or bottom of the ring; keep the lowest energy
top, bottom = [Z_holey[np.argmin(np.linalg.norm(C_holey - np.array(c), axis=1))] for c in ((14, 6), (14, 22))]
n = 48
tt = np.linspace(0, 1, n + 1)[:, None]
bow = lambda mid: np.where(tt < 0.5, (1 - 2 * tt) * z_a + 2 * tt * mid, (2 - 2 * tt) * mid + (2 * tt - 1) * z_b)
inits = {"straight": lerp(z_a, z_b, tt[:, 0]), "over the top": bow(top), "under the bottom": bow(bottom)}
holey = {"LERP": inits["straight"]}
for label, g_ in [("geodesic, deterministic", g_holey), ("geodesic, with uncertainty", g_stoch)]:
    runs = {k: geodesic(g_, z_a, z_b, n=n, iters=700, init=v) for k, v in inits.items()}
    best = min(runs, key=lambda k: runs[k][1][-1])
    print(f"{label}: final energy " + ", ".join(f"{k} {runs[k][1][-1]:.1f}" for k in runs) + f" -> keep '{best}'")
    holey[label] = runs[best][0]

for name, path in holey.items():
    with torch.no_grad():
        fr = g_holey(as_tensor(path)).numpy().reshape(-1, H, W)
    peak = np.array([np.unravel_index(f.argmax(), f.shape)[::-1] for f in fr])
    spots = np.array([bright_spots(f) for f in fr])
    print(f"{name:27s}: length {path_length(g_holey, path):5.2f} | brightest pixel in the hole {(np.linalg.norm(peak - 14, axis=1) < 5).sum():2d}/{n + 1}"
          f" | frames with 2+ blobs {(spots >= 2).sum():2d}/{n + 1} | max d^2 to M {dist2_to_manifold(fr).max():.3f}")
around = 2 * np.sqrt(8**2 - 5**2) + 5 * (np.pi - 2 * np.arccos(5 / 8))  # tangent, arc of the r0 = 5 circle, tangent
print(f"for reference: shortest slide around the hole on M = sqrt(pi/2) x {around:.1f} px = {np.sqrt(np.pi / 2) * around:.2f} | "
      f"cross-fade {np.linalg.norm(blob(*a) - blob(*b)):.2f}")

fig = plt.figure(figsize=(15, 8.2))
gs = fig.add_gridspec(4, 9, height_ratios=[3.4, 1, 1, 1], hspace=0.4)
ax1, ax2 = fig.add_subplot(gs[0, 0:4]), fig.add_subplot(gs[0, 5:9])
lo_h, hi_h = Z_holey.min(0) - 0.1 * np.ptp(Z_holey, 0), Z_holey.max(0) + 0.1 * np.ptp(Z_holey, 0)
hg1, hg2 = np.meshgrid(np.linspace(lo_h[0], hi_h[0], 120), np.linspace(lo_h[1], hi_h[1], 120))
with torch.no_grad():
    sig_map = sigma_net(as_tensor(np.column_stack([hg1.ravel(), hg2.ravel()]))).mean(1).numpy().reshape(hg1.shape)
im = ax1.imshow(sig_map, origin="lower", extent=[lo_h[0], hi_h[0], lo_h[1], hi_h[1]], cmap=HOLE_CMAP, norm=LogNorm(), aspect="auto")
plt.colorbar(im, ax=ax1, fraction=0.046, label=r"decoder uncertainty $\sigma(z)$")
ax1.scatter(*Z_holey[::4].T, s=1, color=TEAL, alpha=0.4)
styles = {"LERP": (ORANGE, "-"), "geodesic, deterministic": ("k", "--"), "geodesic, with uncertainty": (GREEN, "-")}
for name, path in holey.items():
    ax1.plot(*path.T, color=styles[name][0], ls=styles[name][1], lw=2.5, label=name)
ax1.legend(fontsize=8, loc="lower right"); ax1.set_xlabel("$z_1$"); ax1.set_ylabel("$z_2$")
ax1.set_title("The latent: codes (teal) and the uncertainty mountain", fontsize=10)
ax2.add_patch(Circle((14, 14), 5, color=CORAL, alpha=0.25))
ax2.scatter(*C_holey[::4].T, s=1, color=TEAL, alpha=0.4)
for row, (name, path) in enumerate(holey.items(), start=1):
    with torch.no_grad():
        fr = g_holey(as_tensor(path)).numpy().reshape(-1, H, W)
    peak = np.array([np.unravel_index(f.argmax(), f.shape)[::-1] for f in fr])
    ax2.plot(*peak.T, color=styles[name][0], ls=styles[name][1], lw=2, marker="o", ms=2.5, label=name)
    for j, k in enumerate(np.linspace(0, n, 9).astype(int)):
        ax = fig.add_subplot(gs[row, j]); ax.imshow(fr[k], cmap="gray", vmin=0, vmax=1)
        ax.set_xticks([]); ax.set_yticks([])
        if bright_spots(fr[k]) >= 2:
            for sp in ax.spines.values():
                sp.set_color(CORAL); sp.set_linewidth(3)
        if j == 0:
            ax.set_ylabel(name.replace("geodesic, ", ""), color=styles[name][0], fontsize=9)
ax2.set_xlim(0, 27); ax2.set_ylim(27, 0); ax2.set_aspect("equal"); ax2.legend(fontsize=8, loc="lower right")
ax2.set_title("The image: brightest pixel of each frame; the hole in coral", fontsize=10)
plt.show()

# %% MNIST: do geodesics matter on real data?
vae, _ = train_vae(X_mnist, beta=1.0, sample=True)   # Part 2's frozen VAE: d = 2, Bernoulli, beta = 1, seed 0, 60 epochs
g_mnist = vae.decode
with torch.no_grad():
    mu_m, logvar_m = vae.encode(Xt_mnist)
    recon = ((g_mnist(mu_m) - Xt_mnist) ** 2).mean().item()
kl_m = (0.5 * (mu_m**2 + logvar_m.exp() - logvar_m - 1).sum(1)).mean().item()
Z_vae = mu_m.numpy()
print(f"Part 2's VAE reproduced: recon MSE {recon:.4f} (0.0385) | centre spread {np.sqrt(Z_vae.var(0).sum()):.3f} (1.818) | "
      f"mean sigma {(0.5 * logvar_m).exp().mean():.4f} (0.0645) | mean KL {kl_m:.3f} (6.291)")

# ---- Part 2's hole map, copied verbatim (Part 2, cell 3) ----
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

def padded_box(Z: np.ndarray, pad: float = 0.1) -> np.ndarray:
    lo, hi = Z.min(0), Z.max(0)
    return np.stack([lo - pad * (hi - lo), hi + pad * (hi - lo)], axis=1)
# ----
box = padded_box(Z_vae)
near_vae, _ = hole_maps(lambda x: vae.encode(x)[0], g_mnist, Z_vae, box)
mg1, mg2 = np.meshgrid(np.linspace(*box[0], 100), np.linspace(*box[1], 100))
mag_m = np.sqrt(np.linalg.det(pullback_metric(g_mnist, np.column_stack([mg1.ravel(), mg2.ravel()])))).reshape(mg1.shape)
with torch.no_grad():
    mag_codes = np.sqrt(np.linalg.det(pullback_metric(g_mnist, Z_vae[::20])))
print(f"magnification on the codes: 5th-95th percentile {np.percentile(mag_codes, 5):.0f} to {np.percentile(mag_codes, 95):.0f}")

# 20 pairs of different digits: data-space length of the straight line vs the geodesic
rng = np.random.default_rng(8)
pairs = [(i, j) for i, j in rng.integers(0, len(X_mnist), (40, 2)) if y_mnist[i] != y_mnist[j]][:20]
results = []
for i, j in pairs:
    straight = lerp(Z_vae[i], Z_vae[j], np.linspace(0, 1, 33))
    geo, _ = geodesic(g_mnist, Z_vae[i], Z_vae[j], n=32, iters=1000)
    conf = [judge_samples(g_mnist(as_tensor(p)).detach().numpy()[1:-1])[0] for p in (straight, geo)]
    results.append((path_length(g_mnist, straight), path_length(g_mnist, geo), *conf, straight, geo))
ratio = np.array([r[0] / r[1] for r in results])
print(f"LERP length / geodesic length over {len(pairs)} pairs: median {np.median(ratio):.3f}, "
      f"range {ratio.min():.3f} to {ratio.max():.3f}; {(ratio > 1.1).sum()} pairs above 1.1")
print(f"judge confidence on the in-between frames: LERP {np.mean([r[2] for r in results]):.3f} | "
      f"geodesic {np.mean([r[3] for r in results]):.3f} (real digits {held_conf:.3f})")

k = int(ratio.argmax())
i, j = pairs[k]
fig = plt.figure(figsize=(15, 7.6))
gs = fig.add_gridspec(3, 3, height_ratios=[3.6, 1, 1], hspace=0.35, wspace=0.45, width_ratios=[1, 1, 0.8])
ax1, ax2, ax3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])
ext = [*box[0], *box[1]]
im = ax1.imshow(near_vae, origin="lower", extent=ext, cmap=HOLE_CMAP, aspect="auto")
plt.colorbar(im, ax=ax1, fraction=0.046, label="nearest-code distance")
ax1.set_title("Part 2's hole map", fontsize=10)
im = ax2.imshow(mag_m, origin="lower", extent=ext, cmap="viridis", norm=LogNorm(), aspect="auto")
plt.colorbar(im, ax=ax2, fraction=0.046, label=r"$\sqrt{\det G}$")
ax2.set_title("Part 4's magnification map, same model", fontsize=10)
for ax in (ax1, ax2):
    ax.plot(*results[k][4].T, color=ORANGE, lw=2); ax.plot(*results[k][5].T, color=GREEN, lw=2)
    ax.set_xlabel("$z_1$")
ax3.hist(ratio, bins=10, color=GREEN, alpha=0.8); ax3.axvline(1, color="k", ls="--", lw=1)
ax3.set_xlabel("LERP length / geodesic length"); ax3.set_ylabel("digit pairs")
ax3.set_title(f"{len(pairs)} pairs: how much a geodesic saves", fontsize=10)
for row, (name, idx, colour) in enumerate([("LERP", 4, ORANGE), ("geodesic", 5, GREEN)], start=1):
    ax = fig.add_subplot(gs[row, :])
    with torch.no_grad():
        frames = g_mnist(as_tensor(results[k][idx][np.linspace(0, 32, 11).astype(int)])).numpy().reshape(-1, H, W)
    ax.imshow(montage(frames, 1, 11), cmap="gray", vmin=0, vmax=1); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"{name}: digit {y_mnist[i]} -> {y_mnist[j]}, data-space length {results[k][idx - 4]:.1f}",
                 loc="left", fontsize=10, color=colour)
plt.show()

# %% Flow matching trains the straight line
import copy
from sklearn.datasets import make_moons
def moons(n: int, seed: int) -> torch.Tensor:
    """Two moons, centred and scaled to roughly unit spread: the 'data' x0."""
    X = make_moons(n, noise=0.05, random_state=seed)[0]
    return torch.from_numpy(((X - [0.5, 0.25]) * [1.15, 2.0]).astype(np.float32))

def velocity_net() -> nn.Module:
    return nn.Sequential(nn.Linear(3, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 2))

def train_flow(model: nn.Module, x0: torch.Tensor, eps: torch.Tensor | None, steps: int = 3000) -> nn.Module:
    """Rectified flow: x_t = (1 - t) x0 + t eps, regress v(x_t, t) onto eps - x0. eps=None draws fresh noise (no coupling)."""
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(steps):
        idx = torch.randint(0, len(x0), (1024,))
        e = torch.randn(1024, 2) if eps is None else eps[idx]
        t = torch.rand(1024, 1)
        xt = (1 - t) * x0[idx] + t * e
        loss = ((model(torch.cat([xt, t], 1)) - (e - x0[idx])) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return model

@torch.no_grad()
def sample(model: nn.Module, eps: torch.Tensor, n_steps: int) -> torch.Tensor:
    """Euler steps of dx/dt = v from t = 1 (noise) to t = 0 (data); returns the whole trajectory (n_steps + 1, n, 2)."""
    x, traj = eps.clone(), [eps.clone()]
    for k in range(n_steps, 0, -1):
        t = torch.full((len(x), 1), k / n_steps)
        x = x - model(torch.cat([x, t], 1)) / n_steps
        traj.append(x.clone())
    return torch.stack(traj)

def sliced_w2(a: torch.Tensor, b: torch.Tensor, n_proj: int = 128) -> float:
    """Sliced Wasserstein-2 distance between two equal-size 2-D point clouds."""
    dirs = torch.randn(n_proj, 2, generator=torch.Generator().manual_seed(0))
    dirs = dirs / dirs.norm(dim=1, keepdim=True)
    pa, pb = (a @ dirs.T).sort(0).values, (b @ dirs.T).sort(0).values
    return ((pa - pb) ** 2).mean().sqrt().item()

def straightness(traj: torch.Tensor) -> float:
    """Liu et al. (2022): mean squared gap between each step's velocity and the trajectory's end-to-end displacement."""
    n_steps = len(traj) - 1
    v = (traj[1:] - traj[:-1]) * n_steps
    return ((v - (traj[-1] - traj[0])[None]) ** 2).sum(-1).mean().item()

torch.manual_seed(SEED)
x0 = moons(20_000, seed=SEED)
flow1 = train_flow(velocity_net(), x0, eps=None)                       # 1-rectified flow: random (noise, data) pairs
eps_r = torch.randn(20_000, 2)
x0_r = sample(flow1, eps_r, 100)[-1]                                   # reflow: pair each noise with where the ODE sends it
flow2 = train_flow(copy.deepcopy(flow1), x0_r, eps=eps_r)              # 2-rectified flow, warm-started from the first

ref, eps_test = moons(5000, seed=1), torch.randn(5000, 2, generator=torch.Generator().manual_seed(2))
print("Euler steps | sliced W2 to real moons: 1-rectified, 2-rectified (reflow)")
step_grid = [1, 2, 4, 8, 16, 100]
sw = {name: [sliced_w2(sample(m, eps_test, k)[-1], ref) for k in step_grid] for name, m in [("1-RF", flow1), ("2-RF", flow2)]}
for k, s1, s2 in zip(step_grid, sw["1-RF"], sw["2-RF"]):
    print(f"{k:11d} | {s1:.3f}  {s2:.3f}")
target = 1.5 * sw["1-RF"][-1]
need = {name: next((k for k, v in zip(step_grid, s) if v <= target), None) for name, s in sw.items()}
print(f"Euler steps to get within 1.5x of the 100-step result ({target:.3f}): 1-rectified {need['1-RF']}, 2-rectified {need['2-RF']}")
print(f"straightness S (0 = perfectly straight): 1-rectified {straightness(sample(flow1, eps_test, 100)):.4f}, "
      f"2-rectified {straightness(sample(flow2, eps_test, 100)):.4f}")

# The guardrail: flow matching never trained on noise -> noise lines. Two seeds in SD's 16,384-d noise space still sag.
s0, s1 = np.random.default_rng(11).standard_normal((2, 4 * 64 * 64))
print(f"two noise seeds, d = 16,384: ||seed|| {np.linalg.norm(s0):.1f}, {np.linalg.norm(s1):.1f} | LERP midpoint "
      f"{np.linalg.norm(lerp(s0, s1, [0.5])[0]):.1f} | SLERP midpoint {np.linalg.norm(slerp(s0, s1, [0.5])[0]):.1f} (Part 3)")

fig, axes = plt.subplots(1, 4, figsize=(17, 4.3))
show = torch.arange(60)
pair_x0 = x0[torch.randperm(len(x0), generator=torch.Generator().manual_seed(3))[:60]]
for e, d_ in zip(eps_test[show], pair_x0):
    axes[0].plot([e[0], d_[0]], [e[1], d_[1]], color=SLATE, lw=0.7, alpha=0.7)
axes[0].set_title("Training: straight noise -> data lines cross", fontsize=10)
for ax, m, name in [(axes[1], flow1, "1-rectified: the paths it follows curve"), (axes[2], flow2, "after one reflow: nearly straight")]:
    traj = sample(m, eps_test[show], 100)
    for p in range(len(show)):
        ax.plot(traj[:, p, 0], traj[:, p, 1], color=GREEN, lw=0.8, alpha=0.8)
    ax.set_title(name, fontsize=10)
for ax in axes[:3]:
    ax.scatter(*ref[:1500].T, s=1, color=TEAL, alpha=0.3); ax.scatter(*eps_test[show].T, s=6, color="k")
    ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_aspect("equal")
for name, colour in [("1-RF", SLATE), ("2-RF", GREEN)]:
    axes[3].semilogx(step_grid, sw[name], "o-", color=colour, lw=2.5, label={"1-RF": "1-rectified", "2-RF": "after reflow"}[name])
axes[3].set_xlabel("Euler steps"); axes[3].set_ylabel("sliced W2 to real moons"); axes[3].legend()
axes[3].set_title("Straighter paths need fewer steps", fontsize=10)
plt.tight_layout(); plt.show()
