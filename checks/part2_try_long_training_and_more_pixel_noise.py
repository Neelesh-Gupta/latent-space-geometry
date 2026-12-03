"""Side experiments for Part 2 (not in the post): KL-only over long training, void-crossing base rate, wider sigma_x."""
import re
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

src = (Path(__file__).resolve().parents[1] / "part2_ghosts_and_hybrids.py").read_text(encoding="utf-8")
cells = re.split(r"^# %%.*$", src, flags=re.M)[1:]
g: dict = {}
exec(cells[0].replace('%pip install', '# %pip install'), g)  # setup
exec(cells[2], g)  # MNIST AE + hole helpers (shows a figure into Agg, harmless)
np, torch, NN = g["np"], g["torch"], g["NearestNeighbors"]
X, y, Z_ae, ae = g["X_mnist"], g["y_mnist"], g["Z_ae"], g["ae_mnist"]
Xt = torch.from_numpy(X)

# 1) Void-crossing base rate for random different-class pairs in the AE latent
rng = np.random.default_rng(7)
scale = np.sqrt(((Z_ae - Z_ae.mean(0)) ** 2).sum(1).mean()); tau = g["hole_threshold"](Z_ae)
index = NN(n_neighbors=1).fit(Z_ae)
pairs = [p for p in rng.integers(0, len(X), (600, 2)) if y[p[0]] != y[p[1]]][:500]
tw = np.linspace(0, 1, 41)
gaps = []
for i, j in pairs:
    line = (1 - tw)[:, None] * Z_ae[i] + tw[:, None] * Z_ae[j]
    gaps.append(index.kneighbors(line)[0][:, 0].max() / scale / tau)
gaps = np.array(gaps)
print(f"[void] random cross-class pairs: max gap/tau median {np.median(gaps):.2f}; frac > 1: {(gaps > 1).mean():.0%}; frac > 3: {(gaps > 3).mean():.0%}; max {gaps.max():.1f}")

# 2) KL-only and VAE: spread over long training
for name, beta, sample in [("KL only", 1.0, False), ("VAE", 1.0, True)]:
    t0 = time.time()
    torch.manual_seed(0)
    m, opt = g["VAE"](2), None
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    out = []
    for ep in range(1, 201):
        for idx in torch.randperm(len(Xt)).split(128):
            loss = g["vae_loss"](m, Xt[idx], beta, sample)
            opt.zero_grad(); loss.backward(); opt.step()
        if ep in (20, 60, 100, 150, 200):
            with torch.no_grad():
                mu, lv = m.encode(Xt)
                zp = torch.randn(2000, 2, generator=torch.Generator().manual_seed(1))
                dec = m.decode(zp).numpy()
                d_img = NN(n_neighbors=1).fit(X).kneighbors(dec)[0][:, 0]
                cyc = (m.encode(m.decode(zp))[0] - zp).norm(dim=1).median().item()
            out.append(f"ep{ep}: spread {mu.var(0).sum().sqrt():.3f} mean|mu| {mu.norm(dim=1).mean():.3f} "
                       f"prior-decode dist-to-data median {np.median(d_img):.2f} cycle-err median {cyc:.3f}")
    print(f"[{name}] ({time.time() - t0:.0f}s)\n  " + "\n  ".join(out))

# reference: data-to-data NN distance in pixels
dd = NN(n_neighbors=2).fit(X).kneighbors(X[:2000])[0][:, 1]
print(f"[ref] real digit -> nearest other real digit: median {np.median(dd):.2f}")

# 3) wider sigma_x
for sx in (0.6, 1.0):
    m, _ = g["train_vae"](X, sigma_x=sx, epochs=40)
    with torch.no_grad():
        mu, lv = m.encode(Xt)
        kl = (0.5 * (mu**2 + lv.exp() - lv - 1).sum(1)).mean().item()
        mse = ((m.decode(mu) - Xt) ** 2).mean().item()
    print(f"[dial] sigma_x {sx}: KL {kl:.2f} nats, recon MSE {mse:.4f}, mean sigma {(0.5 * lv).exp().mean():.3f}, spread {mu.var(0).sum().sqrt():.3f}")
