"""Side experiments for Part 4 (not in the post): three settings of the decoder uncertainty on Holey Blob World."""
import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")

src = (Path(__file__).resolve().parents[1] / "part4_straight_lines_are_a_choice.py").read_text(encoding="utf-8")
cells = re.split(r"^# %%.*$", src, flags=re.M)[1:]
ns: dict = {}
exec("\n".join(l for l in cells[0].splitlines() if not l.lstrip().startswith("%pip")), ns)
exec("""
from sklearn.cluster import KMeans
X_holey, C_holey = holey_blob_world(5000, np.random.default_rng(SEED))
ae_holey, Z_holey, _ = train_ae(flat(X_holey), d=2)
g_holey = ae_holey.dec
with torch.no_grad():
    z_a, z_b = ae_holey.enc(torch.from_numpy(flat(np.stack([blob(6, 14), blob(22, 14)])))).numpy()
Zt, Xt_h = torch.from_numpy(Z_holey), torch.from_numpy(flat(X_holey))
with torch.no_grad():
    resid2 = (g_holey(Zt) - Xt_h) ** 2
line = as_tensor(lerp(z_a, z_b, np.linspace(0, 1, 65)))
for K, a_ in [(64, 1.0), (256, 1.0), (256, 1.5)]:
    km = KMeans(K, n_init=4, random_state=SEED).fit(Z_holey)
    c = torch.from_numpy(km.cluster_centers_.astype(np.float32))
    hk = np.array([np.linalg.norm(Z_holey[km.labels_ == k] - km.cluster_centers_[k], axis=1).mean() for k in range(K)])
    lam = torch.from_numpy((0.5 / (a_ * hk) ** 2).astype(np.float32))
    v = lambda z: torch.exp(-lam * torch.cdist(z, c) ** 2)
    logW = torch.full((K, H * W), 5.0, requires_grad=True)
    opt = torch.optim.Adam([logW], lr=0.05)
    for it in range(500):
        prec = v(Zt) @ logW.exp() + 1.0
        nll = 0.5 * (prec * resid2 - torch.log(prec)).sum(1).mean()
        opt.zero_grad(); nll.backward(); opt.step()
    with torch.no_grad():
        sig = lambda z: ((v(z) @ logW.exp() + 1.0) ** -0.5)
        print(K, a_, 'nll', round(nll.item(), 1), 'sigma on codes', sig(Zt).mean().item(), 'resid rms', resid2.mean().sqrt().item(),
              'sigma along line', sig(line).mean(1)[::4].numpy().round(3))
    logW.requires_grad_(False)
    g_st = lambda z: torch.cat([g_holey(z), sig(z)], 1)
    top, bottom = [Z_holey[np.argmin(np.linalg.norm(C_holey - np.array(cc), axis=1))] for cc in ((14, 6), (14, 22))]
    tt = np.linspace(0, 1, 65)[:, None]
    bow = lambda mid: np.where(tt < 0.5, (1 - 2 * tt) * z_a + 2 * tt * mid, (2 - 2 * tt) * mid + (2 * tt - 1) * z_b)
    for nm, init in [('straight', lerp(z_a, z_b, tt[:, 0])), ('top', bow(top)), ('bottom', bow(bottom))]:
        p, e = geodesic(g_st, z_a, z_b, n=64, iters=1500, init=init)
        with torch.no_grad():
            fr = g_holey(as_tensor(p)).numpy().reshape(-1, H, W)
        print('   ', nm, 'E', round(e[-1], 1), 'mu-length', round(path_length(g_holey, p), 2), 'ghost frames', sum(bright_spots(f) >= 2 for f in fr),
              'maxd2', dist2_to_manifold(fr).max().round(2))
""", ns)
