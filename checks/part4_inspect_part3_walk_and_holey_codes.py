"""Side experiments for Part 4 (not in the post): Part 3's d=16 walk, and how far the walk across Holey Blob World is from the training codes."""
import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")

src = (Path(__file__).resolve().parents[1] / "part4_straight_lines_are_a_choice.py").read_text(encoding="utf-8")
cells = re.split(r"^# %%.*$", src, flags=re.M)[1:]
ns: dict = {}
exec("\n".join(l for l in cells[0].splitlines() if not l.lstrip().startswith("%pip")), ns)
exec("""
X_blob, C_blob = blob_world(5000, np.random.default_rng(SEED))
# ---- Part 3's d=16 path
vae_blob, _ = train_vae(flat(X_blob), d=16)
g16 = vae_blob.decode
rng = np.random.default_rng(4); za, zb = rng.standard_normal((2, 300, 16))
t41 = np.linspace(0, 1, 41)
with torch.no_grad():
    fr = g16(as_tensor(slerp(za[0], zb[0], t41))).numpy().reshape(-1, H, W)
    mu16 = vae_blob.encode(torch.from_numpy(flat(X_blob)))[0].numpy()
print('SLERP frames peak:', fr.max((1, 2))[::5].round(2), 'd2', dist2_to_manifold(fr)[::5].round(2))
print('pos', blob_position(fr)[::5].round(1).tolist())
# all 300 prior pairs: endpoint peak and d2
with torch.no_grad():
    fz = g16(as_tensor(za)).numpy().reshape(-1, H, W)
print('300 prior endpoints: peak median', np.median(fz.max((1, 2))).round(3), 'd2 median', np.median(dist2_to_manifold(fz)).round(3),
      'd2 of za[0], zb[0]:', dist2_to_manifold(g16(as_tensor(np.stack([za[0], zb[0]]))).detach().numpy().reshape(-1, H, W)).round(3))
# encoded real blobs at the decoded endpoints' positions
pa, pb = blob_position(fr[[0, -1]])
print('endpoint positions', pa.round(2), pb.round(2))
with torch.no_grad():
    ea, eb = vae_blob.encode(torch.from_numpy(flat(np.stack([blob(*pa), blob(*pb)]))))[0].numpy()
for name, (z0, z1) in {'prior': (za[0], zb[0]), 'encoded': (ea, eb)}.items():
    for pn, p in [('LERP', lerp(z0, z1, t41)), ('SLERP', slerp(z0, z1, t41)), ('geo', geodesic(g16, z0, z1, n=40, iters=2000, ridge=1e-3)[0])]:
        with torch.no_grad():
            f = g16(as_tensor(p)).numpy().reshape(-1, H, W)
        tr = blob_position(f); s = np.linalg.norm(np.diff(tr, axis=0), axis=1)
        print(name, pn, f'L {path_length(g16, p):.2f} spd {s.std()/s.mean():.2f} steps {s.min():.2f}-{s.max():.2f} maxd2 {dist2_to_manifold(f).max():.2f} minpeak {f.max((1,2)).min():.2f}')

# ---- Holey: latent hole geometry and RBF variance
X_holey, C_holey = holey_blob_world(5000, np.random.default_rng(SEED))
ae_holey, Z_holey, _ = train_ae(flat(X_holey), d=2)
g_holey = ae_holey.dec
with torch.no_grad():
    z_a, z_b = ae_holey.enc(torch.from_numpy(flat(np.stack([blob(6, 14), blob(22, 14)])))).numpy()
nn_ = NearestNeighbors(n_neighbors=2).fit(Z_holey)
spacing = np.median(nn_.kneighbors(Z_holey)[0][:, 1])
line = lerp(z_a, z_b, np.linspace(0, 1, 65))
print('holey: code spacing', spacing.round(3), 'line nearest-code distance / spacing:', (nn_.kneighbors(line)[0][:, 0] / spacing)[::4].round(1))
print('code extent', np.ptp(Z_holey, 0).round(2))
""", ns)
