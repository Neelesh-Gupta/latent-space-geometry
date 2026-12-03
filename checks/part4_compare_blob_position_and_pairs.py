"""Side experiments for Part 4 (not in the post): blob-position estimator bias, and which Blob World pairs bend."""
import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")

src = (Path(__file__).resolve().parents[1] / "part4_straight_lines_are_a_choice.py").read_text(encoding="utf-8")
cells = re.split(r"^# %%.*$", src, flags=re.M)[1:]
ns: dict = {}
for k in (1,):
    exec("\n".join(l for l in cells[k - 1].splitlines() if not l.lstrip().startswith("%pip")), ns)
exec("""
X_blob, C_blob = blob_world(5000, np.random.default_rng(SEED))
ae_blob, Z_blob, mse_blob = train_ae(flat(X_blob), d=2)
g_blob = ae_blob.dec

def pos(frames, floor=0.1):
    w = np.clip(frames - floor, 0, None)
    return np.column_stack([(w * xs).sum((1, 2)), (w * ys).sum((1, 2))]) / w.sum((1, 2))[:, None]

with torch.no_grad():
    rec = g_blob(ae_blob.enc(torch.from_numpy(flat(np.stack([blob(6, 6), blob(22, 22), blob(14, 14), blob(5, 20)]))))).numpy().reshape(-1, H, W)
print('COM verbatim:', centre_of_mass(rec).round(2).tolist())
print('thresholded :', pos(rec).round(2).tolist())
print('background |x| mean', np.abs(rec - np.stack([blob(6, 6), blob(22, 22), blob(14, 14), blob(5, 20)])).mean())

for a, b in [((6, 6), (22, 22)), ((5, 10), (23, 18)), ((6, 20), (22, 9)), ((5, 14), (23, 14)), ((8, 5), (20, 23)), ((5, 6), (23, 12))]:
    with torch.no_grad():
        za, zb = ae_blob.enc(torch.from_numpy(flat(np.stack([blob(*a), blob(*b)])))).numpy()
    lp = lerp(za, zb, np.linspace(0, 1, 65))
    gp, _ = geodesic(g_blob, za, zb, n=64, iters=1500)
    dev = np.linalg.norm(gp - lp, axis=1).max() / np.linalg.norm(zb - za)
    with torch.no_grad():
        tl, tg = [pos(g_blob(as_tensor(p)).numpy().reshape(-1, H, W)) for p in (lp, gp)]
    dvec = np.subtract(b, a) / np.hypot(*np.subtract(b, a))
    stray = lambda tr: np.abs(np.cross(dvec, tr - np.array(a))).max()
    sp = lambda tr: (lambda s: s.std() / s.mean())(np.linalg.norm(np.diff(tr, axis=0), axis=1))
    print(a, b, f'latent bend {dev:.3f} | LERP stray {stray(tl):.2f} px, spd {sp(tl):.2f} | geo stray {stray(tg):.2f}, spd {sp(tg):.2f} | '
          f'L {path_length(g_blob, lp):.2f} vs {path_length(g_blob, gp):.2f} true {np.sqrt(np.pi/2)*np.hypot(*np.subtract(b, a)):.2f}')
""", ns)
