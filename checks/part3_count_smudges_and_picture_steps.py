"""Check Part 3, cell 6: how many smudges its SLERP walk shows, and how unevenly the whole picture changes per step."""
import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.show = lambda *a, **k: plt.close("all")

src = (Path(__file__).resolve().parents[1] / "part3_high_dimensional_soap_bubble.py").read_text(encoding="utf-8")
cells = re.split(r"^# %%.*$", src, flags=re.M)[1:]
ns: dict = {}
exec("\n".join(l for l in cells[0].splitlines() if not l.lstrip().startswith("%pip")), ns)   # setup
exec(cells[5], ns)                                                                              # cell 6: Blob World VAE(d = 16)
exec('''
def peaks(img, level):
    """Local maxima above `level`, as (value, x, y), brightest first."""
    p = np.pad(img, 1, constant_values=-np.inf)
    nb = np.stack([p[1+dy:H+1+dy, 1+dx:W+1+dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx])
    yy, xx = np.where((img > nb.max(0)) & (img > level))
    return sorted([(round(float(img[y, x]), 2), int(x), int(y)) for y, x in zip(yy, xx)], reverse=True)

two = lambda f: len(peaks(f, 0.4 * f.max())) >= 2   # a second spot at least 40% as bright as the first

print("== the SLERP walk from cell 6 (za[0] -> zb[0], 41 frames)")
fr = decode_blob(slerp(za[0], zb[0], t41))
print("frames with 2+ spots:", sum(map(two, fr)), "of", len(fr), "| per frame:", "".join("2" if two(f) else "1" for f in fr))
for k in (0, 10, 20, 30, 40):
    print(f"frame {k:2d}: spots (value, x, y) {peaks(fr[k], 0.3 * fr[k].max())[:3]} | peak {fr[k].max():.2f} | d^2 {dist2_to_manifold(fr[k:k+1])[0]:.2f}")
px = np.linalg.norm(np.diff(fr.reshape(len(fr), -1), axis=0), axis=1)
print(f"whole-picture change per step (pixel distance): {px.min():.4f} to {px.max():.4f}, "
      f"largest / smallest {px.max() / px.min():.2f}, std/mean {px.std() / px.mean():.2f}")

print("== all 300 SLERP walks")
r = []
for i in range(len(za)):
    f = decode_blob(slerp(za[i], zb[i], t41)).reshape(len(t41), -1)
    s = np.linalg.norm(np.diff(f, axis=0), axis=1)
    r.append((s.max() / s.min(), s.std() / s.mean()))
r = np.array(r)
print(f"largest / smallest picture change: median {np.median(r[:, 0]):.2f} (5th-95th percentile {np.percentile(r[:, 0], 5):.2f}-{np.percentile(r[:, 0], 95):.2f})"
      f" | std/mean median {np.median(r[:, 1]):.2f}")

print("== the 600 random endpoints, and 600 real blobs for comparison")
e = decode_blob(np.concatenate([za, zb]))
print(f"random endpoints with 2+ spots: {sum(map(two, e))} of {len(e)} | median peak {np.median(e.max((1, 2))):.2f}")
real = decode_blob(mu_b[:600])
print(f"real blobs (encoded, then decoded) with 2+ spots: {sum(map(two, real))} of {len(real)} | median peak {np.median(real.max((1, 2))):.2f}")
''', ns)
