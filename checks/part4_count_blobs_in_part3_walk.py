"""Check two things in Part 4: how many blobs each frame of Part 3 walk shows, and where the off-axis rubber band goes."""
import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
cells = re.split(r"^# %%.*$", (Path(__file__).resolve().parents[1] / "part4_straight_lines_are_a_choice.py").read_text(encoding="utf-8"), flags=re.M)[1:]
import matplotlib.pyplot as plt
plt.show = lambda *a, **k: plt.close("all")
ns = {}
for k in (1, 3, 4, 5):
    exec("\n".join(l for l in cells[k - 1].splitlines() if not l.lstrip().startswith("%pip")), ns)
exec('''

def peaks(img, level):
    p = np.pad(img, 1, constant_values=-np.inf)
    nb = np.stack([p[1+dy:H+1+dy, 1+dx:W+1+dx] for dy in (-1,0,1) for dx in (-1,0,1) if dy or dx])
    yy, xx = np.where((img > nb.max(0)) & (img > level))
    return sorted([(round(float(img[y, x]), 2), int(x), int(y)) for y, x in zip(yy, xx)], reverse=True)
for name in ("SLERP", "geodesic"):
    fr = frames3[name]
    for k in (0, 10, 20, 30, 40):
        print(name, "frame", k, "peaks (value, x, y):", peaks(fr[k], 0.3 * fr[k].max())[:4])
    print(name, "frames with 2+ peaks above 40% of the frame's own peak:", sum(len(peaks(f, 0.4 * f.max())) >= 2 for f in fr), "of", len(fr))
print("sharp AE geodesic frames with 2+ peaks:", sum(len(peaks(f, 0.4 * f.max())) >= 2 for f in frames_s["geodesic"]), "of", len(frames_s["geodesic"]))
g = runs["off-axis pair"][0]["geodesic"]
print("off-axis band, latent points:", [tuple(np.round(g[i], 1)) for i in range(0, 65, 8)])
print("max sqrt(det G) along LERP / geodesic:", [round(float(np.sqrt(np.linalg.det(pullback_metric(g_blob, runs["off-axis pair"][0][n]))).max()), 2) for n in ("LERP", "geodesic")])
''', ns)
