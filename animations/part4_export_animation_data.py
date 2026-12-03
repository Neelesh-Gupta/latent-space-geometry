"""Export the data the three Manim scenes draw, straight from part4_straight_lines_are_a_choice.py (cells 1, 3, 4, 8).

Run from the repo root: python animations/part4_export_animation_data.py  ->  animations/part4_*_data.npz
The scenes only load these files, so they render on their own.
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = (Path(__file__).resolve().parents[1] / "part4_straight_lines_are_a_choice.py").read_text(encoding="utf-8")
cells = re.split(r"^# %%.*$", src, flags=re.M)[1:]
plt.show = lambda *a, **k: plt.close("all")
import sys
ONLY = sys.argv[1] if len(sys.argv) > 1 else "all"     # "crossing" re-exports only cell 8's data
ns: dict = {"ONLY": ONLY}
for k in ((1, 8) if ONLY == "crossing" else (1, 3, 4, 8)):
    exec("\n".join(l for l in cells[k - 1].splitlines() if not l.lstrip().startswith("%pip")), ns)
    print(f"ran cell {k}", flush=True)

ns["Path"] = Path
ns["HERE"] = Path(__file__).resolve().parent
exec('''
out = Path(HERE)
# ---- rubber band: cell 4, off-axis pair, over cell 3's magnification map
if ONLY == "all":
    paths, tracks, energy_log, a, b = runs["off-axis pair"]
    coarse = (slice(None, None, 2), slice(None, None, 2))
    np.savez(out / "part4_rubber_band_data.npz", mag=np.where(on_data, mag, np.nan)[coarse], extent=np.array(extent),
             lerp=paths["LERP"], geo=paths["geodesic"], track_lerp=tracks["LERP"], track_geo=tracks["geodesic"],
             energy=np.array([energy_log[0], energy_log[-1]]), a=np.array(a), b=np.array(b),
             codes=Z_blob[::8])
    # ---- tissot: cell 3's code cloud and the metric at a 9 x 9 grid over it
    tg1, tg2 = np.meshgrid(np.linspace(lo[0], hi[0], 9), np.linspace(lo[1], hi[1], 9))
    tgrid = np.column_stack([tg1.ravel(), tg2.ravel()])
    tgrid = tgrid[code_index.kneighbors(tgrid)[0][:, 0] < 2 * spacing]
    np.savez(out / "part4_tissot_data.npz", codes=Z_blob[::4], grid=tgrid, G=pullback_metric(g_blob, tgrid), lo=lo, hi=hi)
# ---- crossing lines: cell 8, 12 noise points, random data partners, 1-RF and 2-RF trajectories
r_eps = eps_test.norm(dim=1)
ring = torch.nonzero((r_eps > 1.3) & (r_eps < 2.3)).squeeze(1)       # real noise samples, spread around the data
ang = torch.atan2(eps_test[ring, 1], eps_test[ring, 0])
order = ring[torch.argsort(ang)]
eps12 = eps_test[order[torch.linspace(0, len(order) - 1, 12).round().long()]]
partners = x0[torch.randperm(len(x0), generator=torch.Generator().manual_seed(5))[:12]]
np.savez(out / "part4_crossing_lines_data.npz", eps=eps12.numpy(), partners=partners.numpy(),
         traj1=sample(flow1, eps12, 60).numpy(), traj2=sample(flow2, eps12, 60).numpy(), moons=ref[:700].numpy())
print("saved", sorted(p.name for p in out.iterdir()))
''', ns)
