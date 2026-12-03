"""Hero GIF: a swiss roll flattened two ways. Left: PCA's best-fitting plane (layers collide).
Right: the true unrolling (t, h) (neighbours stay neighbours). Seamless loop: u goes 0 -> 1 -> 0."""
from manim import *
import numpy as np
from matplotlib import colormaps

config.background_color = "#0f1117"
TEAL_S, CORAL_S = "#14b8a6", "#f97362"

N = 850
rng = np.random.default_rng(0)
t = rng.uniform(1.5 * np.pi, 4.5 * np.pi, N)
h = rng.uniform(0, 30, N)
P = np.column_stack([t * np.cos(t), h, t * np.sin(t)])  # 3-D swiss roll (height along the 2nd axis)
P -= P.mean(axis=0)
COLORS = [ManimColor.from_rgb(colormaps["viridis"](v)[:3]) for v in (t - t.min()) / np.ptp(t)]


def fit_box(xy: np.ndarray, width: float, height: float, uniform: bool = True) -> np.ndarray:
    """Centre a 2-D point set and scale it to fit a width x height box (uniformly, or per axis)."""
    xy = xy - (xy.max(axis=0) + xy.min(axis=0)) / 2
    sx, sy = width / np.ptp(xy[:, 0]), height / np.ptp(xy[:, 1])
    return xy * (min(sx, sy) if uniform else np.array([sx, sy]))


# Start: look almost straight down the roll's axis so the spiral reads clearly; a small tilt
# lets the height show as thickness. Painter's order: draw far-from-viewer points first.
tilt = np.radians(18)
ROLL = fit_box(np.column_stack([P[:, 0] + P[:, 1] * np.sin(tilt) * 0.6, P[:, 2] * np.cos(tilt) + P[:, 1] * np.sin(tilt)]), 5.0, 4.4)

# Left target: top-2 PCA plane (computed, not hand-picked). Put the height-like PC on the vertical.
_, _, Vt = np.linalg.svd(P, full_matrices=False)
pcs = P @ Vt[:2].T
if abs(Vt[0, 1]) < abs(Vt[1, 1]):  # make sure the vertical screen axis is the PC aligned with height
    pcs = pcs[:, ::-1]
PCA_XY = fit_box(np.column_stack([pcs[:, 1], pcs[:, 0]]), 5.0, 4.4, uniform=False)
# Right target: the true flat sheet (t, h), stretched to the same box (any rescaling is still a chart).
FLAT_XY = fit_box(np.column_stack([t, h]), 5.0, 4.4, uniform=False)

LEFT_C, RIGHT_C = np.array([-3.55, -0.35, 0]), np.array([3.55, -0.35, 0])


class SwissRollUnfold(Scene):
    def construct(self):
        u = ValueTracker(0.0)

        def make_cloud(target: np.ndarray, centre: np.ndarray) -> VGroup:
            dots = VGroup(*[Dot(radius=0.032, color=c) for c in COLORS])

            def place(group: VGroup) -> None:
                a = u.get_value()
                xy = (1 - a) * ROLL + a * target
                for dot, (x, y) in zip(group, xy):
                    dot.move_to(centre + np.array([x, y, 0]))

            place(dots)
            dots.add_updater(place)
            return dots

        left = make_cloud(PCA_XY, LEFT_C)
        right = make_cloud(FLAT_XY, RIGHT_C)
        divider = Line(UP * 3.6, DOWN * 3.6, color=GREY_D, stroke_width=2)
        t_left = Text("PCA: a flat chart", font_size=30).move_to(LEFT_C[0] * RIGHT + UP * 3.35)
        t_right = Text("Autoencoder: a bent chart", font_size=30).move_to(RIGHT_C[0] * RIGHT + UP * 3.35)
        c_left = Text("layers collide", font_size=28, color=CORAL_S).move_to(LEFT_C[0] * RIGHT + DOWN * 3.3)
        c_right = Text("neighbours stay neighbours", font_size=28, color=TEAL_S).move_to(RIGHT_C[0] * RIGHT + DOWN * 3.3)

        self.add(divider, t_left, t_right, left, right)  # frame 0 already shows the layout
        self.wait(1.0)
        self.play(u.animate.set_value(1), run_time=3, rate_func=smooth)
        self.play(FadeIn(c_left), FadeIn(c_right), run_time=0.5)
        self.wait(1.5)
        self.play(FadeOut(c_left), FadeOut(c_right), run_time=0.5)
        self.play(u.animate.set_value(0), run_time=2.5, rate_func=smooth)
        self.wait(0.5)
