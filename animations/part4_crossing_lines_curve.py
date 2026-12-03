"""Cell 8 in three beats: straight noise -> data training lines cross; at a crossing the two directions average into
one (v* = E[eps - x0 | x_t = x]) and the learned trajectories bend; reflow straightens them (16 Euler steps -> 1).
Data: animations/part4_crossing_lines_data.npz (part4_export_animation_data.py). Loop: starts and ends on the moons and noise dots alone."""
from pathlib import Path

import numpy as np
from manim import *

config.background_color = "#0f1117"
TEAL_S, CORAL_S, SLATE_S, GREEN_S = "#14b8a6", "#f97362", "#64748b", "#22c55e"

D = np.load(Path(__file__).parent / "part4_crossing_lines_data.npz")
SCALE, CENTRE = 1.42, np.array([0.0, -0.4, 0.0])


def to_scene(p: np.ndarray) -> np.ndarray:
    p = np.atleast_2d(p)
    return np.column_stack([CENTRE[0] + SCALE * p[:, 0], CENTRE[1] + SCALE * p[:, 1], np.zeros(len(p))])


def crossings(a: np.ndarray, b: np.ndarray) -> list[tuple[float, int, int, np.ndarray]]:
    """All interior intersections of the segments a_i -> b_i, with the angle between them."""
    found = []
    for i in range(len(a)):
        for j in range(i + 1, len(a)):
            d1, d2 = b[i] - a[i], b[j] - a[j]
            den = d1[0] * d2[1] - d1[1] * d2[0]
            if abs(den) < 1e-9:
                continue
            w = a[j] - a[i]
            t1, t2 = (w[0] * d2[1] - w[1] * d2[0]) / den, (w[0] * d1[1] - w[1] * d1[0]) / den
            if 0.15 < t1 < 0.85 and 0.15 < t2 < 0.85:
                ang = np.arccos(abs(d1 @ d2) / (np.linalg.norm(d1) * np.linalg.norm(d2)))
                found.append((ang, i, j, a[i] + t1 * d1))
    return sorted(found, key=lambda f: -f[0])


class CrossingLinesCurve(Scene):
    def construct(self):
        eps, part, tr1, tr2 = D["eps"], D["partners"], D["traj1"], D["traj2"]
        s = ValueTracker(0.0)

        moons = VGroup(*[Dot(p, radius=0.02, color=TEAL_S, fill_opacity=0.45) for p in to_scene(D["moons"])])
        noise = VGroup(*[Dot(p, radius=0.07, color=WHITE) for p in to_scene(eps)])
        lines = VGroup(*[Line(to_scene(e)[0], to_scene(x)[0], color=GREY_B, stroke_width=2) for e, x in zip(eps, part)])

        picks, used = [], set()
        for ang, i, j, pt in crossings(eps, part):
            if i not in used and j not in used and np.all(np.abs(pt) < 2.6):
                picks.append((i, j, pt)); used |= {i, j}
            if len(picks) == 2:
                break
        rings, pairs, means = VGroup(), VGroup(), VGroup()
        for i, j, pt in picks:
            c = to_scene(pt)[0]
            rings.add(Circle(radius=0.28, color=CORAL_S, stroke_width=3).move_to(c))
            dirs = [(part[k] - eps[k]) / np.linalg.norm(part[k] - eps[k]) for k in (i, j)]
            pairs.add(VGroup(*[Arrow(c, c + 0.85 * np.append(dv, 0), buff=0, color=GREY_A, stroke_width=4,
                                     max_tip_length_to_length_ratio=0.3) for dv in dirs]))
            m = (dirs[0] + dirs[1]) / 2
            means.add(Arrow(c, c + 0.85 * np.append(m, 0), buff=0, color=GREEN_S, stroke_width=6,
                            max_tip_length_to_length_ratio=0.3))

        def trajectories() -> VGroup:
            v = s.get_value()
            g = VGroup()
            for k in range(tr1.shape[1]):
                pts = to_scene((1 - v) * tr1[:, k] + v * tr2[:, k])
                g.add(VMobject(stroke_color=GREEN_S, stroke_width=3).set_points_smoothly(list(pts)))
            return g

        eq1 = Text("training: straight lines from noise to data", font_size=28).to_edge(UP, buff=0.3)
        eq2 = MathTex(r"v^*(x,t) = \mathbb{E}[\epsilon - x_0 \,\vert\, x_t = x]", font_size=40).to_edge(UP, buff=0.3)
        eq3 = MathTex(r"\text{reflow: retrain on } (\mathrm{ODE}(\epsilon), \epsilon)", font_size=40).to_edge(UP, buff=0.3)
        steps_lab = Text("Euler steps needed:", font_size=26).to_corner(DR, buff=0.45).shift(LEFT * 0.6)
        steps_16 = Text("16", font_size=30, color=CORAL_S).next_to(steps_lab, RIGHT, buff=0.18)
        steps_1 = Text("1", font_size=30, color=GREEN_S).next_to(steps_lab, RIGHT, buff=0.18)
        key = VGroup(Dot(color=WHITE, radius=0.07), Text("noise", font_size=22),
                     Dot(color=TEAL_S, radius=0.07), Text("data", font_size=22)).arrange(RIGHT, buff=0.15)
        key.to_corner(DL, buff=0.45)
        traj = always_redraw(trajectories)

        self.add(moons, noise, key)                                   # frame 0: moons and noise only
        self.wait(0.4)
        self.play(FadeIn(eq1), LaggedStart(*[Create(l) for l in lines], lag_ratio=0.08), run_time=2.2)
        self.play(Create(rings), FadeIn(pairs), run_time=0.8)
        self.wait(0.4)
        self.play(FadeOut(eq1), FadeIn(eq2), ReplacementTransform(pairs, means), run_time=1.0)
        self.play(lines.animate.set_stroke(opacity=0.25), Create(traj), FadeIn(steps_lab), FadeIn(steps_16), run_time=2.0)
        self.wait(0.6)
        self.play(FadeOut(eq2), FadeIn(eq3), FadeOut(rings), FadeOut(means), run_time=0.8)
        self.play(s.animate.set_value(1.0), FadeOut(steps_16, run_time=0.6), run_time=2.4, rate_func=smooth)
        self.play(FadeIn(steps_1), run_time=0.4)
        self.wait(1.0)
        self.play(FadeOut(VGroup(lines, eq3, steps_lab, steps_1)), FadeOut(traj), run_time=1.0)
        self.wait(0.3)
