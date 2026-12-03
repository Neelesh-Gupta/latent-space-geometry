"""HERO: the distribution of ||z|| for z ~ N(0, I_d) as d sweeps 1 -> 512 -> 1 (log-spaced). The hump slides
to sqrt(d) while its spread stays near 0.71, leaving the region near the origin empty.
Seamless loop: the tracker u = ln d goes 0 -> ln 512 -> 0 with smooth easing."""
from manim import *
import numpy as np
from math import lgamma

config.background_color = "#0f1117"
TEAL_S, CORAL_S, SLATE_S = "#14b8a6", "#f97362", "#64748b"
R_MAX, Y_MAX = 26.0, 0.9


def chi_pdf(r: np.ndarray, d: float) -> np.ndarray:
    """Exact density of ||z||, z ~ N(0, I_d), for real d >= 1 (computed in log space)."""
    r = np.maximum(r, 1e-9)
    log_p = (d - 1) * np.log(r) - r**2 / 2 - (d / 2 - 1) * np.log(2) - lgamma(d / 2)
    return np.exp(log_p)


def chi_mean_std(d: float) -> tuple[float, float]:
    mean = np.sqrt(2) * np.exp(lgamma((d + 1) / 2) - lgamma(d / 2))
    return mean, np.sqrt(max(d - mean**2, 1e-9))


class SoapBubbleGrowth(Scene):
    def construct(self):
        u = ValueTracker(0.0)
        d_of = lambda: float(np.exp(u.get_value()))

        axes = Axes(x_range=[0, R_MAX, 2], y_range=[0, Y_MAX, 0.3], x_length=11.6, y_length=4.2,
                    axis_config={"color": SLATE_S, "stroke_width": 2, "include_tip": False},
                    x_axis_config={"numbers_to_include": list(range(0, 27, 4)), "font_size": 24},
                    y_axis_config={"numbers_to_include": [0, 0.3, 0.6, 0.9], "font_size": 24,
                                   "decimal_number_config": {"num_decimal_places": 1}}).shift(UP * 0.15)
        x_lab = Text("distance from the origin", font_size=22, color=SLATE_S)
        x_lab.next_to(axes.c2p(R_MAX, 0), DOWN, buff=1.45).align_to(axes.x_axis, RIGHT)
        y_lab = Text("density", font_size=22, color=SLATE_S).rotate(PI / 2).next_to(axes.y_axis, LEFT, buff=0.45)

        rs = np.linspace(1e-4, R_MAX, 1400)

        def curve() -> VGroup:
            d = d_of()
            ys = np.minimum(chi_pdf(rs, d), Y_MAX)
            pts = [axes.c2p(r, y) for r, y in zip(rs, ys)]
            line = VMobject(color=TEAL_S, stroke_width=4).set_points_as_corners(pts)
            fill = VMobject(stroke_width=0).set_points_as_corners([axes.c2p(0, 0)] + pts + [axes.c2p(R_MAX, 0)])
            fill.set_fill(TEAL_S, opacity=0.35)
            return VGroup(fill, line)

        hump = always_redraw(curve)

        def ruler() -> VGroup:
            d = d_of()
            y = -0.85
            start, end = axes.c2p(0, 0) + UP * y, axes.c2p(np.sqrt(d), 0) + UP * y
            arrow = DoubleArrow(start, end, buff=0, color=WHITE, stroke_width=3,
                                max_tip_length_to_length_ratio=0.5, tip_length=0.16)
            lab = MathTex(r"\text{radius } \sqrt{d}", font_size=30).next_to(end, RIGHT, buff=0.15)
            return VGroup(arrow, lab)

        ruler_m = always_redraw(ruler)

        def spread() -> VGroup:
            d = d_of()
            mean, std = chi_mean_std(d)
            h = 0.607 * float(chi_pdf(np.array([np.sqrt(max(d - 1, 0))]), d)[0]) if d > 1 else 0.607 * chi_pdf(np.array([0.0]), d)[0]
            h = min(h, Y_MAX * 0.95)
            lo, hi = axes.c2p(max(mean - std, 0), h), axes.c2p(mean + std, h)
            br = DoubleArrow(lo, hi, buff=0, color=WHITE, stroke_width=2.5, tip_length=0.12,
                             max_tip_length_to_length_ratio=0.45)
            lab = MathTex(r"\pm" + f"{std:.2f}", font_size=28).next_to(br, RIGHT, buff=0.12)
            lab.add_background_rectangle(color=config.background_color, opacity=0.85)
            return VGroup(br, lab)

        spread_m = always_redraw(spread)

        origin = Dot(axes.c2p(0, 0), color=CORAL_S, radius=0.1)
        origin_lab = Text("origin: densest point of z", font_size=20, color=CORAL_S)
        origin_lab.next_to(axes.c2p(0, 0), UR, buff=0.1).shift(UP * 0.05 + RIGHT * 0.15)
        origin_lab.add_background_rectangle(color=config.background_color, opacity=0.85)

        eq = MathTex(r"\lVert z \rVert \approx \sqrt{d} \pm 0.71", font_size=40).to_corner(UL, buff=0.4)
        sub = Text("z ~ N(0, I) in d dimensions", font_size=22, color=SLATE_S).next_to(eq, DOWN, aligned_edge=LEFT, buff=0.15)

        d_lab = MathTex("d =", font_size=38)
        s_lab = MathTex(r"\sqrt{d} =", font_size=38).next_to(d_lab, DOWN, aligned_edge=LEFT, buff=0.25)
        VGroup(d_lab, s_lab).to_corner(UR, buff=0.45).shift(LEFT * 1.4)
        d_num = always_redraw(lambda: Integer(int(round(d_of())), font_size=38).next_to(d_lab, RIGHT, buff=0.15))
        s_num = always_redraw(lambda: DecimalNumber(np.sqrt(d_of()), num_decimal_places=2, font_size=38)
                              .next_to(s_lab, RIGHT, buff=0.15))

        self.add(axes, x_lab, y_lab, hump, ruler_m, spread_m, origin, origin_lab, eq, sub, d_lab, d_num, s_lab, s_num)
        self.wait(0.5)
        self.play(u.animate.set_value(np.log(512)), run_time=7, rate_func=smooth)
        self.wait(1.0)
        self.play(u.animate.set_value(0.0), run_time=2, rate_func=smooth)
        self.wait(0.3)
