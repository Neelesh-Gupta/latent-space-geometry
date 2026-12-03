"""HERO for Part 2. Codes start as isolated points in islands (holes everywhere), inflate into noise balls,
then the KL spring pulls them in until the balls tile the prior's 2-sigma disc. Seamless loop: the
trackers return to 0. Final layout (sunflower radius 2.0, ball radius 0.6) was checked to cover the
radius-2 disc completely."""
from manim import *
import numpy as np
from scipy.optimize import linear_sum_assignment

config.background_color = "#0f1117"
BG, TEAL_S, CORAL_S, SLATE_S = "#0f1117", "#14b8a6", "#f97362", "#64748b"
BALL_R, FINAL_R = 0.6, 2.0  # in latent units
ISLAND_SIZES = [7, 7, 7, 6, 7, 6]


def layout() -> tuple[np.ndarray, np.ndarray]:
    """Island positions (start) and a disc-filling sunflower (end), matched so paths don't cross much."""
    rng = np.random.default_rng(3)
    start = []
    for i, n in enumerate(ISLAND_SIZES):
        a = np.radians(i * 60 + 15 + rng.uniform(-10, 10))
        centre = rng.uniform(2.6, 3.3) * np.array([np.cos(a), np.sin(a)])
        start += list(centre + rng.normal(0, 0.22, (n, 2)))
    start = np.array(start)
    k = np.arange(len(start)) + 0.5
    end = np.column_stack([FINAL_R * np.sqrt(k / len(k)) * np.cos(k * 2.39996),
                           FINAL_R * np.sqrt(k / len(k)) * np.sin(k * 2.39996)])
    rows, cols = linear_sum_assignment(np.linalg.norm(start[:, None] - end[None], axis=-1) ** 2)
    return start[rows], end[cols]  # rows == arange, so island membership is kept


def zigzag(a: np.ndarray, b: np.ndarray, n: int = 14, amp: float = 0.05) -> list[np.ndarray]:
    d = b - a
    length = np.linalg.norm(d)
    if length < 1e-3:
        return [a, b]
    perp = np.array([-d[1], d[0], 0.0]) / length
    pts = [a]
    for j in range(1, n):
        pts.append(a + d * j / n + perp * amp * (1 if j % 2 else -1))
    return pts + [b]


class BallsTileThePlane(Scene):
    def construct(self):
        start, end = layout()
        r, k = ValueTracker(0.0), ValueTracker(0.0)

        ax = Axes(x_range=[-4, 4, 1], y_range=[-4, 4, 1], x_length=7.0, y_length=7.0,
                  axis_config=dict(color=GREY_B, stroke_width=1.5, stroke_opacity=0.35, include_ticks=False)).shift(RIGHT * 2.6)
        unit = ax.c2p(1, 0)[0] - ax.c2p(0, 0)[0]
        void = Square(side_length=7.0, stroke_width=0, fill_color=CORAL_S, fill_opacity=0.22).move_to(ax.c2p(0, 0))
        void_lab = Text("coral = the void", font_size=20, color=CORAL_S).next_to(void, DOWN, buff=0.1).align_to(void, RIGHT)

        def centres() -> np.ndarray:
            s = k.get_value()
            return (1 - s) * start + s * end

        ball_fill = interpolate_color(ManimColor(BG), ManimColor(TEAL_S), 0.4)
        balls = always_redraw(lambda: VGroup(*[
            Circle(radius=max(r.get_value(), 1e-3) * unit, stroke_color=TEAL_S, stroke_width=1.2, stroke_opacity=0.6,
                   fill_color=ball_fill, fill_opacity=1).move_to(ax.c2p(*c)) for c in centres()]))
        islands = np.split(np.arange(len(start)), np.cumsum(ISLAND_SIZES)[:-1])

        def island_springs() -> VGroup:  # one spring per island, origin -> island centroid
            c = centres()
            return VGroup(*[VMobject(stroke_color=YELLOW, stroke_width=2.5, stroke_opacity=0.85 * min(1.0, 4 * k.get_value()))
                            .set_points_as_corners(zigzag(ax.c2p(0, 0), ax.c2p(*c[idx].mean(0)), n=16, amp=0.07))
                            for idx in islands])
        springs = always_redraw(island_springs)
        dots = always_redraw(lambda: VGroup(*[Dot(ax.c2p(*c), radius=0.045, color=WHITE) for c in centres()]))
        prior = DashedVMobject(Circle(radius=2 * unit, color=SLATE_S, stroke_width=3).move_to(ax.c2p(0, 0)), num_dashes=48)
        prior_lab = MathTex(r"2\sigma \text{ of } p(z)", font_size=30, color=GREY_A).move_to(ax.c2p(2.35, 2.35))
        prior_lab.add_background_rectangle(color=BG, opacity=0.8)

        kl = MathTex(r"\mathrm{KL} = \tfrac12\sum_j", "(", r"\mu_j^2", "+", r"\sigma_j^2 - \log\sigma_j^2", "- 1)",
                     font_size=36).to_corner(UL, buff=0.45)
        texts = ["codes are points:\nthe decoder is trained\nonly at the dots",
                 "noise turns each code\ninto a ball the decoder\nmust decode",
                 "the KL spring pulls the\nballs in until they tile\nthe prior's disc"]
        status = Text(texts[0], font_size=26, line_spacing=0.9).next_to(kl, DOWN, aligned_edge=LEFT, buff=0.55)

        def status_to(i: int) -> Text:
            return Text(texts[i], font_size=26, line_spacing=0.9).next_to(kl, DOWN, aligned_edge=LEFT, buff=0.55)

        self.add(void, void_lab, ax, balls, prior, prior_lab, dots, springs, kl, status)
        self.wait(1.0)
        new = status_to(1)
        self.play(FadeOut(status), FadeIn(new), run_time=0.5)
        status = new
        self.play(r.animate.set_value(BALL_R), kl[4].animate.set_color(TEAL_S), run_time=3, rate_func=smooth)
        self.wait(0.5)
        new = status_to(2)
        self.play(FadeOut(status), FadeIn(new), run_time=0.5)
        status = new
        self.play(k.animate.set_value(1.0), kl[2].animate.set_color(YELLOW), run_time=3.5, rate_func=smooth)
        self.wait(1.3)
        new = status_to(0)
        self.play(r.animate.set_value(0.0), k.animate.set_value(0.0), kl[2].animate.set_color(WHITE),
                  kl[4].animate.set_color(WHITE), FadeOut(status), FadeIn(new), run_time=1.6, rate_func=smooth)
        self.wait(0.3)
