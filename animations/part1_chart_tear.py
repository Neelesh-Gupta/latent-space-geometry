"""A ring of Clock Hand images is cut at one point and straightened onto a line: neighbours on
the circle (0 deg and 330 deg) end up at opposite ends. Seamless loop: u goes 0 -> 1 -> 0."""
from manim import *
import numpy as np

config.background_color = "#0f1117"
TEAL_S, CORAL_S = "#14b8a6", "#f97362"

RADIUS, HALF_LINE, CUT_DEG = 2.5, 5.9, 345.0
CENTRE = np.array([0.0, -0.35, 0.0])
ANGLES = np.arange(0, 360, 30)  # 12 thumbnails


def clock_hand_rgb(alpha_deg: float, size: int = 28, up: int = 4) -> np.ndarray:
    """Clock Hand image (bar + fat end dot) pointing at screen angle alpha, as an upscaled RGB array."""
    yy, xx = np.mgrid[0:size, 0:size]
    a = np.radians(alpha_deg)
    dx, dy = np.cos(a), -np.sin(a)  # image rows grow downwards

    def blob(cx: float, cy: float, s: float) -> np.ndarray:
        return np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s**2))

    parts = [blob(14 + r * dx, 14 + r * dy, 0.9) for r in np.linspace(0, 9, 12)]
    img = np.max(parts + [blob(14 + 9 * dx, 14 + 9 * dy, 1.8)], axis=0)
    img = np.kron(img, np.ones((up, up)))
    return (np.stack([img] * 3, axis=-1) * 255).astype(np.uint8)


def circle_pos(alpha_deg: float) -> np.ndarray:
    a = np.radians(alpha_deg)
    return CENTRE + RADIUS * np.array([np.cos(a), np.sin(a), 0])


def line_pos(alpha_deg: float) -> np.ndarray:
    s = ((alpha_deg - CUT_DEG) % 360) / 360  # arc length from the cut, in (0, 1)
    return CENTRE + np.array([-HALF_LINE + 2 * HALF_LINE * s, -0.6, 0])


class ChartTear(Scene):
    def construct(self):
        u = ValueTracker(0.0)

        def pos(alpha: float) -> np.ndarray:
            a = u.get_value()
            return (1 - a) * circle_pos(alpha) + a * line_pos(alpha)

        # The teal curve: the circle minus a tiny gap at the cut, morphing into the line.
        sweep = CUT_DEG + np.linspace(0.6, 359.4, 240)
        ring = always_redraw(lambda: VMobject(stroke_color=TEAL_S, stroke_width=5).set_points_smoothly([pos(a) for a in sweep]))
        cut = always_redraw(lambda: Line(UP * 0.22, DOWN * 0.22, color=CORAL_S, stroke_width=6)
                            .rotate(np.radians(CUT_DEG)).move_to(circle_pos(CUT_DEG)).set_stroke(opacity=1 - u.get_value()))

        thumbs = Group()
        frames = {}
        for alpha in ANGLES:
            img = ImageMobject(clock_hand_rgb(alpha)).set_width(0.8)
            frame = Square(side_length=0.82, color=GREY_D, stroke_width=2)
            thumb = Group(img, frame)
            thumb.add_updater(lambda m, al=alpha: m.move_to(pos(al) + (1 - u.get_value()) * 0.0))
            thumb.move_to(pos(alpha))
            thumbs.add(thumb)
            frames[alpha] = thumb

        label = MathTex(r"S^1 \to \mathbb{R}", font_size=46).to_corner(UL, buff=0.4)
        first, last = line_pos(0) + UP * 0.55, line_pos(330) + UP * 0.55
        box_a = SurroundingRectangle(frames[0], color=CORAL_S, buff=0.04, stroke_width=4)
        box_b = SurroundingRectangle(frames[330], color=CORAL_S, buff=0.04, stroke_width=4)
        arc = DashedVMobject(ArcBetweenPoints(first, last, angle=-PI / 3, color=CORAL_S, stroke_width=3), num_dashes=40)
        note = Text("neighbours on the circle, opposite ends of the line", font_size=26, color=CORAL_S).next_to(arc, UP, buff=0.15)

        self.add(ring, cut, thumbs, label)  # frame 0 already shows the final layout
        self.wait(1.0)
        self.play(u.animate.set_value(1), run_time=4, rate_func=smooth)
        box_a.move_to(frames[0]); box_b.move_to(frames[330])
        self.play(Create(box_a), Create(box_b), Create(arc), FadeIn(note), run_time=0.8)
        self.wait(1.2)
        self.play(FadeOut(box_a), FadeOut(box_b), FadeOut(arc), FadeOut(note), run_time=0.5)
        self.play(u.animate.set_value(0), run_time=2.5, rate_func=smooth)
        self.wait(0.5)
