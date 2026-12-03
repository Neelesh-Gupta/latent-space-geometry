"""A 2-D cartoon of pixel space: the straight chord between two real images dips inside the curved data
manifold (reaching 1/sqrt(2) of its radius at the midpoint) while the arc stays on it; matching image
panels show the pixel-average ghost and the latent-average hybrid. Seamless loop: t goes 0 -> 1 -> 0."""
from manim import *
import numpy as np

config.background_color = "#0f1117"
TEAL_S, CORAL_S, SLATE_S = "#14b8a6", "#f97362", "#64748b"

R = 4.0                                 # radius of the cartoon "sphere"
O = np.array([-5.0, -3.1, 0.0])         # its centre (bottom-left of the left panel)
X0, X1 = O + R * UP, O + R * RIGHT
A, B = np.array([6.0, 6.0]), np.array([22.0, 22.0])  # blob centres in the 28x28 image (pixels)


def blob(c: np.ndarray, s: float = 2.0, size: int = 28) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size]
    return np.exp(-((xx - c[0]) ** 2 + (yy - c[1]) ** 2) / (2 * s**2))


def to_rgb(img: np.ndarray, up: int = 6) -> np.ndarray:
    img = np.kron(np.clip(img, 0, 1), np.ones((up, up)))
    return (np.stack([img] * 3, axis=-1) * 255).astype(np.uint8)


def arc_point(t: float) -> np.ndarray:
    a = (PI / 2) * (1 - t)
    return O + R * np.array([np.cos(a), np.sin(a), 0.0])


class ChordLeavesManifold(Scene):
    def construct(self):
        t = ValueTracker(0.0)

        # ---- left: the cartoon of pixel space -------------------------------------------------
        inner = DashedVMobject(Arc(radius=R / np.sqrt(2), start_angle=0, angle=PI / 2, arc_center=O,
                                   color=SLATE_S, stroke_width=2.5), num_dashes=28)
        inner_lab = MathTex(r"\text{radius}/\sqrt{2}", font_size=34, color=SLATE_S)
        inner_lab.move_to(O + np.array([0.95, 0.75, 0]))
        manifold = Arc(radius=R, start_angle=0, angle=PI / 2, arc_center=O, color=TEAL_S, stroke_width=7)
        m_lab = MathTex(r"\mathcal{M}", font_size=44, color=TEAL_S).move_to(arc_point(0.5) + 0.45 * np.array([1, 1, 0]))
        chord = Line(X0, X1, color=CORAL_S, stroke_width=3)
        d0, d1 = Dot(X0, color=WHITE, radius=0.08), Dot(X1, color=WHITE, radius=0.08)
        l0 = MathTex("x_0", font_size=36).next_to(d0, LEFT, buff=0.15)
        l1 = MathTex("x_1", font_size=36).next_to(d1, DOWN, buff=0.15)

        coral_dot = always_redraw(lambda: Dot((1 - t.get_value()) * X0 + t.get_value() * X1, color=CORAL_S, radius=0.12))
        teal_dot = always_redraw(lambda: Dot(arc_point(t.get_value()), color=TEAL_S, radius=0.12))

        eq = MathTex(r"x(t) = (1-t)\,x_0 + t\,x_1", font_size=40, color=CORAL_S).to_corner(UL, buff=0.45)
        t_lab = MathTex("t =", font_size=36).next_to(eq, DOWN, aligned_edge=LEFT, buff=0.3)
        t_num = always_redraw(lambda: DecimalNumber(t.get_value(), num_decimal_places=2, font_size=36)
                              .next_to(t_lab, RIGHT, buff=0.15))
        note = Text("cartoon: a 2-D stand-in for pixel space", font_size=20, color=SLATE_S).to_corner(DL, buff=0.3)

        # ---- right: the two image panels ------------------------------------------------------
        size = 2.55

        def ghost() -> np.ndarray:
            s = t.get_value()
            return (1 - s) * blob(A) + s * blob(B)

        def hybrid() -> np.ndarray:
            s = t.get_value()
            return blob((1 - s) * A + s * B)

        top_c, bot_c = np.array([4.6, 1.55, 0]), np.array([4.6, -2.15, 0])
        top_img = always_redraw(lambda: ImageMobject(to_rgb(ghost())).set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
                                .set_width(size).move_to(top_c))
        bot_img = always_redraw(lambda: ImageMobject(to_rgb(hybrid())).set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
                                .set_width(size).move_to(bot_c))
        top_box = Square(size + 0.08, color=CORAL_S, stroke_width=5).move_to(top_c)
        bot_box = Square(size + 0.08, color=TEAL_S, stroke_width=5).move_to(bot_c)
        top_t = Text("pixel average: a ghost", font_size=24, color=CORAL_S).next_to(top_box, UP, buff=0.12)
        bot_t = Text("latent average: a hybrid", font_size=24, color=TEAL_S).next_to(bot_box, UP, buff=0.12)

        self.add(inner, inner_lab, manifold, m_lab, chord, d0, d1, l0, l1, eq, t_lab, t_num, note,
                 top_img, bot_img, top_box, bot_box, top_t, bot_t, coral_dot, teal_dot)
        self.wait(0.6)
        self.play(t.animate.set_value(1.0), run_time=4, rate_func=smooth)
        self.wait(0.6)
        self.play(t.animate.set_value(0.0), run_time=4, rate_func=smooth)
