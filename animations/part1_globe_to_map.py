"""A hemisphere of the globe peeled into a latitude-longitude chart. Equal small circles on the
sphere become ellipses stretched east-west by 1/cos(latitude). Seamless loop: u goes 0 -> 1 -> 0."""
from manim import *
import numpy as np

config.background_color = "#0f1117"
TEAL_S, CORAL_S = "#14b8a6", "#f97362"

R = 2.7  # globe radius (orthographic view of the front hemisphere)
C = 1.75  # chart scale: radians -> scene units
LAT_MAX = np.radians(80)  # stop short of the poles, where the chart blows up
CENTRE = np.array([0.0, -0.25, 0.0])


def sphere_xy(lam: np.ndarray, phi: np.ndarray) -> np.ndarray:
    return np.column_stack([R * np.cos(phi) * np.sin(lam), R * np.sin(phi)])


def chart_xy(lam: np.ndarray, phi: np.ndarray) -> np.ndarray:
    return np.column_stack([C * lam, C * phi])


def small_circle(lam0: float, phi0: float, rho: float = 0.15, n: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """(lambda, phi) of a circle of geodesic radius rho around (lam0, phi0) on the unit sphere."""
    centre = np.array([np.cos(phi0) * np.sin(lam0), np.sin(phi0), np.cos(phi0) * np.cos(lam0)])
    east = np.array([np.cos(lam0), 0.0, -np.sin(lam0)])
    north = np.cross(centre, east)
    a = np.linspace(0, 2 * np.pi, n)
    pts = np.cos(rho) * centre + np.sin(rho) * (np.outer(np.cos(a), east) + np.outer(np.sin(a), north))
    return np.arctan2(pts[:, 0], pts[:, 2]), np.arcsin(np.clip(pts[:, 1], -1, 1))


class GlobeToMap(Scene):
    def construct(self):
        u = ValueTracker(0.0)

        def curve(lam: np.ndarray, phi: np.ndarray, color, width: float, closed: bool = False) -> VMobject:
            a, b = sphere_xy(lam, phi), chart_xy(lam, phi)

            def build() -> VMobject:
                s = u.get_value()
                xy = (1 - s) * a + s * b
                pts = [CENTRE + np.array([x, y, 0]) for x, y in xy]
                m = VMobject(stroke_color=color, stroke_width=width)
                m.set_points_as_corners(pts + ([pts[0]] if closed else []))
                return m

            return always_redraw(build)

        grid = VGroup()
        lam_line = np.linspace(-np.pi / 2, np.pi / 2, 90)
        for p in np.radians(np.arange(-75, 76, 15)):  # parallels
            grid.add(curve(lam_line, np.full_like(lam_line, p), GREY_C, 1.5))
        phi_line = np.linspace(-LAT_MAX, LAT_MAX, 90)
        for l in np.radians(np.arange(-90, 91, 30)):  # meridians
            grid.add(curve(np.full_like(phi_line, l), phi_line, GREY_C, 1.5))

        circles = VGroup()
        for p0 in (0, 35, -35, 65, -65):
            for l0 in (-60, 0, 60):
                lam, phi = small_circle(np.radians(l0), np.radians(p0))
                circles.add(curve(lam, phi, TEAL_S, 4, closed=True))

        limb = always_redraw(lambda: Circle(radius=R, color=GREY_B, stroke_width=2).move_to(CENTRE).set_stroke(opacity=1 - u.get_value()))
        label = MathTex(r"\varphi : U \to \mathbb{R}^2", font_size=44).to_corner(UL, buff=0.4)
        note = Text("same circles, different sizes on the chart", font_size=26, color=CORAL_S).to_corner(DR, buff=0.35)

        self.add(limb, grid, circles, label)  # frame 0 already shows the final layout
        self.wait(1.0)
        self.play(u.animate.set_value(1), run_time=4, rate_func=smooth)
        self.play(FadeIn(note), run_time=0.4)
        self.wait(1.1)
        self.play(FadeOut(note), run_time=0.4)
        self.play(u.animate.set_value(0), run_time=2.5, rate_func=smooth)
        self.wait(0.5)
