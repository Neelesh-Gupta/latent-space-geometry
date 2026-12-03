"""Density x room = mass. A fixed falling density e^{-r^2/2}, a rising room curve r^{d-1} and their product
(where samples land), each scaled to peak 1, as d sweeps 2 -> 100 -> 2. The mass peak follows sqrt(d - 1)
while the density's maximum stays at r = 0. Seamless loop: d goes out and back with smooth easing."""
from manim import *
import numpy as np

config.background_color = "#0f1117"
TEAL_S, CORAL_S, SLATE_S, GREY_S = "#14b8a6", "#f97362", "#64748b", "#a3aab8"
R_MAX = 13.0
RS = np.linspace(1e-3, R_MAX, 900)


class DensityTimesSurface(Scene):
    def construct(self):
        d = ValueTracker(2.0)

        axes = Axes(x_range=[0, R_MAX, 1], y_range=[0, 1.1, 0.5], x_length=11.8, y_length=3.9,
                    axis_config={"color": SLATE_S, "stroke_width": 2, "include_tip": False},
                    x_axis_config={"numbers_to_include": list(range(0, 14, 2)), "font_size": 24},
                    y_axis_config={"numbers_to_include": [0, 0.5, 1.0], "font_size": 24,
                                   "decimal_number_config": {"num_decimal_places": 1}}).shift(DOWN * 0.9)
        x_lab = Text("radius r", font_size=22, color=SLATE_S).next_to(axes.x_axis, DOWN, buff=0.42).align_to(axes.x_axis, RIGHT)
        y_lab = Text("scaled to peak 1", font_size=20, color=SLATE_S).rotate(PI / 2).next_to(axes.y_axis, LEFT, buff=0.45)

        def poly(ys: np.ndarray, **kw) -> VMobject:
            return VMobject(**kw).set_points_as_corners([axes.c2p(r, y) for r, y in zip(RS, ys)])

        density = DashedVMobject(poly(np.exp(-RS**2 / 2), color=WHITE, stroke_width=3.5), num_dashes=60)

        def room() -> VMobject:
            k = d.get_value()
            ys = np.exp((k - 1) * (np.log(RS) - np.log(R_MAX)))
            return DashedVMobject(poly(ys, color=GREY_S, stroke_width=3), num_dashes=90, dashed_ratio=0.35)

        def mass() -> VGroup:
            k = d.get_value()
            log_m = (k - 1) * np.log(RS) - RS**2 / 2
            ys = np.exp(log_m - log_m.max())
            line = poly(ys, color=TEAL_S, stroke_width=5)
            pts = [axes.c2p(0, 0)] + [axes.c2p(r, y) for r, y in zip(RS, ys)] + [axes.c2p(R_MAX, 0)]
            fill = VMobject(stroke_width=0).set_points_as_corners(pts).set_fill(TEAL_S, opacity=0.3)
            return VGroup(fill, line)

        def peak() -> VGroup:
            k = d.get_value()
            r = np.sqrt(k - 1)
            line = DashedLine(axes.c2p(r, 0), axes.c2p(r, 1.08), color=TEAL_S, stroke_width=2.5, dash_length=0.1)
            lab = MathTex(r"\sqrt{d-1}", font_size=32, color=TEAL_S).next_to(axes.c2p(r, 1.08), UP, buff=0.08)
            return VGroup(line, lab)

        room_m, mass_m, peak_m = always_redraw(room), always_redraw(mass), always_redraw(peak)

        dense_lab = Text("densest point", font_size=20, color=CORAL_S).next_to(axes.c2p(0, 0), DOWN, buff=0.5)
        dense_lab.align_to(axes.c2p(0, 0), LEFT).shift(LEFT * 0.35)
        dense_dot = Dot(axes.c2p(0, 0), color=CORAL_S, radius=0.09)

        eq = MathTex(r"p(r)", r"\;\propto\;", r"r^{d-1}", r"\,e^{-r^2/2}", font_size=44).to_corner(UL, buff=0.4)
        eq[2].set_color(GREY_S); eq[3].set_color(WHITE); eq[0].set_color(TEAL_S)
        legend = VGroup(
            VGroup(DashedLine(ORIGIN, RIGHT * 0.6, color=WHITE, stroke_width=3.5),
                   Text("density, same for every d", font_size=20)).arrange(RIGHT, buff=0.15),
            VGroup(DashedLine(ORIGIN, RIGHT * 0.6, color=GREY_S, stroke_width=3, dash_length=0.06),
                   Text("room: area of a sphere of radius r", font_size=20, color=GREY_S)).arrange(RIGHT, buff=0.15),
            VGroup(Line(ORIGIN, RIGHT * 0.6, color=TEAL_S, stroke_width=5),
                   Text("mass = density x room: where samples land", font_size=20, color=TEAL_S)).arrange(RIGHT, buff=0.15),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).next_to(eq, DOWN, aligned_edge=LEFT, buff=0.25)

        d_lab = MathTex("d =", font_size=40).to_corner(UR, buff=0.5).shift(LEFT * 1.0)
        d_num = always_redraw(lambda: Integer(int(round(d.get_value())), font_size=40).next_to(d_lab, RIGHT, buff=0.15))

        self.add(axes, x_lab, y_lab, mass_m, density, room_m, peak_m, dense_dot, dense_lab, eq, legend, d_lab, d_num)
        self.wait(0.5)
        self.play(d.animate.set_value(100.0), run_time=6, rate_func=smooth)
        self.wait(0.6)
        self.play(d.animate.set_value(2.0), run_time=2, rate_func=smooth)
        self.wait(0.3)
