"""The exact 2-D slice span(z0, z1) for d = 512: a thin teal shell at sqrt(d) +- 0.7 around a hollow coral core.
LERP (orange) takes the chord and sinks to 0.707 sqrt(d); SLERP (blue) rides the shell. Live norm readouts.
Seamless loop: t goes 0 -> 1, pauses, and returns to 0 with smooth easing; paths are redrawn from z0 each frame."""
from manim import *
import numpy as np

config.background_color = "#0f1117"
TEAL_S, CORAL_S, SLATE_S = "#14b8a6", "#f97362", "#64748b"
ORANGE_S, BLUE_S = "#f97316", "#3b82f6"

R = 3.0                                   # scene units for the shell radius sqrt(512) = 22.6
SCALE = 22.6 / R
BAND = 0.7 / SCALE * 1.4                  # shell half-width, drawn 1.4x so it is visible at GIF size
O = np.array([-3.2, -0.35, 0.0])
Z0, Z1 = O + R * RIGHT, O + R * UP


def lerp_pt(t: float) -> np.ndarray:
    return (1 - t) * Z0 + t * Z1


def slerp_pt(t: float) -> np.ndarray:
    a = np.pi * t / 2
    return O + R * np.array([np.cos(a), np.sin(a), 0.0])


class ChordVsArc(Scene):
    def construct(self):
        t = ValueTracker(0.0)

        core = Circle(radius=R - BAND, color=CORAL_S, stroke_width=0).move_to(O).set_fill(CORAL_S, opacity=0.10)
        shell = Annulus(inner_radius=R - BAND, outer_radius=R + BAND, color=TEAL_S, fill_opacity=0.55,
                        stroke_width=0).move_to(O)
        shell_lab = Text("shell", font_size=24, color=TEAL_S).move_to(O + (R + 0.45) * np.array([-0.72, 0.72, 0]))
        core_lab = Text("hollow core", font_size=24, color=CORAL_S).move_to(O + np.array([-1.0, -1.25, 0]))
        plus = MathTex("+", font_size=40, color=CORAL_S).move_to(O)
        plus_lab = Text("densest point", font_size=18, color=CORAL_S).next_to(plus, DOWN, buff=0.1)

        mid = lerp_pt(0.5)
        radial = DashedLine(O, mid, color=ORANGE_S, stroke_width=2.5, dash_length=0.1).set_opacity(0.8)
        radial_lab = MathTex(r"0.707\sqrt{d}", font_size=28, color=ORANGE_S)
        radial_lab.move_to(O + 0.5 * (mid - O) + np.array([0.75, -0.2, 0]))
        radial_lab.add_background_rectangle(color=config.background_color, opacity=0.6)

        d0, d1 = Dot(Z0, color=WHITE, radius=0.09), Dot(Z1, color=WHITE, radius=0.09)
        l0 = MathTex("z_0", font_size=38).next_to(d0, RIGHT, buff=0.3)
        l1 = MathTex("z_1", font_size=38).next_to(d1, UP, buff=0.3)

        def lerp_path() -> VGroup:
            s = max(t.get_value(), 1e-4)
            line = Line(Z0, lerp_pt(s), color=ORANGE_S, stroke_width=5)
            return VGroup(line, Dot(lerp_pt(s), color=ORANGE_S, radius=0.12))

        def slerp_path() -> VGroup:
            s = max(t.get_value(), 1e-4)
            arc = Arc(radius=R, start_angle=0, angle=np.pi * s / 2, arc_center=O, color=BLUE_S, stroke_width=5)
            return VGroup(arc, Dot(slerp_pt(s), color=BLUE_S, radius=0.12))

        lerp_m, slerp_m = always_redraw(lerp_path), always_redraw(slerp_path)

        eq_l = MathTex(r"z_{\text{LERP}}(t) = (1-t)\,z_0 + t\,z_1", font_size=34, color=ORANGE_S)
        eq_s = MathTex(r"z_{\text{SLERP}}(t) = \cos\!\big(\tfrac{\pi t}{2}\big)\,z_0 + \sin\!\big(\tfrac{\pi t}{2}\big)\,z_1",
                       font_size=34, color=BLUE_S)
        eqs = VGroup(eq_l, eq_s).arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to(np.array([3.75, 2.2, 0]))
        sub = Text("an exact slice of 512-D space", font_size=22, color=SLATE_S)
        sub.next_to(eqs, DOWN, aligned_edge=LEFT, buff=0.3)

        t_lab = MathTex("t =", font_size=36)
        t_lab.move_to(np.array([1.85, -0.35, 0]), aligned_edge=LEFT)
        t_num = always_redraw(lambda: DecimalNumber(t.get_value(), num_decimal_places=2, font_size=36)
                              .next_to(t_lab, RIGHT, buff=0.15))
        n_l = Text("LERP  norm =", font_size=28, color=ORANGE_S).move_to(np.array([1.85, -1.2, 0]), aligned_edge=LEFT)
        n_s = Text("SLERP norm =", font_size=28, color=BLUE_S).move_to(np.array([1.85, -1.85, 0]), aligned_edge=LEFT)
        n_s.align_to(n_l, LEFT)

        def lerp_norm() -> DecimalNumber:
            s = t.get_value()
            v = 22.6 * np.sqrt((1 - s) ** 2 + s**2)
            return DecimalNumber(v, num_decimal_places=1, font_size=34,
                                 color=CORAL_S if v < 21.2 else WHITE).next_to(n_l, RIGHT, buff=0.2)

        ln_m = always_redraw(lerp_norm)
        sn_m = always_redraw(lambda: DecimalNumber(22.6, num_decimal_places=1, font_size=34).next_to(n_s, RIGHT, buff=0.2))
        key = Text("coral = outside the shell", font_size=20, color=CORAL_S).next_to(n_s, DOWN, aligned_edge=LEFT, buff=0.35)

        self.add(core, shell, shell_lab, core_lab, plus, plus_lab, radial, radial_lab, lerp_m, slerp_m,
                 d0, d1, l0, l1, eqs, sub, t_lab, t_num, n_l, n_s, ln_m, sn_m, key)
        self.wait(0.4)
        self.play(t.animate.set_value(1.0), run_time=5, rate_func=smooth)
        self.wait(0.5)
        self.play(t.animate.set_value(0.0), run_time=2.5, rate_func=smooth)
        self.wait(0.3)
