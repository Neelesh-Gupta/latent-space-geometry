"""Part 1's globe-to-map beat, then cell 3's latent with Tissot ellipses {v : v^T G(z) v = r^2} inflating from points.
Equal circles on the globe become unequal ellipses on the chart; the decoder stretches its latent the same way.
Data: animations/part4_tissot_data.npz (part4_export_animation_data.py). Loop: ends back on the globe at u = 0."""
from pathlib import Path

import numpy as np
from manim import *

config.background_color = "#0f1117"
TEAL_S, CORAL_S, SLATE_S = "#14b8a6", "#f97362", "#64748b"

D = np.load(Path(__file__).parent / "part4_tissot_data.npz")
LO, HI = D["lo"], D["hi"]
SIDE = 5.6
CENTRE = np.array([0.0, -0.3, 0.0])
SCALE = SIDE / float(np.max(HI - LO))                       # latent units -> scene units

# ---- globe beat, as in Part 1's globe-to-map (front hemisphere -> latitude-longitude chart)
R, C = 2.6, 1.65


def sphere_xy(lam, phi):
    return np.column_stack([R * np.cos(phi) * np.sin(lam), R * np.sin(phi)])


def chart_xy(lam, phi):
    return np.column_stack([C * lam, C * phi])


def small_circle(lam0, phi0, rho=0.15, n=48):
    centre = np.array([np.cos(phi0) * np.sin(lam0), np.sin(phi0), np.cos(phi0) * np.cos(lam0)])
    east = np.array([np.cos(lam0), 0.0, -np.sin(lam0)])
    north = np.cross(centre, east)
    a = np.linspace(0, 2 * np.pi, n)
    pts = np.cos(rho) * centre + np.sin(rho) * (np.outer(np.cos(a), east) + np.outer(np.sin(a), north))
    return np.arctan2(pts[:, 0], pts[:, 2]), np.arcsin(np.clip(pts[:, 1], -1, 1))


def latent_to_scene(z):
    mid = (LO + HI) / 2
    return CENTRE + np.array([(z[0] - mid[0]) * SCALE, (z[1] - mid[1]) * SCALE, 0.0])


class TissotField(Scene):
    def construct(self):
        u, ga, la, r = ValueTracker(0.0), ValueTracker(1.0), ValueTracker(0.0), ValueTracker(0.0)

        def globe() -> VGroup:
            s, op = u.get_value(), ga.get_value()
            g = VGroup()
            if op < 0.01:
                return g
            g.add(Circle(radius=R, color=GREY_B, stroke_width=2).move_to(CENTRE).set_stroke(opacity=op * (1 - s)))
            lam_line = np.linspace(-np.pi / 2, np.pi / 2, 60)
            phi_line = np.linspace(-np.radians(80), np.radians(80), 60)
            lines = [(lam_line, np.full_like(lam_line, p)) for p in np.radians(np.arange(-75, 76, 25))]
            lines += [(np.full_like(phi_line, l), phi_line) for l in np.radians(np.arange(-90, 91, 30))]
            for lam, phi in lines:
                xy = (1 - s) * sphere_xy(lam, phi) + s * chart_xy(lam, phi)
                g.add(VMobject(stroke_color=GREY_C, stroke_width=1.3, stroke_opacity=op)
                      .set_points_as_corners([CENTRE + np.array([x, y, 0]) for x, y in xy]))
            for p0 in (0, 35, -35, 65, -65):
                for l0 in (-60, 0, 60):
                    lam, phi = small_circle(np.radians(l0), np.radians(p0))
                    xy = (1 - s) * sphere_xy(lam, phi) + s * chart_xy(lam, phi)
                    pts = [CENTRE + np.array([x, y, 0]) for x, y in xy]
                    g.add(VMobject(stroke_color=TEAL_S, stroke_width=3.5, stroke_opacity=op)
                          .set_points_as_corners(pts + [pts[0]]))
            return g

        codes = VGroup(*[Dot(latent_to_scene(z), radius=0.022, color=TEAL_S) for z in D["codes"]]).set_opacity(0)
        codes.add_updater(lambda m: m.set_opacity(0.6 * la.get_value()))
        lam_g, vec_g = np.linalg.eigh(D["G"])
        r_scene = 0.42 * SIDE / 9                                   # median ellipse ~ 0.42 grid spacings across
        r_latent = r_scene / SCALE * np.median(np.sqrt(lam_g[:, 0])) * 0.9

        def ellipses() -> VGroup:
            g = VGroup()
            op, k = la.get_value(), max(r.get_value(), 1e-3)
            if op < 0.01:
                return g
            for z, lam, vec in zip(D["grid"], lam_g, vec_g):
                w = 2 * k * r_latent / np.sqrt(lam[0]) * SCALE
                h = 2 * k * r_latent / np.sqrt(lam[1]) * SCALE
                e = Ellipse(width=min(w, 2.2), height=min(h, 2.2), stroke_color=WHITE, stroke_width=2.2)
                e.rotate(np.arctan2(vec[1, 0], vec[0, 0])).move_to(latent_to_scene(z)).set_stroke(opacity=op)
                g.add(e)
            return g

        top = MathTex(r"\{\,v : v^\top G(z)\, v = r^2\,\}", font_size=40).to_edge(UP, buff=0.35)
        top.set_opacity(0).add_updater(lambda m: m.set_opacity(la.get_value()))
        bottom = Text("the decoder is a map projection", font_size=26, color=CORAL_S).to_edge(DOWN, buff=0.3)
        bottom.set_opacity(0).add_updater(lambda m: m.set_opacity(la.get_value()))
        globe_lab = Text("equal circles on the globe, unequal on the map", font_size=24, color=TEAL_S)
        globe_lab.to_edge(DOWN, buff=0.3).set_opacity(0).add_updater(lambda m: m.set_opacity(ga.get_value() * u.get_value()))

        self.add(always_redraw(globe), codes, always_redraw(ellipses), top, bottom, globe_lab)
        self.wait(0.5)
        self.play(u.animate.set_value(1.0), run_time=2.2, rate_func=smooth)
        self.wait(0.4)
        self.play(ga.animate.set_value(0.0), la.animate.set_value(1.0), run_time=1.0)
        self.play(r.animate.set_value(1.0), run_time=2.0, rate_func=smooth)
        self.wait(1.2)
        u.set_value(0.0)                                            # reset the globe while it is invisible
        self.play(la.animate.set_value(0.0), ga.animate.set_value(1.0), run_time=1.0)
        r.set_value(0.0)
        self.wait(0.5)
