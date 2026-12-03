"""HERO. Cell 4's off-axis pair on cell 3's magnification map: the rubber band relaxes from the straight latent
line (orange) to the geodesic (green) while the decoded blob's nine sampled positions go from lurching to evenly spaced.
Data: animations/part4_rubber_band_data.npz (part4_export_animation_data.py). Seamless loop: s goes 0 -> 1, holds, returns to 0."""
from pathlib import Path

import numpy as np
from manim import *
from matplotlib import colormaps

config.background_color = "#0f1117"
TEAL_S, CORAL_S, SLATE_S = "#14b8a6", "#f97362", "#64748b"
ORANGE_S, GREEN_S = "#f97316", "#22c55e"

D = np.load(Path(__file__).parent / "part4_rubber_band_data.npz")
X0, X1, Y0, Y1 = D["extent"]
MAP_W, MAP_H = 5.9, 5.9
MAP_C = np.array([-3.45, 0.05, 0.0])
IMG_SIDE = 3.9
IMG_C = np.array([3.6, 1.05, 0.0])
IDX = np.linspace(0, len(D["lerp"]) - 1, 33).round().astype(int)     # 33 band points
SHOW = np.linspace(0, len(D["lerp"]) - 1, 9).round().astype(int)     # 9 blob positions


def latent_to_scene(z: np.ndarray) -> np.ndarray:
    x = MAP_C[0] + ((z[..., 0] - X0) / (X1 - X0) - 0.5) * MAP_W
    y = MAP_C[1] + ((z[..., 1] - Y0) / (Y1 - Y0) - 0.5) * MAP_H
    return np.stack([x, y, np.zeros_like(x)], -1)


def pixel_to_scene(p: np.ndarray) -> np.ndarray:
    x = IMG_C[0] + (p[..., 0] / 27 - 0.5) * IMG_SIDE
    y = IMG_C[1] - (p[..., 1] / 27 - 0.5) * IMG_SIDE        # image rows grow downward
    return np.stack([x, y, np.zeros_like(x)], -1)


def heatmap() -> ImageMobject:
    m = np.log(D["mag"])
    lo, hi = np.nanpercentile(m, 2), np.nanpercentile(m, 99)
    rgba = (colormaps["viridis"](np.clip((m - lo) / (hi - lo), 0, 1)) * 255).astype(np.uint8)
    rgba[np.isnan(m)] = [15, 17, 23, 255]
    img = ImageMobject(rgba[::-1])                            # array row 0 = lowest z_2: flip for the screen
    img.set_resampling_algorithm(RESAMPLING_ALGORITHMS["bilinear"])
    img.stretch_to_fit_width(MAP_W).stretch_to_fit_height(MAP_H).move_to(MAP_C)
    return img


class RubberBandGeodesic(Scene):
    def construct(self):
        s = ValueTracker(0.0)
        band_lerp, band_geo = latent_to_scene(D["lerp"][IDX]), latent_to_scene(D["geo"][IDX])
        blob_lerp, blob_geo = pixel_to_scene(D["track_lerp"][SHOW]), pixel_to_scene(D["track_geo"][SHOW])
        e0, e1 = D["energy"]

        frame = Rectangle(width=MAP_W, height=MAP_H, stroke_color=SLATE_S, stroke_width=1.5).move_to(MAP_C)
        ax_lab = VGroup(MathTex("z_1", font_size=30).next_to(frame, DOWN, buff=0.12),
                        MathTex("z_2", font_size=30).next_to(frame, LEFT, buff=0.12))
        title_l = Text("the latent, shaded by how fast the image changes", font_size=20, color=SLATE_S)
        title_l.next_to(frame, UP, buff=0.12)
        end_dots = VGroup(*[Dot(p, radius=0.1, color=WHITE) for p in (band_lerp[0], band_lerp[-1])])

        def band() -> VGroup:
            v = s.get_value()
            pts = (1 - v) * band_lerp + v * band_geo
            col = interpolate_color(ManimColor(ORANGE_S), ManimColor(GREEN_S), v)
            line = VMobject(stroke_color=col, stroke_width=5).set_points_smoothly(list(pts))
            dots = VGroup(*[Dot(p, radius=0.045, color=col) for p in pts[1:-1]])
            return VGroup(line, dots)

        energy_tex = MathTex(r"E = \frac{n}{2}\sum_i \lVert g(z_{i+1}) - g(z_i) \rVert^2", font_size=30)
        energy_tex.move_to(np.array([IMG_C[0], -2.35, 0]))
        e_lab = MathTex("E =", font_size=30).move_to(np.array([IMG_C[0] - 0.35, -3.15, 0]))
        e_num = always_redraw(lambda: DecimalNumber(e0 + (e1 - e0) * s.get_value(), num_decimal_places=0, font_size=30)
                              .next_to(e_lab, RIGHT, buff=0.15))

        square = Square(side_length=IMG_SIDE, stroke_color=SLATE_S, stroke_width=1.5, fill_color="#05060a",
                        fill_opacity=1).move_to(IMG_C)
        title_r = Text("the image: where the blob goes", font_size=20, color=SLATE_S).next_to(square, UP, buff=0.12)
        straight = DashedLine(pixel_to_scene(D["a"]), pixel_to_scene(D["b"]), color=GREY_B, stroke_width=1.5,
                              dash_length=0.08)

        def blobs() -> VGroup:
            v = s.get_value()
            pts = (1 - v) * blob_lerp + v * blob_geo
            col = interpolate_color(ManimColor(ORANGE_S), ManimColor(GREEN_S), v)
            g = VGroup()
            for i, p in enumerate(pts):
                strong = i in (0, len(pts) - 1)
                g.add(Dot(p, radius=0.2, color=WHITE, fill_opacity=0.28 if not strong else 0.9))
                g.add(Dot(p, radius=0.06, color=col))
            return g

        cap_z = Text("equal steps in z", font_size=24, color=ORANGE_S)
        cap_x = Text("equal steps in the image", font_size=24, color=GREEN_S)
        for c in (cap_z, cap_x):
            c.next_to(square, DOWN, buff=0.3)
        cap_x.set_opacity(0)                                          # frame 0 shows only the orange caption
        cap_z.add_updater(lambda m: m.set_opacity(1 - s.get_value()))
        cap_x.add_updater(lambda m: m.set_opacity(s.get_value()))

        self.add(heatmap(), frame, ax_lab, title_l, always_redraw(band), end_dots, energy_tex, e_lab, e_num,
                 square, title_r, straight, always_redraw(blobs), cap_z, cap_x)
        self.wait(0.6)
        self.play(s.animate.set_value(1.0), run_time=6, rate_func=smooth)
        self.wait(1.0)
        self.play(s.animate.set_value(0.0), run_time=2, rate_func=smooth)
        self.wait(0.4)
