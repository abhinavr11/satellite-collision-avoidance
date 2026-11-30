"""Four synchronized 3D views of the notebook's optimized impulse retimed.

Run compute_maneuvers.py first. Rendering requires numpy, scipy, and Pillow.
"""

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.interpolate import CubicSpline, PchipInterpolator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'deliverable-1-correction'))
sys.path.insert(0, str(HERE.parent / 'deliverable-2-collision'))
import generate_3d as shared
import cinematic_renderer as cinema

W, H, SS = 1600, 900, 2
BG, WHITE, MUTED = shared.BG, shared.WHITE, shared.MUTED
GREEN, AMBER, RED = shared.GREEN, shared.ORANGE, '#ff8585'
DATA = json.loads((HERE / 'maneuver-results.json').read_text())
CASES = DATA['cases']
BASIS = np.array(DATA['display_basis'])
RELATIVE = np.array(DATA['original_relative_gcrs_m'])
VELOCITY = np.array(DATA['original_relative_velocity_m_s'])
DV = np.array(DATA['delta_v_gcrs_m_s'])
TC = DATA['original_tca_s']
RESPONSES = [CubicSpline(case['times_s'], case['displacement_gcrs_m'], extrapolate=False) for case in CASES]
EVENTS = [0.7, 2.0, 3.3, 5.6]
PLAYBACK = PchipInterpolator([0, .7, 2.0, 3.3, 4.6, 5.6, 6.6, 8.0],
                            [-181., -180., -120., -60., TC - 5, TC - 1, TC - .25, TC])
TIMING = [70, 70, 60] * 60  # 180 frames, exact 12 s.
FONTS = {(s, b): shared.core.font(s, b) for s in (15, 18, 20, 24, 28, 42) for b in (False, True)}


def positions(index, physical_time):
    baseline = (RELATIVE + VELOCITY * (physical_time - TC)) @ BASIS
    a, c = baseline / 2, -baseline / 2
    if physical_time >= CASES[index]['burn_time_s']:
        a = a + RESPONSES[index](physical_time) @ BASIS
    return a, c


def display(points):
    points = np.array(points, dtype=float).copy()
    points[..., 0] = 4.5 * np.arcsinh(points[..., 0] / 4.5)
    return points


class Scene(cinema.Scene):
    def __init__(self, t, cx):
        super().__init__(t, cx, GREEN)
        self.cy = 482
        yaw = math.radians(-70 + 5 * math.sin(2 * math.pi * t / 12))
        elevation = math.radians(50 + 3 * math.cos(2 * math.pi * t / 12))
        distance = 270 - 20 * shared.core.smooth((t - 5.5) / 2.5)
        self.target = np.array([0., 5., -2.])
        self.eye = self.target + distance * np.array([math.cos(yaw) * math.cos(elevation),
                                                      math.sin(yaw) * math.cos(elevation), math.sin(elevation)])
        self.forward = shared.unit(self.target - self.eye)
        self.right = shared.unit(np.cross(self.forward, [0, 0, 1]))
        self.up = np.cross(self.right, self.forward)

    def stage(self, im):
        top, radius = -13., 45.
        left, upper, width, height = round(self.cx - 192), 330, 384, 340
        draw = ImageDraw.Draw(im)
        for i in range(72):
            a, b = i * 2 * math.pi / 72, (i + 1) * 2 * math.pi / 72
            normal = np.array([math.cos((a + b) / 2), math.sin((a + b) / 2), 0])
            if np.dot(normal, self.eye) < 0:
                continue
            points = [[radius * math.cos(a), radius * math.sin(a), top - 1.7],
                      [radius * math.cos(b), radius * math.sin(b), top - 1.7],
                      [radius * math.cos(b), radius * math.sin(b), top],
                      [radius * math.cos(a), radius * math.sin(a), top]]
            screen, _ = self.project(points)
            shade = .35 + .5 * max(0, np.dot(normal, shared.unit([-.6, -.75, 1.3])))
            draw.polygon([tuple(p * SS) for p in screen], fill=shared.blend(np.array([36, 66, 88]) * shade))
        yy, xx = np.mgrid[upper:upper + height, left:left + width]
        ray = self.forward + ((xx - self.cx) / 780)[:, :, None] * self.right + ((self.cy - yy) / 780)[:, :, None] * self.up
        world = self.eye + ray * ((top - self.eye[2]) / ray[:, :, 2])[:, :, None]
        x, y = world[:, :, 0], world[:, :, 1]
        r = np.hypot(x, y)
        mask = np.clip((radius - r) * 3, 0, 1)
        light = np.exp(-((x + 15) ** 2 + (y + 10) ** 2) / 40 ** 2)
        surface = np.array([9., 23., 34.]) + light[:, :, None] * np.array([9, 18, 23])
        grid_dist = np.minimum(np.abs((x + 5) % 10 - 5), np.abs((y + 5) % 10 - 5))
        rings = np.minimum.reduce([abs(r - value) for value in (10, 20, 40)])
        grid = np.maximum(np.exp(-(grid_dist / .16) ** 2) * .27, np.exp(-(rings / .18) ** 2) * .4)
        surface = surface * (1 - grid[:, :, None]) + np.array([55, 90, 108]) * grid[:, :, None]
        pixels = np.zeros((height, width, 4), dtype=np.uint8)
        pixels[:, :, :3] = np.clip(surface, 0, 255).astype(np.uint8)
        pixels[:, :, 3] = (mask * 255).astype(np.uint8)
        surface_image = Image.fromarray(pixels).resize((width * SS, height * SS), Image.Resampling.BICUBIC)
        im.paste(surface_image, (left * SS, upper * SS), surface_image)
        shadow = Image.new('L', surface_image.size)
        sd = ImageDraw.Draw(shadow)
        light_dir = np.array([-.6, -.75, 1.3])
        for vertices in self.world_faces:
            projected = vertices - (vertices[:, 2:3] - top) / light_dir[2] * light_dir
            screen, _ = self.project(projected)
            sd.polygon([((p[0] - left) * SS, (p[1] - upper) * SS) for p in screen], fill=145)
        shadow = shadow.filter(ImageFilter.GaussianBlur(2.5 * SS))
        from PIL import ImageChops
        shadow = ImageChops.multiply(shadow, surface_image.getchannel('A'))
        im.paste(Image.new('RGB', surface_image.size, '#020813'), (left * SS, upper * SS), shadow)
        ring, _ = self.project([[radius * math.cos(a), radius * math.sin(a), top + .02]
                               for a in np.linspace(0, 2 * math.pi, 97)])
        ImageDraw.Draw(im).line([tuple(p * SS) for p in ring], fill=shared.blend(GREEN, .17), width=SS)


def satellite(scene, position, index):
    attitude = shared.rotation(-8 if index == 0 else 78, -13 if index == 0 else 12)

    def transform(points):
        return np.array(points) @ attitude.T + position

    # All marker vertices fit inside the assumed 5 m per-object radius.
    cinema.bevel_box(scene, transform, [0, 0, 0], [5.8, 4.8, 5.2], .35,
                     '#d4ad67' if index == 0 else '#bacbd0', metal=.7)
    for sign in (-1, 1):
        cinema.bevel_box(scene, transform, [sign * 3.85, 0, -.2], [1.3, 3.4, .22], .06, '#456f8b', metal=.8)
        for j in range(4):
            x0, x1 = sign * 3.30, sign * 4.40
            y0, y1 = -1.5 + j * .76, -.86 + j * .76
            points = [[x0, y0, -.06], [x1, y0, -.06], [x1, y1, -.06], [x0, y1, -.06]]
            if sign < 0:
                points.reverse()
            scene.face(transform(points), '#2b659b' if index == 0 else '#478ba7', luminous=True, metal=.9)
    cinema.bevel_box(scene, transform, [-.7, 0, 2.72], [1.8, 2.5, .3], .08, '#dfe8ec', metal=.3)
    scene.line(transform([[.8, 0, 2.6], [.8, 0, 3.15]]), '#e4edf3', .85)
    for j in range(14):
        a, b = j * 2 * math.pi / 14, (j + 1) * 2 * math.pi / 14
        scene.face(transform([[.8, 0, 2.95], [.8 + .95 * math.cos(a), .95 * math.sin(a), 3.45],
                              [.8 + .95 * math.cos(b), .95 * math.sin(b), 3.45]]), '#dfeaf4', metal=.8)
    scene.line(transform([[-2.0, -1.7, 2.1], [-2.2, -2, 3.8]]), '#d9e5ec', .65)
    scene.line(transform([[-2.3, -2.42, 2.35], [2.3, -2.42, 2.35]]), GREEN if index == 0 else WHITE, 1)


def plume(scene, point, strength):
    axis = -shared.unit(DV @ BASIS)
    across = shared.unit(np.cross(axis, [1, 0, 0]))
    third = np.cross(axis, across)
    for length, color, radius in [(11, '#ffb45e', .9), (7.5, '#86d8ff', .55), (4.7, '#eff8ff', .28)]:
        end = point + axis * (length * (.75 + .25 * strength))
        start = point + axis * 2.8
        for i in range(10):
            a, b = i * 2 * math.pi / 10, (i + 1) * 2 * math.pi / 10
            scene.face([start + radius * (math.cos(a) * across + math.sin(a) * third),
                        start + radius * (math.cos(b) * across + math.sin(b) * third), end],
                       color, luminous=True, metal=0)
        scene.glow_line([start, end], color, 1.3, strength)


def render_state(t, physical):
    im = Image.new('RGB', (W * SS, H * SS), BG)
    draw = ImageDraw.Draw(im, 'RGBA')

    def text(x, y, value, size=20, color=WHITE, bold=False, alpha=1):
        if alpha <= 0:
            return
        draw.text((x * SS, y * SS), value, font=FONTS[size, bold], anchor='ma',
                  fill=tuple(shared.rgb(color).astype(int)) + (round(255 * alpha),))

    remaining = max(0, TC - physical)
    clock = ('At encounter' if remaining < .01 else
             f'Encounter in {remaining:.1f} s' if remaining < 10 else f'Encounter in {remaining:.0f} s')
    text(W / 2, 215, clock, 24, MUTED)
    reveal = float(shared.core.smooth((t - 7.9) / .5))
    for i, (case, cx) in enumerate(zip(CASES, (200, 600, 1000, 1400))):
        text(cx, 83, f'Burn {case["label"]} before', 28, bold=True)
        if physical >= case['burn_time_s']:
            text(cx, 137, 'Burn applied', 18, GREEN)
        scene = Scene(t, cx)
        for x in (400, 800, 1200):
            draw.line([(x * SS, 320 * SS), (x * SS, 790 * SS)], fill=(33, 55, 71, 120), width=SS)
        current = [display(p) for p in positions(i, physical)]
        samples = np.linspace(-181, TC, 90)
        base_path = []
        other_path = []
        for value in samples:
            baseline = (RELATIVE + VELOCITY * (value - TC)) @ BASIS
            base_path.append(display(baseline / 2)); other_path.append(display(-baseline / 2))
        scene.line(base_path, AMBER, 1, .25)
        scene.line(other_path, WHITE, 1, .25)
        if physical >= case['burn_time_s']:
            path = [display(positions(i, value)[0]) for value in np.linspace(case['burn_time_s'], physical, 65)]
            scene.glow_line(path, GREEN, 1.6, .9)
        for index, point in enumerate(current):
            satellite(scene, point, index)
        elapsed_flash = t - EVENTS[i]
        if 0 <= elapsed_flash <= .55:
            strength = math.sin(math.pi * elapsed_flash / .55)
            plume(scene, current[0], strength)
            text(cx, 175, 'BURST', 18, AMBER, bold=True, alpha=max(.2, strength))
        if reveal > 0 and case['collision']:
            midpoint = (current[0] + current[1]) / 2
            for plane in ('xy', 'xz', 'yz'):
                ring = []
                for a in np.linspace(0, 2 * math.pi, 65):
                    point = midpoint.copy()
                    u, v = {'xy': (0, 1), 'xz': (0, 2), 'yz': (1, 2)}[plane]
                    point[u] += 6.5 * math.cos(a); point[v] += 6.5 * math.sin(a)
                    ring.append(point)
                scene.glow_line(ring, RED, 1, reveal * .75)
        scene.stage(im)
        scene.draw_bloom(im)
        scene.draw(draw)
        if reveal > 0:
            color = RED if case['collision'] else GREEN
            text(cx, 695, f'{case["minimum_separation_m"]:.2f} m', 42, color, bold=True, alpha=reveal)
            text(cx, 759, 'COLLISION' if case['collision'] else 'MISS', 24, color, bold=True, alpha=reveal)
            if case['collision']:
                text(cx, 175, 'Too late', 18, RED, alpha=reveal)
    text(W / 2, 855, 'Same optimized 0.161 m/s impulse · local encounter schematic · 10 m collision threshold', 18, MUTED)
    return im.resize((W, H), Image.Resampling.LANCZOS)


def render(t):
    physical = float(PLAYBACK(min(t, 8)))
    frame = render_state(t, physical)
    if t > 10.4:
        fade = float(shared.core.smooth((t - 10.4) / 1.55))
        frame = Image.blend(frame, render_state(0, -181.), fade)
    return frame


def main():
    poster = render(9)
    samples = Image.new('RGB', (W, H * 3))
    for i, t in enumerate((.9, 5.8, 9)):
        samples.paste(render(t), (0, i * H))
    palette = samples.quantize(colors=248, method=Image.Quantize.MEDIANCUT)
    colors = [GREEN, AMBER, RED, WHITE, MUTED, BG, '#86d8ff', '#387d9d']
    palette.putpalette(palette.getpalette()[:248 * 3] + [v for c in colors for v in shared.rgb(c).astype(int)])
    times, elapsed = [], 0
    for duration in TIMING:
        times.append(elapsed / 1000); elapsed += duration
    frames = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i, image in enumerate(pool.map(render, times)):
            frames.append(image.quantize(palette=palette, dither=Image.Dither.FLOYDSTEINBERG))
            if i % 30 == 0:
                print(f'Rendered {i}/{len(times)} frames', flush=True)
    frames[0].save(HERE / 'burn-timing.gif', save_all=True, append_images=frames[1:], duration=TIMING,
                   loop=0, optimize=True, disposal=1)
    poster.save(HERE / 'burn-timing-poster.png')
    metadata = dict(duration_seconds=12, fps=15, size_pixels=[W, H],
                    source='maneuver-results.json',
                    source_sha256=hashlib.sha256((HERE / 'maneuver-results.json').read_bytes()).hexdigest(),
                    method='Identical notebook-selected impulse retimed at four burn epochs. '
                           'Differential two-body+J2 propagation supplies the maneuver displacement. '
                           'The displayed baseline is a local linear encounter. All views share '
                           'the same clock, physical scale and camera. Only the long along-track '
                           'approach is compressed with 4.5*asinh(x/4.5) for framing. Readouts use '
                           'the full uncompressed forecast geometry. Satellite mesh vertices fit '
                           'within the assumed 5 m per-object radius. Plumes symbolize instantaneous impulses.',
                    interpretation=DATA['interpretation'])
    (HERE / 'provenance.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print('Saved', HERE / 'burn-timing.gif', flush=True)


if __name__ == '__main__':
    main()
