"""Render the presentation's real 3D residual vectors and stylized spacecraft.

Requires Pillow and numpy. No external assets, network access, or GPU required.
The animated object is a prediction update, not a satellite maneuver.
"""

import hashlib
import json
import math
import random

import numpy as np
from PIL import Image, ImageDraw

import generate as core


HERE, SOURCE = core.HERE, core.SOURCE
W, H, SS = 1280, 720, 2
BG, WHITE, MUTED = '#08111e', '#eff5ff', '#8d9fb3'
ORANGE, GREEN = '#ffb45e', '#59efbf'
DURATION = 10
TIMING = [70, 70, 60] * 50


def rgb(color):
    if isinstance(color, str):
        return np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)], dtype=float)
    return np.array(color, dtype=float)


def blend(color, opacity=1):
    return tuple(np.clip(rgb(color) * opacity + rgb(BG) * (1 - opacity), 0, 255).astype(int))


def unit(vector):
    vector = np.array(vector, dtype=float)
    return vector / np.linalg.norm(vector)


def rotation(yaw, roll):
    a, b = math.radians(yaw), math.radians(roll)
    return np.array([[math.cos(a), -math.sin(a), 0],
                     [math.sin(a), math.cos(a), 0], [0, 0, 1]]) @ np.array(
                         [[1, 0, 0], [0, math.cos(b), -math.sin(b)],
                          [0, math.sin(b), math.cos(b)]])


class Scene:
    def __init__(self, t, cx):
        self.cx = cx
        self.cy = 330
        yaw = math.radians(-58 + 14 * math.sin(2 * math.pi * t / DURATION))
        elevation = math.radians(29 + 3 * math.cos(2 * math.pi * t / DURATION))
        self.target = np.array([50., 65., -20.])
        direction = np.array([math.cos(yaw) * math.cos(elevation),
                              math.sin(yaw) * math.cos(elevation), math.sin(elevation)])
        self.eye = self.target + direction * 1100
        self.forward = unit(self.target - self.eye)
        self.right = unit(np.cross(self.forward, [0, 0, 1]))
        self.up = np.cross(self.right, self.forward)
        self.items = []

    def project(self, points):
        points = np.atleast_2d(np.array(points, dtype=float))
        delta = points - self.eye
        depth = delta @ self.forward
        scale = 780 / depth
        return np.column_stack((self.cx + (delta @ self.right) * scale,
                                self.cy - (delta @ self.up) * scale)), depth

    def line(self, points, color, width=1, opacity=1, bias=0):
        points, depth = self.project(points)
        self.items.append((float(depth.mean()) + bias, 'line', points,
                           blend(color, opacity), width))

    def face(self, points, color, opacity=1, outline=None, luminous=False):
        points = np.array(points, dtype=float)
        n = unit(np.cross(points[1] - points[0], points[2] - points[0]))
        light = unit([-0.5, -0.8, 1.4])
        shade = 1 if luminous else 0.44 + 0.56 * max(0, np.dot(n, light))
        projected, depth = self.project(points)
        self.items.append((float(depth.mean()), 'face', projected,
                           blend(rgb(color) * shade, opacity),
                           blend(outline, opacity) if outline else None))

    def draw(self, draw):
        for _, kind, points, color, extra in sorted(self.items, key=lambda x: -x[0]):
            points = [tuple(point * SS) for point in points]
            if kind == 'face':
                draw.polygon(points, fill=color)
                if extra:
                    draw.line(points + points[:1], fill=extra, width=SS)
            else:
                draw.line(points, fill=color, width=max(1, round(extra * SS)), joint='curve')


def box(scene, transform, center, dimensions, colors, opacity=1, wire=None):
    center, dimensions = np.array(center), np.array(dimensions) / 2
    vertices = np.array([center + dimensions * p for p in
                         [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
                          (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]])
    vertices = transform(vertices)
    faces = [[0, 3, 2, 1], [0, 1, 5, 4], [1, 2, 6, 5],
             [2, 3, 7, 6], [3, 0, 4, 7], [4, 5, 6, 7]]
    if wire:
        edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6),
                 (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
        for a, b in edges:
            scene.line(vertices[[a, b]], wire, 1.1, opacity)
    else:
        for indices, color in zip(faces, colors):
            scene.face(vertices[indices], color, opacity)


def spacecraft(scene, position, attitude, opacity=1, ghost=False, accent=GREEN):
    mat = rotation(*attitude)

    def transform(points):
        return np.array(points) @ mat.T + position

    gold = ['#927041', '#d6aa56', '#bd8942', '#a37c44', '#efca77', '#e4d5ad']
    wire = ORANGE if ghost else None
    box(scene, transform, [0, 0, 0], [32, 27, 29], gold, opacity, wire)
    # Solar arrays use actual 3D cells, rails, and thickness.
    for side in (-1, 1):
        box(scene, transform, [side * 53, 0, -1], [59, 35, 2.5],
            ['#102237'] * 5 + ['#19587c'], opacity, wire)
        for edge_y in (-18, 18):
            scene.line(transform([[side * 22, edge_y, 1], [side * 84, edge_y, 1]]),
                       ORANGE if ghost else '#70b9cd', 1.2, opacity * 0.8)
        scene.line(transform([[side * 15, 0, 0], [side * 25, 0, 0]]),
                   ORANGE if ghost else '#c9d8db', 2, opacity)
        if not ghost:
            for ix in range(7):
                for iy in range(4):
                    x = side * (25 + ix * 8)
                    y = -15 + iy * 8
                    vertices = [[x, y, 0.5], [x + side * 6.8, y, 0.5],
                                [x + side * 6.8, y + 6.7, 0.5], [x, y + 6.7, 0.5]]
                    scene.face(transform(vertices), '#245b99' if (ix + iy) % 3 else '#327ab4',
                               opacity, luminous=True)
    if ghost:
        scene.line(transform([[0, 0, 15], [0, 0, 38]]), ORANGE, 1, opacity)
        return
    # Thermal radiator, raised instrument, parabolic antenna, and antenna booms.
    box(scene, transform, [-5, 0, 16.2], [16, 17, 3],
        ['#8b9daa'] * 5 + ['#f4f2da'], opacity)
    scene.line(transform([[6, 0, 16], [6, 0, 29]]), '#edf4fc', 2, opacity)
    for j in range(14):
        a, b = 2 * math.pi * j / 14, 2 * math.pi * (j + 1) / 14
        scene.face(transform([[6, 0, 25], [6 + 10 * math.cos(a), 10 * math.sin(a), 29],
                              [6 + 10 * math.cos(b), 10 * math.sin(b), 29]]),
                   '#dae6ed', opacity)
    scene.line(transform([[-12, -10, 12], [-22, -24, 34]]), '#dde9fa', 1.2, opacity)
    scene.line(transform([[12, 9, 12], [23, 20, 38]]), '#dde9fa', 1.2, opacity)
    # Mint position marker makes the corrected object identifiable, without tinting its arrays.
    scene.line(transform([[-17, -14, 15], [17, -14, 15], [17, 14, 15]]),
               accent, 2, opacity)


def reference(scene, green=0):
    for plane in ('xy', 'xz', 'yz'):
        points = []
        for i in range(65):
            a = 2 * math.pi * i / 64
            p = [0., 0., 0.]
            u, v = {'xy': (0, 1), 'xz': (0, 2), 'yz': (1, 2)}[plane]
            p[u], p[v] = 25 * math.cos(a), 25 * math.sin(a)
            points.append(p)
        scene.line(points, GREEN if green > 0.5 else WHITE, 1.1, 0.5)
    for i in range(3):
        a, b = np.zeros(3), np.zeros(3)
        a[i], b[i] = -35, 35
        scene.line([a, b], WHITE, 1, 0.5)


def platform(scene):
    z = -125
    for radius in (100, 200, 300):
        points = [[radius * math.cos(a), radius * math.sin(a), z]
                  for a in np.linspace(0, 2 * math.pi, 97)]
        scene.line(points, '#315269', 1, 0.4, bias=2000)
    for offset in (-200, -100, 0, 100, 200):
        bound = math.sqrt(300 ** 2 - offset ** 2)
        scene.line([[-bound, offset, z], [bound, offset, z]], '#21394b', 1, 0.65, bias=2000)
        scene.line([[offset, -bound, z], [offset, bound, z]], '#21394b', 1, 0.65, bias=2000)
    scene.line([[0, 0, z], [0, 0, 70]], '#708698', 1, 0.4, bias=1800)


def dashed(scene, a, b, color, opacity=1):
    a, b = np.array(a), np.array(b)
    for i in range(0, 24, 2):
        scene.line([a + (b - a) * i / 24, a + (b - a) * (i + 1) / 24],
                   color, 1.6, opacity)


def background():
    # A static background keeps the GIF small and avoids distracting star motion.
    im = Image.new('RGB', (W * SS, H * SS), BG)
    d = ImageDraw.Draw(im)
    rng = random.Random(623)
    for _ in range(96):
        x, y = rng.randrange(35, W - 35), rng.randrange(134, 542)
        r = rng.choice((0.35, 0.4, 0.6))
        d.ellipse(((x - r) * SS, (y - r) * SS, (x + r) * SS, (y + r) * SS),
                  fill=blend('#8badc5', rng.uniform(0.16, 0.4)))
    return im


BACKGROUND = background()


def glow_sprite(alpha):
    size = 132 * SS
    yy, xx = np.mgrid[:size, :size]
    distance = ((xx - size / 2) ** 2 + (yy - size / 2) ** 2) / (20 * SS) ** 2
    pixels = np.zeros((size, size, 4), dtype=np.uint8)
    pixels[:, :, :3] = rgb(GREEN).astype(np.uint8)
    pixels[:, :, 3] = (np.exp(-distance) * 46 * alpha).astype(np.uint8)
    return Image.fromarray(pixels)


def render(t):
    im = BACKGROUND.copy()
    draw = ImageDraw.Draw(im)

    def text(x, y, value, size=18, color=WHITE, bold=False, anchor='la', alpha=1):
        draw.text((x * SS, y * SS), value, font=core.FONTS[size, bold],
                  fill=blend(color, alpha), anchor=anchor)

    def line(points, color, width=1, alpha=1):
        draw.line([(x * SS, y * SS) for x, y in points],
                  fill=blend(color, alpha), width=round(width * SS))

    progress = core.smooth((t - 1.25) / 2.7)
    visible = 1 - core.smooth((t - 8.8) / 1.1)
    reveal = core.smooth((t - 3.7) / 0.5) * visible
    text(66, 99, '3D position error at crossing', 18, MUTED)
    for x, label, color in [(820, 'SGP4', ORANGE), (945, 'Corrected', GREEN),
                            (1101, 'Reference', WHITE)]:
        draw.ellipse(((x - 4) * SS, 65 * SS, (x + 4) * SS, 73 * SS), fill=blend(color))
        text(x + 15, 57, label, 18, color)
    line([(640, 149), (640, 653)], '#223647', alpha=0.75)

    for sat, cx in zip(core.SATELLITES, (329, 951)):
        text(cx, 148, sat['name'], 22, bold=True, anchor='ma')
        scene = Scene(t, cx - 26)
        platform(scene)
        raw = np.array(sat['raw_vector'])
        corrected = np.array(sat['corrected_vector'])
        moving = raw * (1 - progress) + corrected * progress
        # Keep the original three-dimensional position visible after the update.
        ghost_alpha = core.smooth(progress / 0.15) * 0.7 * visible
        if ghost_alpha > 0.01:
            spacecraft(scene, raw, (25, -12), ghost_alpha, ghost=True)
        dashed(scene, [0, 0, 0], raw, ORANGE, 0.65)
        scene.line([raw, [raw[0], raw[1], -125]], ORANGE, 1, 0.18)
        reference(scene, reveal)
        if progress > 0:
            scene.line([raw, moving], GREEN, 2.2, 0.65 * visible)
        # Fade to the same original object as the camera returns to its start.
        if t < 8.8:
            spacecraft(scene, moving, (25, -12), 1,
                       accent=GREEN if progress > 0.01 else ORANGE)
        else:
            if visible > 0.001:
                spacecraft(scene, corrected, (25, -12), visible)
            if 1 - visible > 0.001:
                spacecraft(scene, raw, (25, -12), 1 - visible, accent=ORANGE)
        if reveal > 0:
            point = scene.project([corrected])[0][0]
            glow = glow_sprite(reveal)
            im.paste(glow, (round(point[0] * SS - glow.width / 2),
                            round(point[1] * SS - glow.height / 2)), glow)
        scene.draw(draw)

        refxy = scene.project([[0, 0, -58]])[0][0]
        text(refxy[0], refxy[1] + 5, 'Reference', 15, MUTED, anchor='ma')
        rawxy = scene.project([raw])[0][0]
        text(rawxy[0] + 15, rawxy[1] - 37, f"{sat['raw']:.0f} m", 18, ORANGE)
        text(cx - 221, 571, f"{sat['raw']:.0f} m", 56, ORANGE, bold=True)
        line([(cx - 16, 602), (cx + 28, 602)], MUTED, 2)
        line([(cx + 19, 594), (cx + 28, 602), (cx + 19, 610)], MUTED, 2)
        text(cx + 50, 571, f"{sat['corrected']:.2f} m", 56, GREEN, bold=True, alpha=reveal)
        text(cx, 643, f"{sat['reduction']:.1f}% less error", 20, GREEN,
             bold=True, anchor='ma', alpha=reveal)
    text(640, 687, 'Prediction update · satellite models enlarged', 15, MUTED, anchor='ma')
    return im.resize((W, H), Image.Resampling.LANCZOS)


def main():
    poster = render(6)
    # Build a shared palette from multiple phases to cover gold, solar blue and mint.
    swatches = Image.new('RGB', (W, H * 3))
    for i, t in enumerate((0, 2.5, 6)):
        swatches.paste(render(t), (0, H * i))
    palette = swatches.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    frames = []
    elapsed = 0
    for i, duration in enumerate(TIMING):
        frames.append(render(elapsed / 1000).quantize(palette=palette, dither=Image.Dither.NONE))
        elapsed += duration
        if i % 30 == 0:
            print(f'Rendered {i}/{len(TIMING)} frames', flush=True)
    frames[0].save(HERE / 'trajectory-correction.gif', save_all=True,
                   append_images=frames[1:], duration=TIMING, loop=0, optimize=True, disposal=1)
    poster.save(HERE / 'trajectory-correction-poster.png')
    metadata = json.loads((HERE / 'provenance.json').read_text())
    metadata.update(duration_seconds=10, fps=15, size_pixels=[W, H],
                    source_csv_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                    projection='Perspective camera views the actual three-dimensional GCRS '
                               'prediction-minus-reference residual vectors at elapsed_seconds=0. '
                               'Both reference-centered scenes share the same camera, scale and '
                               'orientation. Camera orbit is periodic over 10 seconds. Numeric '
                               'errors are full 3D Euclidean norms, unaffected by camera angle.',
                    animation='Graphical interpolation between saved predictions, not satellite '
                              'motion or an avoidance maneuver. Satellite models are stylized '
                              'and enlarged for visibility; their geometry is not a Swarm model.',
                    generator='generate_3d.py')
    (HERE / 'provenance.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print('Saved 3D GIF and poster in', HERE, flush=True)


if __name__ == '__main__':
    main()
