"""Synchronized probability-dilution cloud and curve, from the guide's example.

Requires numpy, scipy, and Pillow. Run from any working directory.
"""

from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import minimize_scalar
from scipy.stats import ncx2

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
GUIDE = REPO / 'docs/Collision_Avoidance_Simple_Guide.md'
W, H, SS = 1280, 720, 2
BG, WHITE, MUTED = '#08111e', '#eff5ff', '#8d9fb3'
MINT, AMBER, CORAL, BLUE = '#59efbf', '#ffb45e', '#ff8585', '#387d9d'
KMIN, KMAX = 0.02, 10.0
MISS, RADIUS, SIGMA0 = 50., 10., 50.
FRAME_MS = 50
NFRAMES = 240
PEAK_HOLD = (3.8, 5.3)


def rgb(color):
    return tuple(int(color[i:i + 2], 16) for i in (1, 3, 5)) if isinstance(color, str) else tuple(color)


def mix(color, alpha):
    return tuple(round(a * alpha + b * (1 - alpha)) for a, b in zip(rgb(color), rgb(BG)))


def unit(v):
    v = np.array(v, dtype=float)
    return v / np.linalg.norm(v)


def smooth(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def get_font(size, bold=False):
    paths = [Path('/System/Library/Fonts/Supplemental') / ('Arial Bold.ttf' if bold else 'Arial.ttf'),
             Path('/usr/share/fonts/truetype/dejavu') / ('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')]
    for path in paths:
        if path.exists():
            return ImageFont.truetype(str(path), round(size * SS))
    return ImageFont.truetype('DejaVuSans.ttf', round(size * SS))


FONTS = {(size, bold): get_font(size, bold) for size in (14, 15, 17, 18, 20, 22, 24, 28)
         for bold in (False, True)}


def pc(k):
    variance = SIGMA0 ** 2 * np.asarray(k)
    return ncx2.cdf(RADIUS ** 2 / variance, df=2, nc=MISS ** 2 / variance)


OPTIMUM = minimize_scalar(lambda logk: -pc(np.exp(logk)),
                          bounds=(math.log(KMIN), math.log(KMAX)), method='bounded',
                          options={'xatol': 1e-12})
KPEAK = float(np.exp(OPTIMUM.x))
PPEAK = float(pc(KPEAK))
CURVE_K = np.unique(np.r_[np.geomspace(KMIN, KMAX, 501), KPEAK])
CURVE_PC = pc(CURVE_K)


def state(t):
    if t < 0.7:
        return KMIN, 'start'
    if t < PEAK_HOLD[0]:
        p = smooth((t - 0.7) / (PEAK_HOLD[0] - 0.7))
        return float(np.exp(np.log(KMIN) * (1 - p) + np.log(KPEAK) * p)), 'rise'
    if t <= PEAK_HOLD[1]:
        return KPEAK, 'maximum'
    p = smooth((t - PEAK_HOLD[1]) / (10 - PEAK_HOLD[1]))
    return float(np.exp(np.log(KPEAK) * (1 - p) + np.log(KMAX) * p)), 'dilution'


class View:
    def __init__(self):
        self.width, self.height = 650, 450
        self.cx, self.cy = 325, 258
        self.target = np.array([20., 0., 0.])
        self.eye = np.array([250., -450., 480.])
        self.forward = unit(self.target - self.eye)
        self.right = unit(np.cross(self.forward, [0, 0, 1]))
        self.up = np.cross(self.right, self.forward)

    def project(self, points):
        points = np.atleast_2d(points)
        delta = points - self.eye
        depth = delta @ self.forward
        return np.column_stack((self.cx + delta @ self.right * 650 / depth,
                                self.cy - delta @ self.up * 650 / depth)), depth


VIEW = View()
yy, xx = np.mgrid[:VIEW.height, :VIEW.width]
ray = (VIEW.forward + ((xx - VIEW.cx) / 650)[:, :, None] * VIEW.right +
       ((VIEW.cy - yy) / 650)[:, :, None] * VIEW.up)
travel = -VIEW.eye[2] / ray[:, :, 2]
WORLD = VIEW.eye + ray * travel[:, :, None]
FLOOR_R = np.hypot(WORLD[:, :, 0] - 20, WORLD[:, :, 1])
FLOOR_MASK = np.clip((223 - FLOOR_R) * 0.8, 0, 1)


def cloud(k):
    sigma = SIGMA0 * math.sqrt(k)
    im = Image.new('RGB', (VIEW.width * SS, VIEW.height * SS), BG)
    # A fixed perspective floor and a common, nonlinear density brightness scale.
    d2 = (WORLD[:, :, 0] - MISS) ** 2 + WORLD[:, :, 1] ** 2
    density_relative = KMIN / k * np.exp(-d2 / (2 * sigma ** 2))
    brightness = density_relative ** 0.25
    surface = np.empty((*FLOOR_MASK.shape, 3), dtype=float)
    surface[:] = [9, 23, 34]
    surface += brightness[:, :, None] * np.array([14, 63, 65])
    grid_dist = np.minimum(np.abs((WORLD[:, :, 0] + 25) % 50 - 25),
                           np.abs((WORLD[:, :, 1] + 25) % 50 - 25))
    grid = np.exp(-(grid_dist / 0.6) ** 2) * 0.22
    surface = surface * (1 - grid[:, :, None]) + np.array([65, 99, 115]) * grid[:, :, None]
    surface = surface * FLOOR_MASK[:, :, None] + np.array(rgb(BG)) * (1 - FLOOR_MASK[:, :, None])
    im = Image.fromarray(np.clip(surface, 0, 255).astype(np.uint8)).resize(im.size, Image.Resampling.BICUBIC)
    draw = ImageDraw.Draw(im, 'RGBA')

    def line(world, color, width=1, alpha=1):
        points, _ = VIEW.project(world)
        draw.line([tuple(p * SS) for p in points], fill=rgb(color) + (round(255 * alpha),),
                  width=max(1, round(width * SS)), joint='curve')

    for r in (100, 200, 223):
        line([[20 + r * math.cos(a), r * math.sin(a), -0.1]
              for a in np.linspace(0, 2 * math.pi, 100)], '#3a6175', alpha=0.35)

    # A fixed fourth-root density mapping retains visible depth as the cloud widens.
    xmin, xmax = max(-205, MISS - 3.1 * sigma), min(245, MISS + 3.1 * sigma)
    ymin, ymax = max(-225, -3.1 * sigma), min(225, 3.1 * sigma)
    nx, ny = max(37, math.ceil((xmax - xmin) / 8)), max(37, math.ceil((ymax - ymin) / 8))
    xgrid, ygrid = np.meshgrid(np.linspace(xmin, xmax, nx), np.linspace(ymin, ymax, ny))
    u, v = (xgrid - MISS) / sigma, ygrid / sigma
    rel = KMIN / k * np.exp(-(u * u + v * v) / 2)
    vertices = np.stack([xgrid, ygrid, 85 * rel ** 0.25], axis=-1)
    polys = []
    for j in range(vertices.shape[0] - 1):
        for i in range(vertices.shape[1] - 1):
            polygon = vertices[[j, j, j + 1, j + 1], [i, i + 1, i + 1, i]]
            center = polygon.mean(axis=0)
            standardized_r = math.hypot((center[0] - MISS) / sigma, center[1] / sigma)
            radius = math.hypot(center[0] - 20, center[1])
            fade = float(smooth((3.1 - standardized_r) / 0.9) * smooth((218 - radius) / 25))
            if fade < 0.001:
                continue
            n = unit(np.cross(polygon[1] - polygon[0], polygon[3] - polygon[0]))
            shade = 0.46 + 0.54 * max(0, np.dot(n, unit([-0.4, -0.7, 1.3])))
            level = float(rel[j:j + 2, i:i + 2].mean()) ** 0.25
            color = np.array([18, 57, 80]) + level * np.array([82, 176, 142])
            color = tuple(np.clip(color * shade, 0, 255).astype(int))
            projected, depth = VIEW.project(polygon)
            alpha = round(255 * min(0.92, 0.3 + 0.65 * level) * fade)
            polys.append((depth.mean(), projected, color + (alpha,)))
    for _, points, color in sorted(polys, key=lambda x: -x[0]):
        draw.polygon([tuple(p * SS) for p in points], fill=color)
    # One and two sigma contours make expanding width readable at low density.
    for level, alpha in ((1, 0.8), (2, 0.45)):
        points = []
        for angle in np.linspace(0, 2 * math.pi, 161):
            x, y = MISS + sigma * level * math.cos(angle), sigma * level * math.sin(angle)
            z = 85 * (KMIN / k * math.exp(-level * level / 2)) ** 0.25
            if math.hypot(x - 20, y) > 219:
                if len(points) > 1:
                    line(points, '#80e9d9', 0.85, alpha)
                points = []
            else:
                points.append([x, y, z])
        if len(points) > 1:
            line(points, '#80e9d9', 0.85, alpha)

    # Fixed physical collision disk. Draw last so its footprint remains visible.
    ring = [[RADIUS * math.cos(a), RADIUS * math.sin(a), 0.5]
            for a in np.linspace(0, 2 * math.pi, 97)]
    projected, _ = VIEW.project(ring)
    draw.polygon([tuple(p * SS) for p in projected], fill=rgb(CORAL) + (48,))
    line(ring, CORAL, 1.8)
    mean, _ = VIEW.project([[MISS, 0, 0.5]])
    x, y = mean[0]
    draw.polygon([(x * SS, (y - 5) * SS), ((x + 5) * SS, y * SS),
                  (x * SS, (y + 5) * SS), ((x - 5) * SS, y * SS)], fill=rgb(WHITE) + (255,))
    return im


GX0, GX1, GY0, GY1 = 782, 1210, 202, 548
YMAX = 0.0165


def graph_xy(k, probability):
    x = GX0 + np.log(np.asarray(k) / KMIN) / np.log(KMAX / KMIN) * (GX1 - GX0)
    y = GY1 - np.asarray(probability) / YMAX * (GY1 - GY0)
    return np.column_stack((np.atleast_1d(x), np.atleast_1d(y)))


def render_state(t, k, phase):
    im = Image.new('RGB', (W * SS, H * SS), BG)
    im.paste(cloud(k), (20 * SS, 139 * SS))
    draw = ImageDraw.Draw(im, 'RGBA')

    def text(x, y, value, size=18, color=WHITE, bold=False, anchor='ma', alpha=1):
        if alpha <= 0:
            return
        draw.text((x * SS, y * SS), value, font=FONTS[size, bold],
                  fill=rgb(color) + (round(alpha * 255),), anchor=anchor)

    def line(points, color, width=1, alpha=1):
        draw.line([tuple(np.array(point) * SS) for point in points],
                  fill=rgb(color) + (round(alpha * 255),), width=max(1, round(width * SS)), joint='curve')

    text(335, 75, 'Probability cloud', 28, bold=True)
    text(997, 75, 'Collision probability', 28, bold=True)
    line([(712, 84), (712, 631)], '#213747', alpha=0.8)
    # Minimal legend, stationary through the whole animation.
    text(196, 137, 'Collision region', 15, CORAL)
    text(443, 137, 'Fixed mean', 15, WHITE)
    mean, _ = VIEW.project([[MISS, 0, 0.5]])
    disk, _ = VIEW.project([[0, 0, 0.5]])
    text(disk[0, 0] + 20 - 55, disk[0, 1] + 139 + 23, '10 m', 14, CORAL)
    text(mean[0, 0] + 20 + 35, mean[0, 1] + 139 + 23, '50 m', 14, MUTED)
    sigma = SIGMA0 * math.sqrt(k)
    text(335, 600, f'σ = {sigma:.1f} m', 24, MINT, bold=True)

    peak_x, peak_y = graph_xy(KPEAK, PPEAK)[0]
    draw.rectangle((peak_x * SS, GY0 * SS, GX1 * SS, GY1 * SS),
                   fill=rgb(AMBER) + (9,))
    text((peak_x + GX1) / 2, GY0 + 12, 'Dilution', 15, AMBER)
    for value in (0, 0.005, 0.01, 0.015):
        y = graph_xy(KMIN, value)[0, 1]
        line([(GX0, y), (GX1, y)], '#233b4e', 0.8, 0.8)
        text(GX0 - 18, y - 9, f'{100 * value:g}%', 15, MUTED, anchor='ra')
    for value in (0.02, 0.1, 0.5, 2, 10):
        x = graph_xy(value, 0)[0, 0]
        line([(x, GY0), (x, GY1)], '#203346', 0.7, 0.6)
        text(x, GY1 + 14, f'{value:g}', 15, MUTED)
    line([(GX0, GY0), (GX0, GY1), (GX1, GY1)], '#6a8397', 1, 0.7)
    text((GX0 + GX1) / 2, 600, 'Covariance scale k', 18, MUTED)
    curve = graph_xy(CURVE_K, CURVE_PC)
    line(curve, '#46606f', 2, 0.8)
    active = np.r_[CURVE_K[CURVE_K < k], k]
    active_points = graph_xy(active, pc(active))
    left = active <= KPEAK
    if np.count_nonzero(left) > 1:
        line(active_points[left], MINT, 3)
    if k > KPEAK:
        right = np.r_[KPEAK, active[~left]]
        line(graph_xy(right, pc(right)), AMBER, 3)
    probability = float(pc(k))
    x, y = graph_xy(k, probability)[0]
    color = AMBER if k > KPEAK * (1 + 1e-8) else MINT
    # Guides and a halo keep the moving point easy to follow.
    for start in np.arange(y + 9, GY1, 11):
        line([(x, start), (x, min(start + 5, GY1))], color, 1, 0.55)
    for radius, alpha in ((19, 0.045), (13, 0.10), (8, 0.2)):
        draw.ellipse(((x - radius) * SS, (y - radius) * SS,
                      (x + radius) * SS, (y + radius) * SS), fill=rgb(color) + (round(alpha * 255),))
    draw.ellipse(((x - 5) * SS, (y - 5) * SS, (x + 5) * SS, (y + 5) * SS), fill=rgb(color) + (255,))
    label = f'{100 * probability:.2f}%' if probability >= 1e-5 else '<0.001%'
    anchor, label_x = ('la', x + 14) if x < GX1 - 90 else ('ra', x - 14)
    text(label_x, y - 13, label, 20, color, bold=True, anchor=anchor)
    text(997, 137, f'k = {k:.3g}', 18, color)
    if phase == 'maximum':
        pulse = 11 + 2 * math.sin(2 * math.pi * (t - PEAK_HOLD[0]) / 0.8)
        draw.ellipse(((x - pulse) * SS, (y - pulse) * SS,
                      (x + pulse) * SS, (y + pulse) * SS), outline=rgb(WHITE) + (180,), width=SS)
        text(x, y - 47, 'Maximum', 17, WHITE, bold=True)
    text(640, 680, 'Illustrative model · fixed miss distance 50 m · collision radius 10 m', 15, MUTED)
    return im.resize((W, H), Image.Resampling.LANCZOS)


def render(t):
    k, phase = state(t)
    frame = render_state(t, k, phase)
    if t > 11:
        fade = smooth((t - 11) / 0.95)
        frame = Image.blend(frame, render_state(0, KMIN, 'start'), float(fade))
    return frame


def main():
    # Independent collision-disk quadrature cross-check, using the repository method.
    sys.path.insert(0, str(REPO))
    from collision_probability.probability import collision_probability
    for k in (KMIN, 0.1, KPEAK, 1, KMAX):
        calculated = collision_probability(np.array([MISS, 0]), np.eye(2) * SIGMA0 ** 2 * k,
                                           RADIUS, rtol=1e-7, atol=1e-13)['pc']
        assert np.isclose(calculated, pc(k), rtol=1e-6, atol=1e-12)
    poster = render(4.5)
    samples = Image.new('RGB', (W, H * 3))
    for i, t in enumerate((0, 4.5, 9.5)):
        samples.paste(render(t), (0, i * H))
    palette = samples.quantize(colors=248, method=Image.Quantize.MEDIANCUT)
    extras = [MINT, AMBER, CORAL, WHITE, MUTED, BG, BLUE, '#80e9d9']
    palette.putpalette(palette.getpalette()[:248 * 3] + [v for color in extras for v in rgb(color)])
    frames = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i, frame in enumerate(pool.map(render, np.arange(NFRAMES) * FRAME_MS / 1000)):
            frames.append(frame.quantize(palette=palette, dither=Image.Dither.FLOYDSTEINBERG))
            if i % 40 == 0:
                print(f'Rendered {i}/{NFRAMES} frames', flush=True)
    frames[0].save(HERE / 'probability-dilution.gif', save_all=True, append_images=frames[1:],
                   duration=FRAME_MS, loop=0, disposal=1, optimize=True)
    poster.save(HERE / 'probability-dilution-poster.png')
    with (HERE / 'probability-sweep.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['covariance_scale_k', 'sigma_m', 'collision_probability'])
        writer.writerows(zip(CURVE_K, SIGMA0 * np.sqrt(CURVE_K), CURVE_PC))
    provenance = dict(source='docs/Collision_Avoidance_Simple_Guide.md, Section 7 illustrative example',
                      source_sha256=hashlib.sha256(GUIDE.read_bytes()).hexdigest(),
                      mean_m=[MISS, 0], base_covariance_m2=[[SIGMA0 ** 2, 0], [0, SIGMA0 ** 2]],
                      collision_radius_m=RADIUS, covariance_scale_range=[KMIN, KMAX],
                      numerical_peak_k=KPEAK, numerical_peak_pc=PPEAK,
                      peak_sigma_m=SIGMA0 * math.sqrt(KPEAK),
                      duration_seconds=12, fps=20, size_pixels=[W, H],
                      pause_at_maximum_seconds=PEAK_HOLD[1] - PEAK_HOLD[0],
                      computation='Exact noncentral chi-square CDF for an isotropic 2D Gaussian, '
                                  'independently cross-checked against repository collision-disk quadrature.',
                      display='Fixed perspective and spatial scale. Surface height and brightness are proportional '
                              'to fourth-root density for visibility; '
                              'both mappings are fixed across frames. Contours are at one and two sigma. '
                              'Cloud clips at the fixed viewport. Only k changes; mean and collision disk '
                              'are fixed. Right-hand graph and marker use exact numerical Pc.',
                      interpretation='Illustrative probability-dilution demonstration from the guide, '
                                     'not an additional result on the Swarm encounter. Lower probability '
                                     'under increasing covariance does not establish a safer encounter.')
    (HERE / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(f'Saved {HERE / "probability-dilution.gif"}; peak k={KPEAK:.6f}, Pc={PPEAK:.8f}', flush=True)


if __name__ == '__main__':
    main()
