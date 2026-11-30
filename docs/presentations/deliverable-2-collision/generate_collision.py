"""Data-derived 3D encounter comparison. Requires Pillow, numpy and scipy.

Reuses the procedural spacecraft renderer from deliverable 1. No remote assets.
"""

import csv
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / 'deliverable-1-correction'))
import generate_3d as renderer
import cinematic_renderer as cinema

SOURCE = REPO / 'experiments/encounter_train_test/forecast_trajectories.csv'
SUMMARY = REPO / 'experiments/encounter_train_test/summary.json'
W, H, SS = 1280, 720, 2
BG, WHITE, MUTED = renderer.BG, renderer.WHITE, renderer.MUTED
ORANGE, GREEN, CORAL = renderer.ORANGE, renderer.GREEN, '#ff8585'
TIMING = [70, 70, 60] * 50
FONT = renderer.core.font
FONTS = {size: FONT(size, True) for size in [24, 28, 42, 46]}


def load():
    summary = json.loads(SUMMARY.read_text())
    with SOURCE.open() as file:
        rows = list(csv.DictReader(file))
    times = np.array([float(r['elapsed_seconds']) for r in rows])
    methods = []
    for name, key, color in [('SGP4', 'sgp4_frozen_covariance', ORANGE),
                             ('Ours', 'corrected_projected', GREEN),
                             ('GPS reference', 'reference', WHITE)]:
        curves = []
        for satellite in ('a', 'c'):
            positions = np.array([[float(row[f'swarm_{satellite}_{key}_{axis}_m'])
                                   for axis in 'xyz'] for row in rows])
            curves.append(CubicSpline(times, positions, extrapolate=False))
        result = (summary['ground_truth'] if key == 'reference' else
                  summary['encounter_results'][key])['closest_approach']
        tca = result['elapsed_seconds']

        def relative(t):
            return curves[1](t) - curves[0](t)

        minimum = minimize_scalar(lambda t: float(np.dot(relative(t), relative(t))),
                                  bounds=(tca - 0.5, tca + 0.5), method='bounded',
                                  options={'xatol': 1e-11})
        assert minimum.success
        distance = float(np.linalg.norm(relative(tca)))
        assert abs(distance - result['miss_distance_m']) < 1e-5
        assert abs(np.sqrt(minimum.fun) - distance) < 1e-5
        methods.append(dict(name=name, key=key, color=color, curves=curves, tca=tca,
                            miss=distance, collision=distance <= summary['combined_radius_m']))
    assert [m['collision'] for m in methods] == [False, True, True]
    # One rigid rotation for all views; X follows reference relative velocity,
    # Y follows the uncorrected closest-approach offset, and Z completes the basis.
    a, c = methods[2]['curves']
    x = renderer.unit(c(methods[2]['tca'], 1) - a(methods[2]['tca'], 1))
    raw_a, raw_c = methods[0]['curves']
    miss = raw_c(methods[0]['tca']) - raw_a(methods[0]['tca'])
    y = renderer.unit(miss - x * np.dot(miss, x))
    z = np.cross(x, y)
    basis = np.column_stack((x, y, z))
    assert np.allclose(basis.T @ basis, np.eye(3), atol=1e-12)
    return methods, basis, summary['combined_radius_m']


METHODS, BASIS, THRESHOLD = load()


def positions(method, tau):
    a, c = method['curves']
    relative = (c(method['tca'] + tau) - a(method['tca'] + tau)) @ BASIS
    return -relative / 2, relative / 2


def render_state(t, tau, reveal):
    im = cinema.BACKGROUND.copy()
    draw = ImageDraw.Draw(im)

    def text(x, y, value, size=18, color=WHITE, anchor='ma', alpha=1, bold=False):
        if alpha <= 0.001:
            return
        font = FONTS[size] if bold else renderer.core.FONTS[size, False]
        draw.text((x * SS, y * SS), value, font=font,
                  fill=renderer.blend(color, alpha), anchor=anchor)

    for x in (426.5, 853.5):
        draw.line([(x * SS, 76 * SS), (x * SS, 650 * SS)],
                  fill=renderer.blend('#223647', 0.8), width=SS)
    for method, cx in zip(METHODS, (213, 640, 1067)):
        color = method['color']
        text(cx, 88, method['name'], 28, color, bold=True)
        draw.line([((cx - 16) * SS, 134 * SS), ((cx + 16) * SS, 134 * SS)],
                  fill=renderer.blend(color, 0.65), width=2 * SS)
        scene = cinema.Scene(t, cx, color, reveal if method['collision'] else 0)
        paths = [np.array([positions(method, value)[i] for value in np.linspace(-0.9, 0.9, 65)])
                 for i in range(2)]
        for path in paths:
            scene.line(path, color, 1.2, 0.25)
        current = positions(method, tau)
        if reveal > 0 and not method['collision']:
            renderer.dashed(scene, current[0], current[1], color, reveal * 0.65)
        for i, point in enumerate(current):
            trail = [positions(method, value)[i] for value in np.linspace(-0.9, tau, 30)]
            scene.glow_line(trail, color, 1.8, 0.9)
            cinema.spacecraft(scene, point, i, color)
        if reveal > 0 and method['collision']:
            cinema.contact(scene, t, reveal)
        scene.draw_stage(im)
        scene.draw_bloom(im)
        scene.draw(draw)
        distance = float(np.linalg.norm(current[1] - current[0]))
        text(cx, 555, f'{distance:.2f} m', 46, color, bold=True)
        text(cx, 618, 'COLLISION' if method['collision'] else 'MISS', 24,
             CORAL if method['collision'] else ORANGE, alpha=reveal, bold=True)

    text(640, 687, '10 m collision threshold · constructed case · satellite models enlarged',
         15, MUTED)
    return im.resize((W, H), Image.Resampling.LANCZOS)


def render(t):
    progress = renderer.core.smooth((t - 0.8) / 3.2)
    tau = -0.9 * (1 - progress)
    reveal = renderer.core.smooth((t - 3.9) / 0.35)
    frame = render_state(t, tau, reveal)
    if t > 8.8:
        fade = renderer.core.smooth((t - 8.8) / 1.1)
        frame = Image.blend(frame, render_state(t, -0.9, 0), fade)
    return frame


def main():
    poster = render(6)
    swatches = Image.new('RGB', (W, H * 4))
    for i, t in enumerate((0, 2.5, 6)):
        swatches.paste(render(t), (0, H * i))
    # Give the small spacecraft enough palette weight to retain metallic tones.
    for i, cx in enumerate((213, 640, 1067)):
        detail = poster.crop((cx - 95, 260, cx + 95, 425)).resize((426, H))
        swatches.paste(detail, (i * 426, H * 3))
    palette = swatches.quantize(colors=248, method=Image.Quantize.MEDIANCUT)
    accents = [ORANGE, GREEN, CORAL, WHITE, MUTED, BG, '#ff8c8e', '#365d7d']
    reserved = [int(color[j:j + 2], 16) for color in accents for j in (1, 3, 5)]
    palette.putpalette(palette.getpalette()[:248 * 3] + reserved)
    frames, elapsed, times = [], 0, []
    for duration in TIMING:
        times.append(elapsed / 1000)
        elapsed += duration
    # Shared palette and deterministic frame order keep the loop consistent.
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i, frame in enumerate(pool.map(render, times)):
            frames.append(frame.quantize(palette=palette, dither=Image.Dither.FLOYDSTEINBERG))
            if i % 30 == 0:
                print(f'Rendered {i}/{len(TIMING)} frames', flush=True)
    frames[0].save(HERE / 'collision-comparison.gif', save_all=True, append_images=frames[1:],
                   duration=TIMING, loop=0, optimize=True, disposal=1)
    poster.save(HERE / 'collision-comparison-poster.png')
    metadata = dict(source_csv=str(SOURCE.relative_to(REPO)),
                    source_csv_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                    source_summary=str(SUMMARY.relative_to(REPO)),
                    source_summary_sha256=hashlib.sha256(SUMMARY.read_bytes()).hexdigest(),
                    duration_seconds=10, fps=15, frame_timing_ms=[70, 70, 60],
                    size_pixels=[W, H], combined_collision_distance_m=THRESHOLD,
                    encounters=[{k: m[k] for k in ['name', 'key', 'tca', 'miss', 'collision']}
                                for m in METHODS],
                    geometry='Cubic splines through saved GCRS positions. Each view subtracts '
                             'its pair midpoint at each sample, preserving relative geometry, '
                             'then applies the same fixed orthonormal rotation and perspective '
                             'camera. All panels use the same spatial scale. Each method is '
                             'synchronized to its own closest approach, and the physical '
                             'interval [-0.9, 0] seconds is slowed and held at closest approach.',
                    visual_style='Beveled spacecraft meshes, metallic surface shading, projected soft shadows, '
                                 'extruded perspective stages, bloom trails, spatial contact rings and periodic camera dolly.',
                    interpretation='Collision means minimum center separation <= 10 m under '
                                   'the illustrative 5 m radius per object. This is a constructed '
                                   'time-shifted encounter, not an observed historical collision. '
                                   'Corrected mean geometry is not a 100% collision probability. '
                                   'Enlarged stylized satellite meshes are markers, not the '
                                   'collision test. No impact or post-impact dynamics are modeled.')
    (HERE / 'provenance.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print('Saved', HERE / 'collision-comparison.gif', flush=True)


if __name__ == '__main__':
    main()
