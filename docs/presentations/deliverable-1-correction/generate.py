"""Rebuild the minimal, data-derived presentation GIF (requires Pillow).

Run from any directory: python generate.py
Only the update between saved predictions is animated; this is not a maneuver.
"""

import csv
import hashlib
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SOURCE = REPO / 'experiments/encounter_train_test/forecast_trajectories.csv'
W, H, SS = 1280, 720, 2
FRAME_MS = [70, 70, 60] * 40  # Exact 8-second loop, 120 frames.
BG = '#09121e'
WHITE = '#eef5fc'
MUTED = '#8d9fb3'
GRID = '#213445'
ORANGE = '#ffb45e'
GREEN = '#59efbf'


def font(size, bold=False):
    filename = 'Arial Bold.ttf' if bold else 'Arial.ttf'
    candidates = [Path('/System/Library/Fonts/Supplemental') / filename,
                  Path('/usr/share/fonts/truetype/dejavu') /
                  ('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')]
    for candidate in candidates:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size * SS)
    return ImageFont.truetype('DejaVuSans.ttf', size * SS)


FONTS = {(size, bold): font(size, bold) for size, bold in
         [(42, True), (22, True), (18, False), (15, False),
          (56, True), (28, True), (20, True)]}


def mix(color, opacity):
    fg = tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))
    bg = tuple(int(BG[i:i + 2], 16) for i in (1, 3, 5))
    return tuple(round(a * opacity + b * (1 - opacity)) for a, b in zip(fg, bg))


def norm(vector):
    return math.sqrt(sum(x * x for x in vector))


def smooth(value):
    value = max(0, min(1, value))
    return value * value * (3 - 2 * value)


def load_data():
    rows = list(csv.DictReader(SOURCE.open()))
    center = min(rows, key=lambda row: abs(float(row['elapsed_seconds'])))
    assert float(center['elapsed_seconds']) == 0
    satellites = []
    for letter in ('a', 'c'):
        def residual(row, method):
            return [float(row[f'swarm_{letter}_{method}_{axis}_m']) -
                    float(row[f'swarm_{letter}_reference_{axis}_m'])
                    for axis in 'xyz']
        raw = residual(center, 'sgp4_frozen_covariance')
        corrected = residual(center, 'corrected_projected')
        raw_error, corrected_error = norm(raw), norm(corrected)
        # The plane contains both center residuals, preserving both distances.
        e1 = [x / raw_error for x in raw]
        parallel = sum(x * y for x, y in zip(corrected, e1))
        orthogonal = [x - parallel * y for x, y in zip(corrected, e1)]
        perpendicular = norm(orthogonal)
        assert perpendicular > 0
        improved = sum(norm(residual(row, 'corrected_projected')) <
                       norm(residual(row, 'sgp4_frozen_covariance')) for row in rows)
        assert improved == len(rows)
        satellites.append(dict(name=f'Swarm {letter.upper()}', raw_vector=raw,
                               corrected_vector=corrected, raw=raw_error,
                               corrected=corrected_error, xy=(parallel, perpendicular),
                               reduction=100 * (1 - corrected_error / raw_error)))
    return satellites


SATELLITES = load_data()


def render(t):
    im = Image.new('RGB', (W * SS, H * SS), BG)
    d = ImageDraw.Draw(im)

    def text(x, y, content, size=18, color=WHITE, bold=False, anchor='la', opacity=1):
        d.text((x * SS, y * SS), content, font=FONTS[size, bold],
               fill=mix(color, opacity), anchor=anchor)

    def line(points, color, width=1, opacity=1):
        d.line([(x * SS, y * SS) for x, y in points], fill=mix(color, opacity),
               width=max(1, round(width * SS)))

    def circle(x, y, radius, color, width=1, fill=False, opacity=1):
        box = [(x - radius) * SS, (y - radius) * SS,
               (x + radius) * SS, (y + radius) * SS]
        d.ellipse(box, fill=mix(color, opacity) if fill else None,
                  outline=None if fill else mix(color, opacity), width=width * SS)

    def square(x, y, color, opacity=1):
        d.rectangle([(x - 6) * SS, (y - 6) * SS, (x + 6) * SS, (y + 6) * SS],
                    fill=mix(color, opacity))

    def diamond(x, y):
        d.polygon([(x * SS, (y - 6) * SS), ((x + 6) * SS, y * SS),
                   (x * SS, (y + 6) * SS), ((x - 6) * SS, y * SS)], fill=WHITE)

    progress = smooth((t - 1.15) / 2.15)
    visibility = 1 - smooth((t - 7.15) / 0.8)
    reveal = smooth((t - 3.15) / 0.5) * visibility

    text(64, 43, 'Trajectory correction', 42, bold=True)
    text(66, 101, 'Position error at crossing', 18, MUTED)
    square(820, 70, ORANGE)
    text(837, 58, 'SGP4', 18, ORANGE)
    circle(945, 70, 6, GREEN, fill=True)
    text(961, 58, 'Corrected', 18, GREEN)
    diamond(1101, 70)
    text(1117, 58, 'Reference', 18)

    line([(640, 176), (640, 638)], GRID)
    for satellite, cx in zip(SATELLITES, (329, 951)):
        cy = 366
        text(cx, 149, satellite['name'], 22, bold=True, anchor='ma')
        # Same scale in both panels, 0.47 px per metre; no exaggerated accuracy.
        scale = 0.47
        for r in (47, 94, 141, 188):
            circle(cx, cy, r, GRID)
        line([(cx - 199, cy), (cx + 199, cy)], GRID)
        line([(cx, cy - 150), (cx, cy + 150)], GRID)
        theta = math.radians(-35)

        def project(u, v):
            return (cx + scale * (u * math.cos(theta) - v * math.sin(theta)),
                    cy + scale * (u * math.sin(theta) + v * math.cos(theta)))

        original = project(satellite['raw'], 0)
        corrected = project(*satellite['xy'])
        moving = tuple(a + progress * (b - a) for a, b in zip(original, corrected))
        line([(cx, cy), original], ORANGE, 2, 0.45)
        square(*original, ORANGE)
        text(original[0] + 14, original[1] - 8, f"{satellite['raw']:.0f} m",
             18, ORANGE)
        # The moving green marker is a prediction update, not satellite motion.
        if progress > 0 and visibility > 0:
            line([original, moving], GREEN, 3, 0.55 * visibility)
            for radius, alpha in ((22, 0.06), (15, 0.11), (9, 0.22)):
                circle(*moving, radius, GREEN, fill=True, opacity=alpha * visibility)
            circle(*moving, 6, GREEN, fill=True, opacity=visibility)
        circle(cx, cy, 13, WHITE, opacity=0.65)
        diamond(cx, cy)
        text(cx, cy + 24, 'Reference', 15, MUTED, anchor='ma')

        # Persistent side-by-side measured endpoints; no invented interim error.
        x = cx - 221
        text(x, 567, f"{satellite['raw']:.0f} m", 56, ORANGE, bold=True)
        line([(cx - 16, 598), (cx + 28, 598)], MUTED, 2)
        line([(cx + 19, 590), (cx + 28, 598), (cx + 19, 606)], MUTED, 2)
        text(cx + 50, 567, f"{satellite['corrected']:.2f} m", 56, GREEN,
             bold=True, opacity=reveal)
        text(cx, 638, f"{satellite['reduction']:.1f}% less error", 20, GREEN,
             bold=True, anchor='ma', opacity=reveal)

    # A short phase label distinguishes graphical interpolation from orbital motion.
    if 0.08 < progress < 1 and t < 3.3:
        text(640, 683, 'Prediction update', 15, MUTED, anchor='ma')
    else:
        text(640, 683, 'Constructed Swarm A/C case', 15, MUTED, anchor='ma')
    return im.resize((W, H), Image.Resampling.LANCZOS)


def main():
    # One palette prevents color flicker and reserves the full green/orange range.
    poster = render(5)
    palette = poster.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    frames = []
    elapsed = 0
    for duration in FRAME_MS:
        frame = render(elapsed / 1000)
        frames.append(frame.quantize(palette=palette, dither=Image.Dither.NONE))
        elapsed += duration
    frames[0].save(HERE / 'trajectory-correction.gif', save_all=True,
                   append_images=frames[1:], duration=FRAME_MS, loop=0,
                   optimize=True, disposal=1)
    poster.save(HERE / 'trajectory-correction-poster.png')
    provenance = json.loads((HERE / 'provenance.json').read_text())
    provenance.update(source_csv_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                      duration_seconds=8, fps=15, size_pixels=[W, H],
                      frame_timing_ms=[70, 70, 60],
                      projection='Fixed 2D planes contain the original and corrected '
                                 '3D residuals at elapsed_seconds=0. Both panels use '
                                 '0.47 pixels/metre. Reference is centered. Movement '
                                 'between endpoints is a graphical prediction update, '
                                 'not orbital motion. All readouts are measured endpoints.')
    (HERE / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print('Created GIF and poster in', HERE)
    for satellite in SATELLITES:
        print(satellite['name'], satellite['raw'], satellite['corrected'])


if __name__ == '__main__':
    main()
