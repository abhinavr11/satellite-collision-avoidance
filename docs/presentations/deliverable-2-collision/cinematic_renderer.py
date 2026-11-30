"""Procedural shaded meshes, perspective stage, bloom, and projected shadows.

All effects are decorative; satellite center positions come from the data.
"""

import itertools
import math

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

import generate_3d as base

SS = base.SS
BG = base.BG


class Scene(base.Scene):
    def __init__(self, t, cx, color, contact=0):
        super().__init__(t, cx)
        self.cy = 347
        focus = base.core.smooth((t - 1.8) / 2.4) * (1 - base.core.smooth((t - 8.8) / 1.1))
        yaw = math.radians(-67 + 11 * math.sin(2 * math.pi * t / 10))
        elevation = math.radians(40 + 4 * math.cos(2 * math.pi * t / 10))
        distance = 665 - 78 * focus
        self.target = np.array([0., 0., -10.])
        self.eye = self.target + distance * np.array(
            [math.cos(yaw) * math.cos(elevation), math.sin(yaw) * math.cos(elevation),
             math.sin(elevation)])
        self.forward = base.unit(self.target - self.eye)
        self.right = base.unit(np.cross(self.forward, [0, 0, 1]))
        self.up = np.cross(self.right, self.forward)
        self.color, self.contact = color, contact
        self.world_faces, self.blooms = [], []

    def face(self, points, color, opacity=1, outline=None, luminous=False, metal=0.5):
        points = np.array(points, dtype=float)
        self.world_faces.append(points)
        n = base.unit(np.cross(points[1] - points[0], points[2] - points[0]))
        center = points.mean(axis=0)
        view = base.unit(self.eye - center)
        if np.dot(n, view) <= 0:
            return
        key = base.unit([-0.6, -0.75, 1.3])
        rim = base.unit([0.7, 0.6, 0.4])
        diffuse = 0.28 + 0.72 * max(0, np.dot(n, key))
        specular = max(0, np.dot(n, base.unit(key + view))) ** (24 if metal < 0.8 else 60)
        rimlight = max(0, np.dot(n, rim)) ** 3
        lighting = (base.rgb(color) * diffuse + np.array([45, 75, 105]) * rimlight * 0.35 +
                    np.array([205, 205, 190]) * specular * metal)
        if self.contact:
            distance = np.linalg.norm(center)
            if distance > 0.1:
                amount = max(0, np.dot(n, -center / distance)) / (1 + (distance / 25) ** 2)
                lighting += np.array([65, 18, 15]) * amount * self.contact
        if luminous:
            lighting = 0.72 * lighting + 0.28 * base.rgb(color)
        projected, depth = self.project(points)
        self.items.append((float(depth.mean()), 'face', projected,
                           base.blend(lighting, opacity),
                           base.blend(outline, opacity) if outline else None))

    def glow_line(self, points, color, width=1.4, alpha=1):
        points = np.array(points)
        if len(points) < 2:
            return
        projected, _ = self.project(points)
        self.blooms.append((projected, color, alpha))
        self.line(points, color, width, alpha)

    def draw_bloom(self, im):
        layer = Image.new('RGBA', im.size)
        draw = ImageDraw.Draw(layer)
        for points, color, alpha in self.blooms:
            draw.line([tuple(point * SS) for point in points],
                      fill=tuple(base.rgb(color).astype(int)) + (round(50 * alpha),), width=7 * SS)
        layer = layer.filter(ImageFilter.GaussianBlur(4 * SS))
        im.paste(layer, (0, 0), layer)

    def draw_stage(self, im):
        """Ray/plane intersections give a shaded perspective surface and its grid."""
        draw = ImageDraw.Draw(im)
        radius, top, bottom = 137, -38, -45
        # A real extruded rim, with brighter front edges and dark side faces.
        for i in range(96):
            a, b = 2 * math.pi * i / 96, 2 * math.pi * (i + 1) / 96
            normal = np.array([math.cos((a + b) / 2), math.sin((a + b) / 2), 0])
            if np.dot(normal, self.eye) < 0:
                continue
            vertices = [[radius * math.cos(a), radius * math.sin(a), bottom],
                        [radius * math.cos(b), radius * math.sin(b), bottom],
                        [radius * math.cos(b), radius * math.sin(b), top],
                        [radius * math.cos(a), radius * math.sin(a), top]]
            points, _ = self.project(vertices)
            shade = 0.3 + 0.6 * max(0, np.dot(normal, base.unit([-0.6, -0.75, 1.3])))
            draw.polygon([tuple(p * SS) for p in points], fill=base.blend(base.rgb('#244258') * shade))

        left, upper = round(self.cx - 208), 195
        width, height = 416, 355
        yy, xx = np.mgrid[upper:upper + height, left:left + width]
        u, v = (xx - self.cx) / 780, (self.cy - yy) / 780
        direction = (self.forward[None, None, :] + u[:, :, None] * self.right +
                     v[:, :, None] * self.up)
        travel = (top - self.eye[2]) / direction[:, :, 2]
        world = self.eye + direction * travel[:, :, None]
        x, y = world[:, :, 0], world[:, :, 1]
        radial = np.sqrt(x * x + y * y)
        edge = np.clip((radius - radial) * 1.5, 0, 1)
        light = np.exp(-((x + 55) ** 2 + (y + 30) ** 2) / 145 ** 2)
        pixels = np.zeros((height, width, 4), dtype=np.uint8)
        surface = (np.array([9., 23., 33.])[None, None, :] +
                   light[:, :, None] * np.array([9., 18., 24.]))
        # Faint world-space grid and range rings stay on the surface.
        grid = np.minimum(np.abs((x + 22.5) % 45 - 22.5), np.abs((y + 22.5) % 45 - 22.5))
        grid_alpha = np.exp(-(grid / 0.52) ** 2) * 0.36
        ring_dist = np.minimum.reduce([np.abs(radial - r) for r in [45, 90, 134]])
        grid_alpha = np.maximum(grid_alpha, np.exp(-(ring_dist / 0.5) ** 2) * 0.43)
        surface = surface * (1 - grid_alpha[:, :, None]) + np.array([54, 88, 107]) * grid_alpha[:, :, None]
        aura = np.exp(-(radial / 65) ** 2) * 0.075
        surface += aura[:, :, None] * base.rgb(self.color)
        if self.contact:
            surface += np.exp(-(radial / 38) ** 2)[:, :, None] * np.array([28, 7, 6]) * self.contact
        pixels[:, :, :3] = np.clip(surface, 0, 255).astype(np.uint8)
        pixels[:, :, 3] = (255 * edge).astype(np.uint8)
        surface_image = Image.fromarray(pixels).resize((width * SS, height * SS), Image.Resampling.BICUBIC)
        im.paste(surface_image, (left * SS, upper * SS), surface_image)

        # Project each actual mesh polygon along the key light onto the floor.
        mask = Image.new('L', im.size)
        md = ImageDraw.Draw(mask)
        light_dir = np.array([-0.6, -0.75, 1.3])
        for vertices in self.world_faces:
            shadow = vertices - (vertices[:, 2:3] - top) / light_dir[2] * light_dir
            points, _ = self.project(shadow)
            md.polygon([tuple(p * SS) for p in points], fill=145)
        mask = mask.filter(ImageFilter.GaussianBlur(3.5 * SS))
        clip = Image.new('L', im.size)
        clip.paste(surface_image.getchannel('A'), (left * SS, upper * SS))
        mask = ImageChops.multiply(mask, clip)
        im.paste(Image.new('RGB', im.size, '#020813'), (0, 0), mask)
        # Add a thin colored rim after shadowing, in perspective.
        rim = [[136 * math.cos(a), 136 * math.sin(a), top + 0.3]
               for a in np.linspace(0, 2 * math.pi, 129)]
        screen, _ = self.project(rim)
        draw = ImageDraw.Draw(im)
        draw.line([tuple(p * SS) for p in screen], fill=base.blend(self.color, 0.19), width=SS)


def polygon(scene, transform, points, center, color, **kwargs):
    points = np.array(points, dtype=float)
    n = np.cross(points[1] - points[0], points[2] - points[0])
    if np.dot(n, points.mean(axis=0) - center) < 0:
        points = points[::-1]
    scene.face(transform(points), color, **kwargs)


def bevel_box(scene, transform, center, dimensions, bevel, color, metal=0.5):
    center, h = np.array(center), np.array(dimensions) / 2
    inner = h - bevel
    # Six flat faces, twelve beveled edges, and eight clipped corners.
    for axis in range(3):
        other = [i for i in range(3) if i != axis]
        for sign in (-1, 1):
            vertices = []
            for u, v in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
                p = np.zeros(3); p[axis] = sign * h[axis]
                p[other[0]], p[other[1]] = u * inner[other[0]], v * inner[other[1]]
                vertices.append(p + center)
            polygon(scene, transform, vertices, center, color, metal=metal)
    for first, second in [(0, 1), (0, 2), (1, 2)]:
        remaining = 3 - first - second
        for a, b in itertools.product((-1, 1), repeat=2):
            vertices = []
            for swap, end in [(0, -1), (1, -1), (1, 1), (0, 1)]:
                p = np.zeros(3)
                p[first] = a * (h[first] if not swap else inner[first])
                p[second] = b * (inner[second] if not swap else h[second])
                p[remaining] = end * inner[remaining]
                vertices.append(p + center)
            polygon(scene, transform, vertices, center, base.rgb(color) * 1.12, metal=metal)
    for signs in itertools.product((-1, 1), repeat=3):
        vertices = []
        for axis in range(3):
            p = np.array(signs) * inner
            p[axis] = signs[axis] * h[axis]
            vertices.append(p + center)
        polygon(scene, transform, vertices, center, base.rgb(color) * 1.2, metal=metal)


def spacecraft(scene, position, index, color):
    attitude = base.rotation(-8 if index == 0 else 78, -13 if index == 0 else 12)

    def transform(points):
        return np.array(points) @ attitude.T * 0.41 + position

    # Different thermal finishes make both objects visible during contact.
    body = '#d4ad67' if index == 0 else '#bacbd0'
    bevel_box(scene, transform, [0, 0, 0], [42, 34, 38], 3.4, body, metal=0.7)
    for sign in (-1, 1):
        bevel_box(scene, transform, [sign * 59, 0, -3], [68, 35, 3.3], 0.7, '#496979', metal=0.8)
        # Individually shaded glass cells, inset into their metallic frame.
        for i in range(8):
            for j in range(4):
                x, y = sign * (27 + i * 7.8), -15.6 + j * 7.7
                vertices = [[x, y, -1.18], [x + sign * 6.6, y, -1.18],
                            [x + sign * 6.6, y + 6.5, -1.18], [x, y + 6.5, -1.18]]
                if sign < 0:
                    vertices.reverse()
                cell = '#245988' if index == 0 else '#397b9d'
                if (i + j) % 3 == 0:
                    cell = '#366c9c' if index == 0 else '#488ba8'
                scene.face(transform(vertices), cell, luminous=True, metal=0.95)
        scene.line(transform([[sign * 20, 0, -3], [sign * 27, 0, -3]]), '#bfcbd6', 2)
    # Raised radiator, optical payload, parabolic dish, and fine antenna booms.
    bevel_box(scene, transform, [-8, 0, 21], [16, 24, 4], 1, '#e0e7e8', metal=0.3)
    for stripe in (-7, -3, 1, 5):
        scene.line(transform([[-14, stripe, 23.2], [-2, stripe, 23.2]]), '#647c8d', 0.7)
    bevel_box(scene, transform, [22, -7, 4], [4, 12, 13], 0.6, '#172a39', metal=0.8)
    scene.line(transform([[7, 0, 19], [7, 0, 32]]), '#f6eedb', 1.6)
    for i in range(18):
        a, b = 2 * math.pi * i / 18, 2 * math.pi * (i + 1) / 18
        scene.face(transform([[7, 0, 28], [7 + 11 * math.cos(a), 11 * math.sin(a), 33],
                              [7 + 11 * math.cos(b), 11 * math.sin(b), 33]]), '#dfeaf4', metal=0.8)
    for sign in (-1, 1):
        scene.line(transform([[sign * 17, -13, 15], [sign * 27, -27, 43]]), '#d2dde3', 0.85)
    scene.line(transform([[-17, -17.2, 18], [17, -17.2, 18]]), color, 1.7)


def contact(scene, t, alpha):
    """Three spatial rings indicate threshold overlap, with no impact physics."""
    for plane, radius in [('xy', 18), ('xz', 21), ('yz', 18)]:
        points = []
        for angle in np.linspace(0, 2 * math.pi, 97):
            p = [0., 0., 0.]
            u, v = {'xy': (0, 1), 'xz': (0, 2), 'yz': (1, 2)}[plane]
            p[u], p[v] = radius * math.cos(angle), radius * math.sin(angle)
            points.append(p)
        scene.glow_line(points, '#ff8c8e', 1.0, alpha * (0.7 + 0.2 * math.sin(t * 4)))


def background():
    yy, xx = np.mgrid[:720, :1280]
    vignette = np.exp(-(((xx - 640) / 900) ** 2 + ((yy - 350) / 470) ** 2))
    pixels = np.array([4, 9, 18]) + vignette[:, :, None] * np.array([4, 9, 13])
    for cx, color in [(213, base.ORANGE), (640, base.GREEN), (1067, base.WHITE)]:
        aura = np.exp(-((xx - cx) / 175) ** 2 - ((yy - 342) / 200) ** 2)
        pixels += aura[:, :, None] * base.rgb(color) * 0.014
    im = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8)).resize((1280 * SS, 720 * SS))
    draw = ImageDraw.Draw(im)
    rng = np.random.default_rng(623)
    for _ in range(75):
        x, y = rng.integers(25, 1255), rng.integers(160, 530)
        r = 0.45 * SS
        draw.ellipse((x * SS - r, y * SS - r, x * SS + r, y * SS + r),
                     fill=base.blend('#b7d4e4', float(rng.uniform(0.1, 0.3))))
    return im


BACKGROUND = background()
