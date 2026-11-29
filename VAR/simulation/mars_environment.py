"""
mars_environment.py
===================

Realistic, procedurally generated Mars surface for PyBullet.
Style target: orange wind-swept sand, terraced (layered) rock outcrops with dark
strata, gullies, scattered dark debris, and a big rocky hill on the horizon.

What you get
------------
* Real 3-D terrain (heightfield collision, so the rover drives over it):
  - smooth orange sand swells with fine wind ripples
  - terraced rock outcrops / ledges (layered like sedimentary rock)
  - gullies (wind/water-carved channels) and a few shallow craters
  - large rocky hills toward the edges of the map
* Orange sand ground texture with dark brown rock patches and streaks.
* Dark, flat, faceted rocks and debris clustered on the rocky areas.
* Hazy distant hills + far-ground plane, light grey sky like the references.

Public API
----------
    create_mars_environment(...)  -> dict
    mars_gui_options()            -> str   (pass to p.connect(p.GUI, options=...))
    setup_mars_rendering()        -> None  (call after connecting)
    MARS_GRAVITY                  -> -3.71 m/s^2

Everything is generated from `seed`, so the same seed gives the same planet.
Only numpy and pybullet are required (no PIL, no pybullet_data).
"""

import math
import os
import struct
import tempfile
import zlib

import numpy as np
import pybullet as p


# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------

MARS_GRAVITY = -3.71  # m/s^2 (Earth is -9.81)

# Light grey sky (as in the reference renders). Used as GUI background + haze.
# For a butterscotch sky use (0.80, 0.60, 0.44).
SKY_RGB = (0.86, 0.86, 0.87)

# Sun position (shadows). Fairly low -> visible relief.
SUN_LIGHT_POSITION = (-40.0, -25.0, 32.0)

# Colour palette (orange sand + brown/dark rock)
SAND_LIGHT = np.array([0.96, 0.67, 0.42])
SAND_MID = np.array([0.88, 0.56, 0.33])
SAND_SHADE = np.array([0.72, 0.43, 0.25])
ROCK_DARK = np.array([0.24, 0.16, 0.12])
ROCK_MID = np.array([0.42, 0.27, 0.18])


# ----------------------------------------------------------------------------
# Small numeric helpers
# ----------------------------------------------------------------------------

def _smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _periodic_noise(n, beta, rng, kmin=0):
    """
    Tileable fractal ("1/f^beta") noise on an n x n grid, zero mean / unit std.

    beta ~ 0   : white noise (grain)
    beta ~ 2   : natural looking bumps
    beta ~ 3+  : very smooth, large rolling shapes
    """
    freq = np.fft.fftfreq(n) * n
    kx, ky = np.meshgrid(freq, freq)
    k = np.hypot(kx, ky)
    k[0, 0] = 1.0
    amplitude = k ** (-beta / 2.0)
    amplitude[0, 0] = 0.0
    amplitude[k < kmin] = 0.0  # drop very large features (keeps tiled textures uniform)

    white = rng.standard_normal((n, n))
    out = np.fft.ifft2(np.fft.fft2(white) * amplitude).real
    out -= out.mean()
    std = out.std()
    return out / std if std > 0 else out


def _sample_height(heights, res, x, y):
    """Bilinear height lookup. heights is indexed [iy, ix], grid centred on 0,0."""
    n = heights.shape[0]
    fx = np.clip(np.asarray(x, dtype=float) / res + (n - 1) / 2.0, 0.0, n - 1.000001)
    fy = np.clip(np.asarray(y, dtype=float) / res + (n - 1) / 2.0, 0.0, n - 1.000001)
    x0 = np.floor(fx).astype(int)
    y0 = np.floor(fy).astype(int)
    tx = fx - x0
    ty = fy - y0
    h00 = heights[y0, x0]
    h10 = heights[y0, x0 + 1]
    h01 = heights[y0 + 1, x0]
    h11 = heights[y0 + 1, x0 + 1]
    return (h00 * (1 - tx) + h10 * tx) * (1 - ty) + (h01 * (1 - tx) + h11 * tx) * ty


def _blur(a, sigma):
    """Gaussian blur (sigma in grid cells) via FFT; removes steep, jagged slopes."""
    n = a.shape[0]
    f = np.fft.fftfreq(n)
    kx, ky = np.meshgrid(f, f)
    g = np.exp(-2.0 * (np.pi * sigma) ** 2 * (kx ** 2 + ky ** 2))
    return np.fft.ifft2(np.fft.fft2(a) * g).real


def _terrace(level, sharpness=0.48):
    """
    Turn a smooth field into stair-steps (layered rock ledges).
    Flat shelves separated by short steep risers.
    """
    base = np.floor(level)
    frac = level - base
    return base + _smoothstep(0.5 - sharpness, 0.5 + sharpness, frac)


# ----------------------------------------------------------------------------
# Terrain height map (sand swells + rock outcrops + gullies + hills + craters)
# ----------------------------------------------------------------------------

def _generate_heightmap(n, res, rng, relief, crater_count, spawn_clear):
    """
    Returns (heights[iy, ix] in metres, list_of_craters, rock_mask[iy, ix] 0..1).

    The rover spawn area around (0, 0) is flattened to exactly 0 and the outer
    border is tapered to 0 so it blends into the far-ground plane.
    rock_mask is ~1 on rocky outcrops and ~0 on open sand (used to place rocks).
    """
    half = (n - 1) * res / 2.0
    coords = (np.arange(n) - (n - 1) / 2.0) * res
    X, Y = np.meshgrid(coords, coords)  # X varies with ix, Y varies with iy
    R = np.hypot(X, Y)

    # --- 1. Sand: broad smooth swells + softer medium bumps + fine grain
    sand = (
        _periodic_noise(n, 4.4, rng) * 0.20
        + _periodic_noise(n, 3.4, rng) * 0.035
        + _periodic_noise(n, 1.8, rng) * 0.003
    )
    h = sand * relief

    # --- 2. Wind ripples on the sand (fine parallel lines, warped)
    wind = rng.uniform(0.0, math.pi)
    wavelength = rng.uniform(1.6, 2.6)
    along = X * math.cos(wind) + Y * math.sin(wind)
    warp = _periodic_noise(n, 3.5, rng) * 1.2
    phase = 2.0 * math.pi * (along + warp) / wavelength
    ripple = np.sin(phase) + 0.35 * np.sin(2.0 * phase + 0.8)
    ripple_mask = _smoothstep(-0.3, 0.9, _periodic_noise(n, 3.0, rng))
    h += 0.025 * relief * ripple * ripple_mask

    # --- 3. Rock outcrops: where is rock?  More rock away from the spawn point.
    radial = _smoothstep(spawn_clear + 2.0, 0.85 * half, R)
    rock_field = _periodic_noise(n, 3.4, rng) * 0.9 + radial * 1.1 - 0.35
    rock_mask = _smoothstep(0.1, 0.9, rock_field)

    # Layered / terraced rock: stair-stepped smooth noise + ridged crest lines.
    strata = _periodic_noise(n, 3.4, rng) + 0.25 * _periodic_noise(n, 2.6, rng)
    ledges = _terrace(strata * 0.8 + 1.0) * 0.14
    crest = 1.0 - np.abs(_periodic_noise(n, 3.2, rng))          # 1 on ridge lines
    crest = _smoothstep(0.3, 1.0, crest)
    rock_relief = ledges + 0.10 * crest + 0.012 * _periodic_noise(n, 1.6, rng)
    h += rock_mask * rock_relief * relief

    # --- 4. Gullies: narrow carved channels, mostly in the sand
    g1 = np.abs(_periodic_noise(n, 3.0, rng))
    gully = np.exp(-((g1 / 0.45) ** 2))                          # 1 along channel centre
    h -= 0.07 * relief * gully * (1.0 - 0.7 * rock_mask) * radial

    # --- 5. Big rocky hills toward the edges (the "mound" on the horizon)
    hill_noise = _blur(_periodic_noise(n, 4.4, rng), 6.0)
    hill_noise /= hill_noise.std() + 1e-9
    cheb = np.maximum(np.abs(X), np.abs(Y))
    hill_zone = _smoothstep(0.30 * half, 0.65 * half, cheb) * (1.0 - _smoothstep(0.72 * half, 1.0 * half, cheb))
    hill = _smoothstep(-0.6, 1.8, hill_noise) * hill_zone
    hill_height = 2.4 * relief
    h += hill * (hill_height * 0.7 + 0.08 * _terrace(hill_noise * 0.8 + 2.0) * relief)

    # --- 6. Impact craters (shallow, soft)
    craters = []
    attempts = 0
    while len(craters) < crater_count and attempts < 400:
        attempts += 1
        r = rng.uniform(1.5, 4.0)
        limit = half - r - 6.0
        if limit <= 0:
            break
        cx = rng.uniform(-limit, limit)
        cy = rng.uniform(-limit, limit)

        if math.hypot(cx, cy) < r * 1.7 + spawn_clear + 1.5:
            continue
        if any(math.hypot(cx - c["x"], cy - c["y"]) < 0.9 * (r + c["r"]) for c in craters):
            continue

        depth = 0.10 * r * rng.uniform(0.7, 1.1)
        rim = 0.30 * depth
        phi1, phi2 = rng.uniform(0, 2 * math.pi, 2)

        dx = X - cx
        dy = Y - cy
        theta = np.arctan2(dy, dx)
        rr = r * (1.0 + 0.08 * np.sin(3 * theta + phi1) + 0.05 * np.sin(5 * theta + phi2))
        d = np.hypot(dx, dy) / rr

        bowl = np.where(d < 1.0, -depth * 0.5 * (1.0 + np.cos(np.pi * np.minimum(d, 1.0))), 0.0)
        rim_ridge = rim * np.exp(-(((d - 1.0) / 0.25) ** 2))
        ejecta = np.where(d > 1.0, 0.35 * rim * np.exp(-(d - 1.0) / 1.2), 0.0)
        h += bowl + rim_ridge + ejecta
        rock_mask = np.maximum(rock_mask, 0.6 * np.exp(-(((d - 1.1) / 0.5) ** 2)))

        craters.append({"x": cx, "y": cy, "r": r, "depth": depth})

    # Soften everything slightly so slopes stay drivable (ledges stay visible)
    h = _blur(h, 2.5)

    # --- 7. Flat landing zone around the rover + tapered outer border
    landing = _smoothstep(spawn_clear, spawn_clear + 3.5, R)
    h *= landing
    rock_mask *= landing
    edge_distance = np.minimum(half - np.abs(X), half - np.abs(Y))
    h *= _smoothstep(0.0, 0.16 * 2 * half, edge_distance)

    return h, craters, np.clip(rock_mask, 0.0, 1.0)


# ----------------------------------------------------------------------------
# Ground texture (written as PNG with zlib - no PIL needed)
# ----------------------------------------------------------------------------

def _write_png(path, rgb):
    height, width, _ = rgb.shape
    raw = np.concatenate(
        [np.zeros((height, 1), dtype=np.uint8), rgb.reshape(height, width * 3)], axis=1
    ).tobytes()

    def chunk(tag, data):
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )
    with open(path, "wb") as f:
        f.write(png)


def _make_ground_texture(path, size, rng):
    """
    Tileable orange-sand texture with dark brown rock patches, streaks and
    speckles. Returns its mean RGB colour (0-1).
    """
    low = _periodic_noise(size, 2.4, rng, kmin=3)
    mid = _periodic_noise(size, 1.8, rng, kmin=8)
    fine = _periodic_noise(size, 1.0, rng)
    speck = _periodic_noise(size, 0.0, rng)
    patch = _periodic_noise(size, 2.4, rng, kmin=4)
    patch2 = _periodic_noise(size, 1.6, rng, kmin=10)

    # Sand: light <-> shaded orange
    t = np.clip(0.55 + 0.20 * low + 0.12 * mid, 0.0, 1.0)[..., None]
    sand = SAND_SHADE * (1.0 - t) + SAND_LIGHT * t
    sand = np.where(t > 0.55, SAND_MID * (1.0 - (t - 0.55) / 0.45) + SAND_LIGHT * ((t - 0.55) / 0.45), sand)

    # Fine wind ripple streaks (all along one direction, wrapped so it tiles)
    xs = np.arange(size)[None, :] / size
    ys = np.arange(size)[:, None] / size
    streak = np.sin(2 * math.pi * (14 * xs + 4 * ys + 0.25 * _periodic_noise(size, 3.0, rng)))
    sand = sand * (1.0 + 0.035 * streak)[..., None]

    # Dark rock patches (irregular, with a softer brown halo)
    dark = _smoothstep(1.0, 1.7, patch + 0.5 * patch2)[..., None]
    halo = _smoothstep(0.5, 1.2, patch + 0.5 * patch2)[..., None]
    rock = ROCK_MID * (1.0 - dark) + ROCK_DARK * dark
    rock = rock * (1.0 + 0.10 * fine[..., None])
    color = sand * (1.0 - 0.55 * halo) + rock * 0.55 * halo
    color = color * (1.0 - dark) + rock * dark

    # Fine grain + tiny dark pebbles
    grain = 1.0 + 0.05 * fine + 0.04 * speck
    pebbles = np.where(speck > 2.5, 0.60, 1.0)
    color = color * (grain * pebbles)[..., None]

    rgb = (np.clip(color, 0.0, 1.0) * 255).astype(np.uint8)
    _write_png(path, rgb)
    return color.reshape(-1, 3).mean(axis=0)


# ----------------------------------------------------------------------------
# Procedural rock / horizon meshes (written as OBJ)
# ----------------------------------------------------------------------------

def _icosphere(subdivisions):
    t = (1.0 + 5 ** 0.5) / 2.0
    verts = [
        (-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0),
        (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
        (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1),
    ]
    faces = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]
    verts = [np.array(v, dtype=float) / np.linalg.norm(v) for v in verts]

    for _ in range(subdivisions):
        cache = {}

        def midpoint(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = verts[a] + verts[b]
                verts.append(m / np.linalg.norm(m))
                cache[key] = len(verts) - 1
            return cache[key]

        new_faces = []
        for a, b, c in faces:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            new_faces += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = new_faces

    return np.array(verts), faces


def _write_obj(path, vertices, faces, orient_point):
    """
    Write a flat-shaded OBJ. Each triangle is wound so that its normal points
    away from `orient_point` (callable: face_centroid -> reference point).
    """
    lines = []
    for v in vertices:
        lines.append("v %.5f %.5f %.5f" % tuple(v))

    normals = []
    out_faces = []
    for a, b, c in faces:
        va, vb, vc = vertices[a], vertices[b], vertices[c]
        n = np.cross(vb - va, vc - va)
        length = np.linalg.norm(n)
        if length < 1e-12:
            continue
        n /= length
        centroid = (va + vb + vc) / 3.0
        if np.dot(n, orient_point(centroid)) < 0:
            b, c = c, b
            n = -n
        normals.append(n)
        out_faces.append((a, b, c))

    for n in normals:
        lines.append("vn %.5f %.5f %.5f" % tuple(n))
    for i, (a, b, c) in enumerate(out_faces, start=1):
        lines.append("f %d//%d %d//%d %d//%d" % (a + 1, i, b + 1, i, c + 1, i))

    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def _make_rock_mesh(path, rng):
    """
    Lumpy, faceted, rather flat rock (slab-like, like weathered outcrop debris),
    flat-bottomed, horizontal radius normalised to 1 and resting on z = 0.
    Returns the mesh height (z extent) at unit scale.
    """
    verts, faces = _icosphere(2)

    radius = np.ones(len(verts))
    for _ in range(7):
        axis = rng.standard_normal(3)
        axis /= np.linalg.norm(axis)
        radius += rng.uniform(0.05, 0.20) * np.sin(
            rng.uniform(1.5, 4.0) * (verts @ axis) + rng.uniform(0, 2 * math.pi)
        )
    radius += rng.uniform(-0.07, 0.07, len(verts))  # sharp facets
    radius = np.maximum(radius, 0.45)

    pts = verts * radius[:, None]
    pts *= np.array([1.0, rng.uniform(0.55, 1.0), rng.uniform(0.30, 0.70)])  # flatter
    pts[:, 2] = np.maximum(pts[:, 2], -0.35 * np.abs(pts[:, 2]).max())  # flat base

    pts[:, 2] -= pts[:, 2].min()
    pts /= np.hypot(pts[:, 0], pts[:, 1]).max()

    center = np.array([0.0, 0.0, pts[:, 2].mean()])
    _write_obj(path, pts, faces, lambda c: c - center)
    return float(pts[:, 2].max())


def _ridge_profile(count, rng, h_min, h_max):
    """Periodic ridge heights (skyline) between h_min and h_max."""
    theta = np.linspace(0.0, 2.0 * math.pi, count, endpoint=False)
    signal = np.zeros(count)
    for k in range(1, 60):
        signal += (1.0 / k ** 1.1) * np.sin(k * theta + rng.uniform(0, 2 * math.pi))
    signal = (signal - signal.min()) / (signal.max() - signal.min())
    return h_min + (h_max - h_min) * signal ** 1.3


def _write_ridge_ring_obj(path, radius, heights):
    """A ring of hills around the world, wound so the inside surface faces the viewer."""
    count = len(heights)
    theta = np.linspace(0.0, 2.0 * math.pi, count, endpoint=False)
    bottom = np.stack([radius * np.cos(theta), radius * np.sin(theta), np.full(count, -0.1)], axis=1)
    crest_r = radius + 2.2 * heights
    crest = np.stack([crest_r * np.cos(theta), crest_r * np.sin(theta), heights], axis=1)
    vertices = np.vstack([bottom, crest])

    faces = []
    for i in range(count):
        j = (i + 1) % count
        faces.append((i, j, count + j))
        faces.append((i, count + j, count + i))

    # Normals face the origin and up, i.e. toward a viewer standing inside.
    def toward_viewer(centroid):
        inward = np.array([-centroid[0], -centroid[1], 0.0])
        inward /= np.linalg.norm(inward) + 1e-9
        return inward + np.array([0.0, 0.0, 0.3])

    _write_obj(path, vertices, faces, toward_viewer)


# ----------------------------------------------------------------------------
# PyBullet helpers
# ----------------------------------------------------------------------------

def _cast_down(xs, ys, top=100.0, only_body=None):
    """Ray-cast straight down. Returns (z[], normal[]) with nan where nothing was hit."""
    zs = np.full(len(xs), np.nan)
    normals = np.tile(np.array([0.0, 0.0, 1.0]), (len(xs), 1))
    chunk = 4000
    for start in range(0, len(xs), chunk):
        sl = slice(start, start + chunk)
        origins = [[float(x), float(y), top] for x, y in zip(xs[sl], ys[sl])]
        targets = [[float(x), float(y), -top] for x, y in zip(xs[sl], ys[sl])]
        results = p.rayTestBatch(origins, targets)
        for k, hit in enumerate(results):
            if hit[0] < 0 or (only_body is not None and hit[0] != only_body):
                continue
            zs[start + k] = hit[3][2]
            normals[start + k] = hit[4]
    return zs, normals


def _create_heightfield_body(data2d, res, texture_repeats):
    n = data2d.shape[0]
    shape = p.createCollisionShape(
        shapeType=p.GEOM_HEIGHTFIELD,
        meshScale=[res, res, 1.0],
        heightfieldTextureScaling=texture_repeats,
        heightfieldData=np.ascontiguousarray(data2d, dtype=float).flatten().tolist(),
        numHeightfieldRows=n,
        numHeightfieldColumns=n,
    )
    return p.createMultiBody(baseMass=0, baseCollisionShapeIndex=shape)


# Orientation transforms that undo themselves (T(T(a)) == a).
_SELF_INVERSE_TRANSFORMS = {
    "identity": lambda a: a,
    "transpose": lambda a: a.T,
    "flip_x": lambda a: a[:, ::-1],
    "flip_y": lambda a: a[::-1, :],
    "rotate_180": lambda a: a[::-1, ::-1],
    "anti_transpose": lambda a: a[::-1, ::-1].T,
}


def _fit(heights, res, xs, ys, measured):
    expected = _sample_height(heights, res, xs, ys)
    valid = ~np.isnan(measured)
    if valid.sum() < 8:
        return np.inf, 0.0
    diff = measured[valid] - expected[valid]
    offset = float(diff.mean())
    return float(np.sqrt(np.mean((diff - offset) ** 2))), offset


def _build_terrain(heights, res, texture_repeats, rng):
    """
    Create the heightfield body and make sure the physical surface really matches
    `heights` (same axes, same vertical position). Different PyBullet builds can
    differ in how they read the data, so this is measured with ray casts and fixed.
    """
    n = heights.shape[0]
    half = (n - 1) * res / 2.0
    sample_xs = rng.uniform(-half + 2.0, half - 2.0, 80)
    sample_ys = rng.uniform(-half + 2.0, half - 2.0, 80)

    body = _create_heightfield_body(heights, res, texture_repeats)
    measured, _ = _cast_down(sample_xs, sample_ys, only_body=body)

    fits = {name: _fit(fn(heights), res, sample_xs, sample_ys, measured)
            for name, fn in _SELF_INVERSE_TRANSFORMS.items()}
    best = min(fits, key=lambda name: fits[name][0])

    if best != "identity" and fits[best][0] < 0.7 * fits["identity"][0]:
        # Physics reads our data through `best`; feed the inverse so it ends up as `heights`.
        p.removeBody(body)
        body = _create_heightfield_body(_SELF_INVERSE_TRANSFORMS[best](heights), res, texture_repeats)
        measured, _ = _cast_down(sample_xs, sample_ys, only_body=body)

    rms, offset = _fit(heights, res, sample_xs, sample_ys, measured)
    if not np.isfinite(rms) or rms > 0.05:
        print("WARNING: terrain collision does not match the height map (rms %.3f m)." % rms)

    # Bullet centres heightfields vertically; shift so physics == heights (ground at spawn is z = 0).
    p.resetBasePositionAndOrientation(body, [0.0, 0.0, -offset], [0, 0, 0, 1])
    return body


# ----------------------------------------------------------------------------
# Rocks
# ----------------------------------------------------------------------------

_ROCK_PALETTE = [
    ((0.17, 0.12, 0.10), 0.45),  # near-black basalt (dominant, like the references)
    ((0.28, 0.18, 0.13), 0.30),  # dark brown
    ((0.42, 0.27, 0.18), 0.17),  # rusty brown
    ((0.60, 0.40, 0.27), 0.08),  # sand-coated
]


def _sample_rock_radius(rng, r_min=0.05, r_max=0.45, a=2.6):
    """Power-law sizes: lots of small debris, few boulders."""
    u = rng.uniform()
    e = 1.0 - a
    return (r_min ** e + u * (r_max ** e - r_min ** e)) ** (1.0 / e)


def _pick_rock_positions(rng, count, half, craters, spawn_clear, heights, res, rock_mask):
    """
    Most rocks go onto the rocky outcrop zones (rock_mask high) and in small
    clusters; a few lone rocks sit on open sand.
    """
    placed = []
    attempts = 0
    while len(placed) < count and attempts < count * 80:
        attempts += 1
        s = _sample_rock_radius(rng)
        mode = rng.uniform()

        if mode < 0.12 and craters:
            c = craters[rng.integers(len(craters))]
            ang = rng.uniform(0, 2 * math.pi)
            dist = c["r"] * rng.uniform(0.85, 1.7)
            x, y = c["x"] + dist * math.cos(ang), c["y"] + dist * math.sin(ang)
            accept = 1.0
        else:
            x, y = rng.uniform(-half + 3, half - 3), rng.uniform(-half + 3, half - 3)
            m = float(_sample_height(rock_mask, res, x, y))
            # rocky zones almost always accepted, sand rarely
            accept = 0.04 + 0.96 * m ** 1.5

        if rng.uniform() > accept:
            continue
        if abs(x) > half - 3 or abs(y) > half - 3:
            continue
        if math.hypot(x, y) < spawn_clear + 0.3 + s:
            continue
        if any(math.hypot(x - ox, y - oy) < 0.7 * (s + os_) for ox, oy, os_ in placed):
            continue
        placed.append((x, y, s))
    return placed


def _create_rocks(rng, positions, mesh_paths, mesh_heights):
    xs = np.array([q[0] for q in positions])
    ys = np.array([q[1] for q in positions])
    ground_z, normals = _cast_down(xs, ys)

    palette_colors = [c for c, _ in _ROCK_PALETTE]
    palette_weights = np.array([w for _, w in _ROCK_PALETTE])
    palette_weights = palette_weights / palette_weights.sum()

    rock_ids = []
    for (x, y, s), gz, nrm in zip(positions, ground_z, normals):
        if np.isnan(gz):
            continue
        v = rng.integers(len(mesh_paths))
        scale = [s * rng.uniform(0.85, 1.35), s * rng.uniform(0.85, 1.35), s * rng.uniform(0.6, 1.0)]
        base = np.array(palette_colors[rng.choice(len(palette_colors), p=palette_weights)])
        color = list(np.clip(base * rng.uniform(0.85, 1.15, 3), 0, 1)) + [1.0]

        visual = p.createVisualShape(
            shapeType=p.GEOM_MESH, fileName=mesh_paths[v], meshScale=scale,
            rgbaColor=color, specularColor=[0.03, 0.03, 0.03],
        )
        # Tiny pebbles are visual-only so they never jitter the rover's wheels.
        collision = -1
        if s >= 0.08:
            collision = p.createCollisionShape(
                shapeType=p.GEOM_MESH, fileName=mesh_paths[v], meshScale=scale
            )

        height = mesh_heights[v] * scale[2]
        embed = rng.uniform(0.10, 0.25) * height  # sit well buried in the sand
        tilt_x = float(np.clip(-nrm[1], -0.3, 0.3)) + rng.uniform(-0.12, 0.12)
        tilt_y = float(np.clip(nrm[0], -0.3, 0.3)) + rng.uniform(-0.12, 0.12)
        orientation = p.getQuaternionFromEuler([tilt_x, tilt_y, rng.uniform(0, 2 * math.pi)])

        rock = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=collision,
            baseVisualShapeIndex=visual,
            basePosition=[float(x), float(y), float(gz - embed)],
            baseOrientation=orientation,
        )
        if collision != -1:
            p.changeDynamics(rock, -1, lateralFriction=1.3, restitution=0.0)
        rock_ids.append(rock)
    return rock_ids


# ----------------------------------------------------------------------------
# Horizon backdrop
# ----------------------------------------------------------------------------

def _haze(color, amount):
    """Blend a colour toward the sky colour (atmospheric haze)."""
    return list(np.array(color) * (1.0 - amount) + np.array(SKY_RGB) * amount) + [1.0]


def _create_backdrop(rng, cache_dir, seed, ground_color, terrain_size, min_height=0.0):
    ids = []

    # Far ground: always placed below the lowest point of the terrain,
    # so it can never show through inside the map.
    far_radius = 170.0
    disc_z = min(-0.04, float(min_height) - 0.10)
    disc_visual = p.createVisualShape(
        shapeType=p.GEOM_CYLINDER, radius=far_radius, length=0.02,
        rgbaColor=_haze(ground_color * 1.0, 0.10), specularColor=[0, 0, 0],
    )
    ids.append(p.createMultiBody(0, -1, disc_visual, basePosition=[0, 0, disc_z]))

    # Two layers of hills: nearer = more orange/brown, farther = hazier.
    layers = [
        (terrain_size * 1.9, 4.0, 11.0, 0.25, np.array([0.62, 0.38, 0.24])),
        (terrain_size * 2.9, 6.0, 18.0, 0.50, np.array([0.70, 0.46, 0.31])),
    ]
    for index, (radius, h_min, h_max, haze, color) in enumerate(layers):
        heights = _ridge_profile(240, rng, h_min, h_max)
        path = os.path.join(cache_dir, "mars_ridge_%d_%d.obj" % (seed, index))
        _write_ridge_ring_obj(path, radius, heights)
        visual = p.createVisualShape(
            shapeType=p.GEOM_MESH, fileName=path,
            rgbaColor=_haze(color, haze), specularColor=[0, 0, 0],
        )
        ids.append(p.createMultiBody(0, -1, visual, basePosition=[0, 0, 0]))
    return ids


# ----------------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------------

def mars_gui_options():
    """Options string for p.connect(p.GUI, options=...): sky colour + window size."""
    r, g, b = SKY_RGB
    return ("--background_color_red=%.3f --background_color_green=%.3f "
            "--background_color_blue=%.3f --width=1280 --height=800" % (r, g, b))


def _configure(flag, value, **kwargs):
    try:
        p.configureDebugVisualizer(flag, value, **kwargs)
        return True
    except Exception:
        return False


def setup_mars_rendering(shadows=True, hide_panels=True):
    """Sky colour, sun and shadows. Call right after p.connect()."""
    if hide_panels:
        _configure(p.COV_ENABLE_GUI, 0)
    _configure(p.COV_ENABLE_RGB_BUFFER_PREVIEW, 0)
    _configure(p.COV_ENABLE_DEPTH_BUFFER_PREVIEW, 0)
    _configure(p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, 0)

    enable = 1 if shadows else 0
    _configure(p.COV_ENABLE_SHADOWS, enable)
    _configure(p.COV_ENABLE_SHADOWS, enable, lightPosition=list(SUN_LIGHT_POSITION))
    _configure(p.COV_ENABLE_SHADOWS, enable, shadowMapResolution=4096, shadowMapWorldSize=30)
    _configure(p.COV_ENABLE_SHADOWS, enable, rgbBackground=list(SKY_RGB))


def create_mars_environment(
    seed=42,
    rock_count=220,
    terrain_size=50.0,
    grid_points=256,
    crater_count=3,
    relief=1.0,
    spawn_clear_radius=2.5,
    with_backdrop=True,
    cache_dir=None,
):
    """
    Build the Martian world in the currently connected PyBullet client.

    Parameters
    ----------
    seed               : same seed -> identical terrain and rocks
    rock_count         : number of rocks / debris pieces (power-law sizes)
    terrain_size       : side length of the drivable square, metres
    grid_points        : heightfield resolution (256 -> ~0.2 m cells at 50 m)
    crater_count       : number of shallow impact craters
    relief             : terrain roughness multiplier (0.5 = calmer, 2 = rugged)
    spawn_clear_radius : flat, rock-free radius around (0, 0) for the rover
    with_backdrop      : add distant hills + far ground
    cache_dir          : where generated texture / meshes are written

    Returns a dict with:
        ground / terrain : heightfield body id
        rocks            : list of rock body ids
        backdrop         : list of horizon body ids
        craters          : list of {"x", "y", "r", "depth"}
        heightmap        : numpy array [iy, ix] of terrain heights (m)
        rock_mask        : numpy array [iy, ix], 1 on rocky outcrops, 0 on sand
        height_at(x, y)  : terrain height in metres at a world position
        terrain_size     : metres
    """
    rng = np.random.default_rng(seed)

    if cache_dir is None:
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cache_dir = os.path.join(project_root, "assets", "generated", "mars")
    try:
        os.makedirs(cache_dir, exist_ok=True)
        if not os.access(cache_dir, os.W_OK):
            raise OSError
    except OSError:
        cache_dir = tempfile.mkdtemp(prefix="mars_env_")

    n = int(grid_points)
    res = terrain_size / (n - 1)
    half = terrain_size / 2.0

    # 1. Terrain shape
    heights, craters, rock_mask = _generate_heightmap(
        n, res, rng, relief, crater_count, spawn_clear_radius)

    # 2. Ground texture (tiled every ~8 m)
    texture_path = os.path.join(cache_dir, "mars_ground_%d.png" % seed)
    ground_color = _make_ground_texture(texture_path, 1024, rng)
    texture_id = p.loadTexture(texture_path)
    repeats = max(1, int(round(terrain_size / 8.0)))

    # 3. Collision + visual terrain
    terrain = _build_terrain(heights, res, repeats, rng)
    p.changeVisualShape(
        terrain, -1, textureUniqueId=texture_id,
        rgbaColor=[1, 1, 1, 1], specularColor=[0.02, 0.02, 0.02],
    )
    p.changeDynamics(terrain, -1, lateralFriction=1.2, spinningFriction=0.02,
                     rollingFriction=0.01, restitution=0.0)

    # 4. Rocks
    mesh_paths, mesh_heights = [], []
    for i in range(10):
        path = os.path.join(cache_dir, "mars_rock_%d_%d.obj" % (seed, i))
        mesh_heights.append(_make_rock_mesh(path, rng))
        mesh_paths.append(path)
    positions = _pick_rock_positions(rng, rock_count, half, craters, spawn_clear_radius,
                                     heights, res, rock_mask)
    rocks = _create_rocks(rng, positions, mesh_paths, mesh_heights)

    # 5. Horizon
    backdrop = _create_backdrop(rng, cache_dir, seed, ground_color, terrain_size,
                                min_height=float(heights.min())) if with_backdrop else []

    slope = np.degrees(np.arctan(np.hypot(*np.gradient(heights, res))))
    print("Mars environment created.")
    print("  Terrain: %.0f x %.0f m, height %.2f to %.2f m, max slope %.1f deg"
          % (terrain_size, terrain_size, heights.min(), heights.max(), slope.max()))
    print("  Craters:", len(craters), "| Rocks:", len(rocks), "| Terrain ID:", terrain)

    return {
        "ground": terrain,
        "terrain": terrain,
        "rocks": rocks,
        "backdrop": backdrop,
        "craters": craters,
        "heightmap": heights,
        "rock_mask": rock_mask,
        "height_at": lambda x, y: float(_sample_height(heights, res, x, y)),
        "terrain_size": terrain_size,
    }

# ----------------------------------------------------------------------------
# Single obstacle stone (used by the rover's obstacle tests)
# ----------------------------------------------------------------------------

def create_stone(x, y, ground_z, radius=0.4, height=0.6, yaw=0.0, seed=0):
    """
    Place one static Mars stone with collision, using the same mesh generator and
    colours as the other rocks. Returns the body id.
    """
    rng = np.random.default_rng(1000 + seed)
    path = os.path.join(tempfile.gettempdir(), "mars_obstacle_stone_%d.obj" % seed)
    mesh_height = _make_rock_mesh(path, rng)
    scale = [radius, radius, height / mesh_height]
    color = list(_ROCK_PALETTE[1][0]) + [1.0]  # dark brown

    visual = p.createVisualShape(
        shapeType=p.GEOM_MESH, fileName=path, meshScale=scale,
        rgbaColor=color, specularColor=[0.03, 0.03, 0.03],
    )
    collision = p.createCollisionShape(shapeType=p.GEOM_MESH, fileName=path, meshScale=scale)
    stone = p.createMultiBody(
        baseMass=0,
        baseCollisionShapeIndex=collision,
        baseVisualShapeIndex=visual,
        basePosition=[float(x), float(y), float(ground_z - 0.15 * height)],  # partly buried
        baseOrientation=p.getQuaternionFromEuler([0.0, 0.0, yaw]),
    )
    p.changeDynamics(stone, -1, lateralFriction=1.3, restitution=0.0)
    return stone