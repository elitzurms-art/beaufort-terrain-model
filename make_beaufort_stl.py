"""Build multi-colour printable STL parts of Beaufort castle and the Litani bend from SRTM data.

Usage: python -I make_beaufort_stl.py <N33E035.hgt.gz> <osm dir with buildings.npy, route.npy> <output dir>

For each version (contours / smooth) seven STL parts are written that share one coordinate
system. Load all of them together in the slicer as ONE object with multiple parts and give
each part a filament:
    1_base + 2_green              -> green
    3_cliffs                      -> brown / tan
    4_river                       -> blue
    5_castle + 6_houses + 7_road  -> stone (beige / light grey)
Building locations, the Yohmor road and the castle outline are from OpenStreetMap (ODbL).
"""
import gzip
import os
import sys

import numpy as np
from scipy.ndimage import binary_closing, binary_dilation, binary_opening, distance_transform_edt, uniform_filter1d, zoom
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

# ---- settings -------------------------------------------------------------
LAT_S, LAT_N = 33.285, 33.342      # area bounds (includes the Litani bend)
LON_W, LON_E = 35.485, 35.552
MODEL_WIDTH_MM = 180.0             # east-west size of the print
GRID_MM = 0.5                      # mesh resolution
Z_EXAG = 2.0                       # vertical exaggeration
BASE_MM = 5.0                      # solid base under the lowest point
CONTOUR_M = 20.0                   # terrace step for the "contours" version
SKIN_MM = 1.6                      # thickness of the coloured top layer
CLIFF_SLOPE_DEG = 27.0             # real-world slope above which terrain is "cliff" colour
RIVER_HALF_WIDTH_MM = 1.1
RIVER_CARVE_MM = 0.5
ROAD_HALF_WIDTH_MM = 0.5
HOUSE_PITCH_CELLS = 3              # one house cube per 3x3 grid cells (1.5 mm) that contain a building
HOUSE_HEIGHT_MM = 0.9
CASTLE_EXAG = 4.0                  # the castle is drawn this many times larger than true scale
CASTLE_CELL_MM = 0.25              # castle detail resolution (must divide GRID_MM)
# Beaufort castle outline (lat, lon) from OpenStreetMap way 165393593
CASTLE_OUTLINE = [(33.32488, 35.53217), (33.32491, 35.53245), (33.32456, 35.5324), (33.32436, 35.53241),
                  (33.32431, 35.53247), (33.32381, 35.53226), (33.32382, 35.53217), (33.32399, 35.5322),
                  (33.32399, 35.53212), (33.324, 35.5321), (33.32397, 35.53204), (33.32391, 35.53196),
                  (33.32386, 35.53178), (33.32384, 35.53172), (33.32382, 35.53166), (33.32384, 35.53162),
                  (33.32386, 35.5316), (33.3239, 35.53162), (33.32406, 35.53168), (33.3242, 35.53169),
                  (33.32432, 35.5317), (33.32461, 35.53196), (33.32461, 35.532), (33.32467, 35.53204),
                  (33.32474, 35.53204)]
CASTLE_TOWERS = [(33.32488, 35.53217), (33.32491, 35.53245), (33.32381, 35.53226), (33.32384, 35.53162),
                 (33.32432, 35.5317), (33.32431, 35.53247)]
CASTLE_KEEP = (33.32412, 35.53188)
# ---------------------------------------------------------------------------
GREEN, CLIFF, RIVER, ROAD, HOUSE, CASTLE = 0, 1, 2, 3, 4, 5
PART_NAMES = {GREEN: "2_green", CLIFF: "3_cliffs", RIVER: "4_river", ROAD: "7_road"}
PREVIEW_RGB = {GREEN: (0.45, 0.52, 0.25), CLIFF: (0.66, 0.52, 0.34), RIVER: (0.20, 0.45, 0.75),
               ROAD: (0.95, 0.80, 0.35), HOUSE: (0.93, 0.90, 0.80), CASTLE: (0.93, 0.90, 0.80)}
# castle height levels in mm above its platform; level index 0 means "no castle here"
CASTLE_Z = [-SKIN_MM, 0.6, 1.5, 2.0, 2.5, 3.25, 3.75, 4.5, 5.0]
PODIUM, HALL, WALK, MERLON, TOWER, TOWER_M, KEEP, KEEP_M = range(1, 9)


def load_dem(path):
    with gzip.open(path, "rb") as f:
        data = np.frombuffer(f.read(), dtype=">i2").reshape(3601, 3601).astype(np.float64)
    r0 = int(round((34.0 - LAT_N) * 3600))
    r1 = int(round((34.0 - LAT_S) * 3600))
    c0 = int(round((LON_W - 35.0) * 3600))
    c1 = int(round((LON_E - 35.0) * 3600))
    sub = data[r0:r1 + 1, c0:c1 + 1]
    if (sub < -1000).any():
        raise SystemExit("DEM has voids in this area")
    return sub[::-1]  # row 0 = south


def trace_river(dem):
    """Least-cost path along the valley floor from the north edge to the west edge."""
    ny, nx = dem.shape
    cost = (dem - dem.min() + 1.0) ** 2
    idx = np.arange(ny * nx).reshape(ny, nx)
    rows, cols, w = [], [], []
    pairs = [(idx[:, :-1], idx[:, 1:], 1.0), (idx[:-1, :], idx[1:, :], 1.0),
             (idx[:-1, :-1], idx[1:, 1:], 2 ** 0.5), (idx[:-1, 1:], idx[1:, :-1], 2 ** 0.5)]
    for a, b, length in pairs:
        for p, q in ((a.ravel(), b.ravel()), (b.ravel(), a.ravel())):
            rows.append(p)
            cols.append(q)
            w.append(length * cost.ravel()[q])
    graph = coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(ny * nx, ny * nx)).tocsr()
    start = idx[-1, np.argmin(dem[-1])]          # north edge
    end = idx[np.argmin(dem[:, 0]), 0]           # west edge
    _, pred = dijkstra(graph, indices=start, return_predecessors=True)
    path = [end]
    while path[-1] != start:
        path.append(pred[path[-1]])
    r, c = np.divmod(np.array(path[::-1]), nx)
    return r.astype(float), c.astype(float)


def build(dem, terraced, buildings=None, route=None):
    lat_mid = np.radians((LAT_S + LAT_N) / 2)
    width_m = np.radians(LON_E - LON_W) * 6371000 * np.cos(lat_mid)
    height_m = np.radians(LAT_N - LAT_S) * 6371000
    scale = MODEL_WIDTH_MM / width_m                 # mm per metre
    depth_mm = height_m * scale
    nx = int(round(MODEL_WIDTH_MM / GRID_MM)) + 1
    ny = int(round(depth_mm / GRID_MM)) + 1
    zr = zoom(dem, (ny / dem.shape[0], nx / dem.shape[1]), order=3, mode="nearest")[:ny, :nx]
    ny, nx = zr.shape
    x = np.arange(nx) * GRID_MM
    y = np.arange(ny) * GRID_MM
    zmin = zr.min()

    def to_mm(lat, lon):
        return ((np.asarray(lon) - LON_W) / (LON_E - LON_W) * x[-1],
                (np.asarray(lat) - LAT_S) / (LAT_N - LAT_S) * y[-1])

    def cells(v):
        return (v[:-1, :-1] + v[:-1, 1:] + v[1:, 1:] + v[1:, :-1]) / 4.0

    def line_distance(px, py):
        """Distance (mm) of every grid vertex from a polyline given in mm."""
        t = np.concatenate([[0], np.cumsum(np.hypot(np.diff(px), np.diff(py)))])
        tt = np.arange(0, t[-1], GRID_MM / 4)
        r = np.round(np.interp(tt, t, py) / GRID_MM).astype(int)
        c = np.round(np.interp(tt, t, px) / GRID_MM).astype(int)
        ok = (r >= 0) & (r < ny) & (c >= 0) & (c < nx)
        hit = np.zeros((ny, nx), bool)
        hit[r[ok], c[ok]] = True
        return distance_transform_edt(~hit) * GRID_MM

    # slope (real world, degrees) -> cliff colour
    gy, gx = np.gradient(zr, GRID_MM / scale)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))

    z = np.floor((zr - zmin) / CONTOUR_M) * CONTOUR_M + zmin if terraced else zr
    s = (z - zmin) * scale * Z_EXAG + BASE_MM

    # river
    pr, pc = trace_river(dem)
    pr, pc = uniform_filter1d(pr, 5, mode="nearest"), uniform_filter1d(pc, 5, mode="nearest")
    dist = line_distance(pc / (dem.shape[1] - 1) * x[-1], pr / (dem.shape[0] - 1) * y[-1])
    s -= RIVER_CARVE_MM * np.clip((RIVER_HALF_WIDTH_MM + 0.6 - dist) / 0.6, 0, 1)

    cliff = binary_closing(binary_opening(cells(slope) > CLIFF_SLOPE_DEG, iterations=1), iterations=2)
    cls = np.full((ny - 1, nx - 1), GREEN, np.int8)
    cls[cliff] = CLIFF
    cls[cells(dist) <= RIVER_HALF_WIDTH_MM] = RIVER
    if route is not None:
        rx, ry = to_mm(route[:, 0], route[:, 1])
        cls[cells(line_distance(rx, ry)) <= ROAD_HALF_WIDTH_MM] = ROAD

    # castle footprint: real outline, enlarged about its centre, plus square towers
    from matplotlib.path import Path
    ox, oy = to_mm(*zip(*CASTLE_OUTLINE))
    cx, cy = (ox.min() + ox.max()) / 2, (oy.min() + oy.max()) / 2

    def big(lat, lon):
        px, py = to_mm(lat, lon)
        return cx + (px - cx) * CASTLE_EXAG, cy + (py - cy) * CASTLE_EXAG

    ccx, ccy = np.meshgrid((x[:-1] + x[1:]) / 2, (y[:-1] + y[1:]) / 2)
    poly = Path(np.column_stack(big(*zip(*CASTLE_OUTLINE))))
    castle_c = poly.contains_points(np.column_stack([ccx.ravel(), ccy.ravel()])).reshape(ccx.shape)
    towers = [tuple(float(v) for v in big(*t)) for t in CASTLE_TOWERS]
    for tx, ty in towers:
        castle_c |= (np.abs(ccx - tx) < 1.25) & (np.abs(ccy - ty) < 1.25)
    castle_c = binary_closing(castle_c, iterations=1)

    # houses: one cube per 3x3 block of cells that contains at least one building
    house_c = np.zeros_like(castle_c)
    blocked = binary_dilation(castle_c | (cls == RIVER) | (cls == ROAD), iterations=1)
    if buildings is not None:
        bx, by = to_mm(buildings[:, 0], buildings[:, 1])
        p = HOUSE_PITCH_CELLS
        bi, bj = np.floor(by / GRID_MM / p).astype(int), np.floor(bx / GRID_MM / p).astype(int)
        for i, j in set(zip(bi.tolist(), bj.tolist())):
            i0, j0 = i * p, j * p
            if i0 < 0 or j0 < 0 or i0 + 2 > ny - 1 or j0 + 2 > nx - 1 or blocked[i0:i0 + 2, j0:j0 + 2].any():
                continue
            house_c[i0:i0 + 2, j0:j0 + 2] = True
    cls[house_c] = HOUSE
    cls[castle_c] = CASTLE
    cls = fix_diagonals(cls)

    def cell_vertices(mask):
        v = np.zeros((ny, nx), bool)
        i, j = np.nonzero(mask)
        for di in (0, 1):
            for dj in (0, 1):
                v[i + di, j + dj] = True
        return v

    # flat platform under the castle
    cv = cell_vertices(cls == CASTLE)
    platform = float(np.percentile(s[cv], 60))
    s[cv] = platform

    # flat-topped house cubes
    house_top = s.copy()
    p = HOUSE_PITCH_CELLS
    hi, hj = np.nonzero(cls == HOUSE)
    for i0, j0 in set(zip((hi - hi % p).tolist(), (hj - hj % p).tolist())):
        blk = np.zeros(cls.shape, bool)
        blk[i0:i0 + p, j0:j0 + p] = cls[i0:i0 + p, j0:j0 + p] == HOUSE
        v = cell_vertices(blk)
        house_top[v] = s[v].max() + HOUSE_HEIGHT_MM
    n_houses = len(set(zip((hi // p).tolist(), (hj // p).tolist())))

    castle = castle_levels(cls == CASTLE, x, y, towers, tuple(float(v) for v in big(*CASTLE_KEEP)))
    info = dict(scale=scale, zmin_m=float(dem.min()), zmax_m=float(dem.max()), castle_xy=(float(cx), float(cy)),
                platform=platform, n_houses=n_houses, house_top=house_top, castle=castle)
    return x, y, s, cls, info


def fix_diagonals(cls):
    """Remove cells that touch a same-colour cell only at a corner (non-manifold geometry)."""
    for _ in range(200):
        a, b, c, d = cls[:-1, :-1], cls[:-1, 1:], cls[1:, 1:], cls[1:, :-1]
        bad = ((a == c) & (a != b) & (a != d)) | ((b == d) & (b != a) & (b != c))
        if not bad.any():
            return cls
        i, j = np.nonzero(bad)
        fill = np.maximum.reduce([a[i, j], b[i, j], c[i, j], d[i, j]])
        for di, dj in ((0, 0), (0, 1), (1, 1), (1, 0)):
            cls[i + di, j + dj] = fill
    raise SystemExit("could not clean colour regions")


def castle_levels(mask, x, y, towers, keep):
    """Height-level map of the castle on a fine grid (index into CASTLE_Z, 0 = empty)."""
    f = int(round(GRID_MM / CASTLE_CELL_MM))
    i, j = np.nonzero(mask)
    i0, i1, j0, j1 = i.min(), i.max() + 1, j.min(), j.max() + 1
    m = np.kron(mask[i0:i1, j0:j1], np.ones((f, f), bool))
    xs = x[j0] + np.arange(m.shape[1] + 1) * CASTLE_CELL_MM
    ys = y[i0] + np.arange(m.shape[0] + 1) * CASTLE_CELL_MM
    X, Y = np.meshgrid((xs[:-1] + xs[1:]) / 2, (ys[:-1] + ys[1:]) / 2)
    ii, jj = np.indices(m.shape)
    checker = ((ii // 3 + jj // 3) % 2).astype(bool)
    depth = distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1] * CASTLE_CELL_MM   # distance to the outside
    lev = np.where(m, PODIUM, 0)
    for bx, by, w, h in ((-1.4, 2.4, 1.8, 1.2), (0.6, -3.2, 1.4, 1.8), (1.4, 1.2, 1.2, 2.2)):   # inner halls
        hx, hy = (xs[0] + xs[-1]) / 2 + bx, (ys[0] + ys[-1]) / 2 + by
        lev[m & (np.abs(X - hx) < w / 2) & (np.abs(Y - hy) < h / 2) & (depth > 1.4)] = HALL
    wall = m & (depth <= 1.0)
    lev[wall] = WALK
    lev[wall & (depth <= 0.5) & checker] = MERLON
    for tx, ty in towers:
        dx, dy = np.abs(X - tx), np.abs(Y - ty)
        tw = m & (dx < 1.25) & (dy < 1.25)
        lev[tw] = TOWER
        lev[tw & ((dx > 0.75) | (dy > 0.75)) & checker] = TOWER_M
    dx, dy = np.abs(X - keep[0]), np.abs(Y - keep[1])
    kp = m & (dx < 1.6) & (dy < 1.6)
    lev[kp] = KEEP
    lev[kp & ((dx > 1.1) | (dy > 1.1)) & checker] = KEEP_M
    for _ in range(200):       # remove corner-only contacts
        a, b, c, d = lev[:-1, :-1], lev[:-1, 1:], lev[1:, 1:], lev[1:, :-1]
        bad1 = np.minimum(a, c) > np.maximum(b, d)
        bad2 = np.minimum(b, d) > np.maximum(a, c)
        if not (bad1.any() or bad2.any()):
            break
        p, q = np.nonzero(bad1)
        low = np.maximum(b[p, q], d[p, q])
        lev[p, q], lev[p + 1, q + 1] = low, low
        p, q = np.nonzero(bad2)
        low = np.maximum(a[p, q], c[p, q])
        lev[p, q + 1], lev[p + 1, q] = low, low
    else:
        raise SystemExit("could not clean castle geometry")
    if ((lev > 0) != m).any():
        raise SystemExit("castle footprint changed during cleanup")
    return dict(lev=lev, xs=xs, ys=ys)


def castle_mesh(castle, platform):
    """Watertight mesh of the castle built from stacked boxes (voxel surface)."""
    lev, xs, ys = castle["lev"], castle["xs"], castle["ys"]
    zs = platform + np.array(CASTLE_Z)
    filled = np.pad(lev[None] > np.arange(len(zs) - 1)[:, None, None], 1)
    # outward-facing quad corners as (dx, dy, dz) offsets, keyed by neighbour direction (dk, di, dj)
    faces = {(1, 0, 0): [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)],
             (-1, 0, 0): [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)],
             (0, 0, 1): [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)],
             (0, 0, -1): [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)],
             (0, 1, 0): [(1, 1, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)],
             (0, -1, 0): [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)]}
    core = filled[1:-1, 1:-1, 1:-1]
    nk, ni, nj = core.shape
    tris = []
    for (dk, di, dj), corners in faces.items():
        nb = filled[1 + dk:1 + dk + nk, 1 + di:1 + di + ni, 1 + dj:1 + dj + nj]
        k, i, j = np.nonzero(core & ~nb)
        v = [np.column_stack([xs[j + a], ys[i + b], zs[k + c]]) for a, b, c in corners]
        tris.append(np.stack([v[0], v[1], v[2]], 1))
        tris.append(np.stack([v[0], v[2], v[3]], 1))
    return np.concatenate(tris)


def base_mesh(x, y, z):
    """Closed solid between z=0 and the height field z."""
    X, Y = np.meshgrid(x, y)
    top = np.stack([X, Y, z], axis=-1)
    a, b, c, d = top[:-1, :-1], top[:-1, 1:], top[1:, 1:], top[1:, :-1]
    tris = [np.stack([a, b, c], axis=-2).reshape(-1, 3, 3),
            np.stack([a, c, d], axis=-2).reshape(-1, 3, 3)]
    per = np.concatenate([top[0, :-1], top[:-1, -1], top[-1, :0:-1], top[:0:-1, 0]])
    nxt = np.roll(per, -1, axis=0)
    per0, nxt0 = per.copy(), nxt.copy()
    per0[:, 2] = 0
    nxt0[:, 2] = 0
    tris.append(np.stack([per, per0, nxt0], axis=1))
    tris.append(np.stack([per, nxt0, nxt], axis=1))
    centre = np.broadcast_to([x.mean(), y.mean(), 0.0], per0.shape)
    tris.append(np.stack([centre, nxt0, per0], axis=1))
    return np.concatenate(tris)


def skin_mesh(x, y, ztop, zbot, mask):
    """Closed solid between two height fields, restricted to the masked grid cells."""
    X, Y = np.meshgrid(x, y)
    top = np.stack([X, Y, ztop], axis=-1)
    bot = np.stack([X, Y, zbot], axis=-1)
    i, j = np.nonzero(mask)
    corners = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]       # a b c d, CCW from above
    ta, tb, tc, td = (top[p] for p in corners)
    ba, bb, bc, bd = (bot[p] for p in corners)
    tris = [np.stack([ta, tb, tc], 1), np.stack([ta, tc, td], 1),
            np.stack([ba, bc, bb], 1), np.stack([ba, bd, bc], 1)]
    padded = np.pad(mask, 1)
    sides = [((-1, 0), 0, 1), ((0, 1), 1, 2), ((1, 0), 2, 3), ((0, -1), 3, 0)]   # S E N W
    for (di, dj), p, q in sides:
        open_side = ~padded[i + 1 + di, j + 1 + dj]
        pi = (corners[p][0][open_side], corners[p][1][open_side])
        qi = (corners[q][0][open_side], corners[q][1][open_side])
        pt, pb, qt, qb = top[pi], bot[pi], top[qi], bot[qi]
        tris += [np.stack([pt, pb, qb], 1), np.stack([pt, qb, qt], 1)]
    return np.concatenate(tris)


def write_stl(path, tris):
    n = len(tris)
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    ln = np.linalg.norm(normals, axis=1, keepdims=True)
    rec = np.zeros(n, dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"] = normals / np.where(ln == 0, 1, ln)
    rec["v"] = tris
    with open(path, "wb") as f:
        f.write(b"Beaufort / Litani terrain".ljust(80, b" "))
        f.write(np.uint32(n).tobytes())
        f.write(rec.tobytes())


def check_watertight(tris):
    v = np.round(tris.reshape(-1, 3), 4)
    _, idx = np.unique(v, axis=0, return_inverse=True)
    f = idx.reshape(-1, 3)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    m = idx.max() + 1
    key = e[:, 0].astype(np.int64) * m + e[:, 1]
    rkey = e[:, 1].astype(np.int64) * m + e[:, 0]
    uniq, counts = np.unique(key, return_counts=True)
    ok = (counts == 1).all() and np.isin(rkey, uniq).all()
    vol = np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2])).sum() / 6
    return bool(ok), float(vol)


def preview(path, x, y, s, cls, info):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource
    rgb = np.zeros(cls.shape + (3,))
    for k, col in PREVIEW_RGB.items():
        rgb[cls == k] = col

    def cell_max(v):
        return np.maximum.reduce([v[:-1, :-1], v[:-1, 1:], v[1:, 1:], v[1:, :-1]])

    sc = np.where(cls == HOUSE, cell_max(info["house_top"]), (s[:-1, :-1] + s[1:, 1:]) / 2)
    c = info["castle"]
    f = int(round(GRID_MM / CASTLE_CELL_MM))
    ch = info["platform"] + np.array(CASTLE_Z)[c["lev"]]
    j0, i0 = int(round(c["xs"][0] / GRID_MM)), int(round(c["ys"][0] / GRID_MM))
    coarse = ch.reshape(ch.shape[0] // f, f, ch.shape[1] // f, f).max(axis=(1, 3))
    sub = sc[i0:i0 + coarse.shape[0], j0:j0 + coarse.shape[1]]
    inside = cls[i0:i0 + coarse.shape[0], j0:j0 + coarse.shape[1]] == CASTLE
    sub[inside] = coarse[inside]
    ls = LightSource(315, 45)
    shaded = ls.shade_rgb(rgb, sc, vert_exag=1.0, dx=GRID_MM, dy=GRID_MM, blend_mode="soft")

    fig = plt.figure(figsize=(20, 9))
    ax = fig.add_subplot(131)
    ax.imshow(shaded, origin="lower", extent=[0, x.max(), 0, y.max()])
    ax.set_title("top view (north up)")
    ax.set_xlabel("mm")
    ax = fig.add_subplot(132, projection="3d")
    X, Y = np.meshgrid(x[:-1], y[:-1])
    ax.plot_surface(X, Y, sc, facecolors=shaded, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
    ax.set_box_aspect((np.ptp(x), np.ptp(y), sc.max()))
    ax.view_init(elev=42, azim=-70)
    ax.set_axis_off()
    ax.set_title("whole model")

    # castle close-up: every fine cell drawn as a flat-topped column
    ax = fig.add_subplot(133, projection="3d")
    lev = np.pad(c["lev"], 1)
    hz = np.array([0.0] + CASTLE_Z[1:])[lev]
    xe = np.concatenate([[c["xs"][0] - CASTLE_CELL_MM], c["xs"], [c["xs"][-1] + CASTLE_CELL_MM]])
    ye = np.concatenate([[c["ys"][0] - CASTLE_CELL_MM], c["ys"], [c["ys"][-1] + CASTLE_CELL_MM]])
    XX, YY = np.meshgrid(np.repeat(xe, 2)[1:-1], np.repeat(ye, 2)[1:-1])
    ZZ = np.repeat(np.repeat(hz, 2, axis=0), 2, axis=1)
    ax.plot_surface(XX, YY, ZZ, color=(0.93, 0.90, 0.80), rstride=1, cstride=1, linewidth=0,
                    antialiased=False, lightsource=ls)
    ax.set_box_aspect((np.ptp(xe), np.ptp(ye), 5.0))
    ax.view_init(elev=38, azim=-60)
    ax.set_axis_off()
    ax.set_title(f"castle close-up ({np.ptp(c['xs']):.0f} x {np.ptp(c['ys']):.0f} mm)")
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def main():
    dem_path, osm, out = sys.argv[1], sys.argv[2], sys.argv[3]
    dem = load_dem(dem_path)
    buildings = np.load(os.path.join(osm, "buildings.npy"))
    route = np.load(os.path.join(osm, "route.npy"))
    for name, terraced in (("contours", True), ("smooth", False)):
        folder = os.path.join(out, name)
        os.makedirs(folder, exist_ok=True)
        x, y, s, cls, info = build(dem, terraced, buildings, route)
        parts = {"1_base": base_mesh(x, y, s - SKIN_MM)}
        for k, part in PART_NAMES.items():
            parts[part] = skin_mesh(x, y, s, s - SKIN_MM, cls == k)
        parts["6_houses"] = skin_mesh(x, y, info["house_top"], s - SKIN_MM, cls == HOUSE)
        parts["5_castle"] = castle_mesh(info["castle"], info["platform"])
        top = max(t[:, :, 2].max() for t in parts.values())
        print(f"{name}: {x.max():.0f} x {y.max():.0f} x {top:.1f} mm, {info['n_houses']} house cubes")
        for part in sorted(parts):
            ok, vol = check_watertight(parts[part])
            write_stl(os.path.join(folder, f"{part}.stl"), parts[part])
            print(f"  {part}: {len(parts[part])} triangles, watertight={ok}, volume={vol / 1000:.2f} cm3")
        preview(os.path.join(out, f"preview_{name}.png"), x, y, s, cls, info)
    inside = ((buildings[:, 0] > LAT_S) & (buildings[:, 0] < LAT_N) & (buildings[:, 1] > LON_W) & (buildings[:, 1] < LON_E))
    print(f"elevation {info['zmin_m']:.0f}-{info['zmax_m']:.0f} m, scale 1:{1000 / info['scale']:.0f}, "
          f"{int(inside.sum())} mapped buildings in frame, castle at x={info['castle_xy'][0]:.0f} y={info['castle_xy'][1]:.0f} mm")


if __name__ == "__main__":
    main()
