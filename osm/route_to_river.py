"""Shortest road route (OSM tiles) from a town to the traced Litani.

Usage: python -I route_to_river.py <lat> <lon> <output .npy>   (saves an (N, 2) array of lat, lon, town first)
Taibeh descent: 33.27498 35.52053 -> taibeh_route.npy
"""
import glob
import json
import os
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import make_beaufort_stl as m  # noqa: E402

lat0, lon0, out = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
nodes, ways = {}, []
for f in glob.glob("tile_*.json"):
    for e in json.load(open(f, encoding="utf-8"))["elements"]:
        if e["type"] == "node":
            nodes[e["id"]] = (e["lat"], e["lon"])
        elif e["type"] == "way" and e.get("tags", {}).get("highway") not in (None, "footway", "steps", "path"):
            ways.append(e)
dem = m.load_dem(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dem", "N33E035.hgt.gz"))
pr, pc = m.trace_river(dem)
rlat, rlon = m.LAT_S + pr / 3600, m.LON_W + pc / 3600
ky, kx = 110950.0, 111320 * np.cos(np.radians(33.3))     # metres per degree
ids, r, c, w = {}, [], [], []
for wy in ways:
    ns = [n for n in wy["nodes"] if n in nodes]
    for a, b in zip(ns, ns[1:]):
        d = np.hypot((nodes[a][0] - nodes[b][0]) * ky, (nodes[a][1] - nodes[b][1]) * kx)
        ia, ib = ids.setdefault(a, len(ids)), ids.setdefault(b, len(ids))
        r += [ia, ib]
        c += [ib, ia]
        w += [d, d]
graph = coo_matrix((w, (r, c)), shape=(len(ids),) * 2).tocsr()
inv = {v: k for k, v in ids.items()}
P = np.array([nodes[inv[i]] for i in range(len(ids))])
src = int(np.argmin(np.hypot((P[:, 0] - lat0) * ky, (P[:, 1] - lon0) * kx)))
dist, pred = dijkstra(graph, indices=src, return_predecessors=True)
to_river = np.min(np.hypot((P[:, 0, None] - rlat) * ky, (P[:, 1, None] - rlon) * kx), axis=1)
cand = np.nonzero((to_river < 100) & np.isfinite(dist))[0]
path = [cand[np.argmin(dist[cand])]]
while path[-1] != src:
    path.append(pred[path[-1]])
route = P[path[::-1]]
np.save(out, route)
length = np.hypot(*(np.diff(route, axis=0) * [ky, kx]).T).sum()
print(f"{len(route)} points, {length:.0f} m, ends {to_river[path[0]]:.0f} m from the river")
