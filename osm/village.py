"""Extract a village's administrative boundary polygon from the OSM tiles.

Usage: python -I village.py <relation id> <output .npy>   (saves an (N, 2) array of lat, lon)
Deir Mimas: relation 13137253 -> deir_mimas.npy
"""
import glob
import json
import sys

import numpy as np

rel_id, out = int(sys.argv[1]), sys.argv[2]
nodes, ways, rel = {}, {}, None
for f in glob.glob("tile_*.json"):
    for e in json.load(open(f, encoding="utf-8"))["elements"]:
        if e["type"] == "node":
            nodes[e["id"]] = (e["lat"], e["lon"])
        elif e["type"] == "way":
            ways[e["id"]] = e["nodes"]
        elif e["type"] == "relation" and e["id"] == rel_id:
            rel = e
segs = [list(ways[m["ref"]]) for m in rel["members"] if m["type"] == "way" and m.get("role") == "outer"]
ring = segs.pop(0)
while segs:                      # chain the outer ways end to end into one ring
    for k, s in enumerate(segs):
        if s[0] == ring[-1]:
            ring += s[1:]
        elif s[-1] == ring[-1]:
            ring += s[::-1][1:]
        else:
            continue
        segs.pop(k)
        break
    else:
        raise SystemExit("outer ways do not form one ring")
missing = [n for n in ring if n not in nodes]
if missing:
    raise SystemExit(f"{len(missing)} boundary nodes missing from the tiles")
poly = np.array([nodes[n] for n in ring])
np.save(out, poly)
print(f"{len(poly)} points, closed={ring[0] == ring[-1]}, lat {poly[:, 0].min():.4f}-{poly[:, 0].max():.4f}, "
      f"lon {poly[:, 1].min():.4f}-{poly[:, 1].max():.4f}")
