#!/usr/bin/env python3
import sys
import json

from ome_zarr_transformnd import OmeZarrTransformGraph
import numpy as np
import zarr

path, src, tgt, coords_json = sys.argv[1:]
coords = np.array(json.loads(coords_json), float)
grp = zarr.open_group(path)
g = OmeZarrTransformGraph()
g.add_group(grp, True)
out = g.transform(src, tgt, coords)
print(json.dumps({"coordinates": out.tolist()}))
