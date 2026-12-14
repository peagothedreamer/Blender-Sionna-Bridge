"""Run next to solver.py on the Linux GPU host. Use the batch job's config."""
import json
from pathlib import Path
import sys
import tempfile

import sionna.rt as rt
import solver

cfg = json.loads((Path(sys.argv[1])/'job.json').read_text())
for node in cfg['nodes']:
    node['position'] = [a+b for a,b in zip(node['position'], cfg['origin_m'])]
cfg['origin_m'] = [0,0,0]
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    (root/'job.json').write_text(json.dumps(cfg))
    (root/'scene.xml').symlink_to(rt.scene.san_francisco)
    (root/'meshes').symlink_to(Path(rt.scene.san_francisco).parent/'meshes')
    solver.solve(root, merge=True)
    print((root/'result.json').read_text())
