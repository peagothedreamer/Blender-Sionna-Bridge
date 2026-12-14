"""Linux worker. Arguments are job folders from the two city.py uploads."""
import json
import resource
import subprocess
import sys
import time
from pathlib import Path


def once(path):
    import sionna.rt as rt
    import drjit as dr
    import mitsuba as mi
    native = path == 'native'
    xml = rt.scene.san_francisco if native else str(Path(path, 'scene.xml').resolve())
    dr.sync_thread()
    t0 = time.perf_counter()
    scene = rt.load_scene(xml, merge_shapes=native)
    dr.sync_thread()
    elapsed = time.perf_counter()-t0
    return dict(seconds=elapsed, objects=len(scene.objects), variant=mi.variant(),
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if sys.argv[1] == '--once':
    print(json.dumps(once(sys.argv[2])))
else:
    cases = {'native': 'native', 'batch': sys.argv[1], 'simplified': sys.argv[2]}
    result = {key: [] for key in cases}
    for i in range(3):
        keys = list(cases)
        for key in keys[i:] + keys[:i]:
            raw = subprocess.check_output([sys.executable, __file__, '--once', cases[key]])
            result[key].append(json.loads(raw))
    print(json.dumps(result, indent=2))
