import sys, os
sys.path.insert(0, os.getcwd())
import numpy as np, server
from PIL import Image
import gen_api

base = Image.open('reports/_replay_out.png').convert('RGB')
W, H = base.size
m = np.zeros((H, W), dtype=bool)
m[int(H*0.30):int(H*0.52), int(W*0.10):int(W*0.34)] = True
sw = Image.open('material_kb/mesh/mesh_swims_light.jpg').convert('RGB')
cfg = gen_api.load_config(server.GEN_CFG_PATH)
out = server._intent_local_regen(base, {'scale': 1.0, 'rot': 0.0, 'mat_name': 'light knit mesh'},
                                 m, sw, cfg, 'NARWHAL', timeout=240)
print('result =', None if out is None else out.size)
if out is not None:
    out.save('reports/_t_localregen.png')
    a = np.asarray(out, dtype=np.int16); b = np.asarray(base, dtype=np.int16)
    d = np.abs(a - b).max(axis=2)
    print('changed px in mask =', int((d > 6)[m].sum()), '/', int(m.sum()))
    print('changed px OUTSIDE mask =', int((d > 6)[~m].sum()))
