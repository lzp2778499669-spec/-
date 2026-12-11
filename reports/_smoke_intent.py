import json, base64, sys, urllib.request
def d(p):
    return 'data:image/png;base64,' + base64.b64encode(open(p,'rb').read()).decode()
def j(p):
    return 'data:image/jpeg;base64,' + base64.b64encode(open(p,'rb').read()).decode()
lm = 'material_kb/pbr/fur_silver_long/'
import os
sw = None
for f in sorted(os.listdir(lm)):
    if f.lower().endswith(('.png', '.jpg', '.jpeg')):
        sw = j(lm + f); print('swatch =', f); break
poly = [[120,300],[300,286],[330,360],[335,470],[300,530],[180,545],[120,470],[108,380]]
req = {
  'module': 'fabric', 'quality': 'high', 'intent_v3': True, 'intent_prompt': True,
  'color_mode': False, 'pattern_mode': False, 'material_mode': False,
  'base': d('reports/_replay_out.png'),
  'groups': [{
      'name': 'smoke', 'mat_name': '银灰长毛皮草', 'mat_category': 'fur',
      'fabric': sw, 'scale': 1.0, 'rot': 0.0, 'mode': 'repeat',
      'mat_braid': False, 'masks': [{'name': 'smoke', 'points': poly}],
  }],
}
r = urllib.request.Request('http://127.0.0.1:8770/api/generate',
    data=json.dumps(req).encode(), headers={'Content-Type': 'application/json'})
try:
    with urllib.request.urlopen(r, timeout=900) as resp:
        out = json.loads(resp.read().decode())
    print('ok=', out.get('ok'), 'ms=', out.get('ms'), 'err=', out.get('msg') or out.get('error'))
    for k, fn in (('image','reports/_smoke_out.png'), ('image_raw','reports/_smoke_raw.png')):
        v = out.get(k)
        if isinstance(v, str) and v:
            open(fn,'wb').write(base64.b64decode(v.split(',')[-1])); print('saved', fn)
except Exception as e:
    print('ERR', type(e).__name__, e); sys.exit(1)
