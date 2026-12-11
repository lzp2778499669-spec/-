import sys, os, json, base64, io
sys.path.insert(0, os.getcwd())
import numpy as np, server
from PIL import Image

# 1) base：成品图，把鞋领选区抹成中性灰（模拟"这块还没画"）
base = Image.open(r'C:/Users/LINZHANPENG/Downloads/shoe_final_20261209_172201.png').convert('RGB')
mask = np.asarray(Image.open('reports/dbg/region_171938_knit_rib.png').convert('L')) > 127
arr = np.asarray(base).copy()
arr[mask] = np.array([150, 150, 150], dtype=np.uint8)
base2 = Image.fromarray(arr)
base2.save('reports/_t_heel_base.png')

sw = Image.open('material_kb/pbr/mesh_blue_waffle/albedo.png').convert('RGB')
sw.save('reports/_t_heel_swatch.png')

g = {
    'name': 'heel', 'mat_name': '蓝色华夫格', 'mat_category': 'mesh',
    'mat_key': 'mesh_blue_waffle', 'mat_braid': False,
    'fabric': 'data:image/png;base64,' + base64.b64encode(
        open('material_kb/pbr/mesh_blue_waffle/albedo.png','rb').read()).decode(),
    'scale': 0.16, 'rot': 0.0, 'mode': 'repeat',
    'mask': mask,
}
req = {'module': 'fabric', 'quality': 'high', 'intent_v3': True,
       'intent_prompt': True, 'color_mode': False, 'pattern_mode': False,
       'groups': [g]}
_cap = {}
def _fake_json(self, obj, code=200):
    _cap['obj'] = obj
    return None
server.Handler._json = _fake_json
h = object.__new__(server.Handler)
server.Handler._generate_intent_v3(h, base2, [g], req, 0.0)
obj = _cap.get('obj') or {}
img = obj.get('image') or ''
print('ok=', obj.get('ok'), 'img_len=', len(img))
out = None
if img:
    out = Image.open(io.BytesIO(base64.b64decode(img.split(',')[-1]))).convert('RGB')
if out is not None:
    out.save('reports/_t_heel_out.png')
    a = np.asarray(out.convert('RGB'), dtype=np.int16)
    b = np.asarray(base2, dtype=np.int16)
    d = np.abs(a-b).max(axis=2)
    print('changed in mask =', int((d>6)[mask].sum()), '/', int(mask.sum()),
          '=%.0f%%' % (100.0*(d>6)[mask].mean()))
