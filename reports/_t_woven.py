import json, base64, sys, urllib.request
def d(p): return 'data:image/png;base64,' + base64.b64encode(open(p,'rb').read()).decode()
def j(p): return 'data:image/jpeg;base64,' + base64.b64encode(open(p,'rb').read()).decode()
poly = [[150,330],[330,300],[420,340],[430,470],[380,540],[220,555],[140,470]]
req = {
  'module':'fabric','quality':'high','intent_v3':True,'intent_prompt':True,
  'color_mode':False,'pattern_mode':False,'material_mode':False,
  'base': d('reports/_t_base_full.png'),
  'groups':[{
      'name':'深蓝牛仔布纹','mat_name':'深蓝牛仔布纹','mat_category':'纺织',
      'fabric': j('web/fabrics/textile_denim_blue.jpg'),
      'scale':1.0,'rot':0.0,'mode':'repeat','mat_braid':False,
      'masks':[{'name':'denim','points':poly}],
  }],
}
r = urllib.request.Request('http://127.0.0.1:8770/api/generate',
    data=json.dumps(req).encode(), headers={'Content-Type':'application/json'})
with urllib.request.urlopen(r, timeout=900) as resp:
    out = json.loads(resp.read().decode())
print('ok=',out.get('ok'),'ms=',out.get('ms'),'err=',out.get('msg') or out.get('error'))
for k,fn in (('image','reports/_t_woven_out.png'),):
    v=out.get(k)
    if isinstance(v,str) and v:
        open(fn,'wb').write(base64.b64decode(v.split(',')[-1])); print('saved',fn)
