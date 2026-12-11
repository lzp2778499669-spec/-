import json, base64, io, urllib.request, sys
req = json.load(open('reports/_last_request_1654.json', encoding='utf-8'))
body = json.dumps(req).encode('utf-8')
r = urllib.request.Request('http://127.0.0.1:8770/api/generate', data=body,
                           headers={'Content-Type': 'application/json'})
try:
    with urllib.request.urlopen(r, timeout=900) as resp:
        d = json.loads(resp.read().decode('utf-8'))
except Exception as e:
    print('ERR', type(e).__name__, e)
    sys.exit(1)
print('ok=', d.get('ok'), 'ms=', d.get('ms'), 'regions=', d.get('regions'))
for k, fn in (('image', 'reports/_replay_out.png'), ('image_raw', 'reports/_replay_raw.png')):
    v = d.get(k)
    if isinstance(v, str) and v:
        open(fn, 'wb').write(base64.b64decode(v.split(',')[-1]))
        print('saved', fn)
print('prompt_chars=', d.get('prompt_chars'))
