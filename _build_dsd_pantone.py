"""Build compact local Pantone dataset from D.SD reference API responses."""
import json
import os

BASE = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.join(os.path.dirname(os.path.dirname(BASE)), '2026-12-03-09-21-20', '_ref_tmp')


def load(sort):
    with open(os.path.join(TMP, f'pantone_sort_{sort}.txt'), encoding='utf-8') as f:
        raw = f.read().split('|', 1)[1]
    d = json.loads(raw)
    assert d.get('status') == 200
    return d['result']


def hex_to_lab(hex_color):
    """sRGB -> CIE Lab (D65)，与前端 hexToLab 一致，供色号匹配使用。"""
    v = str(hex_color or '').lstrip('#')
    if len(v) != 6:
        return None
    try:
        r, g, b = (int(v[i:i + 2], 16) for i in (0, 2, 4))
    except ValueError:
        return None
    lin = []
    for ch in (r, g, b):
        c = ch / 255
        lin.append(((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92)
    x = (lin[0] * 0.4124 + lin[1] * 0.3576 + lin[2] * 0.1805) / 0.95047
    y = lin[0] * 0.2126 + lin[1] * 0.7152 + lin[2] * 0.0722
    z = (lin[0] * 0.0193 + lin[1] * 0.1192 + lin[2] * 0.9505) / 1.08883

    def f(t):
        return t ** (1 / 3) if t > 0.008856 else (7.787 * t) + (16 / 116)

    fx, fy, fz = f(x), f(y), f(z)
    return {
        'l': round(116 * fy - 16, 1),
        'a': round(500 * (fx - fy), 1),
        'b': round(200 * (fy - fz), 1),
    }


data = {'categories': [], 'groups': {}, 'match': []}
for sort in ('1', '2'):
    src = load(sort)
    groups = []
    for g in src:
        colors = []
        for c in (g.get('color_list') or {}).get('all', []):
            hex_color = str(c.get('color_rgbhex') or '').upper()
            code = str(c.get('code') or '')
            name_zh = str(c.get('name_zh') or '')
            name = str(c.get('name') or '')
            colors.append([hex_color, code, name_zh, name])
            if sort == '1':
                lab = hex_to_lab(hex_color)
                if lab:
                    data['match'].append({
                        'c': code,
                        'n': name_zh or name,
                        'x': '#' + hex_color,
                        'lib': str(c.get('type') or 'TCX').upper(),
                        **lab,
                    })
        groups.append({'name': g.get('hue') or '', 'preview': [str(x).upper() for x in (g.get('color_rgbhex') or [])], 'colors': colors})
    data['groups'][sort] = groups
    if sort == '1':
        data['categories'] = [{'name': g['name'], 'preview': g['preview'], 'count': len(g['colors'])} for g in groups]

out = os.path.join(BASE, 'web', 'dsd-pantone.json')
with open(out, 'w', encoding='utf-8') as f:
    json.dump(data, f, ensure_ascii=False, separators=(',', ':'))
print('wrote', out, os.path.getsize(out), 'bytes')
print('categories', [(c['name'], c['count']) for c in data['categories']])
print('match colors', len(data['match']))
