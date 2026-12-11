import json, base64
def b64(p):
    return 'data:image/png;base64,' + base64.b64encode(open(p,'rb').read()).decode()
base = b64('reports/_replay_out.png')
fabric = 'data:image/jpeg;base64,' + base64.b64encode(
    open('material_kb/mesh/mesh_swatch_teal.jpg','rb').read()).decode() \
    if __import__('os').path.exists('material_kb/mesh/mesh_swatch_teal.jpg') else None
