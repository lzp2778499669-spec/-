"""用已保存的 AI 原片验证 correct()：只修色度/细节，不动结构。"""
import io, base64, numpy as np
from PIL import Image, ImageDraw
import color_render as cr, color_material as cm, _e2e_color as ez

base = Image.open("_last_preview_in.png").convert("RGB")
raw = Image.open("_e2e_ai_raw.png").convert("RGB")
items, info = [], []
for i, spec in enumerate(ez.SPECS):
    m = np.asarray(Image.open(f"_last_mask_{i}.png").convert("L")) > 127
    ys, xs = np.where(m); bw = xs.max()-xs.min()+1; bh = ys.max()-ys.min()+1
    card = Image.open(io.BytesIO(base64.b64decode(ez.card_png(spec, bw, bh).split(",",1)[1])))
    cls, sub, src = cm.classify_patch(np.asarray(base)[ys.min():ys.max()+1, xs.min():xs.max()+1], spec["name"])
    pre = cm.preset_for(sub or None, cls, min(base.size)/2048.0)
    de = cr.card_deviation(raw, card, m)
    flat = cr.flatness(raw, base, m, pre)
    wc = float(np.clip((de-6)/20, 0, 1))
    wd = float(np.clip((0.75-flat["grad_ratio"])/0.45, 0, 0.85))
    print(f'{spec["name"]:6s} dE={de:5.1f} wc={wc:.2f} grad={flat["grad_ratio"]:.2f} wd={wd:.2f}')
    if wc >= .1 or wd >= .1:
        items.append({"mask": m, "card": card, "preset": pre, "strength_color": wc, "strength_detail": wd})
out, meta = cr.correct(raw, base, items)
out.save("_e2e_corrected.png")

box=(150,1100,1800,2150); w=780; tiles=[]
for im,t in [(raw,"AI raw"),(out,"corrected")]:
    c=im.crop(box); c=c.resize((w,int(w*c.size[1]/c.size[0])),Image.LANCZOS); tiles.append((c,t))
H=tiles[0][0].size[1]+24
cv=Image.new("RGB",(w*2+8,H),"white"); d=ImageDraw.Draw(cv); x=0
for c,t in tiles:
    d.text((x+6,6),t,fill="black"); cv.paste(c,(x,24)); x+=w+8
cv.save("_e2e_correct_cmp.png")
print("saved")
