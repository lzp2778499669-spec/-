import io, base64, json, sys
import numpy as np
from PIL import Image
import color_render as cr, color_material as cm
import _e2e_color as ez

def build(base=None, specs=None, dst="_e2e_preview.png"):
    base = base or Image.open("_last_preview_in.png").convert("RGB")
    specs = specs or ez.SPECS
    items = []
    for gi, spec in zip(json.load(open("_last_preview.json"))["groups"], specs):
        m = np.asarray(Image.open(f"_last_mask_{gi['i']}.png").convert("L")) > 127
        bw = gi["bbox"][2] - gi["bbox"][0]; bh = gi["bbox"][3] - gi["bbox"][1]
        card = Image.open(io.BytesIO(base64.b64decode(ez.card_png(spec, bw, bh).split(",", 1)[1])))
        cls, sub, src = cm.classify_patch(
            np.asarray(base)[gi["bbox"][1]:gi["bbox"][3], gi["bbox"][0]:gi["bbox"][2]], spec["name"])
        items.append({"mask": m, "card": card,
                      "preset": cm.preset_for(sub or None, cls, min(base.size) / 2048.0),
                      "seed": 7, "name": spec["name"]})
    out, _ = cr.recolor(base, items)
    out.save(dst)
    for it in items:
        sb, so = cr.surface_stats(base, it["mask"]), cr.surface_stats(out, it["mask"])
        print(f'{it["name"]:6s} {it["preset"]["class_cn"]:8s} grad {sb["grad"]:.4f}->{so["grad"]:.4f} '
              f'({so["grad"]/max(sb["grad"],1e-6):.2f}x) spec {sb["spec"]:.3f}->{so["spec"]:.3f} '
              f'({so["spec"]/max(sb["spec"],1e-6):.2f}x)')
    return out

if __name__ == "__main__":
    build()
