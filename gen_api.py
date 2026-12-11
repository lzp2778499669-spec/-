#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
本地生图接口客户端 —— 真正调用图像生成模型（不是本地合成）

三种后端，按 provider 选择：

  0) narwhal（默认）：内网 NARWHAL 端点，**不需要 API Key**
     POST http://192.168.2.210:18080/generate_image   （另有 18083 / 18086）
     body: {"contents":[{"role":"user","parts":[{text}, {inlineData}...]}],
            "generationConfig":{"responseModalities":["TEXT","IMAGE"],
                                "imageConfig":{"aspectRatio":"1:1","imageSize":"2K"}},
            "count":1,"model_name":"NARWHAL","generate_type":"image"}
     响应双形态兼容：{"status":"success","data":{"image_base64":...}}
     与 candidates[].content.parts[].inlineData.data。

  1) openai 风格：POST {base}/v1/chat/completions
     messages[0].content = [{type:text}, {type:image_url, image_url:{url:"data:image/png;base64,..."}}...]
     返回 choices[0].message.content —— 里面是 markdown 图片链接，或直接 base64。

  2) gemini 原生：POST {base}/v1beta/models/{model}:generateContent
     contents[0].parts = [inline_data..., {text}]，返回 candidates[0]...inlineData.data

图片顺序 = prompt 里 Figure 1 / Figure 2 的编号顺序。

注意：这类接口必须直连，系统代理会拦或超时 → 统一 ProxyHandler({})。
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import socket
import time
import urllib.error
import urllib.request
from urllib.parse import urlparse

from PIL import Image

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

# ---------------- 内网 NARWHAL 默认后端（零凭证） ----------------
NARWHAL_HOST = (os.environ.get("NARWHAL_HOST") or "http://192.168.2.210").rstrip("/")
NARWHAL_PORTS = tuple(
    int(p) for p in (os.environ.get("NARWHAL_PORTS") or "18080,18083,18086").split(",")
    if p.strip().isdigit()
)
NARWHAL_SKILL = (os.environ.get("NARWHAL_SKILL") or "").strip()
NARWHAL_IMAGE_SIZE = "2K"
NARWHAL_MODEL = "NARWHAL"
# 上游支持的标准画幅。默认 1:1 会把竖幅/横幅细节图强行拉成正方形，
# 前端对比滑块里填充位置看起来整体错位；按输入图选最接近的画幅。
NARWHAL_ASPECTS = ("1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4",
                   "9:16", "16:9", "21:9")


def pick_aspect_ratio(width: int, height: int) -> str:
    """挑与输入图长宽比最接近的上游画幅（细节特写通常是竖幅 9:16）。"""
    try:
        target = float(width) / float(height)
    except Exception:                                          # noqa: BLE001
        return "1:1"
    best, best_diff = "1:1", 1e9
    for a in NARWHAL_ASPECTS:
        try:
            pw, ph = (int(x) for x in a.split(":"))
            d = abs(pw / ph - target)
        except Exception:                                      # noqa: BLE001
            continue
        if d < best_diff:
            best, best_diff = a, d
    return best

_EP_CURSOR = 0          # 三端口轮询游标（线程间只影响先后顺序，不影响正确性）

DEFAULT_MODEL = "nano-banana-pro"     # 外部网关的默认模型名
MD_IMG = re.compile(r"!\[[^\]]*\]\((https?://[^\s\)]+)\)")

# 旧版：付费网关的配置来源（现在仅作 --gen-config 的备选姿势，不再默认读取）
DEFAULT_CONFIGS = [
    r"D:/Kontext 训练素材/Comfyui-gemini-nano/config/gpt_image_config.json",
    r"D:/Kontext 训练素材/Comfyui-gemini-nano/config/chat.json",
    r"D:/Kontext 训练素材/Comfyui-gemini-nano/config/easyConfig.json",
    r"D:/Kontext 训练素材/Comfyui-gemini-nano/config/volc_seedream_config.json",
]


def configure_narwhal(host: str | None = None, ports=None, skill: str | None = None):
    """由 server.py 的 CLI 参数调用，覆盖内网端点。"""
    global NARWHAL_HOST, NARWHAL_PORTS, NARWHAL_SKILL
    if host:
        NARWHAL_HOST = str(host).strip().rstrip("/")
    if ports:
        if isinstance(ports, str):
            ports = [p for p in ports.split(",") if p.strip()]
        ps = tuple(int(p) for p in ports if str(p).strip().isdigit())
        if ps:
            NARWHAL_PORTS = ps
    if skill:
        NARWHAL_SKILL = str(skill).strip()


def narwhal_endpoints() -> list[str]:
    return [f"{NARWHAL_HOST}:{p}/generate_image" for p in NARWHAL_PORTS]


def narwhal_status(timeout: float = 1.5) -> dict:
    """TCP 可达性体检（不真的出图，快）。"""
    u = urlparse(NARWHAL_HOST)
    host = u.hostname or NARWHAL_HOST
    items = []
    for p in NARWHAL_PORTS:
        it = {"port": p, "ok": False}
        try:
            s = socket.create_connection((host, p), timeout=timeout)
            s.close()
            it["ok"] = True
        except Exception as e:                             # noqa: BLE001
            it["error"] = f"{type(e).__name__}: {e}"
        items.append(it)
    ok = any(i["ok"] for i in items)
    out = {
        "ok": ok,
        "provider": "narwhal",
        "host": NARWHAL_HOST,
        "ports": items,
        "endpoints": narwhal_endpoints(),
    }
    if not ok:
        out["error"] = (
            f"内网生图端点不可达（{host}:{','.join(str(p) for p in NARWHAL_PORTS)}），"
            "确认是否在公司内网、端点是否已启动"
        )
    return out


def _narwhal_skill_scripts() -> str | None:
    """找接入层 skill 的 scripts 目录（只用于提示来源，调用不依赖 requests）。"""
    cands = []
    if NARWHAL_SKILL:
        cands += [NARWHAL_SKILL, os.path.join(NARWHAL_SKILL, "scripts")]
    home = os.path.expanduser("~")
    cands.append(os.path.join(home, ".workbuddy", "skills", "narwhal-image-endpoint", "scripts"))
    cands.append(os.path.join(home, ".workbuddy", "skills", "narwhal-image-endpoint"))
    here = os.path.dirname(os.path.abspath(__file__))
    for _ in range(6):
        parent = os.path.dirname(here)
        if not parent or parent == here:
            break
        here = parent
        cands.append(os.path.join(here, "skills", "narwhal-image-endpoint", "scripts"))
    for c in cands:
        if c and os.path.isfile(os.path.join(c, "narwhal_client.py")):
            return c
    return None


def _parse_item(item: dict, source: str) -> dict | None:
    if not isinstance(item, dict):
        return None
    key = item.get("api_key") or item.get("apiKey")
    base = item.get("api_base_url") or item.get("base_url")
    if not key or not base:
        return None
    return {
        "name": item.get("name") or "default",
        "api_key": str(key).strip(),
        "api_base": str(base).strip().rstrip("/"),
        "model": (item.get("model") or DEFAULT_MODEL).strip(),
        "provider": (item.get("provider") or "openai").strip().lower(),
        "source": source,
    }


def _load_external(path: str) -> dict:
    if not os.path.isfile(path):
        raise RuntimeError(
            f"指定的生图配置不存在：{path}。"
            "不指定 --gen-config 时会自动走内网 NARWHAL（无需 Key）"
        )
    try:
        data = json.load(open(path, encoding="utf-8"))
    except Exception as e:                                 # noqa: BLE001
        raise RuntimeError(f"生图配置不是合法 JSON：{path}（{type(e).__name__}: {e}）")
    if isinstance(data, dict):
        data = [data]
    for item in data:
        cfg = _parse_item(item, path)
        if cfg:
            return cfg
    raise RuntimeError(
        f"生图配置里没有可用的 api_key + api_base_url：{path}。"
        "参考 gen_config.example.json"
    )


def load_config(path: str | None = None) -> dict:
    """返回 {name, api_key, api_base, model, provider, source}。

    默认走内网 NARWHAL（零凭证）；显式给 path / 环境变量 GEN_CONFIG 时走外部网关。
    """
    explicit = path or os.environ.get("GEN_CONFIG") or None
    if explicit:
        return _load_external(explicit)

    # 默认：内网 NARWHAL，不需要 API Key
    return {
        "name": "narwhal",
        "api_key": "",
        "api_base": NARWHAL_HOST,
        "model": NARWHAL_MODEL,
        "provider": "narwhal",
        "source": "内网 NARWHAL %s:%s" % (NARWHAL_HOST, ",".join(str(p) for p in NARWHAL_PORTS)),
        "endpoints": narwhal_endpoints(),
        "skill": _narwhal_skill_scripts(),
    }


def _data_url(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _b64_png(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _img_from_b64(data: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")


def _download(url: str, timeout: int = 120) -> Image.Image:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with OPENER.open(req, timeout=timeout) as r:
        return Image.open(io.BytesIO(r.read())).convert("RGB")


# ---------------- 协议 0：内网 NARWHAL ----------------
# 参考图体积控制：实测 2400² 每张 PNG → base64 约 8MB，5 组 + 锚点 + 预览
# 很容易把请求体顶到 60MB 以上，上游会长时间不响应甚至直接断连（用户侧表现为
# 「经常生成失败」）。NARWHAL 成品固定 2K，参考图超过 1600 只会白白增大请求体。
NARWHAL_REF_MAX_SIDE = int(os.environ.get("NARWHAL_REF_MAX_SIDE") or "1600")
NARWHAL_JPEG_QUALITY = int(os.environ.get("NARWHAL_JPEG_QUALITY") or "92")


def _is_mask_like(im: Image.Image) -> bool:
    """黑白选区图：几乎全部像素落在 0-8 / 247-255，改用 PNG 无损。

    选区边界决定贴回位置，JPEG 的振铃会吃掉 1–2px 边界，不能让 mask 走有损编码。
    面料小样 / 原图 / AO 灰图都不会满足这个比例。
    """
    try:
        h = im.convert("L").histogram()
        n = sum(h)
        if not n:
            return False
        extreme = sum(h[:9]) + sum(h[247:])
        return extreme / n >= 0.98
    except Exception:                                     # noqa: BLE001
        return False


# 图案替换：透明 PNG 送上游时把透明区合成到中性灰，而不是白/黑。
# 白底会诱导模型「铺白」，黑底会污染暗部；灰可被模型识别为「无内容」。
# 可用环境变量覆盖；None 表示不做特殊处理（面料/色系链路零影响）。
def _parse_alpha_bg(env_val: str) -> tuple:
    try:
        # 2026-12-08 边界修复：空字符串/全逗号 ",,," 时，直接过滤掉空条目，
        # 避免 int("") 抛 ValueError 依赖 try-except 兜底。
        parts = [int(x.strip()) for x in str(env_val).split(",") if x.strip()]
        if not parts:
            raise ValueError
        return tuple((parts * 3)[:3])
    except Exception:
        return (128, 128, 128)


PATTERN_ALPHA_BG = _parse_alpha_bg(os.environ.get("PATTERN_ALPHA_BG", "128"))


def _inline_part(im: Image.Image, keep_alpha_bg=None) -> dict:
    """PIL 图 → NARWHAL inlineData 分片（按内容自动选 PNG / JPEG，并限制尺寸）。

    keep_alpha_bg: 非 None 时，若图片带 alpha，先把它合成到该 RGB 底色再编码。
                   仅图案 swatch 使用；默认 None，其余链路行为完全不变。
    """
    w, h = im.size
    long_side = max(w, h)
    if long_side > NARWHAL_REF_MAX_SIDE > 0:
        k = NARWHAL_REF_MAX_SIDE / long_side
        im = im.resize((max(1, round(w * k)), max(1, round(h * k))), Image.LANCZOS)
    buf = io.BytesIO()
    if _is_mask_like(im):
        im.convert("L").save(buf, format="PNG", optimize=True)
        mime = "image/png"
    else:
        if keep_alpha_bg is not None and im.mode in ("RGBA", "LA"):
            rgba = im.convert("RGBA")
            bg = Image.new("RGB", im.size, tuple(keep_alpha_bg))
            bg.paste(rgba, mask=rgba.getchannel("A"))
            rgb = bg
        else:
            rgb = im.convert("RGB")
        try:
            # 实测：本机 PIL 在 1600² 高噪声照片上同时开 optimize=True +
            # subsampling=0 会抛 OSError(broken data stream)，直接导致生图请求失败。
            # 4:2:0 + 高质量足够做视觉参考，且体积更小。
            rgb.save(buf, format="JPEG", quality=NARWHAL_JPEG_QUALITY,
                     subsampling=2, optimize=True)
        except OSError:
            buf = io.BytesIO()
            try:
                rgb.save(buf, format="JPEG", quality=NARWHAL_JPEG_QUALITY,
                         subsampling=0)
            except OSError:
                buf = io.BytesIO()
                rgb.save(buf, format="PNG")
                mime = "image/png"
            else:
                mime = "image/jpeg"
        else:
            mime = "image/jpeg"
    return {"inlineData": {"mimeType": mime,
                           "data": base64.b64encode(buf.getvalue()).decode()}}


def _narwhal_body(images, prompt, image_size: str, aspect_ratio: str | None = None,
                  alpha_bg_idx: set | None = None) -> dict:
    parts = [{"text": prompt}]
    for i, im in enumerate(images):
        keep_bg = PATTERN_ALPHA_BG if (alpha_bg_idx and i in alpha_bg_idx) else None
        parts.append(_inline_part(im, keep_alpha_bg=keep_bg))
    return {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "responseModalities": ["TEXT", "IMAGE"],
            "imageConfig": {"aspectRatio": aspect_ratio or "1:1",
                            "imageSize": image_size},
        },
        "count": 1,
        "model_name": NARWHAL_MODEL,
        "generate_type": "image",
    }


def _narwhal_extract_ex(raw: dict) -> tuple[str | None, str]:
    """返回 (base64, 路径标签)。

    上游是 Flow2API-TokenDynamic 包装器：「Flow 主路径 → Gemini 兜底」。
    两条路的响应形状不同，这里顺手把用了哪条记下来 —— 2026-12-04 排查
    「AI 从 12-03 的 0% 漏画变成 36%~61% 漏画」时，唯一能拿到的上游线索
    就是这个（请求体逐字节没变，只能怀疑上游换路/换号）。
      data.image_base64      → flow（Flow 主路径）
      candidates[].inlineData → gemini（原生兜底，对 mask 约束明显更弱）
    """
    data = raw.get("data")
    if isinstance(data, dict):
        v = data.get("image_base64") or data.get("image") or data.get("b64")
        if isinstance(v, str) and len(v) > 100:
            return v, "flow"
    cands = raw.get("candidates") or [{}]
    try:
        parts = ((cands[0].get("content") or {}).get("parts") or [])
    except Exception:                                     # noqa: BLE001
        parts = []
    for p in parts:
        inline = p.get("inlineData") or p.get("inline_data")
        if isinstance(inline, dict) and inline.get("data"):
            return inline["data"], "gemini"
    for key in ("image_base64", "image", "b64", "base64"):
        v = raw.get(key)
        if isinstance(v, str) and len(v) > 100:
            return v, "flat:" + key
    return None, "none"


def _narwhal_extract(raw: dict) -> str | None:
    return _narwhal_extract_ex(raw)[0]


def _gen_narwhal(images, prompt, cfg, model, timeout, retry, retry_delay, image_size,
                 total_timeout=None, aspect_ratio=None, alpha_bg_idx=None):
    global _EP_CURSOR
    eps = cfg.get("endpoints") or narwhal_endpoints()
    ar = aspect_ratio or "1:1"
    body = _narwhal_body(images, prompt, image_size or NARWHAL_IMAGE_SIZE, ar,
                         alpha_bg_idx=alpha_bg_idx)
    payload = json.dumps(body).encode("utf-8")
    last = ""
    idx = _EP_CURSOR
    t0 = time.time()
    # 总预算：3 端口 × 多次重试 × 300s 的理论最坏耗时超过半小时，浏览器会一直
    # 转圈直到连接被中间设备掐断，用户只看到「生成失败」。这里给整次调用封顶，
    # 每次单端超时取「剩余预算」与传入 timeout 的较小值。
    budget = float(total_timeout if total_timeout is not None
                   else (os.environ.get("NARWHAL_TOTAL_TIMEOUT") or 0)) or 0
    deadline = t0 + budget if budget > 0 else None
    for attempt in range(retry + 1):
        for k in range(len(eps)):
            left = (deadline - time.time()) if deadline else timeout
            if deadline and left <= 5:
                break
            per = max(5, min(float(timeout), left)) if deadline else timeout
            ep = eps[(idx + k) % len(eps)]
            try:
                req = urllib.request.Request(
                    ep, data=payload,
                    headers={"Content-Type": "application/json"}, method="POST",
                )
                with OPENER.open(req, timeout=per) as r:
                    raw = json.loads(r.read())
                b64, _path = _narwhal_extract_ex(raw)
                if not b64:
                    raise RuntimeError(
                        "响应里没有图片，keys=%s" % list(raw.keys())[:8]
                    )
                im = _img_from_b64(b64)
                _EP_CURSOR = (idx + k + 1) % len(eps)
                return im, {
                    "model": model, "provider": "narwhal",
                    "upstream": ep, "config": cfg.get("name", "narwhal"),
                    # 上游走的哪条路（flow / gemini / flat:*）：排查漏画用
                    "upstream_path": _path,
                    "raw_keys": [str(x) for x in list(raw.keys())[:8]],
                    "image_size": image_size or NARWHAL_IMAGE_SIZE,
                    "aspect_ratio": ar,
                    "elapsed_s": round(time.time() - t0, 1),
                    "attempt": attempt + 1, "size": list(im.size),
                }
            except urllib.error.HTTPError as e:
                txt = ""
                try:
                    txt = e.read()[:400].decode("utf-8", "replace")
                except Exception:                          # noqa: BLE001
                    pass
                last = f"HTTP {e.code} @ {ep}: {txt}"
            except Exception as e:                         # noqa: BLE001
                last = f"{type(e).__name__} @ {ep}: {e}"
        idx += 1
        if attempt < retry:
            wait = retry_delay * (attempt + 1)
            if deadline:
                wait = min(wait, max(0.0, deadline - time.time()))
            if wait > 0:
                time.sleep(wait)
        if deadline and time.time() >= deadline:
            break
    raise RuntimeError(
        f"生图失败（{model} @ {NARWHAL_HOST}）：{last}"
        + (f"；总耗时 {time.time() - t0:.0f}s，已达预算 {budget:.0f}s" if budget else "")
    )


# ---------------- 协议 1：OpenAI 兼容 ----------------
def _gen_openai(images, prompt, cfg, model, timeout):
    content = [{"type": "text", "text": prompt}]
    for im in images:
        content.append({"type": "image_url", "image_url": {"url": _data_url(im)}})
    body = {
        "model": model,
        "stream": False,
        "messages": [{"role": "user", "content": content}],
    }
    url = cfg["api_base"] + "/v1/chat/completions"
    if cfg["api_base"].endswith("/v1"):
        url = cfg["api_base"] + "/chat/completions"
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {cfg['api_key']}", "Content-Type": "application/json"},
        method="POST",
    )
    with OPENER.open(req, timeout=timeout) as r:
        d = json.loads(r.read())
    msg = (d.get("choices") or [{}])[0].get("message") or {}
    text = msg.get("content") or ""
    if isinstance(text, list):
        text = "".join(p.get("text", "") for p in text if isinstance(p, dict))

    # 1) markdown 图片链接
    m = MD_IMG.search(text)
    if m:
        return _download(m.group(1)), text
    # 2) 直接 base64（有的网关这么回）
    if text.strip().startswith("data:image"):
        return _img_from_b64(text.split(",", 1)[-1]), text
    # 3) 兼容 images 字段
    for it in d.get("data") or []:
        if isinstance(it, dict) and it.get("b64_json"):
            return _img_from_b64(it["b64_json"]), text
    raise RuntimeError(f"模型没返回图片，原文：{text[:300]}")


# ---------------- 协议 2：Gemini 原生 ----------------
def _gen_gemini(images, prompt, cfg, model, timeout, image_size="1K"):
    parts = [{"inline_data": {"mime_type": "image/png", "data": _b64_png(im)}} for im in images]
    parts.append({"text": prompt})
    body = {
        "contents": [{"parts": parts}],
        "generationConfig": {"responseModalities": ["IMAGE"],
                             "imageConfig": {"imageSize": image_size}},
    }
    url = f"{cfg['api_base']}/v1beta/models/{model}:generateContent"
    if cfg["api_base"] == "https://generativelanguage.googleapis.com":
        headers = {"x-goog-api-key": cfg["api_key"], "Content-Type": "application/json"}
    else:
        headers = {"Authorization": f"Bearer {cfg['api_key']}", "Content-Type": "application/json"}
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    with OPENER.open(req, timeout=timeout) as r:
        d = json.loads(r.read())
    for cand in d.get("candidates") or []:
        for part in ((cand.get("content") or {}).get("parts") or []):
            for k in ("inlineData", "inline_data"):
                if isinstance(part.get(k), dict) and part[k].get("data"):
                    return _img_from_b64(part[k]["data"]), ""
    raise RuntimeError("Gemini 原生协议没拿到 inlineData")


def generate(images: list[Image.Image], prompt: str, cfg: dict,
             model: str | None = None, timeout: int = 240,
             retry: int = 1, retry_delay: float = 3.0,
             provider: str | None = None,
             image_size: str | None = None,
             total_timeout: float | None = None,
             aspect_ratio: str | None = None,
             alpha_bg_idx: set | None = None) -> tuple[Image.Image, dict]:
    """真正生成一张图。失败抛 RuntimeError，带可定位原因。

    alpha_bg_idx: 图案 swatch 在 images 里的下标集合，这些图带 alpha 时
                  合成到中性灰再送上游；默认 None，其余链路零影响。
    """
    prov = (provider or cfg.get("provider") or "narwhal").strip().lower()
    if prov in ("narwhal", "local"):
        model = model or cfg.get("model") or NARWHAL_MODEL
        return _gen_narwhal(images, prompt, cfg, model, timeout,
                            retry, retry_delay, image_size, total_timeout,
                            aspect_ratio, alpha_bg_idx=alpha_bg_idx)

    model = model or cfg.get("model") or DEFAULT_MODEL
    last = ""
    for attempt in range(retry + 1):
        t0 = time.time()
        try:
            if prov == "gemini":
                im, _ = _gen_gemini(images, prompt, cfg, model, timeout,
                                    image_size or "1K")
            else:
                im, _ = _gen_openai(images, prompt, cfg, model, timeout)
            return im, {
                "model": model, "provider": prov,
                "upstream": cfg["api_base"], "config": cfg["name"],
                "elapsed_s": round(time.time() - t0, 1),
                "attempt": attempt + 1, "size": list(im.size),
            }
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read()[:400].decode("utf-8", "replace")
            except Exception:                              # noqa: BLE001
                pass
            last = f"HTTP {e.code}: {body}"
        except Exception as e:                             # noqa: BLE001
            last = f"{type(e).__name__}: {e}"
        if attempt < retry:
            time.sleep(retry_delay * (attempt + 1))
    raise RuntimeError(f"生图失败（{model} @ {cfg['api_base']}）：{last}")
