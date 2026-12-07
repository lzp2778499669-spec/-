#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""seam A/B 重复采样：给「配置效应」补上重复样本，分离出片噪声。

背景（reports/seam-ab-rejudge-20261204.md）：
  原 seam_ab.csv 每个 (样本, 配置) 只有 1 张成片，配置差异与端点出片噪声混在
  一起，只能当方向性排查。本轮对**有信号的 3 个配置**补重复：
    default / pbr_off / ring_off（bake_off、texture_off 的 Δ 在噪声内，不重复）
  4 个样本 × 3 次重复 = 36 张。

约定：
  - 成片写 reports/seam_ab_repeat3/final_<sid>_<cfg>_r<n>.png，不覆盖任何既有产物；
  - 每次成功立即追写 repeat.csv（断点续跑安全）；
  - --resume 跳过已有成片且已记入 csv 的格子。
"""
import argparse
import csv
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import ab_c1                                # noqa: E402
import sample_matrix as SM                  # noqa: E402
import seam_ab as SA                        # noqa: E402

OUT_DIR = os.path.join(HERE, "seam_ab_repeat3")
OUT_CSV = os.path.join(OUT_DIR, "repeat.csv")
CONFIGS = ("default", "pbr_off", "ring_off")
SAMPLES = ("f01", "f05", "f06", "f08")
REPS = 3
FIELDS = ["sample_id", "config", "rep", "old_seam", "new_seam_b12",
          "new_seam_b8", "new_seam_b12_blur", "detail", "wall_clock_s"]


def load_rows():
    if not os.path.exists(OUT_CSV):
        return []
    with open(OUT_CSV, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def dump_rows(rows):
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT_CSV, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def one(sid, cfg, rep):
    d = os.path.join(SM.SAMP_DIR, sid)
    base_p = os.path.join(d, "base.png")
    mask_p = os.path.join(d, "mask_1.png")
    base, gs, tg, meta = ab_c1.rebuild_groups(sid)
    body = {
        "module": meta["page"], "base": SM.b64url(base), "groups": gs,
        "quality": "2k", "weight_direct": True, "texture_lock": True,
        "pbr_local": False, "color_mode": False, "c1_strength": 0.0,
    }
    body.update(SA.CONFIGS[cfg])
    fp = os.path.join(OUT_DIR, "final_%s_%s_r%d.png" % (sid, cfg, rep))
    t0 = time.time()
    last = None
    for attempt in (1, 2):
        try:
            resp = SM.post("/api/generate", body, timeout=1500)
            if not resp.get("ok"):
                raise RuntimeError(resp.get("msg") or str(resp)[:200])
            SM.save_url(resp["image"], fp)
            last = None
            break
        except Exception as e:                                  # noqa: BLE001
            last = e
            print("      第 %d 次失败：%s" % (attempt, e), flush=True)
            time.sleep(3)
    if last is not None:
        raise last
    s = SA.score(base_p, fp, mask_p)
    s.update(sample_id=sid, config=cfg, rep=rep,
             wall_clock_s=round(time.time() - t0, 1))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", nargs="*", default=list(SAMPLES))
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS))
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    rows = load_rows()
    done = {(r["sample_id"], r["config"], int(r["rep"])) for r in rows}
    todo = [(s, c, r) for s in a.samples for c in a.configs
            for r in range(1, a.reps + 1)]
    if a.resume:
        todo = [t for t in todo if t not in done]
    print("待跑 %d 格（已存在 %d 格）" % (len(todo), len(done)), flush=True)

    ok = fail = 0
    for i, (sid, cfg, rep) in enumerate(todo, 1):
        print("[%d/%d] %s %s r%d 提交中…" % (i, len(todo), sid, cfg, rep), flush=True)
        try:
            s = one(sid, cfg, rep)
        except Exception as e:                                  # noqa: BLE001
            print("   ✗ 放弃：%s" % e, flush=True)
            fail += 1
            continue
        rows = [r for r in rows if not (r["sample_id"] == sid
                                        and r["config"] == cfg
                                        and int(r["rep"]) == rep)]
        rows.append(s)
        ok += 1
        dump_rows(rows)
        print("   ✓ old=%.3f b12=%.3f b8=%.3f lp12=%+.3f detail=%.3f (%.0fs)"
              % (s["old_seam"], s["new_seam_b12"], s["new_seam_b8"],
                 s["new_seam_b12_blur"], s["detail"], s["wall_clock_s"]), flush=True)

    print("\n完成：成功 %d，失败 %d，结果 %s" % (ok, fail, OUT_CSV), flush=True)
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
