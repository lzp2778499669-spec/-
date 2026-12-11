/* 面料材质填充
 * 数据坐标 = 原图像素坐标（接口返回的 maskCoords 就是原图尺寸，width/height 原样回显）
 * 渲染 = 底图 + 每类一张离屏层（bbox 大小，even-odd 裁剪，平铺循环）
 */
'use strict';

/* 2026-12-07：分类生成策略改为后台静默识别、自动套用，前端不再暴露配置入口。
 * 后台仍按文件名/分类文字自动识别分类并套用 material_kb/gen_policy.json，不受此开关影响。
 * 需要重新开放「分类生成策略」页签时，把下面改成 true 即可。 */
const POLICY_TAB_VISIBLE = false;

/* 2026-12-07 生图链路 v2（面料填充页）：
 *   · 送图：原图 / 铺好的预览 / 面料小样(已合入 PBR 凹凸) / 每组蒙版 —— 不再单独送 AO 与高度图
 *   · 后处理：漏画补齐 + 结构关系（交界压边与接触阴影）保留；选区仍裁越界、外扩 6–12px 过渡圈
 *   · 去掉：漏画重发质检、成片保险丝、区域回贴（含收口冻结与绒毛外溢）
 * 一键回退：把下面改成 false，所有参数立刻回到旧链路。 */
const GEN_V2 = true;

const $ = (s) => document.querySelector(s);
window.addEventListener('error', (e) => {
  document.title = 'JSERR ' + e.message;
  const el = document.getElementById('hud');
  if (el) el.textContent = 'JS 错误：' + e.message;
});
window.addEventListener('unhandledrejection', (e) => {
  document.title = 'JSERR ' + (e.reason && e.reason.message || e.reason);
  const el = document.getElementById('hud');
  if (el) el.textContent = 'JS 错误：' + (e.reason && e.reason.message || e.reason);
});
const MAX_SIDE = 2400;            // 处理上限，超过先缩图（接口能到 4096，但浏览器多层平铺会卡）
// 上传体积预算：以前是 1.6MB，高清细节图（如 1400×2400 的鞋面特写）会被
// while 循环反复重编码，一路压到 735×1240 —— 用户上传的是高清图，拿回去的
// 却是糊的，这就是「清晰度不够」的头号原因。后端送给模型的参考图本来就
// 会限到 1600 长边，前端没必要替它「减肥」，让原图分辨率活下来。
const UPLOAD_BUDGET = 4_500_000;  // dataURL 字符数上限（约 3.4MB 二进制）
const UPLOAD_QUALITY = 0.95;      // 需要缩图时的重编码质量
const PALETTE = [
  [255, 59, 48], [0, 160, 255], [61, 220, 132], [255, 159, 10], [175, 82, 222],
  [0, 199, 190], [255, 214, 10], [255, 45, 145], [120, 200, 60], [90, 130, 255],
  [240, 120, 0], [0, 160, 120], [160, 60, 220],
];

const cv = $('#cv');
const ctx = cv.getContext('2d', { willReadFrequently: false });

// 当前页面：面料填充 original / 色系替换 recolor / 图案替换 pattern / 材质替换 material / 图案上身 onbody。
// 材质替换 = 图案替换的镜像板块（上传鞋图 + 材质图 → 结构分割 → 填入选区 → 生成），
// 去掉了「图案应用 / 效果图预览」两块；底层与图案替换共用同一套 pattern 物理引擎。
// 必须在文件顶部声明——初始化早期的 syncGenButtons→genUnlocked 就会读到它，
// 放在文件中部会让 isRecolorWork() 触发 let 暂时性死区，整页脚本中断。
let ACTIVE_PAGE = 'original';
const pageSnapshots = { original: null, recolor: null, pattern: null, material: null, onbody: null };

const S = {
  W: 0, H: 0,
  img: null,
  masks: [],
  mats: [],
  pats: [],            // 图案库（图案替换页独立，绝不与面料库混用）
  sel: new Set(),
  hoverId: null,
  lockId: null,
  dragMat: null,
  showOutline: false,
  showLabels: true,
  panning: null,
  busy: false,
  lastDataUrl: null,
  imageId: null,
  lastResult: null,
  cmpAfter: null,
  cmpBases: [],
  cmpIdx: 0,
  cmpPos: 50,
  spaceDown: false,     // 长按空格 = 平移画布
  overCanvas: false,    // 鼠标是否在画布上
  pan: null,            // 普通模式下的平移手势
  press: null,          // 完成后拖拽图案
  pendingQueue: [],     // 待填充面料队列（按选用顺序）
  _suppressClick: false, // 空格拖动时吞掉浮动按钮的误触
};

let pmEyeActive = false;   // 提取色系替换：吸管是否开启（只有开启后才允许画布取色）
let gradToolActive = false; // 渐变色系替换：画布选区渐变拉杆是否激活
let gradUiController = null; // 由色系 IIFE 注入：load/show/hide
/* 由自定义色系弹窗注入：画布交互（点选区）时反向同步两页内容，避免提到未定义变量 */
let cwHooks = { regionHex: null, syncFromActive: null, syncExtractFromRegion: null };
/* 色系页「材质色感」已改为 AI 按用户编辑的选区自动判读（2026-12-02）：
   不再有手动按钮，也不再向后端发送 mat_class。改选区即改判读依据。 */

const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

/* ---------------- 结构分割状态 ----------------
 * 每个选区 = 与画布同尺寸的 mask canvas + 自己的颜色 / 历史 / 面料。
 * Z.mask / Z.mctx / Z.hist / Z.hi 始终指向「当前选区」，原有工具代码直接复用。
 * 点「完成」后 finalized=true，锁定结构，进入逐个选区的面料填充。
 */
const Z = {
  on: false,            // 结构分割编辑中
  finalized: false,     // 已完成结构，进入填充/图案调整
  tool: 'auto',         // auto | pen | move | brush | eraser | invert
  brush: 28,            // 笔画粗细（原图像素）
  regions: [],          // 所有结构选区
  active: null,         // 当前选区（编辑 / 填充 / 调整目标）
  hoverRegion: null,    // 填充阶段鼠标下的选区
  _seq: 0,
  _antsRaf: 0,
  _antsAt: 0,
  ants: 0,
  mask: null, mctx: null,
  hist: [], hi: -1,
  prev: null,
  pen: null,            // 钢笔点集
  hoverPt: null,
  penAdd: true,         // 钢笔合成方式：true=增加选区，false=减去选区
  editing: null,        // 正在编辑的选区（只有进入编辑态才能用钢笔/画笔/橡皮）
  editBase: null,       // 进入编辑态时的 mask 快照（用于「重置」）
  mergeFrom: null,      // 「合并选区」等待用户点击的源选区
  view: { z: 1, x: 0, y: 0 },
};
const ZCOLOR = '#cbff2e';

/* 面积占比：缩到 ~320px 栅格化后数像素（even-odd，和裁剪规则一致） */
const _ac = document.createElement('canvas');
function areaOf(path) {
  const k = 320 / Math.max(S.W || 1, S.H || 1);
  const w = Math.max(1, Math.round(S.W * k)), h = Math.max(1, Math.round(S.H * k));
  _ac.width = w; _ac.height = h;
  const c = _ac.getContext('2d');
  c.setTransform(1, 0, 0, 1, 0, 0);
  c.clearRect(0, 0, w, h);
  c.fillStyle = '#fff';
  c.save(); c.scale(k, k); c.fill(path, 'evenodd'); c.restore();
  const d = c.getImageData(0, 0, w, h).data;
  let n = 0;
  for (let i = 3; i < d.length; i += 4) if (d[i] > 127) n++;
  return (n / (w * h)) * 100;
}

/* ---------------- 内置测试面料 ---------------- */
/* ---------------- 工具 ---------------- */
function toImg(ev) {
  const r = cv.getBoundingClientRect();
  return {
    x: (ev.clientX - r.left) * (cv.width / r.width),
    y: (ev.clientY - r.top) * (cv.height / r.height),
  };
}
const isOver = (m, x, y) =>
  x >= m.bbox[0] && x <= m.bbox[2] && y >= m.bbox[1] && y <= m.bbox[3];

function pick(x, y) {
  let best = null, bestArea = Infinity;
  for (const m of S.masks) {
    if (!isOver(m, x, y)) continue;
    if (!ctx.isPointInPath(m.path, x, y, 'evenodd')) continue;
    const a = (m.bbox[2] - m.bbox[0]) * (m.bbox[3] - m.bbox[1]);
    if (a < bestArea) { bestArea = a; best = m; }
  }
  return best;
}

function rgba(c, a) { return `rgba(${c[0]},${c[1]},${c[2]},${a})`; }

function hud(t) { $('#hud').textContent = t; }

/* 生成加载态：中间画布被弹窗锁定。滚轮 / 空格平移 / 快捷键都据此放行或拦截，
   保证只有左右两栏能操作，画布不响应。 */
function genAnimActive() {
  const el = $('#genAnim');
  return !!el && !el.classList.contains('hide');
}

function busy(on, text) {
  S.busy = on;
  let el = $('#busy');
  if (on && !el) {
    el = document.createElement('div');
    el.id = 'busy'; el.className = 'busy';
    el.innerHTML = `<div class="spin"></div><span>${text || '处理中…'}</span>`;
    $('.wrap').appendChild(el);
  } else if (!on && el) el.remove();
}

/* ---------------- 分割 ---------------- */
async function segment(dataUrl, owner) {
  if (!dataUrl) return;
  // 分割接口往返期间用户可能切页：结果只能回写发起页，绝不污染当前页
  const page = owner || ACTIVE_PAGE;
  const stale = () => ACTIVE_PAGE !== page;
  S.lastDataUrl = dataUrl;
  busy(true, '分割中…');
  hud('分割中…');
  const t0 = performance.now();
  try {
    const res = await fetch('/api/seg', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ base64_string: dataUrl.split(',')[1], module: pageModule() }),
    });
    const d = await res.json();
    if (stale()) {
      // 切页后只把 imageId 记回发起页快照，masks/画布一律不写当前页
      const snap = pageSnapshots[page];
      if (snap) snap.imageId = d.image_id || null;
      return;
    }
    if (d.code !== 0) {
      const err = new Error(d.msg || ('code ' + d.code));
      err.detail = d.upstream_body || '';
      err.status = d.upstream_status;
      throw err;
    }
    S.imageId = d.image_id || null;
    buildMasks(d);
    clearFail();
    const dt = ((performance.now() - t0) / 1000).toFixed(1);
    hud(`${S.W}×${S.H} · ${S.masks.length} 类材质 · 分割 ${dt}s`
      + (Z.on ? ' · 悬停看结构，点部件选中，完成后填面料' : ''));
  } catch (e) {
    console.error(e);
    const msg = e.status ? `${e.message}（HTTP ${e.status}）` : e.message;
    hud('分割失败：' + msg);
    document.title = 'SEG FAIL ' + msg;
    segFail(msg, e.detail || '');
  } finally {
    busy(false);
  }
}

function pbrLocalEnabled() {
  const el = $('#pbrLocal');
  return !el || el.checked !== false;
}

/* 新写法（意图驱动）：2026-12-07 三面料 A/B 验证后转默认开。
   取消勾选 → 显式传 intent_prompt=false 回退旧写法；仅面料页有此勾选框。 */
function intentPromptEnabled() {
  const el = $('#intentPrompt');
  return !el || el.checked !== false;
}

/* 后处理开关：默认关（与意图写法的现状一致）。
   勾选 → 显式 intent_postprocess=true，服务端把织纹保真 / 结构关系 /
   漏画补齐 / PBR 纹理落地四道本地后处理接回来；不勾 → 显式 false，
   覆盖分类策略里的 skip_postprocess，行为与改动前逐像素一致。 */
function postProcessEnabled() {
  const el = $('#postProcess');
  return !!(el && el.checked);
}

function syncPostProcessUi() {
  const s = $('#postProcessState');
  const el = $('#postProcess');
  // 旧写法链路（intent_prompt=false）本身就会跑全部后处理，开关无意义 → 置灰，
  // 避免出现「关着但实际在跑」的错觉。
  const oldStyle = !intentPromptEnabled();
  if (el) el.disabled = oldStyle;
  if (s) s.textContent = oldStyle ? '旧写法恒开' : (postProcessEnabled() ? '开' : '关');
}

/* 纹理落地开关（2026-12-07）：把面料包 albedo 高频 + 法线凹凸按 default_tile
   铺进选区。默认关 —— 链路 v2 已经把小样凹凸合进送图，这一档是「模型画的
   颗粒不像面料库」时的补救，等于铺第二遍，只在需要时开。 */
function pbrLandingEnabled() {
  const el = $('#pbrLanding');
  return !!(el && el.checked);
}

function syncPbrLandingUi() {
  const s = $('#pbrLandingState');
  const el = $('#pbrLanding');
  const oldStyle = !intentPromptEnabled();
  if (el) el.disabled = oldStyle;
  if (s) s.textContent = oldStyle ? '旧写法恒开' : (pbrLandingEnabled() ? '开' : '关');
}

/* 图片画质：三按钮分段，读选中项的 data-q，默认 2k */
function getQuality() {
  const on = document.querySelector('#genQuality button.on');
  return (on && on.dataset.q) || '2k';
}

/* POST JSON；后端 image_id 缓存失效（重启 / 超过 IMG_CACHE_MAX / 分割未回 id）时
   自动带本地原图重试一次，避免用户看到「缺少底图」这种开发者文案后卡死。 */
async function postJSONWithBaseRetry(path, payload, timeoutMs = 0) {
  const send = (body) => {
    // 生图最长可达数分钟：没有超时时浏览器会一直转圈，直到连接被中间设备
    // 无声掐断，用户只看到「Failed to fetch」。这里显式封顶并给出可读提示。
    const ctl = timeoutMs > 0 ? new AbortController() : null;
    const timer = ctl ? setTimeout(() => ctl.abort(), timeoutMs) : null;
    return fetch(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      ...(ctl ? { signal: ctl.signal } : {}),
    }).then(async (res) => {
      let data;
      try { data = await res.json(); }
      catch (_) { throw new Error(`HTTP ${res.status}：接口返回的不是 JSON`); }
      return data;
    }).catch((e) => {
      if (ctl && ctl.signal.aborted) {
        throw new Error(`生成超时（已等待 ${Math.round(timeoutMs / 60000)} 分钟），服务端可能仍在生成，请稍后重试`);
      }
      throw e;
    }).finally(() => { if (timer) clearTimeout(timer); });
  };
  let d = await send(payload);
  if (d && d.ok === false && /缺少底图/.test(d.msg || '') && S.lastDataUrl) {
    hud('底图缓存已失效，正在用本地原图重试…');
    d = await send({ ...payload, image_id: null, base: S.lastDataUrl });
  }
  return d;
}

function clearFail() {
  const el = document.getElementById('fail');
  if (el) el.remove();
}

function segFail(msg, detail, opts) {
  opts = opts || {};
  clearFail();
  const el = document.createElement('div');
  el.id = 'fail';
  el.style.cssText = 'position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);'
    + 'background:#2a1214;border:1px solid #ff453a;color:#ffb3ae;padding:16px 18px;'
    + 'border-radius:10px;font-size:12.5px;max-width:76%;z-index:30;line-height:1.7';
  el.innerHTML = `<b style="color:#ff6b6b">${opts.title || '分割失败'}</b>　<span style="color:#e8b4b0">${msg}</span>`
    + (detail ? `<div style="margin-top:6px;color:#c99;font-size:11.5px;word-break:break-all">${opts.detailLabel || '上游返回'}：${detail}</div>` : '')
    + `<div id="diagBox" style="margin-top:8px;font-size:11.5px;color:#9a9a8b;white-space:pre-wrap"></div>`
    + `<div style="margin-top:10px;display:flex;gap:8px">
         <button id="btnRetry" class="btn sm">${opts.retryLabel || '重试分割'}</button>
         <button id="btnDiag" class="btn sm">诊断内网接口</button>
         <button id="btnCloseFail" class="btn sm">关闭</button>
       </div>`;
  document.querySelector('.wrap').appendChild(el);
  document.getElementById('btnRetry').onclick = () => {
    clearFail();
    (opts.onRetry || (() => segment(S.lastDataUrl)))();
  };
  document.getElementById('btnCloseFail').onclick = clearFail;
  document.getElementById('btnDiag').onclick = () => runDiag('diagBox');
}

async function runDiag(targetId) {
  const box = document.getElementById(targetId || 'diagBox');
  if (box) box.textContent = '诊断中…';
  try {
    const d = await (await fetch('/api/diag')).json();
    const lines = [
      `分割接口 ${d.host}:${d.port}`,
      d.tcp ? 'TCP 可达 ✓' : 'TCP 不通 ✗',
      d.ok ? `服务 ${d.service || '?'} ${d.version || ''}｜${d.latency_ms}ms` : `读取失败：${d.error}`,
      d.ok ? `端点：${(d.paths || []).join('、')}` : '',
    ].filter(Boolean);
    const g = d.gen;
    if (g) {
      lines.push('');
      lines.push(`生图接口 ${g.provider === 'narwhal' ? '内网 NARWHAL' : (g.provider || '')} ${g.upstream || g.host || ''}`);
      if (g.ports) {
        lines.push(g.ports.map((p) => `  :${p.port} ${p.ok ? '可达 ✓' : '不通 ✗'}`).join('\n'));
      }
      lines.push(g.ok ? '生图接口可达 ✓' : `生图接口不可用：${g.error || ''}`);
    }
    const text = lines.join('\n');
    if (box) box.textContent = text;
    hud(g && !g.ok ? `生图接口异常 · ${g.error || ''}` : (d.ok ? `接口正常 · ${d.latency_ms}ms` : `接口异常 · ${d.error || ''}`));
  } catch (e) {
    if (box) box.textContent = '诊断请求失败：' + e.message;
  }
}

function buildMasks(d) {
  S.masks = (d.masks || []).map((m, i) => {
    const pts = m.maskCoords.map((p) => [p[0], p[1]]);
    const p = new Path2D();
    if (pts.length > 2) {
      p.moveTo(pts[0][0], pts[0][1]);
      for (let k = 1; k < pts.length; k++) p.lineTo(pts[k][0], pts[k][1]);
      p.closePath();
    }
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const [x, y] of pts) {
      if (x < x0) x0 = x; if (x > x1) x1 = x;
      if (y < y0) y0 = y; if (y > y1) y1 = y;
    }
    const pad = 4;
    return {
      id: i,
      nameC: m.nameC, nameE: m.nameE, classId: m.classId,
      color: PALETTE[i % PALETTE.length],
      path: p, pts,
      areaPct: areaOf(p),
      bbox: [
        clamp(Math.floor(x0) - pad, 0, S.W), clamp(Math.floor(y0) - pad, 0, S.H),
        clamp(Math.ceil(x1) + pad, 0, S.W), clamp(Math.ceil(y1) + pad, 0, S.H),
      ],
      mat: null, layer: null, layerKey: '',
    };
  });
  S.hoverId = S.lockId = null;
  S.sel.clear();
  S.masks.forEach(renderLayer);
  redraw();
  syncCur();
  syncGenButtons();
}

// 2026-12-09 数值口径统一（用户："数值为定死的"）：前端可调范围必须等于后端
// 能真正烘焙/写进 prompt 的范围，否则滑块能拖到 15800%，后端悄悄按 500% 生成，
// 就成了"数值不生效"。GEO_MIN/GEO_MAX 与 server.py 的 clamp_geo_scale 同一口径。
const GEO_MIN = 0.05, GEO_MAX = 12;

/* ---------------- 平铺填充 ---------------- */
function drawTiled(c, mat, x0, y0, x1, y1) {
  const tex = fabTex(mat);                 // 明暗：烤好的面料图（k=1 时就是原图）
  const iw = tex.width, ih = tex.height;
  const tw = iw * mat.scale, th = ih * mat.scale;
  if (!(tw > 0 && th > 0)) return;
  // 旋转时坐标系已转过，必须按对角线外扩，否则四角会漏
  const mg = mat.rot ? Math.hypot(x1 - x0, y1 - y0) : 0;
  const ax0 = x0 - mg, ay0 = y0 - mg, ax1 = x1 + mg, ay1 = y1 + mg;
  const nX = Math.ceil((ax1 - ax0) / tw) + 2;
  const nY = Math.ceil((ay1 - ay0) / th) + 2;
  // 极端缩放 / 块数过多时交给浏览器平铺，绝不 return 空手（否则就是漏底）
  if (tw < 3 || th < 3 || nX * nY > 40000) {
    const pat = c.createPattern(tex, 'repeat');
    if (pat) {
      if (pat.setTransform) {
        try { pat.setTransform(new DOMMatrix([mat.scale, 0, 0, mat.scale, mat.ox, mat.oy])); } catch (_) { }
      }
      c.fillStyle = pat;
      c.fillRect(ax0, ay0, ax1 - ax0, ay1 - ay0);
      return;
    }
  }
  // 网格原点对齐到 (ox,oy)，向四周扩到覆盖整个 bbox
  const sx0 = mat.ox + Math.floor((ax0 - mat.ox) / tw) * tw;
  const sy0 = mat.oy + Math.floor((ay0 - mat.oy) / th) * th;
  for (let y = sy0; y < ay1; y += th) {
    for (let x = sx0; x < ax1; x += tw) {
      // +0.6 重叠，消除亚像素缝（漏底就是这儿漏的）
      c.drawImage(tex, x, y, tw + 0.6, th + 0.6);
    }
  }
}

/* 单图模式：只画一张，不重复（锚点同样是 ox,oy） */
/* ---------- 明暗：只调整面料自身的亮度（透明度恒为 100% 覆盖） ----------
   口径：明暗 = 选中的那块面料自己变亮 / 变暗，不是让原鞋面透出来。
   做法：把面料图按 brightness(k) 烤成一张新图（每个 k 只烤一次，挂在 mat 上缓存），
   平铺和单块都用这张烤过的图 —— 等效于面料像素乘一个亮度系数 k。
   后端同一个意思：PBR 改 albedo 亮度，AI 链路先提亮 / 压暗面料图再贴。
   注意：绝不能用「叠原图灰度」那种写法，那等于把原鞋面画回面料上，看着就是透明度。*/
let CAN_FILTER = (() => {
  try {
    const c = document.createElement('canvas').getContext('2d');
    c.filter = 'brightness(0.5)';
    return c.filter === 'brightness(0.5)';
  } catch (_) { return false; }
})();

/* 循环模式用「四方连续」的无缝贴图，单图模式用原图（只放一张） */
function fabSrc(mat) {
  if ((mat.mode || 'repeat') === 'single') return mat.img;
  const t = S.tileOf && mat.img && S.tileOf[mat.img.src];
  return (t && (t.naturalWidth || t.width)) ? t : mat.img;
}

function fabTex(mat) {
  const src = fabSrc(mat);
  const k = (mat.bright == null) ? 1 : mat.bright;
  if (Math.abs(k - 1) < 0.002) return src;   // 100% 原色，直接用源图
  const e = mat.__bt;
  if (e && e.cv && e.src === src && Math.abs(e.k - k) < 0.002) return e.cv;
  const w = src.naturalWidth || src.width || 1;
  const h = src.naturalHeight || src.height || 1;
  const cv = document.createElement('canvas');
  cv.width = w; cv.height = h;
  const g = cv.getContext('2d', { willReadFrequently: !CAN_FILTER });
  if (CAN_FILTER) {
    g.filter = 'brightness(' + k.toFixed(3) + ')';
    g.drawImage(src, 0, 0, w, h);
    g.filter = 'none';
  } else {
    // 老浏览器没有 canvas filter：直接乘像素（一次，之后走缓存）
    g.drawImage(src, 0, 0, w, h);
    try {
      const d = g.getImageData(0, 0, w, h), a = d.data;
      for (let i = 0; i < a.length; i += 4) {
        a[i] = Math.min(255, a[i] * k);
        a[i + 1] = Math.min(255, a[i + 1] * k);
        a[i + 2] = Math.min(255, a[i + 2] * k);
      }
      g.putImageData(d, 0, 0);
    } catch (_) { }
  }
  mat.__bt = { k, src, cv };
  return cv;
}

/* 用户新拖进来的面料没有现成的无缝版：找后端算一张（同一张只算一次）。
   算好后把已经贴上去的地方一起重画，画布立刻从"单图拼接"变成四方连续。 */
async function ensureTile(src) {
  if (!src) return null;
  S.tileOf = S.tileOf || {};
  S._tilePromises = S._tilePromises || {};
  if (S.tileOf[src]) return S.tileOf[src];       // 已算好，直接返回（可 await）
  if (S._tilePromises[src]) return S._tilePromises[src];  // 正在算，复用同一个 Promise
  S._tilePromises[src] = (async () => {
    try {
      const r = await fetch('/api/tile', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: src }),
      });
      const d = await r.json();
      if (d.ok && d.tile) {
        const t = new Image();
        t.src = d.tile;
        await new Promise((res) => { t.onload = res; t.onerror = res; });
        S.tileOf[src] = t;
        repaintMats();
        return t;
      }
    } catch (e) {
      console.warn('无缝贴图生成失败', e);
    } finally {
      delete S._tilePromises[src];
    }
    return null;
  })();
  return S._tilePromises[src];
}

/* 生成前等所有临时上传面料（dataURL）的无缝图算完：否则用户刚传完就点生成，
   小样和视觉锚点仍是硬拼原图，四方连续无从谈起。面料库图已有 __tile，跳过。 */
async function waitPendingTiles() {
  const srcs = new Set();
  for (const m of (S.masks || [])) {
    if (m.mat && m.mat.img && String(m.mat.img.src || '').startsWith('data:')) srcs.add(m.mat.img.src);
  }
  for (const r of ((typeof Z !== 'undefined' && Z.regions) || [])) {
    if (r.mat && r.mat.img && String(r.mat.img.src || '').startsWith('data:')) srcs.add(r.mat.img.src);
  }
  if (!srcs.size) return;
  hud('正在补齐四方连续贴图…');
  await Promise.all([...srcs].map((s) => ensureTile(s)));
}

/* 面料库里的记录缺「文件版」无缝图时（典型情况：后来直接拷进 web/fabrics/ 的新图，
   或手工往 index.json 加了条目），让后端按文件名补一张，补完重画画布。
   传文件名而不是 dataURL —— 图本来就在服务器上，不用再上传一遍。 */
async function fillMissingTiles(files) {
  const need = (files || []).filter(Boolean);
  if (!need.length) return;
  try {
    const r = await fetch('/api/fabrics/tile', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ files: need }),
    });
    const d = await r.json();
    if (!d.ok || !d.tiles) return;
    const jobs = [];
    S.mats.forEach((m) => {
      if (!m.file || !m.img) return;
      const rel = d.tiles[m.file];
      if (!rel) return;
      const t = new Image();
      // rel 形如 "_seam/xxx.jpg"：逐段编码，别把 "/" 也编成 %2F
      // （之前靠服务端 unquote 兜着，换静态服务器就 404）
      t.src = 'fabrics/' + String(rel).split('/').map(encodeURIComponent).join('/');
      jobs.push(new Promise((res) => { t.onload = res; t.onerror = res; }));
      m.img.__tile = t;
      S.tileOf[m.img.src] = t;
      m.__bt = null;                 // 明暗烤图挂在旧源上，清掉重烤
    });
    await Promise.all(jobs);
    repaintMats();
    hud(`面料库 · ${S.mats.length} 块`);
  } catch (e) {
    console.warn('面料库无缝贴图补齐失败', e);
  }
}

function repaintMats() {
  S.masks.forEach((m) => { if (m.mat) renderLayer(m); });
  Z.regions.forEach((r) => { if (r.mat) renderRegionLayer(r); });
  redraw();
  syncCur();
}

function drawSingle(c, mat) {
  const fw = mat.img.width * mat.scale, fh = mat.img.height * mat.scale;
  if (fw > 0 && fh > 0) c.drawImage(fabTex(mat), mat.ox, mat.oy, fw, fh);
}

function renderLayer(m) {
  const [x0, y0, x1, y1] = m.bbox;
  const w = Math.max(1, x1 - x0), h = Math.max(1, y1 - y0);
  if (!m.layer) m.layer = document.createElement('canvas');
  const L = m.layer;
  if (L.width !== w || L.height !== h) { L.width = w; L.height = h; }
  const c = L.getContext('2d');
  c.setTransform(1, 0, 0, 1, 0, 0);
  c.clearRect(0, 0, w, h);
  if (!m.mat) return;
  const mat = m.mat;
  c.save();
  c.translate(-x0, -y0);                     // 用原图坐标绘制
  c.clip(m.path, 'evenodd');                 // 关键：轮廓是带镂空的自相交路径
  c.globalAlpha = (mat.opacity == null) ? 1 : mat.opacity;
  if (mat.rot) {                             // 绕图案锚点旋转，与后端 PIL 同向
    c.translate(mat.ox, mat.oy);
    c.rotate(mat.rot * Math.PI / 180);
    c.translate(-mat.ox, -mat.oy);
  }
  if (mat.mode === 'single') drawSingle(c, mat);
  else drawTiled(c, mat, x0, y0, x1, y1);
  c.restore();
}

/* 目标区域组：结构完成后 = 当前选中的结构选区；否则 Ctrl 多选 / 悬停锁定 */
/* ============================================================
   #16 单一工作集：全项目只有这里决定「填充/生成/导出读哪套选区」
   ------------------------------------------------------------
   两套数据各自的角色（交互完全不变）：
     · Z.regions —— 用户编辑出来的选区，生产路径的唯一工作集
     · S.masks   —— 机器自动分割的只读参考轮廓（画虚线 / auto 点选提供路径 /
                    ?demo=1 自测数据源），生产路径永不带面料
   下游代码一律调 filledRegions()，不要再自己写
   「Z.regions.length ? ... : S.masks...」这种二选一判断。
   ============================================================ */
function filledRegions() {
  // 色系替换页选区存的是 r.grad（纯色/渐变），面料/图案页存的是 r.mat；两者都算「已填充」
  if (Z.regions.length) return Z.regions.filter((r) => !!r.mat || !!r.grad);
  return S.masks.filter((m) => !!m.mat);   // 仅 ?demo=1 老数据
}
/* 当前工作集是否属于色系替换 —— 只认页面状态，绝不用选区内容猜测，
   避免面料页/色系页的组数据互相串台。 */
function isRecolorWork() {
  return (typeof ACTIVE_PAGE !== 'undefined' && ACTIVE_PAGE === 'recolor');
}
/* 图案替换页：与面料填充共用平铺渲染能力，但数据、缓存、生成链路全部分开。
   材质替换页 = 图案替换页的镜像，共用同一套 pattern 链路（含 __pat 隔离标记），
   仅 UI 文案与示例图库不同，所以这里两个页面都返回 true。 */
function isPatternWork() {
  return (typeof ACTIVE_PAGE !== 'undefined' && (ACTIVE_PAGE === 'pattern' || ACTIVE_PAGE === 'material'));
}
function isMaterialWork() {
  return (typeof ACTIVE_PAGE !== 'undefined' && ACTIVE_PAGE === 'material');
}
/* 后端模块隔离标记：面料填充 = fabric，色系替换 = color，图案替换 / 材质替换 = pattern。
   后端按这个前缀分开底图缓存 / 任务，各板块永不共用同一份缓存。
   材质替换与图案替换共用 pattern 引擎与物理渲染，故同用 pattern 模块。 */
function pageModule() {
  if (isRecolorWork()) return 'color';
  if (isPatternWork()) return 'pattern';
  return 'fabric';
}
/* 每页自己的尺寸信息 / 画质控件选择器（各页隔离） */
function pageMetaSel() {
  if (ACTIVE_PAGE === 'recolor') return '#shoeMetaR';
  if (ACTIVE_PAGE === 'pattern') return '#shoeMetaP';
  if (ACTIVE_PAGE === 'material') return '#shoeMetaM';
  return '#shoeMeta';
}
function pageQualitySel() {
  if (ACTIVE_PAGE === 'recolor') return '#genQualityR';
  if (ACTIVE_PAGE === 'pattern') return '#genQualityP';
  if (ACTIVE_PAGE === 'material') return '#genQualityM';
  return '#genQuality';
}
/* 按页面取「本页专属」的已填充选区：面料页只认普通 mat，图案页/材质页只认 __pat 标记的 mat，
   色系页只认 grad。解锁计数用这个，保证各页判定互不干扰。 */
function pageFilledRegions() {
  if (typeof ACTIVE_PAGE !== 'undefined' && ACTIVE_PAGE === 'recolor') {
    return Z.regions.filter((r) => !!r.grad);
  }
  if (isPatternWork()) {
    // 图案页/材质页的填充带 __pat 标记：即使快照/历史里混进面料页数据也不会被当成图案
    return Z.regions.filter((r) => !!(r.mat && r.mat.__pat));
  }
  // 两页画布完全独立：这里再按字段过滤一次，防止任何跨页残留数据混入。
  // 面料页严格只认普通 mat（排除图案页的 __pat 填充），色系页严格只认 grad。
  if (Z.regions.length) return Z.regions.filter((r) => !!(r.mat && !r.mat.__pat));
  return filledRegions();   // ?demo=1 老数据兜底
}
/* 当前是否在用 demo 老数据（没有用户编辑选区） */
function usingDemoData() { return !Z.regions.length && S.masks.some((m) => !!m.mat); }

function targets() {
  if (Z.finalized) return Z.active ? [Z.active] : [];
  const sel = S.masks.filter((m) => S.sel.has(m.id));
  if (sel.length) return sel;
  const a = activeMask();
  return a ? [a] : [];
}

function unionBox(ms) {
  const b = [Infinity, Infinity, -Infinity, -Infinity];
  for (const m of ms) {
    b[0] = Math.min(b[0], m.bbox[0]); b[1] = Math.min(b[1], m.bbox[1]);
    b[2] = Math.max(b[2], m.bbox[2]); b[3] = Math.max(b[3], m.bbox[3]);
  }
  return b;
}

/* 合并填充：一组区域共用同一套 (scale, ox, oy)。
   平铺是按原图绝对坐标算的，所以共用参数 = 图案跨区域自然接上，不会各区域各自居中。 */
function fillGroup(ms, img, name, category) {
  if (!ms || !ms.length) return;
  if (!img || !img.width || !img.height) { hud('面料还在加载…'); return; }
  const box = unionBox(ms);
  const w = box[2] - box[0], h = box[3] - box[1];
  const short = Math.min(img.width, img.height);
  const scale = clamp((Math.min(w, h) * 0.45) / short, GEO_MIN, GEO_MAX);
  const tw = img.width * scale, th = img.height * scale;
  const ox = box[0] + w / 2 - tw / 2;
  const oy = box[1] + h / 2 - th / 2;
  for (const m of ms) {
    m.mat = { img, scale, ox, oy, rot: 0, opacity: 1, bright: 1, mode: 'repeat',
              name: name || img.__name || '', category: category || img.__cat || '',
              pack: img.__pack || '' };
    renderLayer(m);
  }
  redraw(); syncCur(); syncGenButtons();
}

function fillMat(m, img) { fillGroup([m], img); }

function clearMats(ms) {
  for (const m of ms) { m.mat = null; renderLayer(m); }
  redraw(); syncCur(); syncGenButtons();
}
function clearMat(m) { clearMats([m]); }

function zoomMats(ms, factor, px, py) {
  let changed = false;
  for (const m of ms) {
    if (!m.mat) continue;
    const ns = clamp(m.mat.scale * factor, GEO_MIN, GEO_MAX);
    const k = ns / m.mat.scale;
    if (k === 1) continue;
    m.mat.scale = ns;
    m.mat.ox = px - (px - m.mat.ox) * k;     // 以鼠标为锚点
    m.mat.oy = py - (py - m.mat.oy) * k;
    if (m.mask) renderRegionLayer(m); else renderLayer(m);
    changed = true;
  }
  if (changed) { redraw(); syncCur(); }
}
function zoomMat(m, factor, px, py) { zoomMats([m], factor, px, py); }

/* 整组平移：同一组共享同一个位移，接缝不会错开 */
function panMats(ms, dx, dy) {
  for (const m of ms) {
    if (!m.mat) continue;
    m.mat.ox += dx;
    m.mat.oy += dy;
    if (m.mask) renderRegionLayer(m); else renderLayer(m);
  }
  redraw();
}

/* ============================================================
   材质替换：准实时物理预览（停手 220ms 自动出"真材质"效果）

   为什么挂在 redraw() 上：材质填入、三根滑块、滚轮缩放、改选区、撤销
   最终都会 redraw()，一处接管就不会漏；拖动过程仍看 0ms 的 2D 平铺，
   停手后才用 /api/pattern_preview 的确定性物理渲染结果整张覆盖显示层。

   送生成的图2锚点本来就由服务端用同一引擎渲染（preview:null），
   所以这里只改"用户看到的画布"，不会把前端预览错当作成片。
   ============================================================ */
const MAT_LIVE = {
  on: true,              // 控制台可临时设 MAT_LIVE.on = false 关掉本地实时预览
  img: null, key: '',    // 当前显示中的预览图及其对应的材质状态指纹
  timer: null, pending: '', queued: '',
  failKey: '', failAt: 0, lastHud: 0,
};
const MAT_LIVE_DELAY = 220;
const MAT_LIVE_SIDE = 960;

/* 材质状态指纹：只要选区/材质/几何/明暗任一变化就换 key，旧预览立即失效。
   故意不把整张 fabric dataURL 塞进 key（几 MB，每次 redraw 都会算）：
   用图片 src 的头尾片段 + 长度足够区分不同材质。 */
function matLiveKey() {
  // 2026-12-08：材质页选区改为「只做数据标记、画布不显示材质」，
  // 本地物理预览整体停用 —— 既不在画布盖材质效果，也不再发 pattern_preview 请求。
  // 生成链路（buildGroups → /api/generate）不依赖这里，提示词照常送达。
  if (typeof isMaterialWork === 'function' && isMaterialWork()) return '';
  if (!MAT_LIVE.on) return '';
  if (typeof ACTIVE_PAGE === 'undefined' || ACTIVE_PAGE !== 'material') return '';
  if (!S.W || !S.H || !S.img) return '';
  const regs = pageFilledRegions();
  if (!regs.length) return '';
  const base = S.imageId ? ('id:' + S.imageId)
    : ('raw:' + (String(S.lastDataUrl || '').length) + ':' + String(S.lastDataUrl || '').slice(-24));
  const parts = regs.map((r) => {
    const m = r.mat || {};
    const src = String((m.img && m.img.src) || '');
    const b = r.bbox || [0, 0, 0, 0];
    return [r.id, b.join(','), Math.round((r.areaPct || 0) * 100),
      String(m.name || ''), String(m.category || ''),
      src.length + ':' + src.slice(0, 60) + src.slice(-30),
      m.scale, m.ox, m.oy, m.rot || 0,
      m.bright == null ? 1 : m.bright, m.opacity == null ? 1 : m.opacity,
      m.mode || 'repeat', r.userEdited ? 1 : 0].join('|');
  });
  return base + '#' + S.W + 'x' + S.H + '#' + parts.join(';');
}

function matLiveValid() {
  return !!(MAT_LIVE.img && MAT_LIVE.key && MAT_LIVE.key === matLiveKey());
}

function scheduleMatLive() {
  const key = matLiveKey();
  if (!key) return;
  if (MAT_LIVE.key === key || MAT_LIVE.pending === key || MAT_LIVE.queued === key) return;
  if (MAT_LIVE.failKey === key && Date.now() - MAT_LIVE.failAt < 5000) return;
  // 同一个 key 已排队就不要重置计时器：选区蚂蚁线动画会持续 redraw，
  // 每次都 clearTimeout 会让 220ms 永远等不到，预览请求根本发不出去。
  MAT_LIVE.queued = key;
  clearTimeout(MAT_LIVE.timer);
  MAT_LIVE.timer = setTimeout(() => { MAT_LIVE.queued = ''; renderMatLive(key); }, MAT_LIVE_DELAY);
}

async function renderMatLive(key) {
  if (key !== matLiveKey()) return;           // 防抖期间状态又变了，交给下一次
  MAT_LIVE.pending = key;
  try {
    const groups = buildGroups();
    if (!groups.length) return;
    const d = await postJSONWithBaseRetry('/api/pattern_preview', {
      module: 'material',
      image_id: S.imageId,
      base: S.imageId ? null : S.lastDataUrl,
      groups,
      preview_max_side: MAT_LIVE_SIDE,
    }, 60000);
    if (!d || d.ok === false || !d.image) throw new Error((d && d.msg) || '后端未返回预览图');
    const img = new Image();
    await new Promise((res, rej) => {
      img.onload = res;
      img.onerror = () => rej(new Error('预览图解码失败'));
      img.src = d.image;
    });
    if (key !== matLiveKey()) return;         // 请求期间又改了：丢弃旧图，redraw 会重新排程
    MAT_LIVE.img = img;
    MAT_LIVE.key = key;
    MAT_LIVE.failKey = '';
    redraw();
    const now = Date.now();
    if (now - MAT_LIVE.lastHud > 1500) {
      MAT_LIVE.lastHud = now;
      hud(`材质实时效果已更新 · ${d.ms || 0}ms · 非 AI 成片`);
    }
  } catch (e) {
    MAT_LIVE.failKey = key;                   // 失败冷却 5s，避免 hover 触发无限重试
    MAT_LIVE.failAt = Date.now();
    console.warn('[材质实时预览]', e);
  } finally {
    if (MAT_LIVE.pending === key) MAT_LIVE.pending = '';
  }
}

/* ---------------- 主渲染 ---------------- */
function redraw() {
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, S.W, S.H);
  if (!S.img) return;
  // 2026-12-08 材质页：选区只作为「改哪块 + 改成什么材质」的数据标记，
  // 画布上不显示填入的材质，始终保持原图 —— 材质信息只随 r.mat（提示词/mask）
  // 送 AI，避免把选区里的材质小样误当成要照抄的内容，也避免遮挡原图判断。
  // 仅材质替换页生效，其余三板块显示行为完全不变。
  const _noMatFill = (typeof isMaterialWork === 'function') && isMaterialWork();
  if (!_noMatFill && matLiveValid()) {
    // 引擎已经把材质乘回原图光影了，整张替换；不要再叠平铺层
    ctx.drawImage(MAT_LIVE.img, 0, 0, S.W, S.H);
  } else {
    ctx.drawImage(S.img, 0, 0, S.W, S.H);

    if (!_noMatFill) {
      for (const m of S.masks) {
        if (m.mat && m.layer && m.layer.width) ctx.drawImage(m.layer, m.bbox[0], m.bbox[1]);
      }
      // 结构选区填充的面料层
      for (const r of Z.regions) {
        if ((r.mat || r.grad) && r.layer && r.layer.width) ctx.drawImage(r.layer, r.bbox[0], r.bbox[1]);
      }
    }
  }

  if (S.showOutline) {
    for (const m of S.masks) {
      // 结构分割里已被选区接管的部分，只画选区那一条粗虚线，避免同一区域叠多条线
      if ((Z.on || Z.finalized) && regionByPart(m.id)) continue;
      ctx.save();
      ctx.fillStyle = rgba(m.color, 0.1);
      ctx.fill(m.path, 'evenodd');
      ctx.lineWidth = Math.max(1, S.W / 640);
      ctx.setLineDash([6 * S.W / 1024, 5 * S.W / 1024]);
      ctx.strokeStyle = rgba(m.color, 0.85);
      ctx.stroke(m.path);
      ctx.restore();
    }
  }

  // 多选：白色虚线 + 淡色填充，和单选锁定区分开（结构分割内不再叠加）
  if (S.sel.size && !(Z.on || Z.finalized)) {
    for (const m of S.masks) {
      if (!S.sel.has(m.id)) continue;
      ctx.save();
      ctx.fillStyle = rgba(m.color, 0.14);
      ctx.fill(m.path, 'evenodd');
      ctx.lineWidth = Math.max(2, S.W / 420);
      ctx.setLineDash([7 * S.W / 1024, 4 * S.W / 1024]);
      ctx.strokeStyle = 'rgba(255,255,255,.95)';
      ctx.stroke(m.path);
      ctx.restore();
    }
  }

  // 结构分割：选区虚线 → 钢笔预览
  drawZoneOverlay();

  const hm = S.masks.find((m) => m.id === S.hoverId);
  const hmOwner = hm ? regionByPart(hm.id) : null;
  // 固定选区已有轮廓与固定标记，悬停时不再叠加；已被选区接管的部件也只保留选区那一条线
  const skipPinnedHover = !!(Z.on && hmOwner && hmOwner.pinned);
  const skipOwnedHover = !!(hmOwner && (Z.on || Z.finalized));
  if (hm && !Z.finalized && (!Z.on || Z.tool === 'auto') && !skipPinnedHover && !skipOwnedHover) {
    ctx.save();
    if (Z.on) {
      // 结构分割：鼠标下的部件只显示结构虚线
      ctx.fillStyle = rgba(hm.color, 0.08);
      ctx.fill(hm.path, 'evenodd');
      ctx.lineWidth = Math.max(1.5, S.W / 640);
      ctx.setLineDash([Math.max(5, S.W / 120), Math.max(4, S.W / 180)]);
      ctx.strokeStyle = 'rgba(203,255,46,.95)';
      ctx.stroke(hm.path);
    } else {
      ctx.fillStyle = rgba(hm.color, hm.mat ? 0.16 : 0.34);
      ctx.fill(hm.path, 'evenodd');
      ctx.lineWidth = Math.max(2, S.W / 380);
      ctx.strokeStyle = rgba(hm.color, 1);
      ctx.stroke(hm.path);
    }
    ctx.restore();
  }
  const lm = S.masks.find((m) => m.id === S.lockId && m.id !== S.hoverId);
  if (lm) {
    ctx.save();
    ctx.lineWidth = Math.max(1.5, S.W / 500);
    ctx.setLineDash([4 * S.W / 1024, 4 * S.W / 1024]);
    ctx.strokeStyle = rgba(lm.color, 0.95);
    ctx.stroke(lm.path);
    ctx.restore();
  }
  scheduleMatLive();          // 材质页：状态一变就排队做物理预览，停手 220ms 出图
  syncEditBox();
}

/* ---------------- 悬停 / 交互 ---------------- */
function setHover(id, ev) {
  if (S.hoverId !== id) { S.hoverId = id; redraw(); }
  const tip = $('#tip');
  const m = S.masks.find((x) => x.id === id);
  if (!m || !ev || !S.showLabels) { tip.classList.remove('on'); cv.classList.remove('picking'); return; }
  cv.classList.add('picking');
  const area = ((m.areaPct ?? 0)).toFixed(2);
  const sc = m.mat ? ` · ${(m.mat.scale * 100).toFixed(0)}%` : '';
  const marked = S.sel.has(m.id) ? ' <span style="color:#3ddc84">✓已选</span>' : '';
  tip.innerHTML = `<div><i class="c" style="background:rgb(${m.color})"></i>${m.nameC} ${m.nameE}`
    + `<span style="color:#8b8b99"> ${area}%${sc}</span>${marked}</div>`
    + '<div class="tip-sub">点击右键编辑</div>';
  tip.style.left = ev.clientX + 'px';
  tip.style.top = ev.clientY + 'px';
  tip.classList.add('on');
}

/* 当前操作对象：悬停优先，鼠标移开回落到锁定 */
function activeMask() {
  return S.masks.find((x) => x.id === S.hoverId) || S.masks.find((x) => x.id === S.lockId) || null;
}

/* 「图案填充」按键：只有结构分割点过「完成」并生成选区后才高亮可点。 */
function syncPatternFillBtn() {
  const b = $('#btnPatternFillP');
  if (!b) return;
  const ready = !!(Z.finalized && Z.regions.length);
  b.disabled = !ready;
  b.classList.toggle('ready', ready);
  b.title = ready ? '把当前图案分别填充到每个结构选区' : '请先完成鞋子结构分割，再填充图案';
}

function syncCur() {
  const objs = targets();
  const box = $('#curBox');
  const sS = $('#sScale'), vS = $('#vScale');
  const sR = $('#sRot'), vR = $('#vRot');
  const sT = $('#brightRange'), vT = $('#brightVal');
  const bR = $('#btnResetMat'), bC = $('#btnClearMat');
  // 图案替换页：同一套选区/数值，独立控件（P 后缀）
  const sSP = $('#sScaleP'), vSP = $('#vScaleP');
  const sRP = $('#sRotP'), vRP = $('#vRotP');
  const sTP = $('#brightRangeP'), vTP = $('#brightValP');
  const bRP = $('#btnResetPatP');
  const filled = objs.filter((m) => m.mat);
  const any = filled.length > 0;
  syncPatternFillBtn();

  [sS, sR, sT].forEach((el) => { if (el) el.disabled = !any; });
  [sSP, sRP, sTP].forEach((el) => { if (el) el.disabled = !any; });
  document.querySelectorAll('#segMode button, #segModeP button').forEach((b) => { b.disabled = !any; });

  if (any) {
    const f = filled[0].mat;
    const rot = f.rot || 0;
    const br = (f.bright == null) ? 1 : f.bright;
    const pf = (objs.find((m) => m.mat && m.mat.__pat) || {}).mat || f;
    const op = (pf.opacity == null) ? 1 : pf.opacity;
    if (sS) { sS.value = clamp(Math.log10(f.scale), Math.log10(GEO_MIN), Math.log10(GEO_MAX)).toFixed(2); vS.textContent = Math.round(f.scale * 100) + '%'; }
    if (sR) { sR.value = Math.round(rot); vR.textContent = Math.round(rot) + '°'; }
    if (sT) { sT.value = Math.round(br * 100); vT.textContent = Math.round(br * 100) + '%'; }
    if (sSP) { sSP.value = clamp(Math.log10(pf.scale), Math.log10(GEO_MIN), Math.log10(GEO_MAX)).toFixed(2); vSP.textContent = Math.round(pf.scale * 100) + '%'; }
    if (sRP) { sRP.value = Math.round(pf.rot || 0); vRP.textContent = Math.round(pf.rot || 0) + '°'; }
    if (sTP) { sTP.value = Math.round(op * 100); vTP.textContent = Math.round(op * 100) + '%'; }
    document.querySelectorAll('#segMode button, #segModeP button').forEach((b) => {
      b.classList.toggle('on', (b.dataset.mode || 'repeat') === (f.mode || 'repeat'));
    });
  } else {
    if (vS) vS.textContent = '—';
    if (vR) vR.textContent = '—';
    if (vT) vT.textContent = '—';
    if (vSP) vSP.textContent = '—';
    if (vRP) vRP.textContent = '—';
    if (vTP) vTP.textContent = '—';
  }

  if (bR) bR.disabled = !objs.length;
  if (bC) bC.disabled = !objs.length;
  if (bRP) bRP.disabled = !objs.length;

  if (!objs.length) {
    if (box) { box.className = 'cur empty'; box.textContent = '未选中（悬停或点击鞋件；悬停后可直接拖拽/滚轮）'; }
    return;
  }

  if (objs.length > 1) {
    const total = objs.reduce((a, m) => a + (m.areaPct || 0), 0);
    if (box) {
      box.className = 'cur multi';
      box.innerHTML = `<b>已选 ${objs.length} 个区域</b> <span style="color:#9a9aa8">合并调整</span>`
      + `<span class="sub">${objs.map((m) => m.nameC || '选区').join(' + ')}</span>`
      + `<span class="sub">合计 ${total.toFixed(2)}% · ${any ? '已填充' : '未填充'}</span>`;
    }
    return;
  }

  const m = objs[0];
  if (box) {
    box.className = 'cur';
    box.innerHTML = `<b>${m.nameC || '结构选区'}</b> <span style="color:#9a9aa8">${m.nameE || ''}</span>`
      + `<span class="sub">${m.mat ? '已填充面料' : '未填充'} · 面积 ${(m.areaPct ?? 0).toFixed(2)}%</span>`;
  }
}

cv.addEventListener('pointerenter', () => { S.overCanvas = true; });

cv.addEventListener('pointermove', (e) => {
  S.overCanvas = true;
  // 空格平移优先，任何模式都能拖；范围圈用 fixed 定位，平移时仍要贴住鼠标
  if (S.pan) { moveViewPan(e); moveBrushGhost(e.clientX, e.clientY); return; }
  if (Z.on) { zonePointerMove(e); return; }
  if (Z.finalized) { finalizePointerMove(e); return; }
  if (!pmEyeActive) cv.style.cursor = 'default';   // 吸管开启时保留吸管光标
});

cv.addEventListener('pointerleave', () => {
  S.overCanvas = false;
  hideBrushGhost();
  if (Z.hoverDeselected) { Z.hoverDeselected = null; redraw(); }
  if (S.pan) return;                              // 拖动中离开画布也继续平移
  if (Z.on) { zonePenHover(null); setHover(null); return; }
  if (Z.finalized) { clearRegionHover(); return; }
  setHover(null); syncCur();
});

/* 长按空格 + 拖动 = 平移画布（普通模式） */
function startViewPan(e) {
  e.preventDefault();
  S.pan = { x: e.clientX, y: e.clientY, ox: Z.view.x, oy: Z.view.y };
  cv.classList.add('panning');
  try { cv.setPointerCapture(e.pointerId); } catch (_) {}
}
function moveViewPan(e) {
  if (!S.pan) return;
  Z.view.x = S.pan.ox + (e.clientX - S.pan.x);
  Z.view.y = S.pan.oy + (e.clientY - S.pan.y);
  zoneApplyView();
}
function endViewPan() {
  S.pan = null;
  cv.classList.remove('panning');
}

/* 空格按住时，从浮动工具条 / 预览上起手也要能拖动画布（捕获阶段拦掉按钮） */
(function initSpacePanAnywhere() {
  const wrapEl = $('.wrap');
  if (!wrapEl) return;
  wrapEl.addEventListener('pointerdown', (e) => {
    if (!S.spaceDown || e.button !== 0) return;
    if (e.target === cv) return;                 // 画布本身有自己的处理
    e.preventDefault();
    e.stopPropagation();
    S._suppressClick = true;
    startViewPan(e);
  }, true);
  window.addEventListener('pointerup', () => {
    if (!S._suppressClick) return;
    setTimeout(() => { S._suppressClick = false; }, 0);
  }, true);
  wrapEl.addEventListener('click', (e) => {
    if (!S._suppressClick) return;
    e.preventDefault();
    e.stopPropagation();
  }, true);
})();

/* 左键：结构编辑走 zone，完成后走 finalize */
cv.addEventListener('pointerdown', (e) => {
  if (e.button === 1) { e.preventDefault(); return; }      // 中键只阻止浏览器自动滚动
  if (S.spaceDown) { e.preventDefault(); startViewPan(e); return; }
  if (pmEyeActive) { e.preventDefault(); return; }   // 吸管取色时不要弹「先在结构分割里选好区域」
  if (gradToolActive) {                              // 渐变工具：点选区 → 出现 CDR 风格渐变拉杆
    if (e.button !== 0) { e.preventDefault(); return; }
    e.preventDefault(); e.stopPropagation();
    const p = toImg(e);
    const r = pickRegion(p.x, p.y);
    gradUiController?.clearEdit();
    if (r) {
      setActiveRegion(r);
      gradUiController?.load(r);       // 保留已调整的拉杆位置，不再每次点选区都重置
      cwHooks.syncExtractFromRegion?.(r);   // 同步提取页主色，切回提取页看到同一选区同一颜色
      hud('已选中「' + (r.nameC || '选区') + '」· 两端色框选色，拖虚线移动拉杆，拖中心点改两侧占比');
    } else {
      setActiveRegion(null);
      gradUiController?.hide();
      hud('点击结构选区后会出现渐变拉杆');
    }
    return;
  }
  if (Z.on) { zonePointerDown(e); return; }
  if (Z.finalized) { finalizePointerDown(e); return; }
  if (e.button === 0) hud('先在结构分割里选好区域，点「完成」后再填充面料');
});

cv.addEventListener('pointerup', () => {
  if (S.pan) { endViewPan(); return; }
  if (Z.on) { zonePointerUp(); return; }
  endRegionPress();
});
cv.addEventListener('pointercancel', () => { endRegionPress(); endViewPan(); });

cv.addEventListener('contextmenu', (e) => {
  e.preventDefault();
  if (Z.on) {
    const p = toImg(e);
    const r = pickContextRegion(p.x, p.y);
    if (!r) { showCenterToast('这里没有选区，先在结构分割里点选部件'); return; }
    // 编辑某个选区期间不许对别的选区开右键菜单
    if (Z.editing && r !== Z.editing) {
      const nm = Z.editing.nameC || '选区';
      showCenterToast(`正在编辑「${nm}」· 点「完成」后才能操作其他选区`);
      return;
    }
    setActiveRegion(r);
    openZoneContext(e, r);
    return;
  }
  if (!Z.finalized) return;
  const p = toImg(e);
  const r = pickRegion(p.x, p.y);
  if (!r) return;
  setActiveRegion(r);
  openZoneContext(e, r, 'final');
});

/* 滚轮：
 * - 退出结构分割（点「完成」）后，若已选中带面料的选区 → 只缩放该选区里的图案（图案调整的缩放模式）
 * - 结构分割编辑中 / 未选中选区 / 普通浏览 → 仍是缩放画布视图
 * 画布和中间栏黑色区域都能触发，面料库 / 图案调整 / 生成等步骤通用 */
const stageEl = $('#stage');
if (stageEl) stageEl.addEventListener('wheel', (e) => {
  if (genAnimActive()) return;              // 生成加载中：画布锁定
  if (!S.img) return;
  // 工具栏、左上预览、悬浮按钮等 UI 上的滚轮不缩放画布
  if (e.target.closest('.zone-bar, .zone-preview, .canvas-tools, .hud, .zone-live-tip, .zone-edit-box, .zone-ctx, .center-toast')) return;
  e.preventDefault();
  const f = e.deltaY < 0 ? 1.12 : 1 / 1.12;
  // 图案调整的缩放模式：完成后只放大/缩小选中选区内的图案，以鼠标为锚点
  if (Z.finalized && Z.active && Z.active.mat) {
    const p = toImg(e);
    zoomMats([Z.active], f, p.x, p.y);
    hud(`图案调整 · 「${Z.active.nameC || '选区'}」缩放 ${(Z.active.mat.scale * 100).toFixed(0)}%（滚轮只改图案，画布视图不变）`);
    return;
  }
  zoneZoomStep(f);
}, { passive: false });

/* ---- 调整细节：缩放 / 旋转 / 明暗 ---- */
function applyAdj(patch) {
  const ms = targets().filter((m) => m.mat);
  if (!ms.length) return;
  for (const m of ms) Object.assign(m.mat, patch);
  for (const m of ms) { if (m.mask) renderRegionLayer(m); else renderLayer(m); }
  redraw(); syncCur();
}

/* 参数调整：按下滑块 / 切换模式前记一步，避免连续 input 撑爆历史 */
['#sScale', '#sRot', '#brightRange'].forEach((sel) => {
  $(sel)?.addEventListener('pointerdown', () => uPush());
});
$('#sScale').addEventListener('input', (e) => {
  const ms = targets().filter((m) => m.mat);
  if (!ms.length) return;
  const box = unionBox(ms);
  const cx = (box[0] + box[2]) / 2, cy = (box[1] + box[3]) / 2;
  const target = Math.pow(10, parseFloat(e.target.value));
  zoomMats(ms, target / ms[0].mat.scale, cx, cy);
});
$('#sRot').addEventListener('input', (e) => {
  applyAdj({ rot: parseFloat(e.target.value) });
});
// 明暗：跟着选区走 —— 拖动时选区内面料立刻提亮/压暗（只改面料自身，透明度恒为 100%）
$('#brightRange').addEventListener('input', (e) => {
  applyAdj({ bright: parseFloat(e.target.value) / 100 });
});
document.querySelectorAll('#segMode button').forEach((b) => {
  b.addEventListener('click', () => {
    const ms = targets().filter((m) => m.mat);
    if (!ms.length) return;
    uPush();
    applyAdj({ mode: b.dataset.mode });
  });
});

/* 图案替换页：与面料页同一套调整函数，独立滑块 + 独立模式按钮 */
['#sScaleP', '#sRotP', '#brightRangeP'].forEach((sel) => {
  $(sel)?.addEventListener('pointerdown', () => uPush());
});
$('#sScaleP')?.addEventListener('input', (e) => {
  const ms = targets().filter((m) => m.mat && m.mat.__pat);
  if (!ms.length) return;
  const box = unionBox(ms);
  const cx = (box[0] + box[2]) / 2, cy = (box[1] + box[3]) / 2;
  const target = Math.pow(10, parseFloat(e.target.value));
  zoomMats(ms, target / ms[0].mat.scale, cx, cy);
});
$('#sRotP')?.addEventListener('input', (e) => {
  const ms = targets().filter((m) => m.mat && m.mat.__pat);
  if (!ms.length) return;
  applyAdj({ rot: parseFloat(e.target.value) });
});
/* 图案页第三根滑块改为「透明度」：拖动只改选区内图案的透明度，不再改明暗 */
$('#brightRangeP')?.addEventListener('input', (e) => {
  const ms = targets().filter((m) => m.mat && m.mat.__pat);
  if (!ms.length) return;
  applyAdj({ opacity: parseFloat(e.target.value) / 100 });
});
document.querySelectorAll('#segModeP button').forEach((b) => {
  b.addEventListener('click', () => {
    const ms = targets().filter((m) => m.mat && m.mat.__pat);
    if (!ms.length) return;
    uPush();
    applyAdj({ mode: b.dataset.mode });
  });
});
$('#btnResetPatP')?.addEventListener('click', () => {
  const ms = targets().filter((m) => m.mat && m.mat.__pat);
  if (!ms.length) return;
  ms.forEach((r) => fillPatternRegion(r, r.mat.img, r.mat.name || '图案'));
  hud(ms.length > 1 ? `已重置 ${ms.length} 个选区的图案位置` : '已重置图案位置与缩放');
});

/* 「图案填充」：结构分割完成后，把当前图案分别填进每个选区（各选区独立实例） */
$('#btnPatternFillP')?.addEventListener('click', () => {
  if (!Z.finalized || !Z.regions.length) { hud('请先完成鞋子结构分割，再填充图案'); return; }
  const img = (S.refImg && (S.refImg.naturalWidth || S.refImg.width))
    ? S.refImg : ((S.pats && S.pats[0] && S.pats[0].img) || null);
  if (!img) { hud('请先上传图案图片，再点「图案填充」'); return; }
  const name = img.__name || (S.pats && S.pats[0] && S.pats[0].name) || '图案';
  const regions = Z.regions.filter((r) => r.bbox);
  if (!regions.length) { hud('当前没有可用选区，请重新完成结构分割'); return; }
  regions.forEach((r) => fillPatternRegion(r, img, name));
  hud(`图案已填充到 ${regions.length} 个选区 · 各选区独立，可分别调整`);
});

/* ---------------- 拖拽填充 ---------------- */
function addMatFromSource(src, name) {
  const img = new Image();
  img.onload = () => {
    const mat = { img, name, el: null };
    S.mats.push(mat);
    renderMatGrid();
    ensureTile(src);          // 循环模式预览要四方连续，后台补一张
  };
  img.src = src;
}
/* ---- 图片文件判定 / 读取（兼容 MIME 为空的 JPG）----
   有些 JPG 拖进来时 file.type 是空字符串：.jfif 后缀、没有扩展名的文件、
   微信·邮箱·压缩软件解出来的临时文件、部分网络盘/U 盘文件都会这样。
   只按 type 判断会把这些图当成“非图片”静默丢掉，表现就是
   “同为 JPG，有的能拖进来，有的完全没反应”。这里改为 type 或扩展名任一命中即放行。 */
const IMG_EXT_RE = /\.(jpe?g|jpe|jfif|pjpeg|png|apng|webp|gif|bmp|dib|avif|heic|heif|tiff?|svg)$/i;
function isImageFile(f) {
  if (!f) return false;
  if (/^image\//i.test(f.type || '')) return true;      // 浏览器已给出图片类型
  if (IMG_EXT_RE.test(f.name || '')) return true;        // 类型为空但后缀是图片
  return !f.type;                                        // 类型为空且后缀不常见：交给浏览器试解码
}
function readAsDataUrl(file) {
  return new Promise((res, rej) => {
    const r = new FileReader();
    r.onload = () => res(r.result);
    r.onerror = () => rej(new Error('文件读取失败'));
    try { r.readAsDataURL(file); } catch (e) { rej(e); }
  });
}

/* 从拖放数据里取第一个文件：有的来源（邮箱 / 压缩软件 / 部分网盘）dt.files 是空的，
   文件只挂在 dt.items 里，只读 files 就会「完全没反应」 */
function droppedFiles(dt) {
  if (!dt) return [];
  if (dt.files && dt.files.length) return [...dt.files];
  const out = [];
  for (const it of (dt.items ? [...dt.items] : [])) {
    if (it.kind === 'file' && it.getAsFile) {
      const f = it.getAsFile();
      if (f) out.push(f);
    }
  }
  return out;
}
function firstDroppedFile(dt, idx) {
  return droppedFiles(dt)[idx || 0] || null;
}

function addMatFromFile(file) {
  if (!file) return;
  if (!isImageFile(file)) { hud(`「${file.name || '未知文件'}」不是图片，已跳过`); return; }
  readAsDataUrl(file)
    .then((src) => addMatFromSource(src, (file.name || '面料').replace(/\.[^.]+$/, '')))
    .catch(() => hud(`「${file.name || '文件'}」读取失败，请另存为 JPG/PNG 再试`));
}

function renderMatGrid() {
  const g = $('#matGrid');
  g.innerHTML = '';
  S.mats.forEach((mat, i) => {
    // 浏览界面保持换血前的连续 4 列排布：不再插整行分类标题（那样每类不足 4 张会留空位），
    // 分类改由格子左上角的小角标表达，悬停标题里也带上，信息不丢
    const d = document.createElement('div');
    d.className = 'mat';
    d.draggable = true;
    d.title = mat.category ? `${mat.category} · ${mat.name}` : mat.name;
    if (mat.braid) d.title += ' · 编织（走编织专用生图规则）';
    const im = document.createElement('img');
    im.src = mat.img.src || mat.img.toDataURL();
    d.appendChild(im);
    if (mat.category) {
      const c = document.createElement('span');
      c.className = 'mcat'; c.textContent = mat.category;
      d.appendChild(c);
    }
    if (mat.braid) {
      const b = document.createElement('span');
      b.className = 'mbraid'; b.textContent = '编织';
      d.appendChild(b);
    }
    const t = document.createElement('span');
    t.className = 'tag'; t.textContent = mat.name;
    d.appendChild(t);
    d.addEventListener('dragstart', (e) => {
      S.dragMat = mat; d.classList.add('dragging');
      e.dataTransfer.effectAllowed = 'copy';
      e.dataTransfer.setData('text/plain', mat.name);
    });
    d.addEventListener('dragend', () => { S.dragMat = null; d.classList.remove('dragging'); });
    d.addEventListener('click', () => {
      addPendingMat(mat);
      const n = (S.pendingQueue || []).length;
      if (!Z.finalized) hud(`已加入待填充（第 ${n} 款）→ 先完成结构分割，再点虚线选区填充`);
      else if (Z.active) hud(`已加入待填充（第 ${n} 款）→ 选中选区后在列表里手动挑一款`);
      else hud(`已加入待填充（第 ${n} 款）→ 点一个虚线选区填充`);
    });
    g.appendChild(d);
  });
}

cv.addEventListener('dragover', (e) => {
  if (!S.img && !e.dataTransfer.types.includes('Files')) return;
  e.preventDefault();
  e.dataTransfer.dropEffect = 'copy';
  cv.classList.add('dropping');
  const p = toImg(e);
  if (Z.finalized) {
    const r = pickRegion(p.x, p.y);
    if (r !== Z.hoverRegion) { Z.hoverRegion = r; redraw(); }
    return;
  }
  const m = S.img ? pick(p.x, p.y) : null;
  setHover(m ? m.id : null, e);
});
cv.addEventListener('dragleave', () => cv.classList.remove('dropping'));

cv.addEventListener('drop', (e) => {
  e.preventDefault();
  cv.classList.remove('dropping');
  const p = toImg(e);
  const region = Z.finalized ? pickRegion(p.x, p.y) : null;
  const hit = S.img ? pick(p.x, p.y) : null;
  const files = droppedFiles(e.dataTransfer);
  // 有多选就填整组（拖到组内任意一处即可），否则只填命中的那个
  const group = S.sel.size ? S.masks.filter((m) => S.sel.has(m.id)) : (hit ? [hit] : []);

  // 结构分割还没点「完成」时，Z.regions 还没有 bbox、也点不中，此时会落到
  // S.masks（分割接口给的材质 mask）上 —— 填错区域模型，还会让 stepsUnlocked()
  // 误判「已填满」。这里只允许把文件收进面料库，不允许填充。
  if (Z.on) {
    if (files && files.length) addMatFromFile(files[0]);
    hud('结构分割还没点「完成」：面料已加入库，完成后再拖到选区上填充');
    S.dragMat = null;
    return;
  }

  const applyImg = (img, name, category) => {
    if (region) { fillRegion(region, img, name, category); return; }
    if (!group.length) return;
    fillGroup(group, img, name, category);
    hud(group.length > 1
      ? `已合并填充 ${group.length} 个区域 ← ${name}`
      : `已填充 ${group[0].nameC} ← ${name}`);
  };

  if ((region || group.length) && S.dragMat) {
    applyImg(S.dragMat.img, S.dragMat.name, S.dragMat.category || '');
    S.dragMat = null;
    return;
  }
  if ((region || group.length) && files && files.length) {
    const f = files[0];
    if (!isImageFile(f)) { hud(`「${f.name || '未知文件'}」不是图片文件`); S.dragMat = null; return; }
    readAsDataUrl(f).then((src) => {
      const img = new Image();
      img.onload = () => {
        S.mats.push({ img, name: (f.name || '面料').replace(/\.[^.]+$/, '') });
        renderMatGrid();
        ensureTile(src);          // 和 addMatFromSource 一样补四方连续，否则画布预览一直是硬拼缝
        applyImg(img, f.name || '面料');
      };
      img.onerror = () => hud('这张图无法解码，请另存为 JPG/PNG 再试');
      img.src = src;
    }).catch(() => hud('文件读取失败，请重新拖入'));
    S.dragMat = null;
    return;
  }
  // 没命中鞋件也没多选：当鞋图 / 加素材
  if (files && files.length) {
    const f = files[0];
    if (!S.img) loadShoeFile(f);
    else addMatFromFile(f);
  }
  S.dragMat = null;
});

const stage = $('#stage');
const hasFileDrag = (e) => {
  const t = e.dataTransfer && e.dataTransfer.types;
  return !!t && [...t].includes('Files');
};
let stageDrag = 0;
/* 拖动图片文件进入中间窗口：四周黄绿虚线高亮 */
stage.addEventListener('dragenter', (e) => {
  if (!hasFileDrag(e)) return;
  e.preventDefault();
  stageDrag++;
  stage.classList.add('drop-over');
});
stage.addEventListener('dragover', (e) => {
  if (!hasFileDrag(e)) return;
  e.preventDefault();
  stage.classList.add('drop-over');
});
stage.addEventListener('dragleave', () => {
  stageDrag = Math.max(0, stageDrag - 1);
  if (!stageDrag) stage.classList.remove('drop-over');
});
window.addEventListener('dragend', () => { stageDrag = 0; stage.classList.remove('drop-over'); });
stage.addEventListener('drop', (e) => {
  stageDrag = 0;
  stage.classList.remove('drop-over');
  if ($('#cv').contains(e.target)) return;      // 画布内：交给画布（填面料）
  // 鞋图窗口自己已经处理过这次拖放，别再重复载入一遍
  if (e.target && e.target.closest && e.target.closest('.shoe-box')) return;
  e.preventDefault();
  const f = firstDroppedFile(e.dataTransfer);
  if (!f) return;
  if (!isImageFile(f)) {
    hud(`「${f.name || '未知文件'}」不是图片文件，无法载入`);
    return;
  }
  if (S.img) { hud('已有鞋图 · 保持原图，要换图请先点「清空」'); return; }  // 已有鞋图不覆盖
  loadShoeFile(f);
});

/* ---------------- 鞋图加载 ---------------- */
async function loadShoeFile(file) {
  if (!file) return;
  if (!isImageFile(file)) {
    hud(`「${file.name || '未知文件'}」不是图片文件，无法载入`);
    return;
  }
  let src = '';
  try { src = await readAsDataUrl(file); }
  catch (e) { hud(`「${file.name || '文件'}」读取失败，请重新拖入或另存为 JPG/PNG`); return; }
  if (!src || typeof src !== 'string' || src.length < 32) {
    hud(`「${file.name || '文件'}」内容为空，无法载入`);
    return;
  }
  try {
    await loadShoeFromSrc(src);
  } catch (e) {
    hud(`这张图无法解码：${(e && e.message) || '格式不受支持'}，请另存为 JPG 或 PNG 后再试`);
  }
}

async function loadShoeFromSrc(src) {
  // 记录上传发起页：解码 / 缩放 / 压缩 / 分割全是异步的，期间用户可能已经切页。
  // 切页后绝不能把这张图写进当前页，否则两个板块的上传图就会串台。
  const owner = ACTIVE_PAGE;
  const token = (S.loadToken = (S.loadToken || 0) + 1);
  const stale = () => ACTIVE_PAGE !== owner || token !== S.loadToken;
  // 注意：img 后面会被换成缩放后的新图，必须是 let（用 const 会在超大图上抛
  // “Assignment to constant variable”，表现就是大图完全载入不了）
  let img = new Image();
  await new Promise((res, rej) => {
    img.onload = res;
    img.onerror = () => rej(new Error('格式不受支持或文件已损坏'));
    img.src = src;
  });

  let W = img.naturalWidth, H = img.naturalHeight;
  let dataUrl = src, note = '';
  const long = Math.max(W, H);
  if (long > MAX_SIDE) {
    const k = MAX_SIDE / long;
    const c = document.createElement('canvas');
    c.width = Math.round(W * k); c.height = Math.round(H * k);
    c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
    dataUrl = c.toDataURL('image/jpeg', UPLOAD_QUALITY);
    note = `（原图 ${W}×${H} 已缩到 ${c.width}×${c.height} 处理）`;
    const img2 = new Image();
    await new Promise((res, rej) => { img2.onload = res; img2.onerror = rej; img2.src = dataUrl; });
    img = img2; W = c.width; H = c.height;
  } else if (!/^data:/.test(src)) {
    // 传进来的可能是 URL / blob，接口要的是裸 base64 —— 统一转一次 dataURL
    const c = document.createElement('canvas');
    c.width = W; c.height = H;
    c.getContext('2d').drawImage(img, 0, 0);
    dataUrl = c.toDataURL('image/jpeg', 0.95);
  }

  // 体积兜底：超过预算才缩，且一次缩到位（按 sqrt 比例），不再反复重编码。
  // 反复缩会把高清图逐级磨平，且每轮都掉一次 JPEG 质量。
  let guard = 0;
  while (dataUrl.length > UPLOAD_BUDGET && guard++ < 4) {
    const c = document.createElement('canvas');
    const k = Math.sqrt((UPLOAD_BUDGET * 0.85) / dataUrl.length);
    c.width = Math.max(320, Math.round(W * k));
    c.height = Math.max(320, Math.round(H * k));
    c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
    dataUrl = c.toDataURL('image/jpeg', UPLOAD_QUALITY);
    const img3 = new Image();
    await new Promise((res, rej) => { img3.onload = res; img3.onerror = rej; img3.src = dataUrl; });
    img = img3; W = c.width; H = c.height;
    note = `（已压到 ${W}×${H}，避免上游超时）`;
  }

  // 上传还没落盘时用户就切了页：新图只存进发起页快照，当前页一根手指都不碰
  if (stale()) {
    stashShoeToPage(owner, W, H, dataUrl, note);
    return;
  }
  S.W = W; S.H = H; S.img = img;
  cv.width = W; cv.height = H;
  cv.classList.add('on');
  zoneExit(true);                       // 新图 = 新坐标系，旧选区作废
  Z.view = { z: 1, x: 0, y: 0 }; zoneApplyView();   // 新图回到居中视图
  $('#empty').classList.add('hide');
  $('#shoeMeta').textContent = `${W}×${H}${note}`;
  S.masks = []; S.hoverId = S.lockId = null;
  setShoePreview(dataUrl);              // 窗口同步显示小预览图
  redraw();
  syncCur();
  S.imageId = null; syncGenButtons();
  hud('已载入 ' + W + '×' + H + '，分割中…');
  // 拖入 / 上传 / 从作品选择，载入后直接进入结构分割，省掉再点一次「选区」
  autoEnterZone();
  await segment(dataUrl, owner);
}

/* 图片就绪后自动进入结构分割（画布为空或没有选区 UI 时静默跳过） */
function autoEnterZone() {
  if (!S.img || !S.W || !S.H) return false;
  if (!$('#zoneUI')) return false;
  zoneEnter();
  return Z.on;
}

/* ---------------- 绑定 ---------------- */
$('#btnPickShoe').onclick = () => $('#shoeInput').click();
$('#shoeInput').onchange = (e) => {
  const f = e.target.files && e.target.files[0];
  e.target.value = '';                      // 允许重复选同一个文件
  if (f) loadShoeFile(f);
};
$('#matInput').onchange = (e) => { [...e.target.files].forEach(addMatFromFile); e.target.value = ''; };

$('#chkOutline').onchange = (e) => { S.showOutline = e.target.checked; redraw(); };
$('#chkLabels').onchange = (e) => { S.showLabels = e.target.checked; };

const _btnResetMat = $('#btnResetMat');
if (_btnResetMat) _btnResetMat.onclick = () => {
  const ms = targets().filter((m) => m.mat);
  if (!ms.length) return;
  const regions = ms.filter((m) => m.mask);
  if (regions.length) {
    regions.forEach((r) => fillRegion(r, r.mat.img, r.mat.name || '面料', r.mat.category || ''));
    hud(regions.length > 1 ? `已重置 ${regions.length} 个选区的位置与缩放` : '已重置位置与缩放');
    return;
  }
  const m0 = ms[0].mat;
  fillGroup(ms, m0.img, m0.name || '', m0.category || '');
  hud(ms.length > 1 ? `已重置 ${ms.length} 个区域的位置与缩放` : '已重置位置与缩放');
};
const _btnClearMat = $('#btnClearMat');
if (_btnClearMat) _btnClearMat.onclick = () => {
  const ms = targets();
  if (!ms.length) return;
  const regions = ms.filter((m) => m.mask);
  if (regions.length) {
    regions.forEach((r) => clearRegionMat(r));
    hud(regions.length > 1 ? `已清除 ${regions.length} 个选区的面料` : `已清除「${regions[0].nameC || '选区'}」的面料`);
    return;
  }
  clearMats(ms);
  hud(ms.length > 1 ? `已清除 ${ms.length} 个区域的材质` : '已清除 ' + ms[0].nameC);
};
/* 长按空格：任何模式下都可拖动画布（松开空格恢复原工具） */
function setSpacePan(on) {
  if (S.spaceDown === on) return;
  S.spaceDown = on;
  cv.classList.toggle('space-pan', on);
  if (!on) { S.pan = null; Z._pan = null; cv.classList.remove('panning'); }
}
window.addEventListener('keydown', (e) => {
  if (genAnimActive()) return;              // 生成加载中：画布快捷键锁定
  if (e.code !== 'Space') return;
  const t = e.target;
  const tag = (t && t.tagName || '').toUpperCase();
  const type = (t && t.type || '').toLowerCase();
  // 只有真正在输入文字时才不抢空格（range / checkbox / button 都允许平移）
  const typing = t && (t.isContentEditable || tag === 'TEXTAREA' || tag === 'SELECT'
    || (tag === 'INPUT' && !/^(range|checkbox|radio|button|submit|reset|color|file)$/.test(type)));
  if (typing) return;
  if (!S.img) return;
  e.preventDefault();
  if (tag === 'BUTTON' || tag === 'A') t.blur();   // 防止松空格时误触按钮
  setSpacePan(true);
});
window.addEventListener('keyup', (e) => {
  if (e.code !== 'Space') return;
  setSpacePan(false);
});
window.addEventListener('blur', () => setSpacePan(false));

/* 键盘：Esc 取消多选，Ctrl/Cmd+A 全选区域 */
window.addEventListener('keydown', (e) => {
  if (genAnimActive()) return;              // 生成加载中：画布快捷键锁定
  if (e.key === 'Escape') {
    if (S.sel.size) { S.sel.clear(); redraw(); syncCur(); hud('已取消多选'); }
    return;
  }
  if ((e.ctrlKey || e.metaKey) && (e.key === 'a' || e.key === 'A')) {
    if (!S.masks.length) return;
    e.preventDefault();
    S.sel = new Set(S.masks.map((m) => m.id));
    S.lockId = null;
    redraw(); syncCur();
    hud(`已全选 ${S.masks.length} 个区域`);
  }
});

/* 粘贴图片也支持 */
window.addEventListener('paste', (e) => {
  const it = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith('image/'));
  if (!it) return;
  const f = it.getAsFile();
  if (!S.img) loadShoeFile(f); else addMatFromFile(f);
});


/* 清空画布：把图、分割、材质、缓存全部复位，回到初始态（换一张鞋图） */
function clearCanvas() {
  if (!S.img && !S.masks.length) { hud('画布本来就是空的'); return; }
  zoneExit(true);                       // 换图前先把结构分割复位
  $('#result').classList.add('hide');
  S.W = S.H = 0;
  S.img = null;
  S.masks = [];
  S.sel.clear();
  S.hoverId = S.lockId = null;
  S.imageId = null;
  S.lastDataUrl = null;
  S.lastResult = null;
  S.cmpAfter = null;
  S.cmpBases = [];
  S.press = null;
  S.hoverId = null;

  const c = cv.getContext('2d');
  cv.width = 1; cv.height = 1;      // 释放整张位图
  c.setTransform(1, 0, 0, 1, 0, 0);
  c.clearRect(0, 0, 1, 1);
  cv.classList.remove('on');
  Z.view = { z: 1, x: 0, y: 0 }; zoneApplyView();

  $('#empty').classList.remove('hide');
  $('#shoeMeta').textContent = '';
  $('#shoeMetaR').textContent = '';
  $('#shoeMetaP').textContent = '';
  $('#shoeMetaM').textContent = '';
  if (isPatternWork()) { S.refImg = null; try { applyPageRefThumb(null); } catch (_) {} }
  setShoePreview(null);                 // 清空时窗口预览图一并清掉
  $('#tip').classList.remove('on');
  const _cb = $('#curBox');
  if (_cb) { _cb.className = 'cur empty'; _cb.textContent = '未选中（悬停或点击鞋件）'; }
  clearFail();
  syncCur();
  syncGenButtons();
  hud('画布已清空 · 拖入或上传新的鞋图');
}

/* ---------------- 生成成片（本地渲染 / 导出给 ComfyUI） ---------------- */
const _imgIds = new WeakMap();
let _imgSeq = 0;
function imgKey(img) {
  if (!_imgIds.has(img)) _imgIds.set(img, ++_imgSeq);
  return _imgIds.get(img);
}

function imgToDataURL(img) {
  if (img.tagName === 'IMG' && img.src && img.src.startsWith('data:')) return img.src;
  const c = document.createElement('canvas');
  c.width = img.width || img.naturalWidth;
  c.height = img.height || img.naturalHeight;
  c.getContext('2d').drawImage(img, 0, 0);
  return c.toDataURL('image/png');
}

/* 图案替换：判断图片是否真的带透明像素（只采样 64×64，避免大图卡顿）。
   返回 true 才走 single（贴花）模式，否则按 repeat（无缝平铺）。
   注意：白底 PNG 没有透明像素 → 仍走 repeat，不能误判成贴花。 */
function srcHasAlpha(img) {
  try {
    const w = img.naturalWidth || img.width || 1;
    const h = img.naturalHeight || img.height || 1;
    if (!w || !h) return false;
    const s = 64;
    const c = document.createElement('canvas');
    c.width = s; c.height = s;
    const g = c.getContext('2d', { willReadFrequently: true });
    g.clearRect(0, 0, s, s);
    g.drawImage(img, 0, 0, s, s);
    const d = g.getImageData(0, 0, s, s).data;
    let hole = 0;
    for (let i = 3; i < d.length; i += 4) if (d[i] < 24) hole++;
    return hole / (s * s) > 0.08;   // 8% 以上透明像素才算「带底透明 PNG」
  } catch (e) { return false; }
}

/* 选区 mask canvas → PNG dataURL：轮廓提取失败时给后端的像素级兜底。
   转成 L（灰度）而非 RGBA，后端一眼就能按 alpha>127 光栅化。 */
function maskToDataURL(mask) {
  if (!mask || !mask.width || !mask.height) return null;
  try {
    const c = document.createElement('canvas');
    c.width = mask.width; c.height = mask.height;
    const g = c.getContext('2d', { willReadFrequently: true });
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.clearRect(0, 0, c.width, c.height);
    g.drawImage(mask, 0, 0);
    const d = g.getImageData(0, 0, c.width, c.height);
    let on = 0;
    for (let i = 3; i < d.data.length; i += 4) if (d.data[i] > 127) { on++; d.data[i - 3] = d.data[i - 2] = d.data[i - 1] = 255; }
    if (!on) return null;
    for (let i = 0; i < d.data.length; i += 4) if (d.data[i + 3] <= 127) { d.data[i] = d.data[i + 1] = d.data[i + 2] = 0; }
    g.putImageData(d, 0, 0);
    return c.toDataURL('image/png');
  } catch (_) { return null; }
}

/* 把所有已填材质按「同一素材 + 同一套参数」分组：
   合并填充的多个区域参数完全一致 → 自然落进同一组 → 服务端用一套贴图参数渲染，接缝无缝。

   v2026.11.25：
   - 结构选区一旦存在，就**只发结构选区**，不再和 S.masks（分割材质）混发 ——
     两套区域模型同时命中会把同一块布叠两遍。
   - 去重键补上 mat_name / mat_category / pbr_pack，避免「同图不同包」被并成一组。 */
function groupKey(m) {
  return `${imgKey(m.img)}|${m.scale.toFixed(4)}|${m.ox.toFixed(2)}|${m.oy.toFixed(2)}`
    + `|${(m.rot || 0).toFixed(2)}|${((m.opacity == null) ? 1 : m.opacity).toFixed(3)}|${m.mode || 'repeat'}`
    + `|b${(m.bright == null ? 1 : m.bright).toFixed(2)}`
    + `|n${m.name || ''}|c${m.category || ''}|p${m.pack || ''}`;
}

function groupPayload(name, m) {
  const p = {
    name,
    // 2026-12-08 彻底断源：材质替换页绝不把材质图发给 AI。
    // 材质图只是「提示词的载体」，填入选区=告诉 AI 该区用哪段文字规格，
    // 不是让 AI 临摹那张图。参考图（如蓝胶钉大底的蓝色）一旦以 fabric 像素
    // 送进后端，就可能渗进成品。材质页只送 原图 + 选区 mask + 文字提示词。
    // 其余三个板块（图案/面料/色系）照常送 fabric，互不影响。
    fabric: isMaterialWork() ? '' : imgToDataURL(fabSrc(m)),
    scale: m.scale, ox: m.ox, oy: m.oy,
    rot: m.rot || 0,
    // 明暗跟选区走：每块面料一个亮度系数（1=原色），后端按组分别用
    opacity: (m.opacity == null) ? 1 : m.opacity,
    bright: (m.bright == null ? 1 : m.bright),
    mode: m.mode || 'repeat',
    // 图案替换：透传透明标记与图案原始尺寸（施工单写「图元占选区百分比」要用）
    has_alpha: !!m.hasAlpha,
    pattern_wh: [(fabSrc(m).naturalWidth || fabSrc(m).width || 0),
                 (fabSrc(m).naturalHeight || fabSrc(m).height || 0)],
    mat_name: m.name || '',
    mat_category: m.category || '',
    // 分类生成策略：显式带回细分类（若有），后端优先用它匹配策略；
    // 没有时仍沿用 type_from_name 从名字/分类文字识别，行为不变。
    mat_class: m.matClass || m.mat_class || '',
    pbr_pack: m.pack || '',
    // 材质库预埋提示词：有值时后端用它替代整套默认文案（单组生效）
    mat_prompt: m.prompt || '',
    // 纯文字材质：库条目的文字规格已完整、不依赖参考小样 → 材质页只送
    // 「原图 + 选区 mask + 这段文字」，小样与铺图锚点都不送（防照抄外形）。
    // 硬闸在页面：只有材质替换页才可能带上这个标记，图案/面料/色系页恒为 false，
    // 四个板块互不串台（后端除此之外还会再判一次 material_mode）。
    mat_text_only: (isMaterialWork() && !!m.textOnly),
    // 透明底快速近似：仅材质库显式标 translucent=true 的条目走本地半透明渲染。
    // 不能再用「有提示词」当判据——实心橡胶等其他材质也带提示词，会被误判成透明。
    translucent: !!m.translucent,
    masks: [],
  };
  // 2026-12-09 15:37 编织标记透传：库面料一律以 index.json 的 braid 标签为准
  // （前端已把没写/写 false 统一算成 false），所以这里会把 false 也明确带上，
  // 不让后端再按名字猜。只有多图模式上传的临时面料没识别时才不带，
  // 交给后端关键词兜底。
  if (typeof m.braid === 'boolean') p.mat_braid = m.braid;
  return p;
}

/* 多组唯一命名：后端施工单 / 分区色块图全靠 group.name 把「颜色 → 面料 Figure」
   绑在一起。以前生产路径把每组都叫 'structure'，多组时送进模型的分区图是
   「红=structure、绿=structure、蓝=structure」，模型根本无法把颜色对应到面料，
   施工单里也是一堆同名 Region —— 这就是多组多面料成品全部串味的根因。
   这里给每组一个唯一名字：面料名 + 选区名 + 组序号。 */
function nameGroups(list) {
  return list.map((g, i) => {
    const fabric = g.mat_name || '面料';
    const zones = [...new Set((g._zones || []).filter(Boolean))];
    const named = { ...g, name: `${fabric}${zones.length ? '·' + zones.join('/') : ''}#${i + 1}` };
    delete named._zones;
    return named;
  });
}

/* 把选区渐变画成一张纯色卡（给生图模型看的「颜色参考图」）：
   纯色 = 一整块实色；线性 = 按当前角度的渐变条；径向 = 中心向外的渐变圆。
   没有结构线、没有虚线，只有颜色本身。 */
function gradSwatchDataURL(grad, size, height) {
  const w = size || 256, h = height || size || 256;   // 预览时按选区 bbox 出矩形色卡，渐变一次铺满不平铺
  try {
    const c = document.createElement('canvas');
    c.width = w; c.height = h;
    const g = c.getContext('2d');
    const stops = gradMappedStops((grad && grad.stops) || [], (grad && grad.center != null) ? grad.center : 0.5);
    if (!stops.length) { g.fillStyle = '#ffffff'; g.fillRect(0, 0, w, h); return c.toDataURL('image/png'); }
    const addStops = (gr) => {
      stops.forEach((s) => {
        const l = Math.max(0, Math.min(1, (s.l || 0) / 100));
        const hex = String(s.px || '#000000').replace('#', '');
        const n = parseInt(hex.length === 3 ? hex.split('').map((x) => x + x).join('') : hex, 16) || 0;
        const rr = (n >> 16) & 255, gg = (n >> 8) & 255, bb = n & 255;
        const a = s.a == null ? 1 : s.a;
        gr.addColorStop(l, a >= 1 ? ('#' + hex) : ('rgba(' + rr + ',' + gg + ',' + bb + ',' + a + ')'));
      });
    };
    let gr;
    if (grad.type === 'radial') {
      gr = g.createRadialGradient(w / 2, h / 2, 0, w / 2, h / 2, Math.max(w, h) * 0.72);
    } else {
      const rad = (grad.angle || 90) * Math.PI / 180;
      const dx = Math.sin(rad), dy = -Math.cos(rad);
      gr = g.createLinearGradient(w / 2 - dx * w / 2, h / 2 - dy * h / 2,
                                 w / 2 + dx * w / 2, h / 2 + dy * h / 2);
    }
    addStops(gr);
    g.fillStyle = gr;
    g.fillRect(0, 0, w, h);
    return c.toDataURL('image/png');
  } catch (_) { return null; }
}

/* ===== 选区渐变「中心点占比」=====
   中心点落在 start→end 上的比例 k（0.5 = 平分）。色标位置按 k 重排，
   并在 50% 处补一个插值色标，于是拖动中心点就能改变两侧渐变的占比。
   画布渲染、渐变条、色卡预览共用这一套，保证看到的效果一致。 */
function gradMapL(l, k) {
  const c = Math.max(0.05, Math.min(0.95, k == null ? 0.5 : k)) * 100;
  const v = Math.max(0, Math.min(100, l || 0));
  return v <= 50 ? (v / 50) * c : c + ((v - 50) / 50) * (100 - c);
}
function gradUnmapL(p, k) {
  const c = Math.max(0.05, Math.min(0.95, k == null ? 0.5 : k)) * 100;
  const v = Math.max(0, Math.min(100, p || 0));
  return v <= c ? (v / c) * 50 : 50 + ((v - c) / (100 - c)) * 50;
}
function gradMappedStops(stops, k) {
  const arr = (stops || []).slice().sort((a, z) => (a.l || 0) - (z.l || 0));
  const c = (k == null ? 0.5 : k);
  if (arr.length < 2 || Math.abs(c - 0.5) < 0.004) return arr;
  let base = arr;
  const hexOf = (s) => (/^#([0-9a-f]{3}|[0-9a-f]{6})$/i.test(String(s.px || '')) ? String(s.px) : '#000000');
  const rgbOf = (h) => {
    let x = h.replace('#', '');
    if (x.length === 3) x = x.split('').map((v) => v + v).join('');
    const n = parseInt(x, 16) || 0;
    return { r: (n >> 16) & 255, g: (n >> 8) & 255, b: n & 255 };
  };
  const hasMid = arr.some((s) => Math.abs((s.l || 0) - 50) < 2);
  if (!hasMid && (arr[0].l || 0) < 50 && (arr[arr.length - 1].l || 0) > 50) {
    let a = arr[0], b = arr[arr.length - 1];
    for (let i = 0; i < arr.length - 1; i++) {
      if ((arr[i].l || 0) <= 50 && (arr[i + 1].l || 0) >= 50) { a = arr[i]; b = arr[i + 1]; break; }
    }
    const span = ((b.l || 0) - (a.l || 0)) || 1;
    const t = (50 - (a.l || 0)) / span;
    const ca = rgbOf(hexOf(a)), cb = rgbOf(hexOf(b));
    const to2 = (v) => { const s = Math.round(v).toString(16); return s.length < 2 ? '0' + s : s; };
    base = arr.concat([{
      l: 50,
      px: '#' + to2(ca.r + (cb.r - ca.r) * t) + to2(ca.g + (cb.g - ca.g) * t) + to2(ca.b + (cb.b - ca.b) * t),
      a: (a.a == null ? 1 : a.a) + ((b.a == null ? 1 : b.a) - (a.a == null ? 1 : a.a)) * t,
      pc: '', pname: '', plib: '',
    }]).sort((x, z) => (x.l || 0) - (z.l || 0));
  }
  return base.map((s) => ({ ...s, l: gradMapL(s.l || 0, c) }));
}

/* 色系替换的一组数据：fabric 字段复用「色卡 PNG」，让后端原有逐组配对逻辑原样工作；
   color_spec 把颜色语义（色号/类型/角度/色标）结构化送过去写进专用提示词。 */
/* forPreview=true：色卡按选区 bbox 尺寸出一张矩形图，single 模式一次铺满，
   纯本地合成（/api/render）就能得到「颜色大致对了、光影仍是原图」的预览。 */
function buildColorGroups(forPreview) {
  const out = [];
  /* 诊断：记录每个选区为何没进预览，避免「鞋面没效果」却查不到原因。
     注意解锁口径 genUnlocked() 只认 r.grad，这里绝不能再额外用 r.mat 把同一选区踢掉，
     否则按钮明明可用、鞋面却悄悄不参与。色系页以 grad 为准，mat 只是跨页残留。 */
  const diag = (window.__colorGroupDiag = []);
  const named0 = (r) => r.nameC || r.nameE || '选区';
  // 两页彻底分开：色系页只处理本页的 grad 选区，绝不把面料页的 mat 带进来
  const work = Z.regions.length ? pageFilledRegions() : filledRegions();
  for (const r of work) {
    if (!r.grad) { diag.push({ name: named0(r), why: '未落色' }); continue; }
    if (!r.bbox) { diag.push({ name: named0(r), why: '缺少选区范围' }); continue; }
    let polys = null;
    try { polys = zoneTraceContour(r); } catch (e) { polys = null; }
    const maskUrl = maskToDataURL(r.mask);
    if ((!polys || !polys.length) && !maskUrl) {
      diag.push({ name: named0(r), why: '轮廓与 mask 都不可用' });
      console.warn('[buildColorGroups] 选区轮廓与 mask 都不可用，跳过', r.nameE || r.id);
      continue;
    }
    try {
      const stops = r.grad.stops.slice().sort((a, z) => (a.l || 0) - (z.l || 0)).map((s) => ({
        l: Math.round(s.l || 0), px: String(s.px || '#000000').toUpperCase(),
        pc: s.pc || '', a: s.a == null ? 1 : s.a,
      }));
      const spec = {
        mode: r.grad.mode || (stops.length === 1 ? 'solid' : 'gradient'),
        type: r.grad.type || 'linear',
        angle: Math.round(r.grad.angle || 0),
        stops,
        label: stops.map((s) => (s.pc ? s.pc + ' ' : '') + s.px).join(' → '),
      };
      const nm = (r.nameE || r.nameC || '选区') + '·色系';
      const bw = Math.max(1, r.bbox[2] - r.bbox[0]), bh = Math.max(1, r.bbox[3] - r.bbox[1]);
      const swatch = forPreview ? gradSwatchDataURL(r.grad, bw, bh) : gradSwatchDataURL(r.grad);
      if (!swatch) { diag.push({ name: named0(r), why: '色卡生成失败' }); continue; }
      const g = {
        name: nm,
        fabric: swatch,          // 复用 fabric 通道：后端按组解码成「色卡参考图」
        color_spec: spec,
        scale: 1,
        ox: forPreview ? r.bbox[0] : 0,
        oy: forPreview ? r.bbox[1] : 0,
        rot: 0, opacity: 1, bright: 1,
        mode: forPreview ? 'single' : 'repeat',
        mat_name: (r.nameC || r.nameE || ''),   // 仅供本地预览/锚点的保守初值；AI 判材质看选区原像素
        mat_class: '',                        // 材质色感不再手选：AI 从本组选区原图自行判读
        // 手改过形状（橡皮/钢笔/反选）：后端不许再把用户抠掉的那块当孔洞补回来
        user_edited: !!r.userEdited,
        mat_category: '', pbr_pack: '',
        masks: [],
      };
      if (polys && polys.length) {
        polys.forEach((p, i) => g.masks.push(
          (i === 0 && maskUrl) ? { name: nm, points: p, mask: maskUrl } : { name: nm, points: p }));
      } else {
        g.masks.push({ name: nm, mask: maskUrl });
      }
      out.push(g);
      diag.push({ name: named0(r), why: '' });
    } catch (e) {
      diag.push({ name: named0(r), why: '加组失败' });
      console.warn('[buildColorGroups] 选区加组失败', e);
    }
  }
  return out;
}

function buildGroups() {
  // #16：工作集只有一份来源（用户选区 / demo 老数据），两者互斥，绝不再混发。
  const map = new Map();
  if (usingDemoData()) {
    // ?demo=1 老数据：机器分割 mask 直接带面料，无位图，按多边形发送
    for (const m of filledRegions()) {
      const k = groupKey(m.mat);
      if (!map.has(k)) {
        const g = groupPayload(m.nameE, m.mat);
        g._zones = [];
        map.set(k, g);
      }
      const entry = map.get(k);
      entry._zones.push(m.nameE);
      entry.masks.push({ name: m.nameE, points: m.pts });
    }
    return nameGroups([...map.values()]);
  }

  // 生产路径：结构选区是唯一工作集。两页彻底分开，
  // 面料页只取本页的 mat 选区，绝不读色系页的 grad。
  const work = Z.regions.length ? pageFilledRegions() : filledRegions();
  for (const r of work) {
    if (!r.mat) continue;                // 面料专属：只认本页的 mat
    if (!r.bbox) continue;
    let polys = null;
    try { polys = zoneTraceContour(r); } catch (e) { polys = null; }
    const maskUrl = maskToDataURL(r.mask);
    if ((!polys || !polys.length) && !maskUrl) {
      // 2026-12-09「选区必须强制生成」：以前这里直接 continue —— 用户编辑过、
      // 但轮廓追踪失败（细长/自相交/镂空）且 mask 为空的选区会被静默丢弃，
      // 后端根本不知道有这块选区，成品里自然「没生成」。
      // 现在退化为 bbox 矩形多边形送货，保证编辑过的选区一定到达后端。
      const bb = r.bbox;
      if (bb && bb[2] > bb[0] && bb[3] > bb[1]) {
        polys = [[[bb[0], bb[1]], [bb[2], bb[1]], [bb[2], bb[3]], [bb[0], bb[3]]]];
        console.warn('[buildGroups] 轮廓/mask 均不可用，退化 bbox 矩形送货', r.nameE || r.id);
      } else {
        console.warn('[buildGroups] 轮廓、mask、bbox 全不可用，无法送货', r.nameE || r.id);
        continue;
      }
    }
    try {
      const k = groupKey(r.mat);
      if (!map.has(k)) {
        const g = groupPayload('structure', r.mat);
        g._zones = [];
        map.set(k, g);
      }
      const entry = map.get(k);
      entry._zones.push(r.nameE || r.name || '选区');
      if (polys && polys.length) {
        // 多条轮廓（外环 + 内环）都发；mask 只挂在第一条上，
        // 后端按「位图 ∪ 多边形」取并集，洞以位图为准
        polys.forEach((p, i) => entry.masks.push(
          (i === 0 && maskUrl)
            ? { name: 'structure', points: p, mask: maskUrl }
            : { name: 'structure', points: p }));
      } else {
        entry.masks.push({ name: 'structure', mask: maskUrl });
      }
    } catch (e) { console.warn('[buildGroups] 选区加组失败', e); }
  }
  return nameGroups([...map.values()]);
}

/* 把选区 mask 描成外轮廓多边形（给后端 PIL 重绘用）
 *
 * v2026.11.23g 修复：旧实现用 Moore 邻域从「第一个前景像素」开始追踪，
 * 遇到分割接口返回的细长/自相交镂空轮廓（如 mesh 网布）会在起点附近
 * 4 步就闭合，退化成一个几乎为零的多边形；buildGroups 随即走 bbox 矩形
 * 兜底 → 成品就是一块横跨两只鞋的矩形贴片。
 *
 * 新实现复用 regionContour 已经在画布虚线上验证过的 marching squares：
 * 遍历每个 2×2 格子生成边界线段，再按端点接成闭环。对多段、镂空、
 * 贴边轮廓都稳。返回所有闭合轮廓（后端 _rasterize 会取并集）。
 */
function zoneTraceContour(r) {
  const reg = r || Z.active;
  if (!reg || !reg.mask || !S.W || !S.H) return null;
  // 轮廓分辨率跟着输出档位走：旧的 700px 上限在 2K/4K 出图时是肉眼可见的台阶，
  // 窄条和孔洞会被平滑掉。位图 mask 已一并送后端，轮廓只用于需要多边形的链路。
  const k = Math.min(1, 1400 / Math.max(S.W, S.H));
  const w = Math.max(2, Math.round(S.W * k)), h = Math.max(2, Math.round(S.H * k));
  const gw = w + 2, gh = h + 2;   // 外扩 1px，贴边轮廓也能闭合
  const c = document.createElement('canvas');
  c.width = gw; c.height = gh;
  const g = c.getContext('2d', { willReadFrequently: true });
  g.setTransform(1, 0, 0, 1, 0, 0);
  g.clearRect(0, 0, gw, gh);
  g.drawImage(reg.mask, 1, 1, w, h);
  let d;
  try { d = g.getImageData(0, 0, gw, gh).data; } catch (_) { return null; }
  const alpha = (x, y) => d[(y * gw + x) * 4 + 3];
  const on = (x, y) => alpha(x, y) > 127;

  const segs = [];
  const push = (p, q) => segs.push([p, q]);
  const top = (x, y) => [x + 0.5, y];
  const right = (x, y) => [x + 1, y + 0.5];
  const bottom = (x, y) => [x + 0.5, y + 1];
  const left = (x, y) => [x, y + 0.5];
  for (let y = 0; y < gh - 1; y++) {
    for (let x = 0; x < gw - 1; x++) {
      const a = on(x, y), b = on(x + 1, y), cc = on(x + 1, y + 1), dd = on(x, y + 1);
      const idx = (a ? 8 : 0) | (b ? 4 : 0) | (cc ? 2 : 0) | (dd ? 1 : 0);
      if (idx === 0 || idx === 15) continue;
      switch (idx) {
        case 1: case 14: push(left(x, y), bottom(x, y)); break;
        case 2: case 13: push(bottom(x, y), right(x, y)); break;
        case 3: case 12: push(left(x, y), right(x, y)); break;
        case 4: case 11: push(top(x, y), right(x, y)); break;
        case 6: case 9: push(top(x, y), bottom(x, y)); break;
        case 7: case 8: push(left(x, y), top(x, y)); break;
        case 5:
          if ((alpha(x,y)+alpha(x+1,y)+alpha(x+1,y+1)+alpha(x,y+1))/4 > 127) {
            push(top(x,y),left(x,y)); push(bottom(x,y),right(x,y));
          } else {
            push(top(x,y),right(x,y)); push(left(x,y),bottom(x,y));
          }
          break;
        case 10:
          if ((alpha(x,y)+alpha(x+1,y)+alpha(x+1,y+1)+alpha(x,y+1))/4 > 127) {
            push(top(x,y),right(x,y)); push(left(x,y),bottom(x,y));
          } else {
            push(top(x,y),left(x,y)); push(bottom(x,y),right(x,y));
          }
          break;
      }
    }
  }
  if (!segs.length) return null;

  // 线段接环
  const key = (p) => Math.round(p[0] * 2) + ',' + Math.round(p[1] * 2);
  const adj = new Map();
  segs.forEach((s, i) => {
    for (let e = 0; e < 2; e++) {
      const kk = key(s[e]);
      let arr = adj.get(kk); if (!arr) adj.set(kk, arr = []);
      arr.push({ i, e });
    }
  });
  const used = new Uint8Array(segs.length);
  const rings = [];
  for (let i = 0; i < segs.length; i++) {
    if (used[i]) continue;
    used[i] = 1;
    const pts = [segs[i][0], segs[i][1]];
    const startKey = key(pts[0]);
    const walk = (dir) => {
      for (let guard = 0; guard <= segs.length; guard++) {
        const endPt = dir > 0 ? pts[pts.length - 1] : pts[0];
        const cand = (adj.get(key(endPt)) || []).find((o) => !used[o.i]);
        if (!cand) return;
        used[cand.i] = 1;
        const nxt = segs[cand.i][1 - cand.e];
        if (dir > 0) { pts.push(nxt); if (key(nxt) === startKey) return; }
        else pts.unshift(nxt);
      }
    };
    walk(1); walk(-1);
    if (pts.length >= 6) rings.push(pts);
  }
  if (!rings.length) return null;

  const inv = 1 / k;
  const out = [];
  for (const pts of rings) {
    const step = Math.max(1, Math.floor(pts.length / 240));
    const poly = [];
    for (let i = 0; i < pts.length; i += step) {
      poly.push([+((pts[i][0] - 1) * inv).toFixed(1), +((pts[i][1] - 1) * inv).toFixed(1)]);
    }
    if (poly.length >= 3) out.push(poly);
  }
  return out.length ? out : null;
}

/* 生成按钮解锁状态：集中计算，避免三个按钮不同步 */
function genUnlocked() {
  const n = pageFilledRegions().length;   // 按页取本页专属选区，两页解锁互不干扰
  return {
    on: n > 0 && stepsUnlocked() && (!!S.imageId || !!S.lastDataUrl),
    n,
  };
}
/* 具体卡在哪一步：锁定弹窗、状态行、点击提示共用同一份诊断，避免各处说法不一致 */
function genBlockReason() {
  if (!S.img) return isPatternWork() ? '请先上传鞋子款式图片' : '请先上传鞋图';
  if (!(S.imageId || S.lastDataUrl)) return '图片数据未就绪，请重新上传或稍候';
  const { n } = genUnlocked();
  if (n === 0) {
    if (isRecolorWork()) return '请先用结构分割选区并给每个选区选好颜色/渐变';
    if (isMaterialWork()) return '请先用结构分割选区并给每个选区填入材质';
    if (isPatternWork()) return '请先用结构分割选区并给每个选区填入图案';
    return '请先用结构分割选区并填入面料';
  }
  if (!Z.finalized && !usingDemoData()) {
    return `结构分割还没点「完成」（已填 ${n} 个选区），请回分割面板点「完成」`;
  }
  if (!stepsUnlocked()) {
    const missing = Z.regions.filter((r) => {
      if (isRecolorWork()) return !r.grad;
      if (isPatternWork()) return !(r.mat && r.mat.__pat);
      return !(r.mat && !r.mat.__pat);
    }).length;
    const verb = isRecolorWork() ? '选色' : (isMaterialWork() ? '填材质' : (isPatternWork() ? '填图案' : '填面料'));
    return `还有 ${missing} 个选区没${verb}，请填满后再生成`;
  }
  return '请检查上传图片与面料填充状态';
}

function syncGenButtons() {
  const { on, n } = genUnlocked();
  // 所有生成相关按钮统一用 is-locked：视觉变灰但仍可点，点击弹明确原因。
  // 绝不用原生 disabled —— 它会吞掉 click，用户表现就是「点了完全没反应」。
  const setLock = (sel, readyTitle) => {
    const b = $(sel); if (!b) return;
    b.classList.toggle('is-locked', !on);
    b.setAttribute('aria-disabled', on ? 'false' : 'true');
    b.title = on ? readyTitle : genBlockReason();
  };
  setLock('#toolGen', '生成成片（AI 重绘）');
  setLock('#footGen', '生成成片（AI 重绘）');
  setLock('#footGenR', isRecolorWork() ? '按各选区颜色生成成片（AI 重绘）' : '生成成片（AI 重绘）');
  setLock('#btnEffectPreviewR', '生成色系替换大致效果图（本地快速合成，非 AI 成片）');
  setLock('#footGenP', isPatternWork() ? '按各选区图案生成成片（AI 重绘）' : '生成成片（AI 重绘）');
  setLock('#btnEffectPreviewP', '生成图案替换大致效果图（本地快速合成，非 AI 成片）');
  setLock('#footGenM', isMaterialWork() ? '按各选区材质生成成片（AI 重绘）' : '生成成片（AI 重绘）');
  const tz = $('#toolZone');
  if (tz) tz.disabled = !S.img;
  syncFillProgress();
}
/* 给非 requestGenerate 的按钮加同一道锁：未解锁时弹原因，不silent no-op */
function guardUnlocked(fn) {
  return function (...args) {
    if (!genUnlocked().on) {
      const why = genBlockReason();
      hud('无法执行：' + why);
      genLockedDialog(why);
      return false;
    }
    return fn.apply(this, args);
  };
}
/* 未解锁时的持久引导弹窗：明确告诉用户下一步做什么，不再是一闪而过的 toast */
function genLockedDialog(why) {
  clearFail();
  const el = document.createElement('div');
  el.id = 'fail';
  el.style.cssText = 'position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);'
    + 'background:#1c1f18;border:1px solid #cbff2e;border-radius:12px;color:#e9f7c8;'
    + 'padding:20px 22px;font-size:13px;max-width:min(430px,86%);z-index:46;line-height:1.7;'
    + 'box-shadow:0 20px 70px #000c';
  const step = !S.img
    ? '① 先在左侧「鞋图」窗口上传一张鞋图'
    : (!(S.imageId || S.lastDataUrl))
      ? '图片数据还没就绪，请重新上传鞋图'
      : (genUnlocked().n === 0)
        ? '② 点「结构分割」→ 画选区 → 点「完成」→ 给选区填面料'
        : (!stepsUnlocked() && !usingDemoData() && Z.regions.length && !Z.finalized)
          ? '③ 选区已画好但还没锁定，请点结构分割的「完成」'
          : '还有选区没填面料，请先把所有选区填满';
  el.innerHTML = `<b style="color:var(--acc);font-size:14px">还不能生成</b>`
    + `<div style="margin-top:8px;color:#cdd0c4">${why}</div>`
    + `<div style="margin-top:10px;padding:10px 12px;background:#242a1c;border-radius:8px;color:#eaffc4">${step}</div>`
    + `<div style="margin-top:14px;display:flex;gap:8px;justify-content:flex-end">`
    + `<button id="btnGenLockedClose" class="btn sm">知道了</button></div>`;
  document.querySelector('.wrap').appendChild(el);
  document.getElementById('btnGenLockedClose').onclick = clearFail;
}

/* 统一的生成入口：三个按钮都走这里，未解锁时给出明确原因（而不是静默无反应） */
function requestGenerate() {
  const { on } = genUnlocked();
  if (!on) {
    const why = genBlockReason();
    hud('无法生成：' + why);
    genLockedDialog(why);
    return false;
  }
  doGenerate();
  return true;
}

/* 后续步骤（图案调整 / 生成）解锁条件：
 * 结构已点「完成」，且所有虚线选区都填了面料；demo 走 S.masks 的老数据直接放行 */
function stepsUnlocked() {
  // #16：以单一工作集为准，不再各判两套。demo 老数据直接放行，生产选区要求全填满。
  if (Z.on) return false;                       // 结构分割未点「完成」
  if (usingDemoData()) return true;             // ?demo=1 老数据
  if (Z.regions.length) {
    return Z.finalized && Z.regions.every((r) => {
      if (isRecolorWork()) return !!r.grad;
      if (isPatternWork()) return !!(r.mat && r.mat.__pat);
      return !!(r.mat && !r.mat.__pat);
    });
  }
  return false;
}

async function downloadDataURL(dataUrl, filename) {
  try {
    const blob = await (await fetch(dataUrl)).blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.rel = 'noopener';
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 8000);
  } catch (e) {
    // 兜底：直接给 dataURL
    const a = document.createElement('a');
    a.href = dataUrl; a.download = filename; a.click();
  }
}

function stamp() {
  const d = new Date();
  const p = (n) => String(n).padStart(2, '0');
  return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}_${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`;
}

function downloadText(text, filename) {
  const blob = new Blob([text], { type: 'text/plain;charset=utf-8' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 3000);
}

function showResult(src, title, info) {
  S.lastResult = src;
  S.cmpAfter = null;
  $('#cmp').classList.add('hide');
  $('#btnBase').classList.add('hide');
  $('#resultImg').classList.remove('hide');
  $('#resultImg').src = src;
  $('#resultTitle').textContent = title || '生成结果';
  $('#resultInfo').textContent = info || '';
  $('#result').classList.remove('hide');
}

/* 可拖拽左右对比：左=成片，右=对比对象（原图 / 贴图） */
function showCompare(afterSrc, bases, title, info) {
  S.lastResult = afterSrc;
  S.cmpAfter = afterSrc;
  S.cmpBases = bases;
  S.cmpIdx = 0;
  $('#resultImg').classList.add('hide');
  $('#cmp').classList.remove('hide');
  $('#btnBase').classList.remove('hide');
  $('#cmpAfter').src = afterSrc;
  applyCmpBase(0);
  setCmp(50);
  $('#resultTitle').textContent = title || '成片';
  $('#resultInfo').textContent = info || '';
  $('#result').classList.remove('hide');
}

function applyCmpBase(i) {
  S.cmpIdx = i % (S.cmpBases || []).length;
  const b = S.cmpBases[S.cmpIdx];
  if (!b) return;
  $('#cmpBefore').src = b.src;
  $('#cmpTagR').textContent = b.label;
  $('#btnBase').textContent = '对比：' + b.label;
}

function setCmp(pct) {
  S.cmpPos = Math.max(0, Math.min(100, pct));
  const top = $('#cmpAfter'), line = $('#cmpLine');
  if (top) top.style.clipPath = `inset(0 ${100 - S.cmpPos}% 0 0)`;
  if (line) line.style.left = S.cmpPos + '%';
}

async function doRender() {
  // 严格分区：面料渲染只服务面料填充页。色系页的本地预览走 /api/color_preview
  // （物理换色），两条链路的组数据语义不同，绝不能互相顶替。
  if (isRecolorWork()) { hud('色系页没有面料渲染，请点「效果图预览」'); return; }
  const groups = buildGroups();
  if (!groups.length) { hud('先给区域填上面料'); return; }
  busy(true, '本地渲染中…');
  hud(`生成本地成片…（${groups.length} 组材质）`);
  try {
    const d = await postJSONWithBaseRetry('/api/render', {
      module: pageModule(),
      image_id: S.imageId,
      base: S.imageId ? null : S.lastDataUrl,
      groups,
      quality: getQuality(),
      pbr_local: pbrLocalEnabled(),
    });
    if (!d.ok) throw new Error(d.msg || '渲染失败');
    showCompare(d.image, [{ label: '原图', src: originalDataURL() }],
      '贴图预览（送生成的图2）',
      `${d.width}×${d.height} · ${groups.length} 组材质 · ${d.ms}ms · 这不是成片，拖动对比范围`);
    hud(`贴图预览完成 · ${d.ms}ms（点"生成成片"出结果）`);
  } catch (e) {
    hud('渲染失败：' + e.message);
    document.title = 'RENDER FAIL ' + e.message;
  } finally {
    busy(false);
  }
}

async function fetchExport() {
  if (isRecolorWork()) throw new Error('色系页不走面料导出（面料/图2 那套），请用效果图预览或生成图片');
  const groups = buildGroups();
  if (!groups.length) throw new Error('还没有填充面料');
  const d = await postJSONWithBaseRetry('/api/export', {
    module: pageModule(),
    image_id: S.imageId,
    base: S.imageId ? null : S.lastDataUrl,
    groups,
    quality: getQuality(),
    pbr_local: pbrLocalEnabled(),
  });
  if (!d.ok) throw new Error(d.msg || '导出失败');
  return d;
}

async function doExportGen() {
  try {
    const d = await fetchExport();
    downloadDataURL(d.fig1_original, 'fig1_original.png');
    downloadDataURL(d.fig2_composite, 'fig2_composite.png');
    downloadDataURL(d.silhouette, 'silhouette.png');
    downloadText(d.prompt, 'prompt.txt');
    showResult(d.fig2_composite, '导出完成 · 图2（贴图）',
      `图1 原图 + 图2 贴图 + 白剪影 + 提示词（区域：${d.regions}）`);
    hud(`已导出三件套：图1 原图 / 图2 贴图 / 白剪影 / 提示词（${d.regions}）`);
  } catch (e) {
    hud('导出失败：' + e.message);
    document.title = 'EXPORT FAIL ' + e.message;
  }
}


/* ---------- 生图过程动画（参考蝶讯 D.SD：光环 / 扫光 / 轮播提示） ---------- */
const GA_MSGS = [
  '⓪ 正在识别选区所属的鞋子结构…',
  '⓪ 剔除框内混入的中底/其他部位…',
  '⓪ 补全同结构漏选的贴边小块…',
  '① 正在识别贴图里已放好的面料…',
  '① 只在目标结构上精修，光影保持原样…',
  '① 消除平铺接缝与贴纸感，不越界…',
  '② 结构面已锁定，正在整体升清到 2K/4K…',
  '② 提升清晰度，内容一律不变…',
  '即将完成，请勿关闭页面…',
];
/* 两个板块各存一份生图状态：谁在生成、进行到哪一步、从何时开始。
 * 中间画布只有一块，所以只画「当前页」自己的状态；
 * 另一页在生成时切过来看不到任何加载动画，也看不到对面页的进度。 */
const GEN = {
  original: { running: false, stage: null, quality: '2k', t0: 0, msgIdx: 0 },
  recolor:  { running: false, stage: null, quality: '2k', t0: 0, msgIdx: 0 },
  pattern:  { running: false, stage: null, quality: '2k', t0: 0, msgIdx: 0 },
  material: { running: false, stage: null, quality: '2k', t0: 0, msgIdx: 0 },
};
let gaTick = null;

function genState(page) {
  if (page === 'recolor') return GEN.recolor;
  if (page === 'pattern') return GEN.pattern;
  if (page === 'material') return GEN.material;
  return GEN.original;
}

function gaSetMsg(t) {
  const m = $('#gaMsg');
  if (!m || m.textContent === t) return;   // 文案没变就不重启闪烁
  m.textContent = t;
  m.classList.remove('flash');
  void m.offsetWidth;               // 重启闪烁动画
  m.classList.add('flash');
}

function gaClock(t0) {
  const s = Math.max(0, Math.floor((Date.now() - t0) / 1000));
  return `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
}

/* 把当前页的生图状态画到中间画布；当前页没在生成 → 一律隐藏 */
function paintGenAnim() {
  const el = $('#genAnim');
  if (!el) return;
  const st = genState(ACTIVE_PAGE);
  const anyRunning = GEN.original.running || GEN.recolor.running || GEN.pattern.running || GEN.material.running;

  if (!st.running) {
    el.classList.add('hide');
  } else {
    el.classList.remove('hide');
    const title = $('#gaTitle');
    const qEl = $('#gaQuality');
    const tEl = $('#gaTime');
    if (st.stage === 'check') {
      if (title) title.textContent = '正在检查生图接口';
      gaSetMsg('正在连接内网生图服务…');
    } else {
      if (title) title.textContent = 'AI 正在生成成片';
      gaSetMsg(GA_MSGS[st.msgIdx % GA_MSGS.length]);
    }
    if (qEl) qEl.textContent = (st.quality || '2k').toUpperCase();
    if (tEl) tEl.textContent = gaClock(st.t0);
  }

  if (anyRunning && !gaTick) gaTick = setInterval(gaTickFn, 1000);
  if (!anyRunning && gaTick) { clearInterval(gaTick); gaTick = null; }
}

function gaTickFn() {
  const st = genState(ACTIVE_PAGE);
  if (st.running && st.stage === 'gen') {
    st.msgIdx = Math.floor((Date.now() - st.t0) / 2600) % GA_MSGS.length;
  }
  paintGenAnim();
}

/* stage: 'check' = 探活阶段（固定文案）；'gen' = 正式生成（轮播 + 计时）
 * page：本次生成归属的板块，动画与结果都只作用于这一页 */
function genAnimStart(page, stage, quality) {
  const st = genState(page);
  st.running = true;
  st.stage = stage;
  st.quality = quality || '2k';
  st.t0 = Date.now();
  st.msgIdx = 0;
  paintGenAnim();
}

function genAnimStop(page) {
  const st = genState(page);
  st.running = false;
  st.stage = null;
  paintGenAnim();
}

/* 生成完成时用户已经切到另一页：结果只写回发起页的快照，不覆盖当前页画面 */
function stashResultToPage(page, afterSrc, bases, title, info) {
  if (page !== 'original' && page !== 'recolor' && page !== 'pattern' && page !== 'material') return;
  const snap = pageSnapshots[page] || {};
  snap.lastResult = afterSrc;
  snap.cmpAfter = afterSrc;
  snap.cmpBases = (bases || []).map((b) => ({ src: b.src, label: b.label }));
  snap.cmpIdx = 0;
  snap.cmpPos = 50;
  snap.resultTitle = title || '成片';
  snap.resultInfo = info || '';
  snap.resultVisible = true;
  snap.cmpVisible = !!(bases && bases.length);
  pageSnapshots[page] = snap;
}

/* 真正生成：把这套图送进生图模型，由模型重绘出成片 */
async function doGenerate() {
  /* ===== 板块归属必须在任何 await 之前一次性锁定 =====
     2026-12-08 串台根因：原来 patternMode 在开头算，module/material_mode 却在发请求时
     实时读 ACTIVE_PAGE。中间隔着 waitPendingTiles / 探活 fetch 的 await，用户一旦切页，
     同一个请求里 module=fabric 而 pattern_mode=true，material_mode 变 false →
     材质替换被后端当成图案/面料页，护栏、锚点、重打光全部绕过，表现就是"改一小块"。
     现在全部字段都由入口锁定的 owner 推导，中途切页不影响本次请求。 */
  const owner = ACTIVE_PAGE === 'recolor' ? 'recolor'
    : (ACTIVE_PAGE === 'material' ? 'material'
      : (ACTIVE_PAGE === 'pattern' ? 'pattern' : 'original'));
  const ownerName = owner === 'recolor' ? '色系替换'
    : (owner === 'material' ? '材质替换'
      : (owner === 'pattern' ? '图案替换' : '面料填充'));
  const colorMode = owner === 'recolor';                   // 色系替换：走颜色专用方案
  const patternMode = (owner === 'pattern' || owner === 'material'); // 图案/材质共平铺组
  const isMatPage = owner === 'material';                  // 材质替换页专用通道
  // 后端 module 标记：与 pageModule() 同口径，但用锁定的 owner，不受中途切页影响
  const moduleTag = owner === 'recolor' ? 'color'
    : (patternMode ? 'pattern' : 'fabric');
  // 生成期间禁止切页：挡住 waitPendingTiles/探活 await 期间的切页，
  // 避免 groups/origUrl 读到另一页的画布。不用 S.busy 是为了不盖全屏遮罩。
  S.genRunning = true;
  /* 外层 try/finally 覆盖本函数所有 early return（读取面料失败 / 没有可生成区域等）。
     2026-12-08：原来只有后半段的生成请求被 finally 包住，前面两个 early return
     直接 return 时没走到 S.genRunning=false，导致 genRunning 永久卡 true，
     switchPage 的守卫（"正在生成成片，请等本次完成后再切换板块"）从此永远拒绝切页。
     现在无论从哪条路径退出，都会在这里解锁。 */
  try {
  try { await waitPendingTiles(); } catch (_) {}   // 等临时面料无缝图就绪，再取小样/锚点
  /* 原图必须现在取：等接口返回时画布可能已经切到另一页了 */
  const origUrl = (() => { try { return originalDataURL(); } catch (_) { return null; } })();
  let groups = [];
  try { groups = colorMode ? buildColorGroups() : buildGroups(); }
  catch (err) {
    segFail('读取面料失败', String(err && err.message || err), {
      title: '无法生成', detailLabel: '错误',
      retryLabel: '重试生成', onRetry: doGenerate,
    });
    hud('读取面料失败：' + (err && err.message || err));
    return;
  }
  if (!groups.length) {
    segFail('没有可生成的区域', (colorMode ? '选区已选色' : '选区已填面料')
      + '，但没能读出有效的重绘轮廓。请重新点选区'
      + (colorMode ? '选一次颜色' : '填一次面料') + '，或确认结构分割已点「完成」。', {
      title: '无法生成', detailLabel: '说明',
      retryLabel: '重试生成', onRetry: doGenerate,
    });
    hud('没有可生成的区域：轮廓提取为空');
    return;
  }
  const q = getQuality();

  // 生成前快速探活（≤5s）：只提示、不拦截。
  // 本地 PBR 贴面完全不依赖内网，离线时也能出图；是否可生成由后端按材质决定。
  hud('正在检查生图接口…');
  genAnimStart(owner, 'check', q);
  let health = null;
  try {
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), 5000);
    try { health = await (await fetch('/api/gen/health', { signal: ctl.signal })).json(); }
    finally { clearTimeout(timer); }
  } catch (_) { /* 探活失败也继续，后端会给出明确错误 */ }
  if (!health || health.ok === false) {
    hud(health && health.local_pbr_ok
      ? '生图接口不可达，但本地 PBR 可用，继续生成…'
      : '生图接口不可达：若当前面料命中本地 PBR 仍可生成，否则后端会返回明确错误');
  }

  // 切到正式生成阶段：轮播文案 + 计时
  genAnimStart(owner, 'gen', q);
  hud('正在调用生图接口…');
  const t0 = Date.now();
  try {
    const d = await postJSONWithBaseRetry('/api/generate', {
      module: moduleTag,              // 入口锁定的板块，中途切页不变
      image_id: S.imageId,
      base: S.imageId ? null : S.lastDataUrl,
      groups,
      quality: q,
      pbr_local: pbrLocalEnabled(),
      weight_direct: true,
      // 2026-12-07 v2：去掉区域回贴（连带收口冻结、绒毛外溢一并跳过）。
      // GEN_V2=false 时恢复成 true，回到「选区外强制还原原图」的旧行为。
      // 2026-12-08 材质替换例外：恒开回贴 + 按用户画的线严格冻结。
      // 关掉回贴 = 把整只鞋交给模型重画，轮廓/比例/背景都可能被改，
      // 表现就是「选区形变」；材质换的是表面，几何必须逐像素锁死。
      texture_lock: isMatPage ? true : !GEN_V2,
      strict_region: isMatPage ? true : undefined,
      // 质检整段去掉：不再统计未铺面积重发，也不再用成片保险丝整组回退 AI。
      retry_on_uncovered: !GEN_V2,
      quality_guard: !GEN_V2,
      // 面料小样改为「已合入 PBR 凹凸」的一张图；AO / 高度图不再单独送
      // （模型会把黑白凹凸图当图案照抄，把荔枝纹画成规则网格）。
      fabric_pbr_swatch: GEN_V2,
      // 小样按材质自动裁切放大（荔枝/网眼颗粒太密时模型看不清，只会把底材染色）
      fabric_swatch_zoom: GEN_V2,
      send_ao_relief: !GEN_V2,
      // v2 的 PBR 已经在送图阶段合进小样，出片后不再本地重铺纹理（否则等于铺两遍）；
      // 织纹保真同样不参与。
      // v2 的 PBR 已经在送图阶段合进小样；出片后默认不再本地重铺纹理。
      // 「纹理落地」开关勾上才铺第二遍（尺度按 pack.json 的 default_tile 自校准，
      // 强度走安全档 0.55），用于模型把颗粒画成网格/平滑色块时的补救。
      pbr_texture: GEN_V2 ? (pbrLandingEnabled() ? true : false) : undefined,
      fabric_pbr_safe_gain: pbrLandingEnabled() ? 0.55 : undefined,
      fabric_pbr_autoscale: pbrLandingEnabled() ? true : undefined,
      fabric_pbr_normal: pbrLandingEnabled() ? true : undefined,
      texture_fidelity: GEN_V2 ? false : undefined,
      intent_prompt: !colorMode && !patternMode && intentPromptEnabled(),  // 新写法：仅面料页，默认开；取消勾选回退
      // 后处理开关：只在面料页生效。显式 true/false 覆盖服务端分类策略的
      // skip_postprocess，避免「不传」时行为随策略文件漂移。
      intent_postprocess: (!colorMode && !patternMode) ? postProcessEnabled() : undefined,
      color_mode: colorMode,        // 色系替换：走颜色专用提示词，不是面料材质方案
      pattern_mode: patternMode,    // 图案替换：保留原材质，只替换印花/图案
      // 材质替换页专用：告知后端这是「换材质」而非「换印花」，纯文字材质条目
      // 据此只发 原图 + 选区 mask + 文字（不送参考小样），避免照抄参照件外形
      material_mode: isMatPage,       // 入口锁定，切页不串台
      // 图案页的目标锚点由服务端确定性渲染（server.py:_pattern_anchor_image）：
      // 前端 canvas 的 ox/oy 是绝对像素、旋转绕左上角，与引擎语义不同，直传会错位；
      // 且这张 2048² PNG 会让请求体多 8.2MB。其余板块仍传前端预览当视觉锚点。
      preview: patternMode ? null : filledPreviewDataURL(),
    }, 540000);   // 9 分钟上限，略大于后端 8 分钟总预算
    if (!d.ok) throw new Error(d.msg || '生成失败');
    genAnimStop(owner);
    const g = d.gen || {};
    const wd = d.pipeline === 'weight_direct';
    const two = d.pipeline === 'two_stage';
    const pbr = d.pipeline === 'pbr_local';
    // 「原图」必须是上传的鞋原图：cv 已经被填色层和彩色选区虚线污染了。
    const cmp = [{ label: '原图', src: originalDataURL() }];
    const tl = d.texture_lock || {};
    if (wd && tl.enabled && d.image_raw && d.image_raw !== d.image) {
      cmp.push({ label: 'AI 原图（锁定前）', src: d.image_raw });
    }
    if (two && d.image_stage1) cmp.push({ label: '选区精修', src: d.image_stage1 });
    // PBR 路径成片就是贴图本身，不再塞一个内容重复的对比项
    if (d.composite && d.composite !== d.image) cmp.push({ label: '贴图', src: d.composite });
    const ex = d.expand || {};
    const exNote = ex.enabled
      ? ` · 结构精炼：剔除 ${ex.clipped || 0} 处框内杂结构(${ex.clipped_px || 0}px)、补全 ${ex.gaps || 0} 处漏选（${(ex.kinds || []).join('/')}）`
      : '';
    const ringNote = ex.radius_px
      ? ` · 选区外扩 ${ex.radius_px}px 缓冲圈（含相邻组互斥归属）`
      : '';
    const pbrNote = pbr && d.pbr
      ? ` · 材质包：${(d.pbr.groups || []).map((x) => x.pack).join('/')} · 平铺 ${(d.pbr.groups || []).map((x) => x.tile).join('/')}px · 区域外改动 ${d.pbr.outside_changed_px || 0}px`
      : '';
    const tlNote = tl.enabled
      ? ((tl.hf_mix || 0) > 0
          ? ` · 纹理锁定：高频回注×${tl.hf_mix}（${tl.ref_pipeline || '本地贴图'}）锁毛长/织纹，区域外回贴 ${tl.outside_changed_px ?? 0}px`
          : ` · 区域贴回：选区内保留 AI 原样，区域外回贴 ${tl.outside_changed_px ?? 0}px`)
      : (tl.error ? ' · 纹理锁定失败（已保留 AI 原图）' : ' · 未锁定，AI 自由发挥');
    // 织纹保真：按组把真实面料的高频织纹回注到 AI 光影上，修复"质感没按图片体现"
    const tf = tl.texture_fidelity || {};
    const tfAO = (tf.groups || []).filter(g => g.ao_struct).length;
    const tfNote = tf.enabled
      ? ` · 织纹保真：${tf.groups.length} 组真实织纹已还原（×${tf.mix}${tfAO ? `，其中 ${tfAO} 组按 AO 还原经纬上下层压叠` : ''}）`
      : '';
    const sr = tl.structure_relation || {};
    const srNote = sr.enabled
      ? ` · 结构融合：${sr.groups} 组交界压边/接触阴影（让面料嵌进鞋面结构）`
      : '';
    // 锐度对齐：选区外是真实照片、选区内是模型出图，量缺口只补软的部分
    const ac = tl.acutance || {};
    const acNote = ac.enabled
      ? ` · 锐度对齐：${ac.groups} 组已补齐到照片锐度（+${Math.round((ac.amount || 0) * 100)}%）`
      : '';
    const lockNote = tl.enabled && tl.strict
      ? ' · 严格按选区：选区外逐像素保留原图'
      : (tl.ring && tl.ring.enabled
        ? ` · 边界延伸：选区外 ${tl.ring.ring_px}px 缓冲圈按距离渐隐（贴选区 100% → 圈外沿 0%）`
        : '');
    // 色系校准：AI 把材质画平了，就用原图光影把它拉回来（颜色仍以色卡为准）
    const cr = tl.color_render || {};
    const crNote = cr.enabled
      ? ` · 色系校准：${(cr.groups || []).filter((x) => (x.w_color >= 0.1 || x.w_detail >= 0.1))
          .map((x) => `${(x.name || '').replace('·色系', '')}·${x.class_cn}(ΔE${x.dE}`
            + `${x.w_color >= 0.1 ? ` 色度${Math.round(x.w_color * 100)}%` : ''}`
            + `${x.w_detail >= 0.1 ? ` 补细节${Math.round(x.w_detail * 100)}%` : ''})`).join('/')
        || '各组 AI 渲染合格，未改动'}`
      : '';
    // 选区对位补齐：选区没画到面板边界，送模型前先补到真实边界（只补不裁）
    const mrf = tl.mask_refine || {};
    const mrNote = mrf.enabled
      ? ` · 选区补齐：${mrf.gaps} 处没画到边界的漏选已补 ${mrf.gap_px}px（半径 ${mrf.radius || '—'}px，只补不裁）`
        + (mrf.skipped_edited ? ` · 手改过的 ${mrf.skipped_edited} 组保持原样` : '')
      : '';
    // 区域补全：模型只染了它认得出的那几块，剩下的用同一支色卡按原图光影补上
    const cf = tl.color_fill || {};
    const cfNote = cf.enabled
      ? ` · 区域补全：${(cf.groups || []).map((x) =>
          `${(x.name || '').replace('·色系', '')} 补 ${Math.round(x.ratio * 100)}%`).join('/')}`
      : '';
    // 预埋提示词：材质库带了专用指令，后端用它替代默认文案
    const presetNote = d.text_only
      ? ' · 纯文字材质：只发 原图 + 选区边界 + 文字指令（不送参考小样，避免照抄外形）'
      : (d.preset_prompt
        ? ' · 预埋提示词：按该材质专用指令执行（默认文案已跳过）'
        : '');
    const info = wd
      ? `${g.model || ''} · ${g.size ? g.size.join('×') : ''} · ${(d.ms / 1000).toFixed(1)}s · 区域：${d.regions} · ${d.color_mode ? '色系重绘：色卡定颜色，原图光照定明暗，按各组原材质的色感（皮革/织物/毛皮/橡胶）分别渲染镜面与染料积色（非平涂覆盖）' : (d.pattern_mode ? (isMatPage ? '材质替换：原鞋图案/轮廓保持不变，只把选区内的材质换成目标材质，按缩放/旋转/明暗贴合曲面（非换印花）' : '图案替换：原鞋材质/光影保持不变，只把选区内的印花换成目标图案，按缩放/旋转/明暗平铺（非换材质）') : '权重直传：原图 + 原始面料 + 选区 + 数值直接给模型')}${presetNote}${ringNote}${tlNote}${mrNote}${cfNote}${crNote}${tfNote}${srNote}${acNote}${lockNote} · 拖动滑块对比`
      : pbr
        ? `${g.model || ''} · ${g.size ? g.size.join('×') : ''} · ${(d.ms / 1000).toFixed(1)}s · 区域：${d.regions}${pbrNote}${exNote} · 无 AI、确定性可复现 · 拖动滑块对比`
        : two
          ? `${g.model || ''} · ${g.size ? g.size.join('×') : ''} · 共 ${(d.ms / 1000).toFixed(1)}s（选区精修 ${g.stage1_s || '?'}s + 整体升清 ${g.stage2_s || '?'}s）${exNote} · 光影保持贴图、目标结构锁定 · 拖动滑块对比`
          : `${g.model || ''} · ${g.size ? g.size.join('×') : ''} · ${(d.ms / 1000).toFixed(1)}s · 区域：${d.regions}${exNote} · 拖动中间的滑块对比`;
    showCompare(d.image, cmp,
      patternMode ? (isMatPage ? '成片 · 材质替换（AI 重绘）' : '成片 · 图案替换（AI 重绘）')
        : (wd ? (tl.enabled ? '成片 · 权重直传 + 纹理锁定' : '成片 · 权重直传（AI 自由）') : pbr ? '成片 · 本地 PBR 合成（无 AI）' : two ? '成片 · 结构精炼 + 精修 + 升清' : '成片 · AI 重绘完成'),
      info);
    pushWork(d.image, wd ? `直传成片 ${stamp()}` : pbr ? `PBR 成片 ${stamp()}` : `AI 成片 ${stamp()}`, `${g.model || (pbr ? 'PBR' : 'AI')} · ${g.size ? g.size.join('×') : ''}`);
    // 2026-12-09「选区必须强制生成」：串行时若有选区两次都没生成成功，
    // 后端会回传 missing_groups。必须让用户明确看到，而不是静默给一张缺块的成片。
    const _missing = Array.isArray(d.missing_groups) ? d.missing_groups : [];
    hud(`生成完成 · ${(d.ms / 1000).toFixed(1)}s · ${wd ? '权重直传' : pbr ? '本地PBR' : two ? '两阶段' : '单阶段'}${ex.enabled ? ' · 已精炼结构' : ''}`
      + (_missing.length ? ` · ⚠️ ${_missing.join('、')} 未生成，请重试该选区` : ''));
  } catch (e) {
    genAnimStop(owner);
    hud('生成失败：' + e.message);
    document.title = 'GEN FAIL ' + e.message;
    segFail('生图失败', e.message, {
      title: '生成失败', detailLabel: '接口返回',
      retryLabel: '重试生成', onRetry: doGenerate,
    });
  } finally {
    genAnimStop(owner);
    busy(false);
  }
  } finally {
    S.genRunning = false;              // 所有退出路径（含 early return）都解锁，切页守卫不再卡死
  }
}

async function doGenHealth() {
  hud('诊断生图接口…');
  try {
    const d = await (await fetch('/api/gen/health')).json();
    const ports = (d.ports || []).map((p) => `:${p.port}${p.ok ? '✓' : '✗'}`).join(' ');
    hud(d.ok
      ? `生图接口正常 · ${d.provider === 'narwhal' ? '内网 NARWHAL' : (d.model || '')} @ ${d.upstream} ${ports}`
      : `生图接口不可用：${d.error}`);
  } catch (e) { hud('诊断失败：' + e.message); }
}

async function doComfyDiag() {
  hud('探测 ComfyUI…');
  try {
    const d = await (await fetch('/api/comfy/health')).json();
    if (d.ok) {
      const dev = (d.stats && d.stats.devices && d.stats.devices[0]) || {};
      hud(`ComfyUI 在线 · ${dev.name || ''} ${dev.vram_total ? Math.round(dev.vram_total / 1073741824) + 'GB' : ''}`);
    } else {
      hud('ComfyUI 未运行：' + d.error);
      console.warn(d.hint);
    }
  } catch (e) {
    hud('探测失败：' + e.message);
  }
}

const _comfyBtn = $('#btnComfy');
if (_comfyBtn) _comfyBtn.onclick = doComfyDiag;
$('#brightRange').addEventListener('input', (e) => {
  $('#brightVal').textContent = Math.round(parseFloat(e.target.value)) + '%';
});
$('#btnCloseResult').onclick = () => $('#result').classList.add('hide');
$('#result').addEventListener('click', (e) => {
  if (e.target.id === 'result') $('#result').classList.add('hide');
});
$('#btnSaveResult').onclick = async () => {
  const src = ($('#cmp').classList.contains('hide') ? $('#resultImg').src : S.lastResult);
  if (!src) return;
  const name = `shoe_${S.cmpAfter ? 'final' : 'preview'}_${stamp()}.png`;
  await downloadDataURL(src, name);
  hud('已保存到本地：' + name);
};
$('#btnBase').onclick = () => {
  if (!(S.cmpBases || []).length) return;
  applyCmpBase((S.cmpIdx + 1) % S.cmpBases.length);
  setCmp(S.cmpPos ?? 50);
};


/* 对比滑块拖拽（鼠标 / 触屏通用） */
(function bindCompareDrag() {
  const box = $('#cmp');
  if (!box) return;
  let dragging = false;
  const move = (e) => {
    const r = box.getBoundingClientRect();
    const x = (e.touches ? e.touches[0].clientX : e.clientX) - r.left;
    setCmp((x / r.width) * 100);
  };
  box.addEventListener('pointerdown', (e) => {
    dragging = true;
    box.setPointerCapture?.(e.pointerId);
    move(e);
    e.preventDefault();
  });
  box.addEventListener('pointermove', (e) => { if (dragging) move(e); });
  box.addEventListener('pointerup', () => { dragging = false; });
  box.addEventListener('pointercancel', () => { dragging = false; });
  // 双指/滚轮微调
  box.addEventListener('wheel', (e) => {
    if (!S.cmpAfter) return;
    e.preventDefault();
    setCmp(S.cmpPos + (e.deltaY > 0 ? -3 : 3));
  }, { passive: false });
})();

/* ---------------- 启动：面料库从 fabrics/index.json 加载 ---------------- */
window.__libReady = (async () => {
  hud('加载面料库…');
  try {
    const idx = await (await fetch('fabrics/index.json', { cache: 'no-store' })).json();
    S.tileOf = S.tileOf || {};
    const tiles = idx.map((it) => {
      // 循环模式的预览必须用四方连续版，否则画布上是硬拼的接缝
      // （_seam/<name>.jpg 由用户提供，缺了后端才兜底补一张）
      if (!it.tile) return null;
      const t = new Image();
      t.src = 'fabrics/' + it.tile;
      return t;
    });
    const needTile = [];                       // 缺四方连续版的条目（后加进库的图）
    S.mats = idx.map((it, i) => {
      const im = new Image();
      im.src = 'fabrics/' + encodeURIComponent(it.file);
      if (tiles[i]) { im.__tile = tiles[i]; S.tileOf[im.src] = tiles[i]; }
      else if (it.file) needTile.push(it.file);
      // 面料自带的 PBR 材质包 id：选中它填充时随请求发给后端，保证"点哪块就出哪块"
      im.__pack = it.pack || '';
      im.__name = it.name || '';
      im.__cat = it.category || '';
      // 2026-12-09 15:37 用户定：面料库已打好 braid 标签，**库内不再按名字识别**。
      // 只有 index.json 明确 braid:true 的条目才走编织链路；没写/写 false 一律普通面料。
      // 需要识别的只有「多图模式用户上传的临时面料图」（见 loadRefFromSrc）。
      // 值存两处：im.__braid（随请求发给后端）、m.braid（标签筛选/角标用）。
      const br = it.braid === true;
      im.__braid = br;
      return { img: im, name: it.name, system: true, file: it.file || '',
               category: it.category || '', pack: it.pack || '', braid: br };
    });
    renderMatGrid();                       // 先把格子铺出来，缩略图逐张显形
    // 等全部就绪再算"加载完成"，否则用户手快会点到还没解码的面料
    await Promise.all(S.mats.map((m) => new Promise((res) => {
      if (m.img.complete && m.img.naturalWidth) return res();
      m.img.onload = res;
      m.img.onerror = res;
    })));
    await Promise.all(Object.values(S.tileOf).map((t) => new Promise((res) => {
      if (t.complete && t.naturalWidth) return res();
      t.onload = res;
      t.onerror = res;
    })));
    if (needTile.length) {
      // 别卡着首屏：后台补，补好会自己重画
      hud(`面料库 · ${S.mats.length} 块（补无缝 ${needTile.length}）`);
      fillMissingTiles(needTile);
    } else {
      hud(`面料库 · ${S.mats.length} 块`);
    }
  } catch (e) {
    console.warn('面料库加载失败', e);
    hud('面料库加载失败：' + e.message);
  }
})();
hud('待上传');

/* 自测：?real=1 走完整真实链路（载图 → 本地代理 → 内网接口 → 建 mask），不用缓存结果 */
if (new URLSearchParams(location.search).get('real')) {
  (async () => {
    try {
      await loadShoeFromSrc('demo.jpg');
      document.title = `REAL OK masks=${S.masks.length} ${S.W}x${S.H}`;
    } catch (e) {
      document.title = 'REAL FAIL ' + (e && e.message);
    }
  })();
}

/* demo：?demo=1 用本地已缓存的分割结果跑一遍（演示 / 自测用，不依赖内网接口） */
if (new URLSearchParams(location.search).get('demo')) {
  (async () => {
    const img = new Image();
    await new Promise((res) => { img.onload = res; img.src = 'demo.jpg'; });
    S.W = img.naturalWidth; S.H = img.naturalHeight; S.img = img;
    cv.width = S.W; cv.height = S.H;
    cv.classList.add('on');
    $('#empty').classList.add('hide');
    $('#shoeMeta').textContent = `${S.W}×${S.H}（demo 缓存结果）`;
      redraw();

    const dc = document.createElement('canvas');
    dc.width = S.W; dc.height = S.H;
    dc.getContext('2d').drawImage(img, 0, 0);
    S.lastDataUrl = dc.toDataURL('image/jpeg', 0.9);

    const d = await (await fetch('demo_seg.json')).json();
    buildMasks(d);

    await window.__libReady;
    const by = (n) => S.masks.find((m) => m.nameE === n);
    const mat = (i) => S.mats.length ? S.mats[i % S.mats.length] : null;
    const put = (n, i) => { const m = by(n), f = mat(i); if (m && f) fillMat(m, f.img); };
    put('leather', 0); put('midsole', 1); put('lace', 2); put('mesh', 2); put('lining', 3);
    S.lockId = by('leather') ? by('leather').id : null;
    S.showOutline = true; $('#chkOutline').checked = true;
    S.hoverId = by('trim') ? by('trim').id : null;
    redraw(); syncCur();
    hud('DEMO · 皮革←格纹 / 中底←斜格 / 鞋带·网布←斜纹 / 内衬←格纹');

    // 自测用（?demo=1&hover=mesh / &test=wheel / &test=drop）：走真实事件路径
    const qs = new URLSearchParams(location.search);
    // 取一个确定落在区域内部的点：从 bbox 中心向外螺旋搜索（细长/弧形区域的质心常在区域外）
    const insideAny = (m) => {
      const [x0, y0, x1, y1] = m.bbox;
      const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
      const R = Math.max(x1 - x0, y1 - y0) / 2 + 1;
      for (let r = 0; r < R; r += 2) {
        for (let a = 0; a < Math.PI * 2; a += Math.PI / 16) {
          const x = cx + Math.cos(a) * r, y = cy + Math.sin(a) * r;
          if (x < x0 || x > x1 || y < y0 || y > y1) continue;
          if (ctx.isPointInPath(m.path, x, y, 'evenodd')) return { x, y };
        }
      }
      return null;
    };
    const at = (m) => {
      const q = insideAny(m) || { x: (m.bbox[0] + m.bbox[2]) / 2, y: (m.bbox[1] + m.bbox[3]) / 2 };
      const r = cv.getBoundingClientRect();
      return {
        ix: q.x, iy: q.y,
        clientX: r.left + q.x * (r.width / S.W),
        clientY: r.top + q.y * (r.height / S.H),
      };
    };
    const hn = qs.get('hover');
    if (hn && by(hn)) cv.dispatchEvent(new MouseEvent('mousemove', { ...at(by(hn)), bubbles: true }));

    const t = qs.get('test');
    if (t === 'wheel') {
      const m = by('leather'), s0 = m.mat.scale, p = at(m);
      for (let i = 0; i < 4; i++) {
        cv.dispatchEvent(new WheelEvent('wheel', {
          ...p, buttons: 4, deltaY: -100, bubbles: true, cancelable: true,
        }));
      }
      document.title = `WHEEL ${s0.toFixed(3)} -> ${m.mat.scale.toFixed(3)}`;
      hud(`自测 wheel：缩放 ${(s0 * 100).toFixed(0)}% → ${(m.mat.scale * 100).toFixed(0)}%（中键滚轮 ×4）`);
    }
    if (t === 'drop') {
      const m = by('mesh'), p = at(m);
      const beforeImg = m.mat && m.mat.img;
      S.dragMat = S.mats[Math.min(2, S.mats.length - 1)];
      const dt = new DataTransfer();
      dt.setData('text/plain', 'x');
      cv.dispatchEvent(new DragEvent('dragover', { ...p, dataTransfer: dt, bubbles: true, cancelable: true }));
      cv.dispatchEvent(new DragEvent('drop', { ...p, dataTransfer: dt, bubbles: true, cancelable: true }));
      S.dragMat = null;
      const ok = m.mat && m.mat.img !== beforeImg;
      const hit = pick(p.ix, p.iy);
      document.title = `DROP ${ok ? 'FILLED' : 'NOCHANGE'} pick=${hit ? hit.nameE : 'none'} scale=${m.mat ? m.mat.scale.toFixed(3) : 'null'}`;
      hud(`自测 drop：网布 ${ok ? '已换成新面料' : '未变化'} · 命中 ${hit ? hit.nameC : '无'} · 缩放 ${m.mat ? (m.mat.scale * 100).toFixed(0) + '%' : '—'}`);
    }
    if (t === 'clear') {
      const before = { masks: S.masks.length, img: !!S.img, drawn: cv.classList.contains('on') };
      clearCanvas();
      const after = {
        masks: S.masks.length, img: !!S.img, drawn: cv.classList.contains('on'),
        empty: !document.getElementById('empty').classList.contains('hide'),
        w: cv.width, genDisabled: !!document.getElementById('toolGen')?.classList.contains('is-locked'),
      };
      document.title = `CLEAR before=${before.masks}/${before.img}/${before.drawn}`
        + ` after=${after.masks}/${after.img}/${after.drawn} empty=${after.empty} cv=${after.w} genOff=${after.genDisabled}`;
      hud(`自测 clear：清空前 ${before.masks} 区域 → 清空后 ${after.masks} 区域 ·`
        + ` 画布隐藏 ${!after.drawn} · 空态提示 ${after.empty} · 生成按钮禁用 ${after.genDisabled}`);
    }
    if (t === 'lib') {
      const used = S.masks.filter((m) => m.mat)
        .map((m) => `${m.nameE}=${(m.mat.img.src || '').split('/').pop()}`);
      document.title = `LIB n=${S.mats.length} loaded=${S.mats.filter((x) => x.img.complete && x.img.naturalWidth).length}`
        + ` used=[${used.join(' ')}]`;
      hud(`面料库 ${S.mats.length} 块（已解码 ${S.mats.filter((x) => x.img.complete && x.img.naturalWidth).length}）· 已用 [${used.join(' ')}]`);
    }
    if (t === 'adjust') {
      // 回归：左键拖拽位移 / 普通滚轮缩放 / 旋转 / 明暗 / 单图循环
      const snap = () => S.masks.map((m) => m.mat
        ? [m.mat.ox, m.mat.oy, m.mat.scale, m.mat.rot || 0, m.mat.bright ?? 1, m.mat.mode || 'repeat'].join(',')
        : '');
      const diffOf = (a, b) => S.masks.filter((m, i) => a[i] !== b[i]).map((m) => m.nameE);
      const r = cv.getBoundingClientRect();
      const toC = (ix, iy) => ({
        clientX: Math.round(r.left + ix * (r.width / S.W)),
        clientY: Math.round(r.top + iy * (r.height / S.H)),
      });
      const ev = (type, ix, iy) => cv.dispatchEvent(new PointerEvent(type, {
        ...toC(ix, iy), button: 0, buttons: type === 'pointerup' ? 0 : 1,
        bubbles: true, cancelable: true, pointerId: 7, isPrimary: true,
      }));

      // 找一个确定落在某个已填区域内的点
      const target = S.masks.filter((m) => m.mat).sort((a, b) => (b.areaPct || 0) - (a.areaPct || 0))[0];
      let q = null;
      outer:
      for (let y = target.bbox[1] + 4; y < target.bbox[3] - 4; y += 5) {
        for (let x = target.bbox[0] + 4; x < target.bbox[2] - 4; x += 5) {
          if (ctx.isPointInPath(target.path, x, y, 'evenodd') && pick(x, y) === target) { q = { x, y }; break outer; }
        }
      }
      if (!q) { document.title = 'ADJ FAIL 找不到可点位置'; return; }

      // 拖拽
      const s1 = snap();
      ev('pointermove', q.x, q.y);
      ev('pointerdown', q.x, q.y);
      ev('pointermove', q.x + 60, q.y + 40);
      ev('pointerup', q.x + 60, q.y + 40);
      const dragged = diffOf(s1, snap());

      // 滚轮
      const s2 = snap();
      cv.dispatchEvent(new WheelEvent('wheel', { ...toC(q.x, q.y), deltaY: -120, bubbles: true, cancelable: true }));
      const zoomed = diffOf(s2, snap());

      // 滑杆（作用于悬停/锁定区域）
      const s3 = snap();
      const sR = document.getElementById('sRot');
      sR.value = 30; sR.dispatchEvent(new Event('input', { bubbles: true }));
      const sO = document.getElementById('brightRange');
      sO.value = 160; sO.dispatchEvent(new Event('input', { bubbles: true }));
      document.querySelector('#segMode button[data-mode="single"]').click();
      const adjusted = diffOf(s3, snap());
      const anyMat = S.masks.find((m) => m.mat && diffOf(s3, snap()).includes(m.nameE));

      document.title = `ADJ drag=${dragged.join('+') || '无'} wheel=${zoomed.join('+') || '无'}`
        + ` adj=${adjusted.join('+') || '无'}`
        + (anyMat ? ` rot=${anyMat.mat.rot} str=${Math.round((anyMat.mat.bright || 1) * 100)}% mode=${anyMat.mat.mode}` : '')
        + ` on=${[...document.querySelectorAll('#segMode button.on')].map((b) => b.dataset.mode).join(',') || 'none'}`;
      setHover(null); redraw();          // 去掉悬停蒙版，便于看真实效果
      hud(`自测 adjust：拖拽[${dragged.join('+') || '无'}] · 滚轮[${zoomed.join('+') || '无'}]`
        + ` · 调整[${adjusted.join('+') || '无'}]`
        + (anyMat ? ` → ${anyMat.mat.rot}° / 明暗 ${Math.round((anyMat.mat.bright || 1) * 100)}% / ${anyMat.mat.mode}` : ''));
    }
    if (t === 'cmp') {
      // 回归：可拖拽对比。用本地贴图冒充"成片"，避免再花一次生成额度
      const groups = buildGroups();
      const d = await postJSONWithBaseRetry('/api/render', {
        image_id: S.imageId, base: S.imageId ? null : S.lastDataUrl, groups,
      });
      if (!d.ok) throw new Error(d.msg || '渲染失败');
      showCompare(d.image, [{ label: '原图', src: originalDataURL() }],
        '对比测试', '拖动滑块');
      const box = document.getElementById('cmp');
      await new Promise((res) => {
        const im = document.getElementById('cmpAfter');
        if (im.complete && im.naturalWidth) return res();
        im.onload = im.onerror = () => res();
        setTimeout(res, 1200);
      });
      await new Promise((r2) => setTimeout(r2, 120));   // 无头模式没有 rAF，用定时器
      const r = box.getBoundingClientRect();
      const cx = r.left + r.width * 0.25, cy = r.top + r.height / 2;
      const mk = (type, x) => new PointerEvent(type, {
        clientX: x, clientY: cy, bubbles: true, cancelable: true, pointerId: 1, isPrimary: true,
      });
      box.dispatchEvent(mk('pointerdown', cx));
      box.dispatchEvent(mk('pointermove', cx));
      box.dispatchEvent(mk('pointerup', cx));
      const clip = document.getElementById('cmpAfter').style.clipPath || '';
      const line = document.getElementById('cmpLine').style.left;
      // 顺带验证下载链路（按钮内部就是把 dataURL 转 blob 再触发 a[download]）
      let blobInfo = 'none';
      try {
        const b = await (await fetch(S.lastResult)).blob();
        blobInfo = `${Math.round(b.size / 1024)}KB/${b.type}`;
      } catch (e) { blobInfo = 'ERR ' + e.message; }
      document.title = `CMP pos=${S.cmpPos.toFixed(1)} line=${line} rectW=${Math.round(r.width)}`
        + ` clip=${clip} shown=${!box.classList.contains('hide')} blob=${blobInfo}`;
      hud(`自测 cmp：拖到 25% → pos=${S.cmpPos.toFixed(1)} 线=${line} 宽=${Math.round(r.width)} 裁切=${clip}`);
    }
    if (t === 'gen') {
      await doGenerate();
      const box = document.getElementById('result');
      const im = document.getElementById('resultImg');
      const shown = !!box && !box.classList.contains('hide');
      const isPng = !!im && im.src.startsWith('data:image/png');
      document.title = `GEN shown=${shown} png=${isPng} views=${(S.views||[]).length} bytes=${im ? im.src.length : 0}`;
      hud(`自测 gen：${shown ? '成片弹层已打开 ✓' : '未打开 ✗'} · ${isPng ? 'PNG ✓' : '异常 ✗'} · 视图 ${(S.views||[]).length}`);
    }
    if (t === 'export') {
      let line = '';
      try {
        const d = await fetchExport();
        const has = ['fig1_original', 'fig2_composite', 'silhouette', 'prompt']
          .filter((k) => d[k] && String(d[k]).length > 100);
        line = `ok=${d.ok} fields=${has.length}/4 regions=${d.regions} prompt=${d.prompt.length}`;
        document.title = `EXPORT ${line}`;
        hud(`自测 export：${line}`);
      } catch (e) {
        document.title = 'EXPORT FAIL ' + e.message;
        hud('自测 export 失败：' + e.message);
      }
    }
    if (t === 'render') {
      await doRender();
      const box = document.getElementById('result');
      const im = document.getElementById('resultImg');
      const shown = !!box && !box.classList.contains('hide');
      const isPng = !!im && im.src.startsWith('data:image/png');
      document.title = `RENDER shown=${shown} png=${isPng} bytes=${im ? im.src.length : 0}`;
      hud(`自测 render：${shown ? '结果弹层已打开 ✓' : '未打开 ✗'} · `
        + `${isPng ? '返回 PNG ✓' : '返回异常 ✗'} · ${im ? Math.round(im.src.length / 1024) + 'KB' : '—'}`);
    }
    if (t === 'failonly') {
      // 只制造失败，用来看错误面板长什么样（走真实上游，会拿到业务错误码）
      await segment('data:image/jpeg;base64,AAAA');
    }
    if (t === 'failthenok') {
      // 回归：先制造一次失败 → 面板应出现；再成功一次 → 面板必须被摘掉
      const c = document.createElement('canvas');
      c.width = S.W; c.height = S.H;
      c.getContext('2d').drawImage(S.img, 0, 0);
      const good = c.toDataURL('image/jpeg', 0.9);
      await segment('data:image/jpeg;base64,AAAA');
      const appeared = !!document.getElementById('fail');
      await segment(good);
      const cleared = !document.getElementById('fail');
      document.title = `FAILTEST appeared=${appeared} cleared=${cleared}`;
      hud(`自测 failthenok：失败面板 ${appeared ? '出现 ✓' : '没出现 ✗'} / ${cleared ? '成功后已摘掉 ✓' : '成功后仍残留 ✗'}`);
    }
    if (t === 'multi') {
      // 回归：Ctrl+点击 多选 → 拖一个材质 → 整组填充且共用同一套纹理参数（无缝）
      S.masks.forEach((m) => { m.mat = null; renderLayer(m); });
      S.showOutline = false; $('#chkOutline').checked = false;
      S.sel.clear(); S.lockId = null;

      // 找一个"点下去确实会选中该 mask"的位置：重叠处 pick() 会命中更小的相邻区域
      const pointFor = (m) => {
        const [x0, y0, x1, y1] = m.bbox;
        let guard = 0;
        for (let y = y0 + 2; y < y1 - 1; y += 4) {
          for (let x = x0 + 2; x < x1 - 1; x += 4) {
            if (++guard > 80000) return null;
            if (!ctx.isPointInPath(m.path, x, y, 'evenodd')) continue;
            // 必须是"专属点"：不在任何其他 mask 里，否则点击落到谁身上取决于重叠顺序
            let exclusive = true;
            for (const o of S.masks) {
              if (o.id !== m.id && ctx.isPointInPath(o.path, x, y, 'evenodd')) { exclusive = false; break; }
            }
            if (!exclusive) continue;
            const hit = pick(x, y);
            if (hit && hit.id === m.id) return { x, y };
          }
        }
        return null;
      };

      // 取面积最大的几个（窄条区域在屏幕坐标往返时容易点空，不适合做夹具）
      const picks = [];
      const skipped = [];
      for (const m of [...S.masks].sort((a, b) => (b.areaPct || 0) - (a.areaPct || 0))) {
        const q = pointFor(m);
        if (q) picks.push({ m, q });
        else skipped.push(m.nameE);
        if (picks.length === 3) break;
      }
      const hitPts = [];
      const steps = [];
      for (const { m, q } of picks) {
        const r = cv.getBoundingClientRect();
        // clientX/clientY 是整数：先取整再派发，否则 1 屏像素≈1.29 图像素的误差会落到隔壁区域
        const cxp = Math.round(r.left + q.x * (r.width / S.W));
        const cyp = Math.round(r.top + q.y * (r.height / S.H));
        cv.dispatchEvent(new MouseEvent('mousedown', {
          clientX: cxp, clientY: cyp,
          button: 0, ctrlKey: true, bubbles: true, cancelable: true,
        }));
        const ok = S.sel.has(m.id);
        if (!ok) skipped.push(m.nameE);
        steps.push(`${m.nameE}:${ok ? 'ok' : 'miss'}`);
      }
      const selCount = S.sel.size;

      const p0 = hitPts[0] ? pointFor(hitPts[0]) : null;
      const r0 = cv.getBoundingClientRect();
      const p = {
        clientX: r0.left + (p0 ? p0.x : 10) * (r0.width / S.W),
        clientY: r0.top + (p0 ? p0.y : 10) * (r0.height / S.H),
      };
      S.dragMat = S.mats[Math.min(2, S.mats.length - 1)];
      const dt = new DataTransfer();
      dt.setData('text/plain', 'x');
      cv.dispatchEvent(new DragEvent('dragover', { ...p, dataTransfer: dt, bubbles: true, cancelable: true }));
      cv.dispatchEvent(new DragEvent('drop', { ...p, dataTransfer: dt, bubbles: true, cancelable: true }));
      S.dragMat = null;

      const filled = [...S.sel].map((id) => S.masks.find((m) => m.id === id))
        .filter((m) => m && m.mat && m.mat.img === S.dragMat.img);
      const s0 = filled.length ? filled[0].mat : null;
      const seamless = filled.length > 1 && filled.every((m) =>
        Math.abs(m.mat.scale - s0.scale) < 1e-9
        && Math.abs(m.mat.ox - s0.ox) < 1e-9
        && Math.abs(m.mat.oy - s0.oy) < 1e-9);
      document.title = `MULTI sel=${selCount} filled=${filled.length} seamless=${seamless}`
        + ` scale=${s0 ? s0.scale.toFixed(3) : '-'}`
        + ` steps=[${steps.join(' ')}]`
        + ` mats=[${S.masks.map((m) => m.nameE + ':' + (m.mat ? (m.mat.scale * 100).toFixed(0) + '%' : '0')).join(' ')}]`
        + (skipped.length ? ` skip=[${skipped.join(',')}]` : '');
      hud(`自测 multi：Ctrl+点击选中 ${selCount} 个 · 一次填充 ${filled.length} 个 · `
        + (seamless ? '共用同一套纹理参数（无缝）✓' : '参数不一致 ✗'));
    }
    redraw(); syncCur();
  })();
}

/* ---------------- 我的作品（左侧成品展示区） ---------------- */
const WORK_KEY = 'fabric_fill_works_v1';
const works = [];
let workSeq = 0;

function workThumb(src) {
  return new Promise((resolve) => {
    const im = new Image();
    im.onload = () => {
      const k = Math.min(1, 360 / Math.max(im.naturalWidth, im.naturalHeight));
      const c = document.createElement('canvas');
      c.width = Math.max(1, Math.round(im.naturalWidth * k));
      c.height = Math.max(1, Math.round(im.naturalHeight * k));
      c.getContext('2d').drawImage(im, 0, 0, c.width, c.height);
      resolve(c.toDataURL('image/jpeg', 0.82));
    };
    im.onerror = () => resolve(src);
    im.src = src;
  });
}

function persistWorks() {
  try {
    localStorage.setItem(WORK_KEY, JSON.stringify(
      works.slice(0, 30).map((w) => ({ id: w.id, name: w.name, ts: w.ts, meta: w.meta, thumb: w.thumb }))
    ));
  } catch (_) { /* 存储配额满时只保留内存中的作品 */ }
}

function renderWorks(activeId) {
  const list = $('#workList');
  if (!list) return;
  list.innerHTML = '';
  if (!works.length) {
    const empty = document.createElement('div');
    empty.className = 'work-empty';
    empty.innerHTML = '生成后自动出现<br>也可上传成品';
    list.appendChild(empty);
    return;
  }
  works.forEach((w) => {
    const item = document.createElement('div');
    item.className = 'work-item' + (w.id === activeId ? ' on' : '');
    const img = document.createElement('img');
    img.className = 'work-thumb'; img.src = w.thumb; img.alt = w.name;
    const meta = document.createElement('span');
    meta.className = 'work-meta'; meta.textContent = w.name;
    const del = document.createElement('span');
    del.className = 'work-del'; del.textContent = '×'; del.title = '移除作品';
    del.addEventListener('click', (e) => {
      e.stopPropagation();
      const i = works.findIndex((x) => x.id === w.id);
      if (i >= 0) works.splice(i, 1);
      persistWorks(); renderWorks();
    });
    item.append(img, meta, del);
    item.addEventListener('click', () => {
      renderWorks(w.id);
      showResult(w.src || w.thumb, w.name, `${w.ts}${w.meta ? ' · ' + w.meta : ''}`);
    });
    list.appendChild(item);
  });
}

async function pushWork(src, name, meta) {
  if (!src) return null;
  const thumb = await workThumb(src);
  const w = {
    id: 'w' + Date.now() + '_' + (workSeq++),
    name: String(name || '成品').slice(0, 24),
    ts: new Date().toLocaleString('zh-CN', { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit' }),
    meta: meta || '', thumb, src,
  };
  works.unshift(w);
  if (works.length > 30) works.length = 30;
  persistWorks();
  renderWorks(w.id);
  return w;
}

(function initWorks() {
  let saved = [];
  try { saved = JSON.parse(localStorage.getItem(WORK_KEY) || '[]'); } catch (_) {}
  if (Array.isArray(saved)) saved.forEach((w) => works.push({ ...w, src: null }));
  renderWorks();
})();

$('#workInput')?.addEventListener('change', async (e) => {
  const files = [...(e.target.files || [])];
  let n = 0;
  for (const f of files) {
    if (!isImageFile(f)) continue;
    let src = '';
    try { src = await readAsDataUrl(f); } catch (_) { continue; }
    if (!src) continue;
    await pushWork(src, (f.name || '作品').replace(/\.[^.]+$/, ''), '本地上传');
    n++;
  }
  e.target.value = '';
  hud(`已加入 ${n} 个成品到左侧展示区`);
});

/* 图片画质三按钮：点谁谁高亮 */
document.querySelectorAll('#genQuality button').forEach((b) => {
  b.addEventListener('click', () => {
    document.querySelectorAll('#genQuality button').forEach((x) => x.classList.remove('on'));
    b.classList.add('on');
  });
});

$('#toolSave')?.addEventListener('click', () => {
  // 文件名跟着板块走，避免色系页下载出一个叫 fabric_fill 的图
  downloadDataURL(cleanCanvasDataURL('image/png'),
    isRecolorWork() ? 'color_swap.png' : 'fabric_fill.png');
});
$('#toolGen')?.addEventListener('click', requestGenerate);
$('#toolClear')?.addEventListener('click', clearCanvas);
$('#footGen')?.addEventListener('click', requestGenerate);
$('#footClear')?.addEventListener('click', clearCanvas);

/* ================================================================
   ① 鞋图：单图 / 多图模式 + 上传窗口
   ================================================================ */
(function initShoeModes() {
  const boxWrap = $('#shoeBoxes');
  if (!boxWrap) return;
  document.querySelectorAll('#shoeModeTabs button').forEach((b) => {
    b.addEventListener('click', () => {
      document.querySelectorAll('#shoeModeTabs button').forEach((x) => x.classList.remove('on'));
      b.classList.add('on');
      const multi = b.dataset.shoeMode === 'multi';
      boxWrap.classList.toggle('multi', multi);
      boxWrap.classList.toggle('single', !multi);
      S.shoeMode = b.dataset.shoeMode;
      hud(multi ? '多图模式：主图 + 参考图（参考图用来取面料，不参与生成）' : '单图模式');
    });
  });

  // 点击窗口 = 触发对应 file input（按钮在窗口内，交给窗口统一处理）
  const bindPick = (boxSel, inputSel, btnSel) => {
    const box = $(boxSel), input = $(inputSel), btn = $(btnSel);
    if (!box || !input) return;
    box.addEventListener('click', (e) => {
      if (e.target === btn) return;             // 按钮自己会点，避免重复弹窗
      input.click();
    });
    if (btn) btn.addEventListener('click', (e) => { e.stopPropagation(); input.click(); });
    ['dragenter', 'dragover'].forEach((ev) => box.addEventListener(ev, (e) => {
      e.preventDefault(); box.classList.add('over');
    }));
    ['dragleave', 'drop'].forEach((ev) => box.addEventListener(ev, (e) => {
      e.preventDefault(); box.classList.remove('over');
    }));
    box.addEventListener('drop', (e) => {
      const dt = e.dataTransfer;
      const f = firstDroppedFile(dt);
      if (f) { handleShoePick(inputSel, f); return; }
      // 从别的网页/标签页拖过来的图片没有 File，只有一个图片地址，这里兜底接住
      const url = pickDragUrl(dt);
      if (url) { handleShoePickSrc(inputSel, url); return; }
      hud('没有识别到图片文件，请从资源管理器把图片拖进来，或点击窗口选择文件');
    });
  };
  bindPick('#dropShoe', '#shoeInput', '#btnPickShoe');
  bindPick('#dropShoeMulti', '#shoeInput', '#btnPickShoe2');
  bindPick('#dropRef', '#refInput', '#btnPickRef');

  // #shoeInput 的 change 已在上面统一绑定（含 value 复位），这里只补参考图
  $('#refInput')?.addEventListener('change', (e) => {
    const f = e.target.files && e.target.files[0];
    e.target.value = '';
    if (f) loadRefFile(f);
  });
})();

function handleShoePick(inputSel, file) {
  if (inputSel === '#refInput') loadRefFile(file);
  else loadShoeFile(file);
}

/* 从拖拽数据里尽力取一个图片地址（跨页拖图时没有 File） */
function pickDragUrl(dt) {
  if (!dt) return '';
  let url = '';
  try { url = (dt.getData('text/uri-list') || '').split('\n').map((s) => s.trim()).filter((s) => s && !s.startsWith('#'))[0] || ''; } catch (_) {}
  if (!url) {
    try {
      const html = dt.getData('text/html') || '';
      const m = html.match(/<img[^>]+src=["']([^"']+)["']/i);
      if (m) url = m[1];
    } catch (_) {}
  }
  if (!url) { try { url = dt.getData('text/plain') || ''; } catch (_) {} }
  return /^(https?:|data:image\/|blob:)/i.test(url) ? url : '';
}

/* 用图片地址（而非 File）填进鞋图窗 / 参考图窗 */
async function handleShoePickSrc(inputSel, src) {
  try {
    if (inputSel === '#refInput') {
      await loadRefFromSrc(src);
    } else {
      await loadShoeFromSrc(src);
      hud('鞋图已载入');
    }
  } catch (e) {
    hud('这张图片无法直接读取，请改用本地文件上传');
  }
}

/* ---------------- 鞋图窗口：载入后的预览小图 + hover 三键 ---------------- */
function setShoePreview(src) {
  // 两页上传图互相独立：切页时按当前页快照刷新缩略图。
  // 两组窗口一起刷，避免隐藏页残留另一页的图；切回来再由本页快照覆盖。
  // 色系页窗口 ID 带 R 后缀（复制结构时曾漏掉，这里统一覆盖）。
  ['#dropShoe', '#dropShoeMulti', '#dropShoeR', '#dropShoeMultiR'].forEach((sel) => {
    const box = $(sel); if (!box) return;
    const im = box.querySelector('.sb-thumb'); if (!im) return;
    if (src) {
      im.src = src;
      im.classList.remove('hide');
      box.classList.add('has-img');
    } else {
      im.removeAttribute('src');
      im.classList.add('hide');
      box.classList.remove('has-img');
    }
  });
  // 图案替换 / 材质替换页的「鞋子款式图片」卡是 1:1 卡片（.ob-img），单独同步
  if (ACTIVE_PAGE === 'pattern') {
    try { window.patPageShowCard && window.patPageShowCard('cloth', src || null); } catch (_) {}
  } else if (ACTIVE_PAGE === 'material') {
    try { window.matPageShowCard && window.matPageShowCard('cloth', src || null); } catch (_) {}
  }
}

function clearRefImage() {
  if (S.refPendingMat) {
    const q = S.pendingQueue || [];
    const i = q.indexOf(S.refPendingMat);
    if (i >= 0) removePendingMat(i);
  }
  S.refImg = null; S.refView = null; S.refPendingMat = null;
  $('#refThumb')?.classList.add('hide');
  $('#dropRef')?.classList.remove('has-img');
  hud('已删除临时面料');
}

/* 「我的作品」选择弹窗：给鞋图 / 参考图窗口挑一张作品 */
let worksPickKind = 'shoe';
function openWorksPick(kind) {
  // ref=面料参考图 / shoe=鞋图 / patP=图案替换·图案卡 / clothP=图案替换·鞋子款式卡
  // matM=材质替换·材质卡 / clothM=材质替换·鞋子款式卡
  worksPickKind = (kind === 'ref' || kind === 'patP' || kind === 'clothP'
    || kind === 'matM' || kind === 'clothM') ? kind : 'shoe';
  renderWorksPick();
  const m = $('#worksPickModal');
  if (!m) return;
  m.classList.remove('hide');
  requestAnimationFrame(() => requestAnimationFrame(() => m.classList.add('show')));
}
function closeWorksPick() {
  const m = $('#worksPickModal');
  if (!m || m.classList.contains('hide')) return;
  m.classList.remove('show');
  setTimeout(() => m.classList.add('hide'), 220);
}
function renderWorksPick() {
  const list = $('#worksPickList');
  if (!list) return;
  list.innerHTML = '';
  if (!works.length) {
    const tip = document.createElement('div');
    tip.className = 'wp-empty';
    tip.innerHTML = '还没有作品<br>先生成成片，或点左侧「上传成品」';
    list.appendChild(tip);
    return;
  }
  works.forEach((w) => {
    const cell = document.createElement('div');
    cell.className = 'wp-cell';
    cell.title = w.name;
    const im = document.createElement('img');
    im.src = w.src || w.thumb; im.alt = w.name; im.draggable = false;
    const t = document.createElement('span');
    t.className = 't'; t.textContent = w.name;
    cell.append(im, t);
    cell.addEventListener('click', async () => {
      const src = w.src || w.thumb;
      const kind = worksPickKind;
      closeWorksPick();
      if (kind === 'ref') {
        try {
          await loadRefFromSrc(src, String(w.name || '临时面料'));
        } catch (err) { hud('面料图处理失败：' + err.message); }
      } else if (kind === 'patP' || kind === 'clothP') {
        try {
          await window.patPageSetImage(kind === 'patP' ? 'pat' : 'cloth', src, String(w.name || ''));
          hud(`已从作品载入「${w.name || '图片'}」`);
        } catch (err) { hud('图片载入失败：' + err.message); }
      } else if (kind === 'matM' || kind === 'clothM') {
        try {
          await window.matPageSetImage(kind === 'matM' ? 'mat' : 'cloth', src, String(w.name || ''));
          hud(`已从作品载入「${w.name || '图片'}」`);
        } catch (err) { hud('图片载入失败：' + err.message); }
      } else {
        hud(`已从作品载入「${w.name}」`);
        await loadShoeFromSrc(src);
      }
    });
    list.appendChild(cell);
  });
}
$('#btnCloseWorksPick')?.addEventListener('click', closeWorksPick);
$('#worksPickModal')?.addEventListener('click', (e) => {
  if (e.target === $('#worksPickModal')) closeWorksPick();
});
window.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeWorksPick(); });

/* 窗口 hover 三键：重新上传 / 我的作品 / 删除图片 */
(function bindShoeBoxActions() {
  const inputOf = {
    shoe: '#shoeInput', shoe2: '#shoeInput', ref: '#refInput',
    shoeP: '#shoeInputP', shoe2P: '#shoeInputP', patP: '#patInputP',
  };
  document.querySelectorAll('.sb-acts').forEach((bar) => {
    const kind = bar.dataset.sbFor;
    // 按钮条自己吃掉点击，避免冒泡到窗口（窗口点击 = 打开上传对话框）
    bar.addEventListener('click', (e) => e.stopPropagation());
    bar.querySelectorAll('[data-sb-act]').forEach((btn) => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation(); e.preventDefault();
        const act = btn.dataset.sbAct;
        if (act === 'reupload') { $(inputOf[kind] || '#shoeInput').click(); return; }
        if (act === 'works') { openWorksPick(kind === 'ref' ? 'ref' : 'shoe'); return; }
        if (act === 'clear') {
          if (kind === 'ref') clearRefImage();
          else if (kind === 'patP') clearPatternUpload();
          else clearCanvas();
        }
      });
    });
  });
})();

/* ---------------- 高清面料平铺图：上传 → 直接进待选面料列表 ----------------
   旧版这里上传的是「参考款式鞋图」：调分割 → 点缩略图裁纹理。
   现在上传的是面料本身：整张就是面料，不做分割、不裁剪，上传即进待选队列。
   不再提供手动填「面料名称」补语义的输入框（对 AI 直出基本无效）；
   名字只自动取文件名，用作待选列表与组名的标识。 */
S.refImg = null; S.refView = null; S.refPendingMat = null;

function refDataUrl(file) {
  return new Promise((res, rej) => {
    const r = new FileReader();
    r.onload = () => res(r.result);
    r.onerror = () => rej(new Error('文件读取失败'));
    try { r.readAsDataURL(file); } catch (e) { rej(e); }
  });
}

function refNameFromFile(file) {
  const base = String((file && file.name) || '').replace(/\.[^.]+$/, '').trim();
  return base.slice(0, 32) || '临时面料';
}

async function loadRefFile(file) {
  if (!file) return;
  if (!isImageFile(file)) {
    hud(`「${file.name || '未知文件'}」不是图片文件，无法载入`);
    return;
  }
  let src = '';
  try { src = await refDataUrl(file); }
  catch (e) { hud(`「${file.name || '文件'}」读取失败，请重新拖入或另存为 JPG/PNG`); return; }
  if (!src || typeof src !== 'string' || src.length < 32) {
    hud(`「${file.name || '文件'}」内容为空，无法载入`);
    return;
  }
  try {
    await loadRefFromSrc(src, refNameFromFile(file));
  } catch (e) {
    hud('面料图无法解码：' + ((e && e.message) || '格式不受支持') + '，请另存为 JPG/PNG 再试');
  }
}

/* 载入面料平铺图：立刻出缩略图 + 直接入待选队列。
   没有分割、没有网络请求 —— 整张图就是要用的面料。
   名称只取文件名当标识，不再手动补语义。
   关键：入队即触发 ensureTile 生成四方连续版 —— 循环模式要用无缝图，
   否则一张张硬拼、接缝处断线，AI 送图的小样也带硬边。 */
async function loadRefFromSrc(src, name) {
  const img = new Image();
  img.crossOrigin = 'anonymous';
  await new Promise((res, rej) => { img.onload = res; img.onerror = rej; img.src = src; });

  S.refImg = img; S.refView = null;
  const box = $('#dropRef');
  const cv2 = $('#refThumb');
  box?.classList.add('has-img');
  cv2?.classList.remove('hide');
  drawRefThumb();

  const nm = String(name || '临时面料').slice(0, 32) || '临时面料';
  // 2026-12-09 15:37 用户定：库面料直接采信标签，只有多图模式用户上传的
  // 临时面料图才需要识别（按文件名/来源名关键词判是不是立体编织）。
  const br = detectBraid(nm, '');
  img.__braid = br;
  const mat = { img, name: nm, braid: br };
  const prev = S.refPendingMat;   // 多图模式下上一张临时面料，替换时移除
  S.refPendingMat = mat;
  // 仅多图模式：临时面料固定在待选列表第 1 位；单图模式沿用追加到末尾
  if (S.shoeMode === 'multi') addPendingMatFirst(mat, prev);
  else addPendingMat(mat);
  ensureTile(src);          // 后台补四方连续（和面料库/拖拽上传同一条路）
  hud(`已加入待选面料「${nm}」· 正在补四方连续`);
  return true;
}

function drawRefThumb() {
  const cv2 = $('#refThumb');
  if (!cv2 || !S.refImg) return;
  const box = cv2.getBoundingClientRect();
  const w = Math.max(120, Math.round(box.width || 150)), h = Math.max(110, Math.round(box.height || 130));
  cv2.width = w * 2; cv2.height = h * 2;
  const c = cv2.getContext('2d');
  c.scale(2, 2);
  c.clearRect(0, 0, w, h);
  const k = Math.min(w / S.refImg.naturalWidth, h / S.refImg.naturalHeight);
  const dw = S.refImg.naturalWidth * k, dh = S.refImg.naturalHeight * k;
  const ox = (w - dw) / 2, oy = (h - dh) / 2;
  c.drawImage(S.refImg, ox, oy, dw, dh);
  S.refView = { k, ox, oy, w, h };
}

/* ================================================================
   ② 面料库弹窗 900x500
   ================================================================ */
/* 系统图库分类标签：面料库顶部一行，按 index.json 的 category 字段筛选。
   只保留真实存在的材质大类；「实物材质/细腻纹理/粗犷纹理」是风格描述不是材质，已移除。
   前五项是**五大材质类别**（天然皮革/人造革/纺织织物/毛皮皮毛一体/橡胶），
   与后端 fabric_material.MATERIAL_CLASSES 一一对应 —— 选了哪一类，
   生成时就用那一类的提示词与后处理预设（反光强度/浮雕幅度/毛丝/飞毛都不同）。 */
const MAT_CLASS_MAP = {
  '皮革': '天然皮革', '麂皮': '天然皮革', '油蜡皮': '天然皮革', '花皮': '天然皮革',
  '皮草': '毛皮/皮毛一体', '纺织': '纺织/织物', '网布': '纺织/织物',
  '人造革': '人造革', '橡胶': '橡胶',
};
/* 「编织」标签（2026-12-09 15:37 更新）：
   面料库条目**只认 index.json 的 braid 标签**，不再按名字猜（库里已标好）。
   本函数现在只服务「多图模式用户上传的临时面料图」——它没有库标签，
   才按文件名/来源名关键词识别；人字/华夫这类平整织法即使带"编织"也不算。 */
const BR_KEYS = ['编织', '绳编', '藤织', '藤编', '草编', '织带', '交织', '竹编', '辫编',
  'braid', 'braided', 'woven', 'wicker', 'rattan', 'basket weave',
  'interlace', 'interwoven', 'macrame'];
const BR_HARD = ['人字', '华夫', 'herringbone', 'waffle'];
function detectBraid(name, cat) {
  const t = `${cat || ''} ${name || ''}`.toLowerCase();
  if (BR_HARD.some((k) => t.includes(k))) return false;
  return BR_KEYS.some((k) => t.includes(k));
}
const SYS_TAGS = ['天然皮革', '人造革', '纺织/织物', '毛皮/皮毛一体', '橡胶',
  '麂皮', '网布', '编织', '其他'];
const BRAID_TAG = '编织';
let sysFilter = '全部';            // 面料库当前分类（默认全部）

/* 待填充队列：可连续选用多款，按选用顺序从上到下排列，点选区时依次取用第一款 */
function renderPendingBar() {
  const bar = $('#pendingMatBar');
  if (!bar) return;
  const q = S.pendingQueue || (S.pendingQueue = []);
  bar.innerHTML = '';
  if (!q.length) { bar.classList.add('hide'); return; }
  bar.classList.remove('hide');
  q.forEach((mat, i) => {
    const row = document.createElement('div');
    row.className = 'pending-item';
    row.dataset.pendingIdx = String(i);
    const im = document.createElement('img');
    im.alt = '';
    im.src = mat.img.src || mat.img.toDataURL();
    const sp = document.createElement('span');
    sp.textContent = (i + 1) + '. ' + mat.name;
    // 行内「添加」：选中某个选区后，点它才把这款面料填进该选区
    const add = document.createElement('button');
    add.type = 'button'; add.className = 'pending-add'; add.textContent = '添加';
    add.title = '选中选区后，把这款面料添加到该选区';
    add.dataset.pendingAdd = String(i);
    const del = document.createElement('button');
    del.type = 'button'; del.className = 'pending-del'; del.title = '从待填充移除'; del.textContent = '×';
    del.dataset.pendingDel = String(i);
    row.append(im, sp, add, del);
    bar.appendChild(row);
  });
  syncPendingActive();
}
/* 结构分割阶段待选区整体不高亮；完成后才全亮。
   没选中选区时再把「添加」压暗，避免误以为点一下就能填。
   色系替换页的「已选用色系」条与面料页待填充保持同一套禁用口径。 */
function syncPendingActive() {
  [$('#pendingMatBar'), $('#ptPendingBar')].forEach((bar) => {
    if (!bar) return;
    bar.classList.toggle('pre-final', !Z.finalized);
    bar.classList.toggle('no-active', !Z.active);
  });
}
function addPendingMat(mat) {
  if (!mat) return;
  const q = S.pendingQueue || (S.pendingQueue = []);
  if (!q.includes(mat)) q.push(mat);
  renderPendingBar();
}
/* 多图模式：临时面料始终占待选列表第 1 位。
   再次上传时先移除上一张临时面料，再把新的插到队首；
   面料库后来添加的走 addPendingMat 追加，都排在它后面，挤不走。 */
function addPendingMatFirst(mat, old) {
  if (!mat) return;
  const q = S.pendingQueue || (S.pendingQueue = []);
  if (old) {
    const i = q.indexOf(old);
    if (i >= 0) q.splice(i, 1);
  }
  const at = q.indexOf(mat);
  if (at >= 0) q.splice(at, 1);
  q.unshift(mat);
  renderPendingBar();
}
function removePendingMat(i) {
  const q = S.pendingQueue || [];
  if (i < 0 || i >= q.length) return;
  q.splice(i, 1);
  renderPendingBar();
}

(function initFabricModal() {
  const modal = $('#fabricModal');
  if (!modal) return;

  renderMatGrid();

  /* 点击预览 / 删除确认 相关状态 */
  let previewMat = null;          // 当前预览的面料
  let pendingDelete = null;       // 待确认删除的面料

  let closeTimer = null;
  const open = () => {
    if (closeTimer) { clearTimeout(closeTimer); closeTimer = null; }
    modal.classList.remove('hide');
    switchFabTab();
    requestAnimationFrame(() => requestAnimationFrame(() => modal.classList.add('show')));
  };
  const close = () => {
    if (modal.classList.contains('hide')) return;
    modal.classList.remove('show');
    closeTimer = setTimeout(() => { modal.classList.add('hide'); closeTimer = null; }, 260);
  };

  $('#btnOpenFabrics')?.addEventListener('click', open);
  $('#btnCloseFab')?.addEventListener('click', close);
  modal.addEventListener('click', (e) => { if (e.target === modal) close(); });
  const previewModal = $('#previewModal');
  const confirmModal = $('#confirmModal');
  const closePreview = () => {
    if (previewModal.classList.contains('hide')) return;
    previewModal.classList.remove('show');
    previewModal.classList.add('closing');               // 播放退出动画（缩小淡出）
    setTimeout(() => {
      previewModal.classList.add('hide');
      previewModal.classList.remove('closing');
    }, 230);
    previewMat = null;
  };
  const closeConfirm = () => {
    if (confirmModal.classList.contains('hide')) return;
    confirmModal.classList.remove('show');
    setTimeout(() => confirmModal.classList.add('hide'), 220);
    pendingDelete = null;
  };
  window.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape') return;
    if (!confirmModal.classList.contains('hide')) { closeConfirm(); return; }  // 最上层先关
    if (!previewModal.classList.contains('hide')) { closePreview(); return; }
    if (!modal.classList.contains('hide')) close();
  });

  /* 后台静默识别模式：隐藏「分类生成策略」页签，前端不再暴露配置入口 */
  if (!POLICY_TAB_VISIBLE) {
    const policyTab = document.querySelector('#fabTabs button[data-fab="policy"]');
    if (policyTab) policyTab.remove();
  }

  document.querySelectorAll('#fabTabs button').forEach((b) => {
    b.addEventListener('click', () => {
      document.querySelectorAll('#fabTabs button').forEach((x) => x.classList.remove('on'));
      b.classList.add('on');
      switchFabTab();
    });
  });

  /* 标签行：一行分类，点击筛选 */
  const mkTagBtn = (text, cls, onClick, title) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'fab-tag' + (cls ? ' ' + cls : '');
    b.textContent = text;
    if (title) b.title = title;
    if (onClick) b.addEventListener('click', (e) => { e.stopPropagation(); onClick(e); });
    return b;
  };

  function renderTagRows() {
    const wrap = document.createElement('div');
    wrap.className = 'fab-tagwrap';
    const row = document.createElement('div');
    row.className = 'fab-tagrow';
    const setSys = (t) => { sysFilter = t; switchFabTab(); };
    row.appendChild(mkTagBtn('全部', 'fixed' + (sysFilter === '全部' ? ' on' : ''),
      () => setSys('全部'), '显示全部面料'));
    SYS_TAGS.forEach((t) => {
      const n = S.mats.filter((m) => m.system
        && (t === BRAID_TAG ? m.braid : m.category === t)).length;
      // 用户要求「编织标签与其他标签统一一致，不要特立独行」→ 样式与 sys-tag 完全相同，
      // 只有计数口径不同（按 braid 跨材质统计）。
      row.appendChild(mkTagBtn(t, 'sys-tag' + (sysFilter === t ? ' on' : ''),
        () => setSys(t), t === BRAID_TAG
          ? (n ? `只看「编织」面料 · ${n} 块（跨皮革/纺织等材质）` : '还没有面料被标为编织')
          : (n ? `只看「${t}」· ${n} 块` : `「${t}」分类下暂无面料`)));
    });
    wrap.appendChild(row);
    return wrap;
  }

  /* ---------------- 分类生成策略面板（2026-12-07） ----------------
     按 type_from_name 的细分类独立配置：链路(2图/4图)、模板、后处理、飞毛、preset。
     配置存 material_kb/gen_policy.json，读写走 /api/gen_policy，保存即生效。 */
  let _policyCfg = null;
  async function renderPolicyPanel() {
    const box = $('#policyBody');
    if (!box) return;
    box.innerHTML = '<div class="pol-msg">加载策略配置…</div>';
    try {
      const r = await fetch('/api/gen_policy', { cache: 'no-store' });
      const d = await r.json();
      if (!d.ok) throw new Error(d.msg || '读取失败');
      _policyCfg = d.config;
    } catch (e) {
      box.innerHTML = `<div class="pol-msg err">策略配置读取失败：${e.message}</div>`;
      return;
    }
    box.innerHTML = '';
    const head = document.createElement('div');
    head.className = 'pol-head';
    head.innerHTML = `
      <span class="pol-title">面料分类 → 生成策略</span>
      <label class="pol-toggle"><input type="checkbox" id="polEnabled" ${_policyCfg.enabled ? 'checked' : ''}> 启用策略</label>
      <span class="pol-hint">识别分类后自动套用；新增面料图/上传图片同样生效。留空 note 仅供说明。req 显式参数优先于本配置。</span>
      <button type="button" class="btn ghost" id="polReset">恢复默认</button>`;
    box.appendChild(head);

    const keyLabel = {
      default: '未识别 / 兜底', leather: '皮革', suede: '麂皮', patent: '漆皮',
      pu: '人造革', rubber: '橡胶', mesh: '网布', knit: '针织/纺织',
      canvas: '帆布', denim: '牛仔', fur: '毛绒/皮草'
    };
    const cats = _policyCfg.categories || {};
    Object.keys(cats).forEach((key) => {
      const p = cats[key];
      const card = document.createElement('div');
      card.className = 'pol-card' + (key === 'default' ? ' pol-default' : '');
      card.dataset.polKey = key;
      const mkSelect = (label, field, opts) => {
        const f = document.createElement('div');
        f.className = 'pol-field';
        const l = document.createElement('label'); l.textContent = label;
        const sel = document.createElement('select'); sel.dataset.polField = field;
        opts.forEach(([v, t]) => {
          const o = document.createElement('option');
          o.value = v; o.textContent = t; o.selected = String(p[field]) === v;
          sel.appendChild(o);
        });
        f.append(l, sel); return f;
      };
      const mkNum = (label, field, min, max) => {
        const f = document.createElement('div');
        f.className = 'pol-field';
        const l = document.createElement('label'); l.textContent = label;
        const inp = document.createElement('input');
        inp.type = 'number'; inp.min = min; inp.max = max; inp.step = '1';
        inp.value = p[field]; inp.dataset.polField = field;
        f.append(l, inp); return f;
      };
      const mkChk = (label, field) => {
        const f = document.createElement('label');
        f.className = 'pol-field chk-field';
        const inp = document.createElement('input');
        inp.type = 'checkbox'; inp.checked = !!p[field]; inp.dataset.polField = field;
        f.append(inp, document.createTextNode(label)); return f;
      };
      const h = document.createElement('div');
      h.className = 'pol-card-head';
      h.innerHTML = `<span class="pol-key">${keyLabel[key] || key}</span>
        <span class="pol-note">${key}</span>`;
      card.appendChild(h);
      const grid = document.createElement('div');
      grid.className = 'pol-grid';
      grid.appendChild(mkSelect('生图链路', 'pipeline', [
        ['auto', '自动（内置默认）'], ['two_image', '2 图直连'], ['four_image', '4 图']]));
      grid.appendChild(mkSelect('2图模板', 'two_image_template', [
        ['auto', '自动'], ['fur', '毛绒'], ['knit', '针织']]));
      grid.appendChild(mkSelect('4图模板', 'four_image_template', [
        ['auto', '自动'], ['intent', '意图·皮革'], ['intent_fur', '意图·毛绒']]));
      grid.appendChild(mkNum('飞毛像素', 'flyaway_px', 0, 24));
      grid.appendChild(mkChk('跳过后处理', 'skip_postprocess'));
      grid.appendChild(mkChk('材质物理段', 'material_block'));
      card.appendChild(grid);

      // 分类预埋提示词：每类一套完整模板，可展开查看/编辑；带 data-pol-field 自动随保存写回。
      const promptBox = document.createElement('div');
      promptBox.className = 'pol-prompt-box';
      const mkPrompt = (label, field) => {
        const row = document.createElement('div');
        row.className = 'pol-prompt-row';
        const l = document.createElement('label');
        l.textContent = label;
        const tag = document.createElement('span');
        tag.className = 'pol-prompt-tag';
        tag.textContent = '留空 = 用内置默认';
        l.appendChild(tag);
        const ta = document.createElement('textarea');
        ta.dataset.polField = field;
        ta.value = p[field] || '';
        ta.spellcheck = false;
        ta.placeholder = '留空即使用该类内置默认模板';
        row.append(l, ta);
        return row;
      };
      promptBox.appendChild(mkPrompt('4 图提示词模板', 'prompt_template'));
      promptBox.appendChild(mkPrompt('2 图提示词模板', 'two_image_prompt'));
      const pt = document.createElement('div');
      pt.className = 'pol-prompt-toggle';
      pt.textContent = '▸ 提示词（' + (keyLabel[key] || key) + '）';
      pt.addEventListener('click', () => {
        const open = promptBox.classList.toggle('open');
        pt.textContent = (open ? '▾' : '▸') + ' 提示词（' + (keyLabel[key] || key) + '）';
      });
      card.append(pt, promptBox);
      box.appendChild(card);
    });

    const saveBar = document.createElement('div');
    saveBar.className = 'pol-save';
    saveBar.innerHTML = `<button type="button" class="btn" id="polSave">保存策略</button>
      <span class="pol-msg" id="polMsg"></span>`;
    box.appendChild(saveBar);

    const collect = () => {
      const cfg = JSON.parse(JSON.stringify(_policyCfg));
      cfg.enabled = !!$('#polEnabled').checked;
      Object.keys(cfg.categories).forEach((key) => {
        const card = box.querySelector(`[data-pol-key="${key}"]`);
        if (!card) return;
        card.querySelectorAll('[data-pol-field]').forEach((el) => {
          const field = el.dataset.polField;
          if (el.type === 'checkbox') cfg.categories[key][field] = el.checked;
          else if (el.type === 'number') cfg.categories[key][field] = Number(el.value);
          else cfg.categories[key][field] = el.value;
        });
      });
      return cfg;
    };
    $('#polSave').addEventListener('click', async () => {
      const msg = $('#polMsg');
      msg.textContent = '保存中…'; msg.classList.remove('err');
      try {
        const r = await fetch('/api/gen_policy', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ config: collect() })
        });
        const d = await r.json();
        if (!d.ok) throw new Error(d.msg || '保存失败');
        _policyCfg = d.config;
        msg.textContent = '已保存，立即生效';
      } catch (e) {
        msg.textContent = '保存失败：' + e.message; msg.classList.add('err');
      }
    });
    $('#polReset').addEventListener('click', async () => {
      if (!confirm('恢复为出厂默认策略？当前自定义配置会被覆盖。')) return;
      try {
        const r = await fetch('/api/gen_policy', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ reset: true })
        });
        const d = await r.json();
        if (!d.ok) throw new Error(d.msg || '重置失败');
        renderPolicyPanel();
      } catch (e) { hud('重置策略失败：' + e.message); }
    });
  }

  function switchFabTab() {
    const body = $('#fabBody');
    const policyBody = $('#policyBody');
    let activeTab = document.querySelector('#fabTabs button.on')?.dataset.fab || 'system';
    // 后台静默识别：即便有残留状态把策略页签标为 on，也强制回到面料库
    if (!POLICY_TAB_VISIBLE && activeTab === 'policy') activeTab = 'system';
    // 分类生成策略页签：与面料库列表互斥显示，走后端 API 读写 JSON
    if (POLICY_TAB_VISIBLE && activeTab === 'policy') {
      body.classList.add('hide');
      if (policyBody) policyBody.classList.remove('hide');
      renderPolicyPanel();
      return;
    }
    body.classList.remove('hide');
    if (policyBody) policyBody.classList.add('hide');
    body.innerHTML = '';
    body.appendChild(renderTagRows());
    const grid = document.createElement('div');
    grid.className = 'fab-grid';
    const all = S.mats.filter((m) => m.system);
    // 分类筛选：「编织」是按 braid 标记筛（跨材质，皮革/纺织里都可能有），
    // 其余既支持细分类（皮革/麂皮…），也支持五大类（天然皮革/纺织织物…）
    const list = sysFilter === '全部' ? all
      : (sysFilter === BRAID_TAG ? all.filter((m) => m.braid)
        : all.filter((m) => m.category === sysFilter
          || (MAT_CLASS_MAP[m.category] || m.category) === sysFilter));
    list.forEach((mat) => grid.appendChild(fabCell(mat)));
    if (!list.length) {
      const empty = document.createElement('div');
      empty.className = 'fab-empty';
      empty.textContent = sysFilter === '全部' ? '面料库还没有面料' : `「${sysFilter}」分类下还没有面料`;
      grid.appendChild(empty);
    }
    $('#fabInfo').textContent = `面料库 ${all.length} 块 · 当前「${sysFilter}」${list.length} 块 · 点击选料后关闭弹窗，再点画布鞋件填充`;
    body.appendChild(grid);
  }

  /* 生成一组毛玻璃三键（下载 / 选用 / 删除）；系统面料无删除键 */
  function actionButtons(mat, btnClass) {
    const wrap = document.createElement('div');
    wrap.className = 'fab-acts';
    const mk = (act, label, danger) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = btnClass + (danger ? ' danger' : '');
      b.dataset.act = act; b.textContent = label;
      b.addEventListener('click', (e) => { e.stopPropagation(); onFabAction(act, mat, b); });
      return b;
    };
    if (!mat.system) wrap.appendChild(mk('download', '下载', false));  // 系统面料无下载键
    wrap.appendChild(mk('use', '选用', false));
    if (mat.asset || !mat.system) wrap.appendChild(mk('delete', '删除', true));
    return wrap;
  }

  function fabCell(mat) {
    const cell = document.createElement('div');
    cell.className = 'fab-cell';
    cell._mat = mat;
    cell.title = '点击查看原图';
    const im = document.createElement('img');
    im.src = mat.img.src || mat.img.toDataURL();
    im.alt = mat.name;
    im.draggable = false;                         // 禁止浏览器原生拖拽图片（避免拖回弹窗被当成新文件重复导入）
    cell.appendChild(im);
    const nm = document.createElement('span');
    nm.className = 'nm'; nm.textContent = mat.name;
    cell.appendChild(nm);
    // 编织角标：一眼看出这块面料会走「只给数值+面料」的极简规则
    if (mat.braid) {
      const bd = document.createElement('span');
      bd.className = 'mbraid'; bd.textContent = '编织';
      cell.appendChild(bd);
      cell.title = '编织面料（走编织专用生图规则）· 点击查看原图';
    }
    cell.appendChild(actionButtons(mat, 'glass-btn'));
    // 点击格子 = 打开 500x500 原图预览
    cell.addEventListener('click', (e) => openPreview(mat));
    // 兜底：拦截格子内任何原生 dragstart（图片/链接等），彻底杜绝内部拖入触发导入
    cell.addEventListener('dragstart', (e) => { e.preventDefault(); e.stopPropagation(); });
    return cell;
  }

  /* 一次性把所有相关视图刷到最新：侧栏网格 / 当前弹窗页 */
  function syncAllViews() {
    renderMatGrid();
    if (!modal.classList.contains('hide')) switchFabTab();
  }

  /* ---- 预览 / 选用 / 下载 / 删除 ---- */
  function openPreview(mat) {
    previewMat = mat;
    const src = mat.img.src || mat.img.toDataURL();
    const pvImg = $('#previewImg');
    pvImg.src = src;
    pvImg.draggable = false;                      // 预览大图同样禁止原生拖拽
    const bar = $('#previewBar');
    bar.innerHTML = '';
    if (!mat.system) bar.appendChild(mkPreviewBtn('download', '下载', false));  // 系统面料无下载键
    bar.appendChild(mkPreviewBtn('use', '选用', false));
    if (mat.asset || !mat.system) bar.appendChild(mkPreviewBtn('delete', '删除', true));
    previewModal.classList.remove('hide', 'closing');    // 清除上次残留的退出态
    requestAnimationFrame(() => requestAnimationFrame(() => previewModal.classList.add('show')));
  }
  function mkPreviewBtn(act, label, danger) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'glass-btn' + (danger ? ' danger' : '');
    b.dataset.act = act; b.textContent = label;
    b.addEventListener('click', () => onFabAction(act, previewMat, b));
    return b;
  }

  async function onFabAction(act, mat, btn) {
    if (!mat) return;
    if (btn) { btn.classList.add('hl'); setTimeout(() => btn.classList.remove('hl'), 200); }
    if (act === 'download') {
      const src = mat.img.src || mat.img.toDataURL();
      const a = document.createElement('a');
      a.href = src;
      a.download = (mat.name || 'fabric').replace(/[^\w\u4e00-\u9fa5.-]/g, '_') + '.png';
      document.body.appendChild(a); a.click(); a.remove();
      hud(`已下载：${mat.name}`);
    } else if (act === 'use') {
      addPendingMat(mat);
      const n = (S.pendingQueue || []).length;
      closePreview(); close();
      hud(`已加入待填充（第 ${n} 款：${mat.name}）→ 选中选区后手动挑选填充`);
    } else if (act === 'delete') {
      if (mat.system) { hud('系统面料为只读，不可删除'); return; }
      pendingDelete = mat;
      $('#confirmMsg').textContent = '是否确认删除';
      $('#btnConfirmDel').textContent = '确定';
      confirmModal.classList.remove('hide');
      requestAnimationFrame(() => requestAnimationFrame(() => confirmModal.classList.add('show')));
    }
  }

  $('#btnClosePreview')?.addEventListener('click', closePreview);
  previewModal.addEventListener('click', (e) => { if (e.target === previewModal) closePreview(); });
  $('#btnCancelDel')?.addEventListener('click', closeConfirm);
  confirmModal.addEventListener('click', (e) => { if (e.target === confirmModal) closeConfirm(); });
  $('#btnConfirmDel')?.addEventListener('click', () => {
    // 面料删除
    const mat = pendingDelete;
    if (!mat) { closeConfirm(); return; }
    const i = S.mats.indexOf(mat);
    if (i >= 0) S.mats.splice(i, 1);
    pendingDelete = null;
    closeConfirm(); closePreview();
    syncAllViews();
    hud(`已删除：${mat.name}`);
  });
})();

/* 点待填充列表：× 移除；「添加」= 把该款填进当前选中的选区。
   点行本身不再触发填充，必须显式点「添加」，且必须先选中选区。 */
$('#pendingMatBar')?.addEventListener('click', (e) => {
  const del = e.target.closest('[data-pending-del]');
  if (del) {
    removePendingMat(parseInt(del.dataset.pendingDel, 10));
    hud('已从待填充移除一款');
    return;
  }
  const add = e.target.closest('[data-pending-add]');
  if (!add) return;
  const q = S.pendingQueue || [];
  const mat = q[parseInt(add.dataset.pendingAdd, 10)];
  if (!mat) return;
  if (!Z.finalized) { hud('先点「完成」进入填充步骤'); return; }
  const r = Z.active;
  if (!r) { hud('先点一个选区，再点对应面料旁边的「添加」'); return; }
  // 显式添加：填进当前选区，且不从待填充列表移出
  fillRegion(r, mat.img, mat.name, mat.category || '');
  syncPendingActive();
  hud(`已把「${mat.name}」添加到「${r.nameC || '选区'}」· 待填充列表保留`);
});

/* 临时面料不做 localStorage 持久化：待选队列本身也不持久化，
   若只恢复缩略图会造成「图在、待选列表里没有」的不一致。 */

/* ============================================================
 * 结构分割
 * 与鞋子分割合并：点选部件得到结构选区 / 钢笔 / 画笔 / 橡皮 / 反选
 * 历史用操作指令重放；完成后选区可当自由区域填充面料
 * ============================================================ */
const _zs = document.createElement('canvas');   // 降采样统计用

function zoneEls() {
  return {
    ui: $('#zoneUI'), bar: $('#zoneBar'),
    prev: $('#zonePrev'), meta: $('#zonePrevMeta'), zoom: $('#zoneZoom'),
  };
}

/* 不同选区的虚线颜色 */
const REGION_COLORS = ['#cbff2e', '#4fd1ff', '#ff8ad4', '#ffc44d', '#7dffb0', '#b48bff', '#ff7b6b', '#5eead4'];

function makeRegionObj(id, color) {
  const mask = document.createElement('canvas');
  mask.width = S.W; mask.height = S.H;
  return {
    id, color,
    mask,
    mctx: mask.getContext('2d', { willReadFrequently: true }),
    hist: [], hi: -1,
    bbox: null, areaPct: 0,
    mat: null, layer: null,
    pinned: false,
    parts: [],           // 该选区包含的结构部件 id（点选生成，用于同区域稳定颜色）
    _tint: null,         // 区域颜色填充缓存
    _ct: { w: 0, h: 0, gw: 0, gh: 0, canvas: null, ctx: null, paths: null, at: 0, dirty: true },
  };
}
function newRegion() {
  const id = ++Z._seq;
  const r = makeRegionObj(id, REGION_COLORS[(id - 1) % REGION_COLORS.length]);
  Z.regions.push(r);
  setActiveRegion(r);
  return r;
}
function cloneMask(mask) {
  const c = document.createElement('canvas');
  c.width = mask.width; c.height = mask.height;
  c.getContext('2d').drawImage(mask, 0, 0);
  return c;
}

/* 结构部件已被哪个选区占用（同区域反复点击只保留一个选区、一种颜色） */
function regionByPart(partId) {
  return Z.regions.find((r) => r.parts && r.parts.indexOf(partId) >= 0) || null;
}
/* 部件 id 可能从 0 开始，取色时做正数取模，避免拿到 undefined 变成黑色线条 */
function regionColorFor(partId) {
  const n = REGION_COLORS.length;
  return REGION_COLORS[((partId - 1) % n + n) % n];
}

/* 按选区颜色给 mask 着色，用于 30% 透明色块（结果缓存，mask 变化时失效） */
function regionTint(r) {
  if (r._tint) return r._tint;
  const c = document.createElement('canvas');
  c.width = S.W; c.height = S.H;
  const x = c.getContext('2d');
  x.drawImage(r.mask, 0, 0);
  x.globalCompositeOperation = 'source-in';
  x.fillStyle = r.color;
  x.fillRect(0, 0, S.W, S.H);
  r._tint = c;
  return c;
}

/* 当前选区 = 所有工具的作用对象（画笔/橡皮/钢笔/反选/撤销） */
function setActiveRegion(r) {
  Z.active = r || null;
  if (r) {
    Z.mask = r.mask; Z.mctx = r.mctx;
    Z.hist = r.hist; Z.hi = r.hi;
    r.deselected = false;            // 重新选中 → 恢复常驻动态虚线
    if (Z.hoverDeselected === r) Z.hoverDeselected = null;
  } else {
    Z.mask = null; Z.mctx = null;
    Z.hist = []; Z.hi = -1;
  }
  syncZoneBtns();
  syncPendingActive();               // 选中态变化 → 待选列表「添加」按钮随之启用/压暗
  // 填充阶段点选后启动动态虚线（即使全部填完也要流动）
  if (Z.finalized && r) startZoneAnts();
}

function ensureActiveRegion() {
  if (Z.active && Z.active.mask.width === S.W && Z.active.mask.height === S.H) return Z.active;
  return newRegion();
}

/* keepPinned=true 时固定选区保留（用户点「重置」/普通重选），换图时必须传 false 全清 */
function clearAllRegions(keepPinned) {
  const keep = keepPinned ? Z.regions.filter((r) => r.pinned) : [];
  Z.regions = keep;
  setActiveRegion(keep[0] || null);
  Z.hoverRegion = null;
  Z.editing = null; Z.editBase = null;
  Z.mergeFrom = null;
  if (!keepPinned) Z._seq = 0;
  stopZoneAnts();
  Z.ants = 0;
  syncEditBox();
}

function zoneResetAll(keepPinned) {
  clearAllRegions(keepPinned);
  Z.finalized = false;
  Z.on = false;
  Z.pen = null; Z.hoverPt = null;
  zoneContourReset();
}

function zoneEnsure() {
  if (!S.W || !S.H) return false;
  if (!Z.prev) Z.prev = $('#zonePrev');
  return true;
}

/* ---------- mask 绘制原语 ---------- */
function zonePaintPath(path, add) {
  const c = Z.mctx;
  c.save();
  c.globalCompositeOperation = add ? 'source-over' : 'destination-out';
  c.fillStyle = ZCOLOR;
  c.fill(path, 'evenodd');
  c.restore();
  zoneContourTouch();
}

function zonePaintStroke(pts, w, add) {
  const c = Z.mctx;
  if (!pts || !pts.length) return;
  c.save();
  c.globalCompositeOperation = add ? 'source-over' : 'destination-out';
  c.strokeStyle = ZCOLOR; c.fillStyle = ZCOLOR;
  c.lineWidth = w; c.lineCap = 'round'; c.lineJoin = 'round';
  if (pts.length === 1) {
    c.beginPath();
    c.arc(pts[0][0], pts[0][1], w / 2, 0, Math.PI * 2);
    c.fill();
  } else {
    c.beginPath();
    c.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < pts.length; i++) c.lineTo(pts[i][0], pts[i][1]);
    c.stroke();
  }
  c.restore();
  zoneContourTouch();
}

function zoneInvertPaint() {
  const t = document.createElement('canvas');
  t.width = S.W; t.height = S.H;
  const c = t.getContext('2d');
  c.fillStyle = ZCOLOR;
  c.fillRect(0, 0, S.W, S.H);
  c.globalCompositeOperation = 'destination-out';
  c.drawImage(Z.mask, 0, 0);
  Z.mctx.save();
  Z.mctx.globalCompositeOperation = 'source-over';
  Z.mctx.clearRect(0, 0, S.W, S.H);
  Z.mctx.drawImage(t, 0, 0);
  Z.mctx.restore();
}

/* ---------- 历史（指令重放） ---------- */
function zoneApplyOp(op) {
  if (op.t === 'path') zonePaintPath(op.path, op.add);
  else if (op.t === 'stroke') zonePaintStroke(op.pts, op.w, op.add);
  else if (op.t === 'invert') zoneInvertPaint();
  else if (op.t === 'image' && op.img) {
    Z.mctx.save();
    Z.mctx.globalCompositeOperation = 'source-over';
    Z.mctx.clearRect(0, 0, S.W, S.H);
    Z.mctx.drawImage(op.img, 0, 0);
    Z.mctx.restore();
  }
}

function zoneReplay() {
  if (!Z.mctx) return;
  Z.mctx.save();
  Z.mctx.setTransform(1, 0, 0, 1, 0, 0);
  Z.mctx.globalCompositeOperation = 'source-over';
  Z.mctx.clearRect(0, 0, S.W, S.H);
  Z.mctx.restore();
  for (let i = 0; i <= Z.hi; i++) zoneApplyOp(Z.hist[i]);
  zoneAfterChange();
}

function zonePush(op, painted) {
  if (!painted) zoneApplyOp(op);        // 笔画在拖动时已经实时画过，避免重复叠加
  Z.hist.length = Z.hi + 1;
  Z.hist.push(op);
  if (Z.hist.length > 80) Z.hist.shift();
  Z.hi = Z.hist.length - 1;
  zoneAfterChange();
}

function zoneUndo() {
  if (!Z.active) { hud('先点选一个选区'); return; }
  if (Z.hi < 0) { hud('已经到最开始了'); return; }
  Z.hi--; zoneReplay(); hud('上一步');
}
function zoneRedo() {
  if (!Z.active) { hud('先点选一个选区'); return; }
  if (Z.hi >= Z.hist.length - 1) { hud('已经到最后一步了'); return; }
  Z.hi++; zoneReplay(); hud('下一步');
}
/* 重置：清空全部选区步骤，但不退出结构分割界面（固定选区保留） */
function zoneResetSteps() {
  if (!S.img) return;
  clearAllRegions(true);
  Z.on = true;
  Z.finalized = false;
  Z.pen = null; Z.hoverPt = null;
  Z.hoverRegion = null;
  U.stack = []; U.idx = -1;
  hideCenterToast();
  const ui = $('#zoneUI'); if (ui) ui.classList.remove('hide');
  $('#zoneLive')?.classList.add('hide');
  zoneSetTool('auto');
  zoneSyncPreview(); syncZoneBtns(); syncGenButtons(); syncCur();
  startZoneAnts(); redraw();
  hud('已重置全部选区步骤 · 固定选区保留 · 可重新点选部件');
}

/* ============================================================
   全局操作历史：Ctrl+Z 10 步，覆盖选区 / 工具 / 合并 / 固定 / 填充 / 参数
   固定选区不参与恢复，始终保留当前状态
   ============================================================ */
const U = { stack: [], idx: -1, limit: 10, busy: false };

function loadImageSrc(src) {
  return new Promise((resolve, reject) => {
    const im = new Image();
    im.onload = () => resolve(im);
    im.onerror = reject;
    im.src = src;
  });
}
function uSnapshot() {
  if (!S.W || !S.H) return null;
  return {
    on: Z.on, finalized: Z.finalized, seq: Z._seq,
    activeId: Z.active ? Z.active.id : null,
    editingId: Z.editing ? Z.editing.id : null,
    regs: Z.regions.map((r) => ({
      id: r.id, color: r.color, nameC: r.nameC, nameE: r.nameE,
      pinned: !!r.pinned,
      parts: r.parts ? r.parts.slice() : [],
      png: r.mask.toDataURL('image/png'),
      bbox: r.bbox, areaPct: r.areaPct,
      mat: r.mat ? {
        src: r.mat.img && r.mat.img.src, name: r.mat.name,
        scale: r.mat.scale, ox: r.mat.ox, oy: r.mat.oy,
        rot: r.mat.rot, opacity: r.mat.opacity, mode: r.mat.mode,
        // 撤销后必须能把「哪块面料 + 明暗」原样还原，否则面料包会掉、明暗被重置
        bright: (r.mat.bright == null ? 1 : r.mat.bright),
        category: r.mat.category, pack: r.mat.pack,
      } : null,
      // 色系替换页撤销「清除色系 / 删除选区」时要能还原原色
      grad: r.grad ? JSON.parse(JSON.stringify(r.grad)) : null,
      // 用户手改过形状：撤销后必须保留，否则「完成」时又会把抠掉的块补回来
      userEdited: !!r.userEdited,
    })),
  };
}
function uPush() {
  if (U.busy) return;
  const s = uSnapshot();
  if (!s) return;
  U.stack = U.stack.slice(0, U.idx + 1);
  U.stack.push(s);
  if (U.stack.length > U.limit) U.stack.shift();
  U.idx = U.stack.length - 1;
}
async function uApply(s) {
  if (!s || U.busy) return;
  U.busy = true;
  let loaded;
  try {
    loaded = await Promise.all(s.regs.map(async (d) => ({
      d,
      maskImg: await loadImageSrc(d.png),
      matImg: d.mat && d.mat.src ? await loadImageSrc(d.mat.src) : null,
    })));
  } catch (_) {
    U.busy = false; hud('撤销失败：图片解码出错'); return;
  }
  const pinnedNow = new Map(Z.regions.filter((r) => r.pinned).map((r) => [r.id, r]));
  const next = [];
  for (const { d, maskImg, matImg } of loaded) {
    if (pinnedNow.has(d.id)) { next.push(pinnedNow.get(d.id)); continue; }
    const r = makeRegionObj(d.id, d.color);
    r.mctx.drawImage(maskImg, 0, 0);
    r.hist = [{ t: 'image', img: maskImg }]; r.hi = 0;
    r.nameC = d.nameC; r.nameE = d.nameE;
    r.pinned = !!d.pinned;
    r.parts = d.parts ? d.parts.slice() : [];
    r.bbox = d.bbox; r.areaPct = d.areaPct;
    if (d.mat && matImg) {
      r.mat = Object.assign({}, d.mat, { img: matImg });
      r.layer = null;
    }
    r.grad = d.grad ? JSON.parse(JSON.stringify(d.grad)) : null;
    r.userEdited = !!d.userEdited;
    next.push(r);
  }
  Z.regions = next;
  Z._seq = Math.max(s.seq || 0, ...next.map((r) => r.id), 0);
  Z.on = s.on; Z.finalized = s.finalized;
  Z.editing = next.find((r) => r.id === s.editingId) || null;
  Z.editBase = Z.editing ? cloneMask(Z.editing.mask) : null;
  Z.mergeFrom = null; Z.pen = null; Z.hoverPt = null; Z.hoverRegion = null;
  setActiveRegion(next.find((r) => r.id === s.activeId) || null);
  const ui = $('#zoneUI'); if (ui) ui.classList.toggle('hide', !Z.on);
  const live = $('#zoneLive'); if (live) live.classList.toggle('hide', !Z.finalized);
  cv.classList.remove('zone-brush', 'zone-pen', 'zone-move');
  if (Z.on) zoneSetTool(Z.tool || 'auto'); else setHover(null);
  for (const r of next) {
    if (r.mat || r.grad) renderRegionLayer(r);
    zoneContourReset(r);
  }
  zoneSyncPreview(); syncGenButtons(); syncCur();
  syncPendingActive();
  startZoneAnts(); syncEditBox(); redraw();
  U.busy = false;
  hud('已撤销 · 固定选区保持不变');
}
async function uUndo() {
  if (U.busy) return;
  if (U.idx < 0) { zoneUndo(); return; }
  const s = U.stack[U.idx--];
  await uApply(s);
}
async function uRedo() {
  if (U.busy) return;
  if (U.idx >= U.stack.length - 1) { hud('已经到最后一步了'); return; }
  const s = U.stack[++U.idx];
  await uApply(s);
  hud('已重做');
}

/* ---------- 提示 / 居中提示 ---------- */
let _toastTimer = 0;
function showCenterToast(msg, sticky) {
  const t = $('#centerToast');
  if (!t) return;
  clearTimeout(_toastTimer);
  t.textContent = msg;
  t.classList.remove('hide');
  if (!sticky) _toastTimer = setTimeout(hideCenterToast, 2200);
}
function hideCenterToast() {
  const t = $('#centerToast');
  if (t) t.classList.add('hide');
}
function syncEditBox() {
  const box = $('#zoneEditBox');
  if (!box) return;
  if (!Z.editing || !Z.on || !Z.editing.bbox) { box.classList.add('hide'); return; }
  // 「编辑中」固定在底部工具栏正上方居中，不再跟随选区位置
  const bar = $('#zoneBar');
  const bh = bar ? bar.offsetHeight : 58;
  box.style.left = '50%';
  box.style.top = 'auto';
  box.style.bottom = (bh + 22) + 'px';
  box.style.transform = 'translateX(-50%)';
  box.classList.remove('hide');
}

/* ---------- 相邻判定 / 共界线联动 ---------- */
function maskAlphaData(mask, w, h) {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  const x = c.getContext('2d', { willReadFrequently: true });
  x.drawImage(mask, 0, 0, w, h);
  return x.getImageData(0, 0, w, h).data;
}
function masksAdjacent(ma, mb, precise) {
  if (!ma || !mb) return false;
  const k = Math.min(1, 420 / Math.max(S.W, S.H));
  const w = Math.max(2, Math.round(S.W * k)), h = Math.max(2, Math.round(S.H * k));
  const da = maskAlphaData(ma, w, h), db = maskAlphaData(mb, w, h);
  const R = 2, dil = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (db[(y * w + x) * 4 + 3] <= 127) continue;
      for (let dy = -R; dy <= R; dy++) {
        const yy = y + dy; if (yy < 0 || yy >= h) continue;
        for (let dx = -R; dx <= R; dx++) {
          const xx = x + dx; if (xx < 0 || xx >= w) continue;
          dil[yy * w + xx] = 1;
        }
      }
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (da[(y * w + x) * 4 + 3] > 127 && dil[y * w + x]) return true;
    }
  }
  // 合并判定要求"有一点点相邻也算"：粗采样漏掉的极细接触，再用全分辨率 1px 容差确认
  return precise ? masksTouchFull(ma, mb) : false;
}
/* 全分辨率相邻判定：只要两块 mask 有任意一个像素相接/重叠就返回 true */
function masksTouchFull(ma, mb) {
  const W = S.W, H = S.H;
  const ca = document.createElement('canvas'); ca.width = W; ca.height = H;
  const cb = document.createElement('canvas'); cb.width = W; cb.height = H;
  const ga = ca.getContext('2d', { willReadFrequently: true });
  const gb = cb.getContext('2d', { willReadFrequently: true });
  ga.drawImage(ma, 0, 0);
  gb.drawImage(mb, 0, 0);
  const da = ga.getImageData(0, 0, W, H).data;
  const db = gb.getImageData(0, 0, W, H).data;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (db[(y * W + x) * 4 + 3] <= 127) continue;
      for (let dy = -1; dy <= 1; dy++) {
        const yy = y + dy; if (yy < 0 || yy >= H) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const xx = x + dx; if (xx < 0 || xx >= W) continue;
          if (da[(yy * W + xx) * 4 + 3] > 127) return true;
        }
      }
    }
  }
  return false;
}
function regionsAdjacent(a, b, precise) {
  if (!a || !b || a === b || a.pinned || b.pinned) return false;
  if (!a.bbox || !b.bbox) return false;
  return masksAdjacent(a.mask, b.mask, precise);
}
function dilateCanvas(src, radius) {
  const c = document.createElement('canvas');
  c.width = src.width; c.height = src.height;
  const x = c.getContext('2d');
  for (let dy = -radius; dy <= radius; dy += radius || 1) {
    for (let dx = -radius; dx <= radius; dx += radius || 1) x.drawImage(src, dx, dy);
  }
  return c;
}
/* 合并两块相邻选区时，把两者 dilation 的重叠带并进结果，填平细缝，内部不再出现相邻线条 */
function bridgeMaskSeam(a, b) {
  const rad = Math.max(2, Math.round(S.W / 300));
  const da = dilateCanvas(a.mask, rad);
  const db = dilateCanvas(b.mask, rad);
  const ov = document.createElement('canvas');
  ov.width = S.W; ov.height = S.H;
  const x = ov.getContext('2d');
  x.drawImage(da, 0, 0);
  x.globalCompositeOperation = 'destination-in';
  x.drawImage(db, 0, 0);
  a.mctx.save();
  a.mctx.globalCompositeOperation = 'source-over';
  a.mctx.drawImage(ov, 0, 0);
  a.mctx.restore();
}
/* 当前选区画完后，把被它压掉/让出的部分同步给共界相邻选区（两区互不重叠） */
function zoneTransferAdjacency(r, before, add) {
  if (!r) return;
  const near = Z.regions.filter((o) => o !== r && !o.pinned && !r.pinned &&
    (masksAdjacent(r.mask, o.mask) || (before && masksAdjacent(before, o.mask))));
  if (!near.length) return;
  let delta = null;
  if (!add) {
    delta = document.createElement('canvas');
    delta.width = S.W; delta.height = S.H;
    const dc = delta.getContext('2d');
    dc.drawImage(before, 0, 0);
    dc.globalCompositeOperation = 'destination-out';
    dc.drawImage(r.mask, 0, 0);
  }
  const radius = Math.max(3, Math.round(S.W / 400));
  for (const o of near) {
    const c = o.mctx;
    c.save();
    c.globalCompositeOperation = add ? 'destination-out' : 'source-over';
    if (add) {
      c.drawImage(r.mask, 0, 0);
    } else {
      const part = document.createElement('canvas');
      part.width = S.W; part.height = S.H;
      const pc = part.getContext('2d');
      pc.drawImage(delta, 0, 0);
      pc.globalCompositeOperation = 'destination-in';
      pc.drawImage(dilateCanvas(o.mask, radius), 0, 0);
      c.drawImage(part, 0, 0);
    }
    c.restore();
    const st = maskStats(o.mask);
    o.bbox = st.bbox; o.areaPct = st.area;
    zoneContourReset(o);
  }
  zoneSyncPreview(); redraw();
}

/* ---------- 选区操作：固定 / 合并 / 编辑 ---------- */
function pickContextRegion(x, y) {
  const hit = (r) => {
    const b = r.bbox;
    if (!b || x < b[0] || y < b[1] || x >= b[2] || y >= b[3]) return false;
    try { return r.mctx.getImageData(x | 0, y | 0, 1, 1).data[3] > 127; } catch (_) { return false; }
  };
  // 固定选区优先命中，保证右键能立刻看到「解除选区」
  for (let i = Z.regions.length - 1; i >= 0; i--) {
    if (Z.regions[i].pinned && hit(Z.regions[i])) return Z.regions[i];
  }
  for (let i = Z.regions.length - 1; i >= 0; i--) {
    if (hit(Z.regions[i])) return Z.regions[i];
  }
  // 还没建成结构选区：右键直接取当前鼠标下的分割部件
  const m = pick(x, y);
  if (m) {
    uPush();
    const r = newRegion();
    r.nameC = m.nameC;
    r.parts = [m.id];
    r.color = regionColorFor(m.id);
    zonePush({ t: 'path', path: m.path, add: true });
    return r;
  }
  return null;
}
/* 仅做命中，不新建选区（合并/编辑等流程用） */
function pickRegionOnly(x, y) {
  const hit = (r) => {
    const b = r.bbox;
    if (!b || x < b[0] || y < b[1] || x >= b[2] || y >= b[3]) return false;
    try { return r.mctx.getImageData(x | 0, y | 0, 1, 1).data[3] > 127; } catch (_) { return false; }
  };
  for (let i = Z.regions.length - 1; i >= 0; i--) {
    if (Z.regions[i].pinned && hit(Z.regions[i])) return Z.regions[i];
  }
  for (let i = Z.regions.length - 1; i >= 0; i--) {
    if (hit(Z.regions[i])) return Z.regions[i];
  }
  return null;
}
/* 合并时点在两区分界线上/线附近：在容差范围内找与当前选区相邻的那一块 */
function pickMergeNeighbor(x, y, from) {
  if (!from) return null;
  const tol = Math.max(4, Math.round(S.W / 180));
  let best = null, bestD = Infinity;
  for (const r of Z.regions) {
    if (r === from || !r.bbox) continue;
    const b = r.bbox;
    if (x < b[0] - tol || y < b[1] - tol || x >= b[2] + tol || y >= b[3] + tol) continue;
    const x0 = Math.max(0, (x | 0) - tol), y0 = Math.max(0, (y | 0) - tol);
    const ww = Math.min(S.W - x0, tol * 2 + 1), hh = Math.min(S.H - y0, tol * 2 + 1);
    let hit = false;
    try {
      const d = r.mctx.getImageData(x0, y0, ww, hh).data;
      for (let i = 3; i < d.length; i += 4) { if (d[i] > 127) { hit = true; break; } }
    } catch (_) { continue; }
    if (!hit) continue;
    if (!r.pinned && !regionsAdjacent(from, r, true)) continue;
    const cx = (b[0] + b[2]) / 2, cy = (b[1] + b[3]) / 2;
    const dd = (x - cx) * (x - cx) + (y - cy) * (y - cy);
    if (dd < bestD) { bestD = dd; best = r; }
  }
  return best;
}
function toggleRegionPin(r) {
  if (!r) return;
  uPush();
  r.pinned = !r.pinned;
  if (r.pinned && Z.editing === r) {
    Z.editing = null; Z.editBase = null; Z.pen = null;
    syncEditBox(); startZoneAnts();
  }
  hud(`「${r.nameC || '选区'}」${r.pinned ? '已固定 · 编辑/合并无效，重置时保留' : '已解除固定'}`);
  redraw();
}
/* 把选区内部的「孔洞」填实：选中的部件必须整片算数，不能因为分割把
   logo / 网眼 / 内衬挖掉就在中间留一块原色。
   做法：从 bbox 四边向内 flood fill「空的」像素，剩下没被淹到的空 = 内部孔洞 → 填满。
   只在 bbox 内做，所以选区外的空白不受影响；与外部连通的缺口也不会被误填。 */
function fillMaskHoles(r) {
  if (!r || !r.mask || !r.bbox) return 0;
  const b = r.bbox;
  const w = Math.max(1, b[2] - b[0]), h = Math.max(1, b[3] - b[1]);
  if (w * h > 4e6) return 0;                       // 超大区域跳过，别卡死主线程
  let d;
  try { d = r.mctx.getImageData(b[0], b[1], w, h); } catch (_) { return 0; }
  const a = d.data;
  const solid = (i) => a[i * 4 + 3] > 127;
  const seen = new Uint8Array(w * h);
  const q = [];
  const push = (x, y) => {
    if (x < 0 || y < 0 || x >= w || y >= h) return;
    const i = y * w + x;
    if (seen[i] || solid(i)) return;
    seen[i] = 1; q.push(i);
  };
  for (let x = 0; x < w; x++) { push(x, 0); push(x, h - 1); }
  for (let y = 0; y < h; y++) { push(0, y); push(w - 1, y); }
  while (q.length) {
    const i = q.pop();
    const x = i % w, y = (i / w) | 0;
    push(x - 1, y); push(x + 1, y); push(x, y - 1); push(x, y + 1);
  }
  let n = 0;
  for (let i = 0; i < w * h; i++) {
    if (!seen[i] && !solid(i)) { a[i * 4 + 3] = 255; n++; }
  }
  if (n) r.mctx.putImageData(d, b[0], b[1]);
  return n;
}
/* 对全部选区跑一遍孔洞填充 + 重算 bbox */
function fillAllMaskHoles(regions) {
  let n = 0;
  for (const r of (regions || [])) {
    if (fillMaskHoles(r)) {
      const st = maskStats(r.mask);
      if (st && st.bbox) { r.bbox = st.bbox; r.areaPct = st.area; }
      zoneContourReset(r);
      n++;
    }
  }
  return n;
}
function mergeRegions(a, b) {
  bridgeMaskSeam(a, b);            // 先补齐两块之间的细缝，合并后不再残留相邻线条
  a.mctx.save();
  a.mctx.globalCompositeOperation = 'source-over';
  a.mctx.drawImage(b.mask, 0, 0);
  a.mctx.restore();
  a.nameC = (a.nameC || '选区') + ' + ' + (b.nameC || '选区');
  a.parts = [...new Set([...(a.parts || []), ...(b.parts || [])])];
  Z.regions = Z.regions.filter((x) => x !== b);
  if (Z.active === b) setActiveRegion(a);
  if (Z.editing === b) Z.editing = a;
  a.hist = [{ t: 'image', img: cloneMask(a.mask) }]; a.hi = 0;
  fillMaskHoles(a);                 // 两块并起来后中间夹的缝/洞一律填实
  const st = maskStats(a.mask);
  a.bbox = st.bbox; a.areaPct = st.area;
  // 合并后 bbox 变大：必须重建填充层，否则并进来的那块没颜色（画布看着"只填了一半"）
  a.layer = null;
  if (a.grad || a.mat) renderRegionLayer(a);
  zoneContourReset(a); zoneSyncPreview(); syncEditBox(); syncGenButtons(); redraw();
}
/* 「合并同色选区」用的填充指纹：色卡 stops/方向/渐变类型完全一致才算同色；
   面料页则比同一张面料图 + 同名。分割常把整片鞋面拆成皮革/网布/内衬几块，
   用户给它们填了同一个颜色，效果图却只覆盖其中一块 —— 一键把这些碎块并成一片。 */
function fillKeyOf(r) {
  if (!r) return '';
  if (isRecolorWork()) {
    if (!r.grad) return '';
    const stops = (r.grad.stops || [])
      .map((s) => `${Math.round(s.l || 0)}:${String(s.px || '').toUpperCase()}:${s.pc || ''}:${s.a == null ? 1 : s.a}`)
      .join('|');
    return `g|${r.grad.mode || ''}|${r.grad.type || ''}|${Math.round(r.grad.angle || 0)}|${stops}`;
  }
  if (!r.mat) return '';
  return `m|${imgKey(r.mat.img)}|${r.mat.name || ''}|${r.mat.category || ''}`;
}
/* 一键把当前选区与所有「同色/同面料」的其它选区合并成一个。 */
function mergeSameFill(r) {
  if (!r) return;
  if (r.pinned) { showCenterToast('固定选区不能合并', true); return; }
  const key = fillKeyOf(r);
  if (!key) {
    showCenterToast(isRecolorWork() ? '这块选区还没有填色' : '这块选区还没有面料', true);
    return;
  }
  const list = pageFilledRegions().filter((x) => x !== r && !x.pinned && fillKeyOf(x) === key);
  if (!list.length) {
    showCenterToast(isRecolorWork() ? '没有其它同色系的选区可以合并' : '没有其它同面料的选区可以合并', true);
    return;
  }
  uPush();
  for (const b of list) mergeRegions(r, b);
  // mergeRegions 会把名字串成「皮革 + 网布 + 内衬 + 中底」，太长，收口成「皮革等4块」
  const base0 = (r.nameC || '选区').split(' + ')[0];
  r.nameC = `${base0}等${list.length + 1}块`;
  r.nameE = r.nameE || base0;
  setActiveRegion(r);
  hideCenterToast();
  hud(`已把 ${list.length + 1} 块相同${isRecolorWork() ? '色系' : '面料'}的选区合并成 1 块 · 现在共 ${Z.regions.length} 个选区`);
}
function startMerge(r) {
  if (r && r.pinned) { showCenterToast('已固定区域无法编辑', true); return; }
  Z.mergeFrom = r;
  setActiveRegion(r);
  showCenterToast('请点击与该区域相邻的区域（esc取消）', true);
  hud('合并选区：请点击与该区域相邻的区域（esc取消）');
}
function handleMergePick(x, y) {
  const from = Z.mergeFrom;
  if (!from) return;
  if (from.pinned) { showCenterToast('已固定区域无法编辑', true); Z.mergeFrom = null; return; }
  // 合并点击不做"落空即新建选区"，点在分界线上时也能容差命中相邻选区
  let r = pickRegionOnly(x, y);
  if (r === from) r = null;
  if (r && r.pinned) { showCenterToast('已固定区域无法编辑', true); return; }
  if (!r || !regionsAdjacent(from, r, true)) r = pickMergeNeighbor(x, y, from);
  if (r && r.pinned) { showCenterToast('已固定区域无法编辑', true); return; }
  if (!r || !regionsAdjacent(from, r, true)) {
    showCenterToast('该区域与当前区域不相邻，请点击相邻区域（esc取消）', true);
    return;
  }
  uPush();
  mergeRegions(from, r);
  Z.mergeFrom = null;
  hideCenterToast();
  hud(`已合并「${from.nameC}」· 现在共 ${Z.regions.length} 个选区`);
}
function enterRegionEdit(r) {
  if (!r || r.pinned) { showCenterToast('选区已固定，请先解除固定'); return; }
  // 结构已点过「完成」、正在填充面料时，点画笔/橡皮/右键编辑要能回到结构编辑；
  // 改完自动重新「完成」回到填充态，不用再手动切一次。
  if (Z.finalized && !Z.on) {
    zoneEnter();
    Z._reopenFromFinal = true;
    r = Z.regions.find((x) => x.id === r.id) || r;
  }
  uPush();
  Z.editing = r;
  Z.editBase = cloneMask(r.mask);
  Z.pen = null; Z.hoverPt = null;
  Z.mergeFrom = null; hideCenterToast();
  setActiveRegion(r);
  startZoneAnts();                 // 其他选区继续保留动态虚线
  zoneSetTool('auto');
  syncEditBox(); redraw();
  hud('编辑选区：钢笔 / 画笔 / 橡皮已解锁 · 完成后点选区中间的「完成」');
}
function finishRegionEdit() {
  if (!Z.editing) return;
  uPush();
  const ed = Z.editing;
  // 固定选区优先：编辑区移进固定区时，完成时把相交部分从编辑区扣掉
  for (const p of Z.regions) {
    if (p === ed || !p.pinned || !p.mask) continue;
    ed.mctx.save();
    ed.mctx.globalCompositeOperation = 'destination-out';
    ed.mctx.drawImage(p.mask, 0, 0);
    ed.mctx.restore();
  }
  const st = maskStats(ed.mask);
  ed.bbox = st.bbox; ed.areaPct = st.area;
  // 只对「没手动改过形状」的选区补分割孔洞；用户擦掉的内部必须原样保留
  if (!ed.userEdited) fillMaskHoles(ed);
  const st2 = maskStats(ed.mask);
  if (st2.bbox) { ed.bbox = st2.bbox; ed.areaPct = st2.area; }
  zoneContourReset(ed);            // 以编辑后的区域重新生成线条，避免线条滞后/缺口
  regionContour(ed, true);
  Z.editing = null; Z.editBase = null;
  Z.pen = null; Z.hoverPt = null;
  if (!ed.bbox) {                  // 整块被固定区吃掉时移除该选区
    Z.regions = Z.regions.filter((x) => x !== ed);
    if (Z.active === ed) { Z.active = null; Z.hoverRegion = null; }
  }
  syncEditBox(); zoneSetTool('auto'); startZoneAnts(); zoneSyncPreview(); redraw();
  if (Z._reopenFromFinal) {
    Z._reopenFromFinal = false;
    zoneDone();                       // 从填充态临时进来改选区：改完自动回到填充态
    hud('编辑完成 · 已回到面料填充');
    return;
  }
  hud('编辑完成 · 动态选区已恢复');
}
function resetRegionEdit() {
  const r = Z.editing;
  if (!r) return;
  uPush();
  r.mctx.save();
  r.mctx.globalCompositeOperation = 'source-over';
  r.mctx.clearRect(0, 0, S.W, S.H);
  r.mctx.drawImage(Z.editBase, 0, 0);
  r.mctx.restore();
  r.hist = [{ t: 'image', img: cloneMask(Z.editBase) }]; r.hi = 0;
  Z.pen = null; Z.hoverPt = null;
  zoneAfterChange();
  hud('编辑状态已重置');
}

/* ---------- 结构分割工具条「结构分割」悬停重置 ---------- */
(function initZoneResetPop() {
  const btn = document.querySelector('#zoneBar [data-ztool="auto"]');
  const pop = $('#zoneResetPop');
  if (!btn || !pop) return;
  let timer = 0;
  const show = () => {
    clearTimeout(timer);
    const b = btn.getBoundingClientRect();
    pop.classList.remove('hide');           // 先显示才能量到真实高度
    const pw = pop.offsetWidth || 200, ph = pop.offsetHeight || 90;
    pop.style.left = Math.max(4, Math.min(b.left + b.width / 2 - pw / 2, innerWidth - pw - 4)) + 'px';
    pop.style.top = Math.max(4, b.top - ph - 8) + 'px';
  };
  const hideSoon = () => { clearTimeout(timer); timer = setTimeout(() => pop.classList.add('hide'), 260); };
  btn.addEventListener('mouseenter', show);
  btn.addEventListener('mouseleave', hideSoon);
  pop.addEventListener('mouseenter', () => clearTimeout(timer));
  pop.addEventListener('mouseleave', hideSoon);
  $('#zoneResetAll')?.addEventListener('click', () => {
    pop.classList.add('hide');
    zoneResetSteps();
  });
})();

/* ---------- 右键菜单 ---------- */
(function initZoneContext() {
  const menu = $('#zoneCtx');
  if (!menu) return;
  menu.addEventListener('click', (e) => {
    const b = e.target.closest('[data-zctx]');
    if (!b) return;
    const r = menu._target;
    menu.classList.add('hide');
    if (!r) return;
    const act = b.dataset.zctx;
    if (act === 'pin') toggleRegionPin(r);
    else if (act === 'merge') {
      if (r.pinned) { showCenterToast('固定选区不能合并'); return; }
      startMerge(r);
    } else if (act === 'mergeSame') {
      mergeSameFill(r);
    } else if (act === 'edit') {
      if (r.pinned) { showCenterToast('固定选区不能编辑'); return; }
      enterRegionEdit(r);
    } else if (act === 'deselect') {
      deselectRegion(r);
    } else if (act === 'delete') {
      // 固定选区也直接删除，不需要先「解除选区」
      deleteRegion(r);
    } else if (act === 'clearMat') {
      if (isRecolorWork()) {
        if (r.grad) { clearRegionGrad(r); hud(`已清除「${r.nameC || '选区'}」的色系`); }
        else hud('这个选区还没有色系');
      } else {
        if (r.mat) { clearRegionMat(r); hud(`已清除「${r.nameC || '选区'}」的面料`); }
        else hud('这个选区还没有面料');
      }
    }
  });
  document.addEventListener('pointerdown', (e) => {
    if (!menu.contains(e.target)) menu.classList.add('hide');
  }, true);
})();
function openZoneContext(e, r, mode = 'edit') {
  const menu = $('#zoneCtx');
  if (!menu) return;
  menu._target = r;
  menu._mode = mode;
  const pin = menu.querySelector('[data-zctx="pin"]');
  if (pin) pin.textContent = r.pinned ? '解除选区' : '固定选区';
  menu.querySelectorAll('[data-zctx="merge"], [data-zctx="edit"]').forEach((b) => {
    b.classList.toggle('disabled', !!r.pinned);
  });
  // 完成后的填充阶段保留「合并选区」：分割常把整片鞋面切碎（皮革/网布/内衬各一块），
  // 填色只覆盖点中的那一小块。用户需要能在填充阶段把这些碎块合并成整片再填色。
  // 「固定 / 编辑 / 取消选区」仍只在结构阶段出现。
  menu.querySelectorAll('[data-zctx="pin"], [data-zctx="edit"]').forEach((b) => {
    b.classList.toggle('hide', mode === 'final');
  });
  menu.querySelector('[data-zctx="merge"]')?.classList.remove('hide');
  // 填充阶段（final）才出现「合并同色/同面料」：分割把整片鞋面拆成皮革/网布/内衬，
  // 这些碎块填了同一个颜色后应能一键并成一块，否则效果图只覆盖其中一小块。
  const sameBtn = menu.querySelector('[data-zctx="mergeSame"]');
  if (sameBtn) {
    const canSame = (mode === 'final' || Z.finalized) && !!fillKeyOf(r) && !r.pinned;
    sameBtn.classList.toggle('hide', !canSame);
    sameBtn.textContent = isRecolorWork() ? '合并同色选区' : '合并同面料选区';
  }
  menu.querySelector('[data-zctx="delete"]')?.classList.remove('disabled');  // 固定选区同样可删
  menu.querySelector('[data-zctx="deselect"]')?.classList.toggle('hide', mode === 'final');
  const clearBtn = menu.querySelector('[data-zctx="clearMat"]');
  if (clearBtn) {
    clearBtn.textContent = isRecolorWork() ? '清除色系' : '清除面料';
    clearBtn.classList.toggle('hide', mode !== 'final');
  }
  menu.style.left = Math.min(e.clientX + 6, innerWidth - 150) + 'px';
  menu.style.top = Math.min(e.clientY + 6, innerHeight - 260) + 'px';
  menu.classList.remove('hide');
}

/* 右键「取消选区」：只清掉当前选中状态，不删选区本身。
 * 虚线整条去掉；鼠标重新移到该选区上才临时高亮出来，点击后再选中则常驻。
 * 设 deselectGuard，避免右键菜单关闭时鼠标还停在原处被误认为「重新选中」；
 * 必须鼠标再次移动（zonePointerMove）后点击才会选中。 */
function deselectRegion(r) {
  if (!r) return;
  // 完成后的填充阶段：「取消选区」= 整个选区连同面料一起删除，删后不可再悬停/选中
  if (Z.finalized) { deleteRegionFinal(r); return; }
  setActiveRegion(null);
  Z.hoverRegion = null;
  Z.hoverDeselected = null;        // 刚取消时鼠标还压在上面，不能立刻把线画回来
  Z.editing = null; Z.editBase = null; Z.pen = null; Z.hoverPt = null;
  Z.mergeFrom = null;
  hideCenterToast();
  syncEditBox();
  r.deselected = true;             // 虚线隐藏，直到鼠标重新悬停
  Z.deselectGuard = true;
  redraw();
  hud(`已取消选区「${r.nameC || '选区'}」· 虚线已去除，鼠标移回该位置才高亮，点击可重新选中`);
}

/* 右键「删除选区」统一入口：结构分割中、填充完成后都能删，
   固定选区不需要先解除固定；两种情况都走同一套 uPush 快照撤销。 */
function deleteRegion(r) {
  if (!r) return;
  if (Z.finalized) deleteRegionFinal(r);
  else deleteRegionEditing(r);
}
/* 结构分割阶段删除：清掉选区本身 + 当前编辑/选中态，可撤销恢复 */
function deleteRegionEditing(r) {
  if (!r || Z.finalized) return;
  uPush();
  const nm = r.nameC || '选区';
  const wasActive = Z.active === r;
  const wasEditing = Z.editing === r;
  Z.regions = Z.regions.filter((x) => x !== r);
  if (wasActive) setActiveRegion(null);      // 连带清 Z.mask/Z.hist 等当前选区状态
  if (wasEditing) { Z.editing = null; Z.editBase = null; }
  Z.hoverRegion = null;
  Z.hoverDeselected = null;
  Z.deselectGuard = false;
  Z.mergeFrom = null;
  S.press = null;
  hideCenterToast();
  syncEditBox();
  zoneSyncPreview();
  syncGenButtons();
  syncCur();
  redraw();
  hud(`已删除选区「${nm}」· 可撤销恢复`);
}
/* 填充阶段删除整个选区（含面料/mask/虚线），一次可撤销操作。
   删除后 pickRegion 不再命中，鼠标悬停也不会再选中它。 */
function deleteRegionFinal(r) {
  if (!r) return;
  uPush();
  const nm = r.nameC || '选区';
  const hadStyle = isRecolorWork() ? !!r.grad : !!r.mat;
  Z.regions = Z.regions.filter((x) => x !== r);
  Z.hoverRegion = null;
  Z.hoverDeselected = null;
  Z.deselectGuard = false;
  Z.editing = null; Z.editBase = null; Z.pen = null; Z.hoverPt = null;
  Z.mergeFrom = null;
  setActiveRegion(null);
  S.press = null;
  hideCenterToast();
  syncEditBox();
  zoneSyncPreview();
  syncFillProgress();
  syncGenButtons();
  syncCur();
  startZoneAnts();
  redraw();
  hud(`已删除选区「${nm}」${hadStyle ? (isRecolorWork() ? '及其色系' : '及其面料') : ''} · 可撤销恢复`);
}

/* ---------- 钢笔模式弹窗（点击钢笔按钮时显示在按钮上方，开关互斥） ---------- */
(function initPenMode() {
  const pop = $('#penModePop');
  if (!pop) return;
  const sync = () => {
    pop.querySelectorAll('[data-penadd]').forEach((x) => {
      x.classList.toggle('on', (x.dataset.penadd === '1') === Z.penAdd);
    });
  };
  pop._show = () => {
    const btn = document.querySelector('#zoneBar [data-ztool="pen"]');
    if (!btn) return;
    sync();
    pop.classList.remove('hide');
    const b = btn.getBoundingClientRect();
    const pw = pop.offsetWidth, ph = pop.offsetHeight;
    pop.style.left = Math.max(8, Math.min(b.left + b.width / 2 - pw / 2, innerWidth - pw - 8)) + 'px';
    pop.style.top = Math.max(8, b.top - ph - 8) + 'px';
  };
  pop.addEventListener('click', (e) => {
    const b = e.target.closest('[data-penadd]');
    if (!b) return;
    Z.penAdd = b.dataset.penadd === '1';
    sync();                       // 开关互斥：打开一个，另一个自动关闭
    zoneSetTool('pen');
    hud(`钢笔：${Z.penAdd ? '增加' : '减去'}选区${Z.editing ? '' : ' · 需先进入编辑选区状态'}`);
  });
  document.addEventListener('pointerdown', (e) => {
    if (!pop.contains(e.target) && e.target.closest('[data-ztool="pen"]') === null) pop.classList.add('hide');
  }, true);
})();

/* ---------- 统计 / 边缘 / 叠加 ---------- */
function maskStats(mask) {
  if (!mask) return { area: 0, bbox: null };
  const k = Math.min(1, 900 / Math.max(S.W, S.H));
  const w = Math.max(1, Math.round(S.W * k)), h = Math.max(1, Math.round(S.H * k));
  if (_zs.width !== w || _zs.height !== h) { _zs.width = w; _zs.height = h; }
  const c = _zs.getContext('2d', { willReadFrequently: true });
  c.setTransform(1, 0, 0, 1, 0, 0);
  c.clearRect(0, 0, w, h);
  c.drawImage(mask, 0, 0, w, h);
  const d = c.getImageData(0, 0, w, h).data;
  let x0 = 1e9, y0 = 1e9, x1 = -1, y1 = -1, n = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (d[(y * w + x) * 4 + 3] > 127) {
        n++;
        if (x < x0) x0 = x; if (x > x1) x1 = x;
        if (y < y0) y0 = y; if (y > y1) y1 = y;
      }
    }
  }
  if (!n) return { area: 0, bbox: null };
  const inv = 1 / k;
  return {
    area: (n / (w * h)) * 100,
    bbox: [
      clamp(Math.floor(x0 * inv), 0, S.W), clamp(Math.floor(y0 * inv), 0, S.H),
      clamp(Math.ceil((x1 + 1) * inv), 0, S.W), clamp(Math.ceil((y1 + 1) * inv), 0, S.H),
    ],
  };
}

/* 选区轮廓：marching squares 从 mask 提取边界，连成折线后画成虚线结构 */
function zoneStats() { return maskStats(Z.active ? Z.active.mask : null); }

function zoneContourReset(r) {
  const list = r ? [r] : Z.regions;
  for (const x of list) {
    if (!x || !x._ct) continue;
    x._ct.paths = null;
    x._ct.dirty = true;
    x._ct.at = 0;
    x._tint = null;
  }
}
/* mask 改了立即让线条跟随区域变化 */
function zoneContourTouch() {
  if (Z.active && Z.active._ct) Z.active._ct.paths = null;
}

function regionContour(r, force) {
  if (!r || !r.mask || !S.W || !S.H) return null;
  const ct = r._ct;
  const now = performance.now();
  // 只在 mask 变过时重算；涂改过程中节流到 55ms，既跟手又不卡
  if (!force && ct.paths && !ct.dirty) return ct.paths;
  if (!force && ct.paths && now - ct.at < 55) return ct.paths;

  const k = Math.min(1, 480 / Math.max(S.W, S.H));
  const w = Math.max(2, Math.round(S.W * k)), h = Math.max(2, Math.round(S.H * k));
  const gw = w + 2, gh = h + 2;      // 外扩 1px，贴边 / 反选的选区也能闭合
  if (ct.gw !== gw || ct.gh !== gh || ct.w !== w) {
    ct.w = w; ct.h = h;
    ct.gw = gw; ct.gh = gh;
    ct.canvas = document.createElement('canvas');
    ct.canvas.width = gw; ct.canvas.height = gh;
    ct.ctx = ct.canvas.getContext('2d', { willReadFrequently: true });
  }
  const c = ct.ctx;
  c.setTransform(1, 0, 0, 1, 0, 0);
  c.clearRect(0, 0, gw, gh);
  c.drawImage(r.mask, 1, 1, w, h);
  let d;
  try { d = c.getImageData(0, 0, gw, gh).data; } catch (_) { return ct.paths; }
  const alpha = (x, y) => d[(y * gw + x) * 4 + 3];
  const on = (x, y) => alpha(x, y) > 127;

  const segs = [];
  const push = (p, q) => segs.push([p, q]);
  const top = (x, y) => [x + 0.5, y];
  const right = (x, y) => [x + 1, y + 0.5];
  const bottom = (x, y) => [x + 0.5, y + 1];
  const left = (x, y) => [x, y + 0.5];

  for (let y = 0; y < gh - 1; y++) {
    for (let x = 0; x < gw - 1; x++) {
      const a = on(x, y), b = on(x + 1, y), cc = on(x + 1, y + 1), dd = on(x, y + 1);
      const idx = (a ? 8 : 0) | (b ? 4 : 0) | (cc ? 2 : 0) | (dd ? 1 : 0);
      if (idx === 0 || idx === 15) continue;
      switch (idx) {
        case 1: case 14: push(left(x, y), bottom(x, y)); break;
        case 2: case 13: push(bottom(x, y), right(x, y)); break;
        case 3: case 12: push(left(x, y), right(x, y)); break;
        case 4: case 11: push(top(x, y), right(x, y)); break;
        case 6: case 9: push(top(x, y), bottom(x, y)); break;
        case 7: case 8: push(left(x, y), top(x, y)); break;
        case 5:                                   // TR+BL 对角：按中心是否连通决定
          if ((alpha(x, y) + alpha(x + 1, y) + alpha(x + 1, y + 1) + alpha(x, y + 1)) / 4 > 127) {
            push(top(x, y), left(x, y)); push(bottom(x, y), right(x, y));
          } else {
            push(top(x, y), right(x, y)); push(left(x, y), bottom(x, y));
          }
          break;
        case 10:                                  // TL+BR 对角
          if ((alpha(x, y) + alpha(x + 1, y) + alpha(x + 1, y + 1) + alpha(x, y + 1)) / 4 > 127) {
            push(top(x, y), right(x, y)); push(left(x, y), bottom(x, y));
          } else {
            push(top(x, y), left(x, y)); push(bottom(x, y), right(x, y));
          }
          break;
      }
    }
  }
  if (!segs.length) { ct.paths = []; ct.at = now; ct.dirty = false; return ct.paths; }

  // 线段首尾接成折线，虚线才能沿轮廓连续流动
  const key = (p) => Math.round(p[0] * 2) + ',' + Math.round(p[1] * 2);
  const adj = new Map();
  segs.forEach((s, i) => {
    for (let e = 0; e < 2; e++) {
      const kk = key(s[e]);
      let arr = adj.get(kk);
      if (!arr) adj.set(kk, arr = []);
      arr.push({ i, e });
    }
  });
  const used = new Uint8Array(segs.length);
  const paths = [];
  const sx = S.W / w, sy = S.H / h;

  for (let i = 0; i < segs.length; i++) {
    if (used[i]) continue;
    used[i] = 1;
    const pts = [segs[i][0], segs[i][1]];
    const startKey = key(pts[0]);
    const walk = (dir) => {
      for (let guard = 0; guard <= segs.length; guard++) {
        const endPt = dir > 0 ? pts[pts.length - 1] : pts[0];
        const cand = (adj.get(key(endPt)) || []).find((o) => !used[o.i]);
        if (!cand) return;
        used[cand.i] = 1;
        const nxt = segs[cand.i][1 - cand.e];
        if (dir > 0) {
          pts.push(nxt);
          if (key(nxt) === startKey) return;      // 闭环回到起点
        } else {
          pts.unshift(nxt);
        }
      }
    };
    walk(1);
    walk(-1);
    const p = new Path2D();
    p.moveTo((pts[0][0] - 1) * sx, (pts[0][1] - 1) * sy);
    for (let j = 1; j < pts.length; j++) p.lineTo((pts[j][0] - 1) * sx, (pts[j][1] - 1) * sy);
    paths.push(p);
  }
  ct.paths = paths;
  ct.at = now;
  ct.dirty = false;
  return paths;
}

function zoneContour(force) {
  return Z.active ? regionContour(Z.active, force) : null;
}

/* ---------- 动态虚线（蚂蚁线） ---------- */
/* 是否要跑动态虚线：编辑阶段有未填选区就跑；填充阶段即使全部填完，
   只要点了选区也要继续跑，让选中选区的加粗虚线保持流动。 */
function zoneAntsNeeded() {
  if (!(Z.on || Z.finalized)) return false;
  if (Z.regions.some((r) => !r.mat)) return true;
  return Z.finalized && !!Z.active;
}
function startZoneAnts() {
  if (Z._antsRaf) return;
  if (!zoneAntsNeeded()) return;
  const tick = (t) => {
    Z._antsRaf = 0;
    if (!zoneAntsNeeded()) return;
    if (t - Z._antsAt >= 70) {
      Z._antsAt = t;
      Z.ants = (Z.ants + 1) % 1000;
      redraw();
    }
    Z._antsRaf = requestAnimationFrame(tick);
  };
  Z._antsRaf = requestAnimationFrame(tick);
}

function stopZoneAnts() {
  if (Z._antsRaf) { cancelAnimationFrame(Z._antsRaf); Z._antsRaf = 0; }
}

/* 编辑模式的灰色斜线底纹（与画布同尺寸坐标系复用） */
let _zHatch = null, _zHatchTile = 0;
function zoneHatchPattern() {
  const tile = Math.max(14, Math.round(S.W / 50));
  if (_zHatch && _zHatchTile === tile) return _zHatch;
  const c = document.createElement('canvas');
  c.width = c.height = tile;
  const x = c.getContext('2d');
  // 用平行四边形条带铺满，跨 tile 首尾相接，斜线没有缺口/断缝
  const bw = Math.max(4, tile / 3);
  x.fillStyle = 'rgba(230,230,240,1)';
  for (let o = -tile; o <= tile * 2; o += tile) {
    x.beginPath();
    x.moveTo(o, 0);
    x.lineTo(o + bw, 0);
    x.lineTo(o + bw - tile, tile);
    x.lineTo(o - tile, tile);
    x.closePath();
    x.fill();
  }
  _zHatch = ctx.createPattern(c, 'repeat');
  _zHatchTile = tile;
  return _zHatch;
}

/* redraw() 里调用：每个选区独立颜色 + 动态虚线 */
function drawZoneOverlay() {
  if (!(Z.on || Z.finalized) || !Z.regions.length) return;
  const dashOn = Math.max(6, S.W / 120), dashOff = Math.max(4, S.W / 180);
  for (const r of Z.regions) {
    if (!r.bbox) {
      const st = maskStats(r.mask);
      r.bbox = st && st.bbox; r.areaPct = st ? st.area : 0;
    }
    if (!r.bbox) continue;
    const active = r === Z.active;
    const filled = !!r.mat;
    // 填充阶段（退出结构分割后）点选区也要明显高亮
    const selHi = Z.finalized && active;
    /* 取消选区后：整条虚线去掉，不再画静态/压暗版；只有鼠标重新移到该选区上
       才临时把虚线高亮出来，移开又消失。重新点击选中后恢复常驻虚线。 */
    const hoveredD = r.deselected && Z.hoverDeselected === r;
    const lineVisible = !r.deselected || active || Z.editing === r || hoveredD;
    ctx.save();
    // 选中 / 固定选集：色块与该选区线条同色，固定选区 30% 透明
    // 完成后的填充阶段（selHi）：不再画色块，只靠加粗动态虚线高亮，避免遮住面料
    if (!selHi && (active || r.pinned || hoveredD)) {
      let a = Z.editing === r ? 0.33 : (r.pinned ? 0.3 : 0.18);
      if (hoveredD) a = 0.18;
      ctx.globalAlpha = a;
      ctx.drawImage(regionTint(r), 0, 0);
      ctx.globalAlpha = 1;
    }
    const paths = regionContour(r);
    if (lineVisible && paths && paths.length) {
      // 所有选区统一一条「结构分割粗虚线」，不再按固定 / 填充 / 编辑切换线型
      // 填充阶段选中的选区：线更粗、柔光更强，点击后高亮更明显
      const lw = Math.max(2, S.W / 520) * (selHi ? 1.8 : 1);
      ctx.lineCap = 'butt';
      // 虚线高亮：统一满不透明 + 同色柔光，颜色更醒目
      ctx.globalAlpha = 1;
      ctx.strokeStyle = r.color;
      ctx.lineWidth = lw;
      ctx.shadowColor = r.color;
      ctx.shadowBlur = Math.max(6, S.W / 130) * (selHi ? 2 : 1);
      ctx.setLineDash([dashOn, dashOff]);
      // 填充阶段点选的选区始终流动（用户要的动态高亮）；固定 / 正在编辑的线条静止
      ctx.lineDashOffset = (selHi || hoveredD || (!r.pinned && !filled && Z.editing !== r))
        ? -Z.ants : 0;
      for (const p of paths) ctx.stroke(p);
      ctx.shadowBlur = 0;           // 柔光只作用于虚线，别带到斜线 / 文字
      ctx.shadowColor = 'transparent';
      ctx.setLineDash([]);
      ctx.lineDashOffset = 0;
    }
    // 编辑中：区域盖一层灰色斜线（底色不变）
    if (Z.editing === r) {
      const hp = regionContour(r);
      if (hp && hp.length) {
        const clip = new Path2D();
        for (const p of hp) clip.addPath(p);
        ctx.save();
        ctx.clip(clip, 'evenodd');
        ctx.globalAlpha = 0.2;      // 斜线透明度 +80%（不透明度 100%→20%），不遮底下面料
        ctx.fillStyle = zoneHatchPattern();
        ctx.fillRect(r.bbox[0], r.bbox[1], r.bbox[2] - r.bbox[0], r.bbox[3] - r.bbox[1]);
        ctx.restore();
      }
    }
    // 固定选区：正中间标「已固定」，解除后消失
    if (r.pinned) {
      const cx = (r.bbox[0] + r.bbox[2]) / 2, cy = (r.bbox[1] + r.bbox[3]) / 2;
      ctx.font = `700 ${Math.max(6, S.W / 110)}px sans-serif`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.lineWidth = Math.max(2, S.W / 520);
      ctx.strokeStyle = 'rgba(8,8,10,.8)';
      ctx.strokeText('已固定', cx, cy);
      ctx.fillStyle = r.color;
      ctx.fillText('已固定', cx, cy);
    }
    ctx.restore();
  }

  // 钢笔路径预览
  if (Z.on && Z.pen && Z.pen.length) {
    const lw = Math.max(1, S.W / 900);
    ctx.lineWidth = lw;
    ctx.strokeStyle = '#fff';
    ctx.setLineDash([6 * S.W / 1024, 5 * S.W / 1024]);
    ctx.beginPath();
    ctx.moveTo(Z.pen[0][0], Z.pen[0][1]);
    for (let i = 1; i < Z.pen.length; i++) ctx.lineTo(Z.pen[i][0], Z.pen[i][1]);
    if (Z.hoverPt) ctx.lineTo(Z.hoverPt[0], Z.hoverPt[1]);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = '#cbff2e';
    ctx.strokeStyle = '#101014';
    for (const [px, py] of Z.pen) {
      ctx.beginPath(); ctx.arc(px, py, Math.max(3, S.W / 320), 0, Math.PI * 2);
      ctx.fill(); ctx.stroke();
    }
  }
}

function zoneHasPoint(x, y) {
  if (!Z.mctx) return false;
  try { return Z.mctx.getImageData(x | 0, y | 0, 1, 1).data[3] > 127; } catch (_) { return false; }
}

function zoneAfterChange() {
  const r = Z.active;
  if (r) {
    r.hist = Z.hist;
    r.hi = Z.hi;
    const st = maskStats(r.mask);
    r.bbox = st && st.bbox;
    r.areaPct = st ? st.area : 0;
    zoneContourReset(r);
  }
  zoneSyncPreview();
  syncZoneBtns();
  startZoneAnts();
  redraw();
}

/* ---------- 预览 ---------- */
function zoneSyncPreview(st) {
  const c = Z.prev;
  if (!c) return;
  const p = c.getContext('2d');
  const w = c.width, h = c.height;
  p.setTransform(1, 0, 0, 1, 0, 0);
  p.fillStyle = '#08080a';
  p.fillRect(0, 0, w, h);
  if (!S.img || !Z.regions.length) return;
  const k = Math.min(w / S.W, h / S.H);
  const dw = S.W * k, dh = S.H * k;
  const dx = (w - dw) / 2, dy = (h - dh) / 2;
  p.globalAlpha = 0.45;
  p.drawImage(S.img, dx, dy, dw, dh);
  p.globalAlpha = 1;
  for (const r of Z.regions) {
    if (!r.areaPct) continue;
    p.globalAlpha = r === Z.active ? 0.8 : 0.5;
    p.drawImage(r.mask, dx, dy, dw, dh);
  }
  p.globalAlpha = 1;
  const s = st || zoneStats();
  const meta = $('#zonePrevMeta');
  if (meta) {
    const total = Z.regions.length;
    const done = Z.regions.filter((r) => r.mat).length;
    meta.textContent = Z.finalized
      ? `${done}/${total} 已填`
      : ((s && s.area ? s.area.toFixed(2) : '0.00') + '%');
  }
}

/* ---------- 工具切换 ---------- */
function zoneSetTool(t) {
  Z.tool = t;
  Z.pen = null;
  const bar = $('#zoneBar');
  if (bar) bar.querySelectorAll('[data-ztool]').forEach((b) => b.classList.toggle('on', b.dataset.ztool === t));
  if (t !== 'auto') setHover(null);
  if (t !== 'brush' && t !== 'eraser') hideBrushGhost();
  cv.classList.remove('zone-brush', 'zone-pen', 'zone-move');
  if (t === 'brush' || t === 'eraser') cv.classList.add('zone-brush');
  else if (t === 'pen') cv.classList.add('zone-pen');
  else if (t === 'move') cv.classList.add('zone-move');
  redraw();
}

function syncZoneBtns() {
  // 撤销/重做按钮已按需求删除；保留函数体，避免改动所有调用点。
  // 快捷键 Ctrl+Z / Ctrl+Shift+Z 仍可撤销/重做。
  /* 色系替换页：结构分割没点「完成」前，自定义色系工具不可用 */
  const btn = $('#btnCustomCW');
  if (btn) {
    const ok = Z.finalized && !Z.on;
    btn.disabled = !ok;
    btn.classList.toggle('disabled', !ok);
    btn.title = ok ? '提取色系替换 · 渐变色系替换' : '请先完成结构分割，再使用自定义色系';
  }
}

/* ---------- 视图 ---------- */
function zoneApplyView() {
  cv.style.transform = (Z.view.z === 1 && !Z.view.x && !Z.view.y)
    ? '' : `translate(${Z.view.x}px,${Z.view.y}px) scale(${Z.view.z})`;
}
/* 滚轮一帧可能连发多次：累积缩放因子，一个 rAF 只写一次 transform，
   避免每个 wheel 事件都触发布局/合成导致放大时掉帧。 */
let _zoomRaf = 0, _zoomAcc = 1;
function zoneZoomStep(f, cx, cy) {
  _zoomAcc *= f;
  if (_zoomRaf) return;
  _zoomRaf = requestAnimationFrame(() => {
    _zoomRaf = 0;
    const factor = _zoomAcc; _zoomAcc = 1;
    const nz = clamp(Z.view.z * factor, 0.2, 8);
    const k = nz / Z.view.z;
    Z.view.x *= k; Z.view.y *= k;
    Z.view.z = nz;
    zoneApplyView();
    refreshBrushGhost();       // 缩放后范围圈直径按新显示比例重算
  });
}
function zoneFit() {
  if (_zoomRaf) { cancelAnimationFrame(_zoomRaf); _zoomRaf = 0; _zoomAcc = 1; }
  Z.view = { z: 1, x: 0, y: 0 }; zoneApplyView(); refreshBrushGhost();
}
function zoneOne() {
  if (_zoomRaf) { cancelAnimationFrame(_zoomRaf); _zoomRaf = 0; _zoomAcc = 1; }
  const r = cv.getBoundingClientRect();
  if (!r.width) return;
  const baseW = r.width / Z.view.z;
  Z.view.z = clamp(cv.width / baseW, 0.2, 8);
  Z.view.x = 0; Z.view.y = 0;
  zoneApplyView(); refreshBrushGhost();
}

/* ---------- 填充 / 导出 ---------- */
/* 单个选区渲染层：面料平铺 + 渐变色 × 选区 alpha */
function renderRegionLayer(r) {
  if (!r || !r.bbox || (!r.mat && !r.grad)) return;
  const b = r.bbox;
  const w = Math.max(1, b[2] - b[0]), h = Math.max(1, b[3] - b[1]);
  if (!r.layer) r.layer = document.createElement('canvas');
  const L = r.layer;
  if (L.width !== w || L.height !== h) { L.width = w; L.height = h; }
  const c = L.getContext('2d');
  c.setTransform(1, 0, 0, 1, 0, 0);
  c.clearRect(0, 0, w, h);
  /* 两页画布独立，各自只有本页的填充；若旧快照里同时带着 mat+grad，
     按当前页面决定叠放顺序，保证显示的一定是本页内容。 */
  const drawMat = () => {
    const mat = r.mat;
    if (!mat) return;
    c.save();
    c.translate(-b[0], -b[1]);
    c.globalAlpha = (mat.opacity == null) ? 1 : mat.opacity;
    if (mat.rot) {
      c.translate(mat.ox, mat.oy);
      c.rotate(mat.rot * Math.PI / 180);
      c.translate(-mat.ox, -mat.oy);
    }
    if (mat.mode === 'single') drawSingle(c, mat);
    else drawTiled(c, mat, b[0], b[1], b[2], b[3]);
    c.restore();
  };
  /* 选区渐变：直接画到 layer，末尾统一用 mask 裁到选区形状 */
  const drawGrad = () => {
    if (!r.grad || !r.grad.stops || !r.grad.stops.length) return;
    c.save();
    c.translate(-b[0], -b[1]);
    const hs = r.grad.handles;
    let g;
    if (hs && hs.start && hs.end) {
      if (r.grad.type === 'radial') {
        const x0 = hs.start[0], y0 = hs.start[1];
        const rr = Math.max(1, Math.hypot(hs.end[0] - x0, hs.end[1] - y0));
        g = c.createRadialGradient(x0, y0, 0, x0, y0, rr);
      } else {
        g = c.createLinearGradient(hs.start[0], hs.start[1], hs.end[0], hs.end[1]);
      }
    } else {
      const rad = (r.grad.angle || 90) * Math.PI / 180;
      const dx = Math.sin(rad), dy = -Math.cos(rad);
      const cx = (b[0] + b[2]) / 2, cy = (b[1] + b[3]) / 2;
      const len = (Math.abs(dx) * (b[2] - b[0]) + Math.abs(dy) * (b[3] - b[1])) / 2;
      g = c.createLinearGradient(cx - dx * len, cy - dy * len, cx + dx * len, cy + dy * len);
    }
    /* 中心点占比：把色标位置按中心点重排（并在 50% 处补插值色），拉动中心点就能改两侧占比 */
    gradMappedStops(r.grad.stops, (r.grad.center == null ? 0.5 : r.grad.center)).forEach((s) => {
      const l = Math.max(0, Math.min(1, (s.l || 0) / 100));
      const hex = String(s.px || '#000000').replace('#', '');
      const n = parseInt(hex.length === 3 ? hex.split('').map((x) => x + x).join('') : hex, 16) || 0;
      const rr = (n >> 16) & 255, gg = (n >> 8) & 255, bb = n & 255;
      const a = s.a == null ? 1 : s.a;
      g.addColorStop(l, a >= 1 ? ('#' + hex) : ('rgba(' + rr + ',' + gg + ',' + bb + ',' + a + ')'));
    });
    c.fillStyle = g;
    c.fillRect(b[0], b[1], w, h);
    c.restore();
  };
  if (isRecolorWork()) { drawMat(); drawGrad(); }   // 色系页：渐变在最上
  else { drawGrad(); drawMat(); }                    // 面料页：面料在最上
  c.globalCompositeOperation = 'destination-in';   // 乘上选区 alpha
  c.drawImage(r.mask, b[0], b[1], w, h, 0, 0, w, h);
  c.globalCompositeOperation = 'source-over';
}

function fillRegion(r, img, name, category) {
  if (!r || !img) return false;
  uPush();
  if (!r.bbox) {
    const st = maskStats(r.mask);
    r.bbox = st && st.bbox; r.areaPct = st ? st.area : 0;
  }
  if (!r.bbox) { hud('这个选区是空的'); return false; }
  const b = r.bbox;
  const w = Math.max(1, b[2] - b[0]), h = Math.max(1, b[3] - b[1]);
  const short = Math.min(img.width, img.height);
  const scale = clamp((Math.min(w, h) * 0.45) / short, GEO_MIN, GEO_MAX);
  const tw = img.width * scale, th = img.height * scale;
  r.mat = {
    img, scale,
    ox: b[0] + w / 2 - tw / 2,
    oy: b[1] + h / 2 - th / 2,
    rot: 0, opacity: 1, bright: 1, mode: 'repeat',
    name: name || img.__name || '', category: category || img.__cat || '',
    pack: img.__pack || '',
    // 2026-12-09 编织标记：面料库条目显式给了就原样带到生图请求（后端 braid 字段）
    braid: (typeof img.__braid === 'boolean') ? img.__braid : undefined,
  };
  renderRegionLayer(r);
  const total = Z.regions.length;
  const done = Z.regions.filter((x) => x.mat).length;
  hud(`已填充「${r.nameC || '选区'}」← ${name || '面料'} · ${done}/${total}`);
  const next = Z.regions.find((x) => !x.mat);
  if (next) setActiveRegion(next);
  zoneSyncPreview();
  syncGenButtons();
  syncCur();
  startZoneAnts();
  redraw();
  if (done === total) {
    hud(`全部 ${total} 个选区已填面料 · 可继续调整图案数值`);
  }
  return true;
}

/* 图案替换 / 材质替换：把图案或材质铺进选区。数据仍走 r.mat（复用平铺/缩放/旋转/明暗渲染），
   但打上 __pat 标记，与面料填充的普通 mat 做硬隔离，两页的 mat 永不互相计数。
   材质替换页复用同一套 __pat 数据链路，仅文案改为「材质」。 */
function fillPatternRegion(r, img, name) {
  if (!r || !img) return false;
  uPush();
  if (!r.bbox) {
    const st = maskStats(r.mask);
    r.bbox = st && st.bbox; r.areaPct = st ? st.area : 0;
  }
  if (!r.bbox) { hud('这个选区是空的'); return false; }
  const b = r.bbox;
  const w = Math.max(1, b[2] - b[0]), h = Math.max(1, b[3] - b[1]);
  const short = Math.min(img.width, img.height);
  /* 图案页：同一只鞋的所有选区共用同一个「母题绝对尺寸」——以最大选区的短边为基准。
     旧写法按各自选区短边的 45% 定 scale：鞋头/眼片这种小选区会被整体缩小，
     母题只有侧帮的一半大，看上去就是「鞋头图案变密、图案变形」。
     单选区时 refShort == 自己的短边，行为与旧版完全一致。 */
  let refShort = Math.min(w, h);
  try {
    const rs = (typeof Z !== 'undefined' && Z.regions) ? Z.regions : [];
    for (const rr of rs) {
      if (!rr || rr === r) continue;
      let bb2 = rr.bbox;
      if (!bb2 && rr.mask) {
        const st2 = maskStats(rr.mask);
        if (st2 && st2.bbox) { rr.bbox = st2.bbox; rr.areaPct = st2.area; }
        bb2 = st2 && st2.bbox;
      }
      if (!bb2) continue;
      refShort = Math.max(refShort, Math.min(
        Math.max(1, bb2[2] - bb2[0]), Math.max(1, bb2[3] - bb2[1])));
    }
  } catch (e) { /* 拿不到其它选区就只按本区算，保持旧行为 */ }
  const scale = clamp((refShort * 0.45) / short, GEO_MIN, GEO_MAX);
  const tw = img.width * scale, th = img.height * scale;
  // 透明 PNG → single（贴花，只画不透明图元）；满底 JPG/PNG → repeat（无缝平铺）。
  // 原来这里硬编码 'repeat'，透明图也被当小样拼缝平铺，是「白底铺满选区」的根因之一。
  const hasA = srcHasAlpha(img);
  const isMat = isMaterialWork();
  const noun = isMat ? '材质' : '图案';
  r.mat = {
    img, scale,
    ox: b[0] + w / 2 - tw / 2,
    oy: b[1] + h / 2 - th / 2,
    rot: 0, opacity: 1, bright: 1,
    mode: hasA ? 'single' : 'repeat',
    hasAlpha: hasA,              // 供 groupPayload 下发到后端
    name: name || img.__name || noun, category: noun,
    // 材质库预埋提示词：跟着这一组的材质一起送，后端优先用它
    prompt: img.__prompt || '',
    // 纯文字材质：后端据此只发 原图 + 选区 mask + 文字，不送小样/铺图锚点
    // （仅材质替换页成立；图案页共用这个函数，但 isMat 为 false，永不带上）
    textOnly: isMat && !!img.__text_only,
    // 透明标记：仅材质库显式标 translucent 的条目为 true，实心材质不会被误判
    translucent: !!img.__translucent,
    pack: '',
    __pat: true,                 // 图案替换 / 材质替换页共用标记（隔离墙）
  };
  r.grad = null;                 // 图案/材质页只认图片填充，清掉任何跨页残留
  renderRegionLayer(r);
  const total = Z.regions.length;
  const done = Z.regions.filter((x) => x.mat && x.mat.__pat).length;
  hud(`已把${noun}填入「${r.nameC || '选区'}」← ${name || noun} · ${done}/${total}`);
  const next = Z.regions.find((x) => !(x.mat && x.mat.__pat));
  if (next) setActiveRegion(next);
  zoneSyncPreview();
  syncGenButtons();
  syncCur();
  startZoneAnts();
  redraw();
  if (done === total) {
    // 全部填满后没有「下一个待填选区」了，必须把当前选区设为选中态，
    // 否则 targets() 为空，缩放/旋转/明暗三根滑块会一直是禁用（值显示「—」）。
    setActiveRegion(r);
    syncCur();
    hud(`全部 ${total} 个选区已填入${noun} · 可继续调整缩放/旋转/透明度`);
  }
  // 透明底只要大致效果：不再自动跑 AI，本地快速预览（translucent 标记）已覆盖这一步。
  // 其他材质的行为与之前完全一致。
  return true;
}

function clearRegionMat(r) {
  if (!r || !r.mat) return;
  uPush();
  r.mat = null; r.layer = null;
  zoneSyncPreview();
  syncGenButtons();
  startZoneAnts();
  redraw();
}
/* 色系替换页右键「清除色系」：只去掉该选区的色系，不删选区本身 */
function clearRegionGrad(r) {
  if (!r || !r.grad) return;
  uPush();
  r.grad = null; r.layer = null;
  zoneSyncPreview();
  syncGenButtons();
  syncCur();
  startZoneAnts();
  redraw();
}

/* 点「完成」后：鼠标悬停/点击选区 */
function pickRegion(x, y) {
  for (let i = Z.regions.length - 1; i >= 0; i--) {
    const r = Z.regions[i];
    const b = r.bbox;
    if (!b) continue;
    if (x < b[0] || y < b[1] || x >= b[2] || y >= b[3]) continue;
    try {
      if (r.mctx.getImageData(x | 0, y | 0, 1, 1).data[3] > 127) return r;
    } catch (_) { /* ignore */ }
  }
  return null;
}

function clearRegionHover() {
  if (Z.hoverRegion) { Z.hoverRegion = null; redraw(); }
}

function syncFillProgress() {
  const tip = $('#zoneLive');
  if (!tip) return;
  if (!Z.finalized) { tip.classList.add('hide'); return; }
  const total = Z.regions.length;
  const done = Z.regions.filter((r) => r.mat).length;
  tip.classList.remove('hide');
  const txt = $('#zoneLiveTxt');
  if (txt) {
    txt.textContent = total === 0
      ? '没有选区了 · 重新点「结构分割」选一块'
      : (done >= total
        ? `全部 ${total} 个选区已填面料 · 可以调整图案 / 生成成片`
        : `填充进度 ${done}/${total} · 点虚线选区 + 点待填充面料（顺序随意）`);
  }
}

/* 对比用的「原图」：只画上传的鞋图，绝不混入填色层与选区虚线。
   cleanCanvasDataURL() 只是藏掉虚线，画布上仍有面料层，不能当原图用。 */
function originalDataURL() {
  const c = document.createElement('canvas');
  c.width = S.W; c.height = S.H;
  const g = c.getContext('2d');
  if (S.img) g.drawImage(S.img, 0, 0, S.W, S.H);
  return c.toDataURL('image/png');
}

/* 权重直传用的「视觉锚点」：只画原图 + 各选区已经按 scale/rot/bright/opacity
   实时渲染好的面料层，不带任何虚线/高亮。后端一个像素都不改，原样发给生图模型，
   让模型照抄选区里的面料、图案大小、角度和明暗，而不是靠文字猜。 */
function filledPreviewDataURL() {
  if (!S.W || !S.H) return null;
  try {
    const c = document.createElement('canvas');
    c.width = S.W; c.height = S.H;
    const g = c.getContext('2d');
    if (S.img) g.drawImage(S.img, 0, 0, S.W, S.H);
    for (const m of S.masks) {
      if (m.mat && m.layer && m.layer.width) g.drawImage(m.layer, m.bbox[0], m.bbox[1]);
    }
    for (const r of Z.regions) {
      if ((r.mat || r.grad) && r.layer && r.layer.width) g.drawImage(r.layer, r.bbox[0], r.bbox[1]);
    }
    return c.toDataURL('image/png');
  } catch (_) { return null; }
}

/* 导出时临时藏掉选区高亮，避免下载图带上彩色虚线 */
function cleanCanvasDataURL(type) {
  const fin = Z.finalized, on = Z.on;
  Z.finalized = false; Z.on = false; redraw();
  let url;
  try { url = cv.toDataURL(type || 'image/png'); }
  finally { Z.finalized = fin; Z.on = on; redraw(); }
  return url;
}

function zoneDownload() {
  const r = Z.active || Z.regions.find((x) => x.areaPct);
  if (!r || !r.bbox) { hud('还没有选区，先圈一块'); return; }
  const b = r.bbox;
  const w = b[2] - b[0], h = b[3] - b[1];
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  const p = c.getContext('2d');
  p.drawImage(S.img, b[0], b[1], w, h, 0, 0, w, h);
  p.globalCompositeOperation = 'destination-in';
  p.drawImage(r.mask, b[0], b[1], w, h, 0, 0, w, h);
  downloadDataURL(c.toDataURL('image/png'), `抠图选区-${stamp()}.png`);
  hud('已下载抠图结果');
}

/* ---------- 进入 / 退出 ---------- */
function zoneEnter() {
  if (!S.img) { hud('先上传鞋图，再进结构分割'); return; }
  if (!zoneEnsure()) return;
  // 已完成也可以再点「结构分割」返回编辑；已有选区与填充保留
  Z.finalized = false;
  Z.on = true;
  Z.editing = null; Z.editBase = null; Z.mergeFrom = null;
  hideCenterToast();
  Z.deselectGuard = false;
  Z.hoverDeselected = null;
  S.sel.clear(); S.lockId = null; S.hoverId = null;
  const ui = $('#zoneUI');
  if (ui) ui.classList.remove('hide');
  const live = $('#zoneLive'); if (live) live.classList.add('hide');
  setHover(null);
  zoneSetTool('auto');
  zoneSyncPreview();
  syncZoneBtns();
  syncPendingActive();
  syncPatternFillBtn();
  startZoneAnts();
  redraw();
  hud('结构分割：悬停看结构虚线 · 单击替换当前选区 · Shift+单击新增一个选区（不同颜色）');
}

function zoneExit(clear, keepPinned) {
  Z.on = false;
  Z._reopenFromFinal = false;
  hideBrushGhost();
  Z.hoverDeselected = null;
  Z.pen = null; Z.hoverPt = null;
  Z.editing = null; Z.editBase = null; Z.mergeFrom = null;
  hideCenterToast();
  const ui = $('#zoneUI'); if (ui) ui.classList.add('hide');
  const live = $('#zoneLive'); if (live) live.classList.add('hide');
  cv.classList.remove('zone-brush', 'zone-pen', 'zone-move');
  setHover(null);
  if (clear) zoneResetAll(keepPinned);
  else stopZoneAnts();
  syncEditBox();
  syncPendingActive();
  syncPatternFillBtn();
  redraw();
}

/* 点「完成」：锁定结构，进入逐个选区的面料填充 */
function zoneDone() {
  if (!Z.on) return;
  Z._reopenFromFinal = false;      // 不论从哪条路完成，临时编辑标记都作废
  for (const r of Z.regions) {
    // 自动分割出来的内部孔洞（logo / 网眼 / 内衬）补实；但用户用橡皮擦掉的内部
    // 是他明确要删的内容，点「完成」必须保留，不能再补回去。
    if (!r.userEdited) fillMaskHoles(r);
    const st = maskStats(r.mask);
    r.bbox = st && st.bbox;
    r.areaPct = st ? st.area : 0;
    zoneContourReset(r);
  }
  Z.regions = Z.regions.filter((r) => !!r.bbox);
  if (!Z.regions.length) { hud('还没有选区，先点选部件或圈一块区域'); return; }
  // 结构分割里固定的选区，点完成后一律自动解除固定
  for (const r of Z.regions) r.pinned = false;
  Z.on = false; Z.finalized = true;
  Z.editing = null; Z.editBase = null; Z.mergeFrom = null;
  hideCenterToast();
  Z.deselectGuard = false;
  Z.hoverDeselected = null;
  setActiveRegion(null);
  Z.hoverRegion = null;
  const ui = $('#zoneUI'); if (ui) ui.classList.add('hide');
  setHover(null);
  cv.classList.remove('zone-brush', 'zone-pen', 'zone-move');
  syncFillProgress();
  zoneSyncPreview();
  syncGenButtons();
  syncCur();
  syncEditBox();
  syncPendingActive();
  startZoneAnts();
  redraw();
  hud(`结构已完成 · ${Z.regions.length} 个选区 · 点虚线选区再点待填充面料（顺序随意）`);
}

/* ---------- 完成后的填充 / 图案调整 ---------- */
function finalizePointerMove(e) {
  if (Z.deselectGuard) Z.deselectGuard = false;
  const p = toImg(e);
  if (S.press && S.press.r && S.press.r.mat) {
    const r = S.press.r;
    const dx = p.x - S.press.x, dy = p.y - S.press.y;
    if (!S.press.moved && Math.hypot(dx, dy) > 3) S.press.moved = true;
    if (S.press.moved) {
      r.mat.ox = S.press.ox + dx;
      r.mat.oy = S.press.oy + dy;
      renderRegionLayer(r);
      redraw();
      cv.style.cursor = 'grabbing';
      return;
    }
  }
  const r = pickRegion(p.x, p.y);
  if (r !== Z.hoverRegion) { Z.hoverRegion = r; redraw(); }
  // 取消过选区的虚线只在鼠标重新悬停时临时出现
  const hd = r && r.deselected ? r : null;
  if (Z.hoverDeselected !== hd) { Z.hoverDeselected = hd; redraw(); }
  cv.style.cursor = !r ? 'default' : (r.mat ? 'grab' : 'crosshair');
}

function finalizePointerDown(e) {
  if (e.button !== 0) return;
  e.preventDefault();
  if (Z.deselectGuard) { hud('先把鼠标移到选区上，再点击即可重新选中'); return; }
  const p = toImg(e);
  const r = pickRegion(p.x, p.y);
  if (!r) {
    setActiveRegion(null);
    clearRegionHover();
    redraw();
    hud(isRecolorWork() ? '点虚线选区，再到色系库/主色窗选色即可应用'
      : (isPatternWork() ? '点虚线选区，再点图案库里的图案即可填入' : '点虚线选区，再点待填充面料'));
    return;
  }
  // 待填充不再自动按顺序填充：点选区只做选中，款式由右侧待填充列表手动挑选
  setActiveRegion(r);
  Z.hoverRegion = r;
  if (r.mat) {
    uPush();
    S.press = { x: p.x, y: p.y, r, ox: r.mat.ox, oy: r.mat.oy, moved: false };
    try { cv.setPointerCapture(e.pointerId); } catch (_) {}
  }
  syncCur();
  redraw();
  if (isPatternWork()) {
    const noun = isMaterialWork() ? '材质' : '图案';
    hud(`已选中「${r.nameC || '选区'}」${r.mat && r.mat.__pat ? ` · 拖拽移动${noun} · 滚轮缩放` : ` · 点右侧${noun}库里的${noun}填入`}`);
  } else {
    hud((S.pendingQueue || []).length
      ? `已选中「${r.nameC || '选区'}」· 在右侧待填充里挑一款填进来（不会自动按顺序）`
      : `已选中「${r.nameC || '选区'}」${r.mat ? ' · 拖拽移动图案 · 滚轮缩放' : ' · 点待填充面料填充'}`);
  }
}

function endRegionPress() {
  if (!S.press) return;
  S.press = null;
  cv.style.cursor = '';
}

/* ---------- 指针交互 ---------- */
function zonePointerDown(e) {
  if (e.button !== 0) return;
  e.preventDefault();
  const p = toImg(e);
  if (Z.mergeFrom) { handleMergePick(p.x, p.y); return; }
  if (S.spaceDown || Z.tool === 'move') {
    Z._pan = { x: e.clientX, y: e.clientY, ox: Z.view.x, oy: Z.view.y };
    cv.classList.add('panning');
    try { cv.setPointerCapture(e.pointerId); } catch (_) {}
    return;
  }
  if (Z.tool === 'auto') {
    if (Z.deselectGuard) { hud('先把鼠标移到选区上，再点击即可重新选中'); return; }
    const m = pick(p.x, p.y);
    // 编辑某个选区期间，其他选区一律锁死：不能点选、不能新建、不能右键。
    // 只有点「完成」（finishRegionEdit）才解锁，避免编辑中途误切到别的区域。
    if (Z.editing) {
      const nm = Z.editing.nameC || '选区';
      const owner = m ? regionByPart(m.id) : null;
      if (!owner) {
        showCenterToast(`正在编辑「${nm}」· 这里不属于当前选区`);
        hud(`「${nm}」编辑中 · 该位置不属于当前选区，用画笔涂抹补充后点「完成」`);
        return;
      }
      if (owner !== Z.editing) {
        showCenterToast(`正在编辑「${nm}」· 点「完成」后才能操作其他选区`);
        hud(`「${nm}」编辑中 · 先点选区中间的「完成」`);
        return;
      }
    }
    if (!m) {
      setHover(null);
      hud('这里没识别到部件 · 用画笔涂抹或钢笔圈选');
      return;
    }
    // 同一结构区域反复点击：沿用原选区与颜色，不再新建、不再换色
    const owner = regionByPart(m.id);
    if (owner) {
      setActiveRegion(owner);
      Z.hoverRegion = owner;
      hud(owner.pinned
        ? `「${owner.nameC || '选区'}」已固定 · 右键可解除固定`
        : `已选中「${owner.nameC || '选区'}」· 共 ${Z.regions.length} 个选区`);
      redraw();
      return;
    }
    // 点击未归属的部件：保留已有选区（编辑过 / 合并过的成果不会被冲掉），直接新增
    uPush();
    const r = newRegion();
    r.nameC = m.nameC;
    r.parts = [m.id];
    r.color = regionColorFor(m.id);   // 同一结构固定用同一颜色
    zonePush({ t: 'path', path: m.path, add: true });
    const st = zoneStats();
    hud(`选中「${m.nameC} ${m.nameE}」· 共 ${Z.regions.length} 个选区 · 当前 ${(st && st.area ? st.area : 0).toFixed(2)}%`);
    return;
  }
  if (Z.tool === 'brush' || Z.tool === 'eraser') {
    if (!Z.editing || Z.editing.pinned) { showCenterToast('请进入编辑选区状态后使用'); return; }
    setActiveRegion(Z.editing);
    uPush();
    Z._strokeBefore = cloneMask(Z.mask);
    Z._stroke = [[p.x, p.y]];
    Z._strokeAdd = Z.tool === 'brush';
    Z._adjAt = 0;
    zonePaintStroke(Z._stroke, Z.brush, Z._strokeAdd);
    redraw();
    try { cv.setPointerCapture(e.pointerId); } catch (_) {}
    return;
  }
  if (Z.tool === 'pen') {
    if (!Z.editing || Z.editing.pinned) { showCenterToast('请进入编辑选区状态后使用'); return; }
    setActiveRegion(Z.editing);
    if (!Z.pen) Z.pen = [];
    // 点回起点附近 = 闭合
    if (Z.pen.length > 2) {
      const [sx, sy] = Z.pen[0];
      if (Math.hypot(p.x - sx, p.y - sy) < Math.max(12, S.W / 90)) { zonePenCommit(); return; }
    }
    Z.pen.push([p.x, p.y]);
    redraw();
    return;
  }
}

function zonePointerMove(e) {
  if (Z.deselectGuard) Z.deselectGuard = false;   // 鼠标已移动，允许下一次点击重新选中
  if (Z.tool === 'brush' || Z.tool === 'eraser') showBrushGhost(e.clientX, e.clientY);
  else hideBrushGhost();
  const p = toImg(e);
  if (Z._pan) {
    Z.view.x = Z._pan.ox + (e.clientX - Z._pan.x);
    Z.view.y = Z._pan.oy + (e.clientY - Z._pan.y);
    zoneApplyView();
    return;
  }
  if (Z._stroke) {
    const last = Z._stroke[Z._stroke.length - 1];
    if (Math.hypot(p.x - last[0], p.y - last[1]) < 1.5) return;
    const seg = [last, [p.x, p.y]];
    zonePaintStroke(seg, Z.brush, Z._strokeAdd);
    Z._stroke.push([p.x, p.y]);
    // 相邻选区随线条编辑实时让位/补位，不等松手或「完成」
    const now = performance.now();
    if (Z._strokeBefore && (!Z._adjAt || now - Z._adjAt > 90)) {
      Z._adjAt = now;
      zoneTransferAdjacency(Z.active, Z._strokeBefore, Z._strokeAdd);
    }
    redraw();
    return;
  }
  if (Z.tool === 'auto') {
    const m = pick(p.x, p.y);
    const owner = m ? regionByPart(m.id) : null;
    // 编辑期间只允许悬停高亮当前选区，否则别的部件看着像能点
    if (Z.editing) {
      setHover(owner === Z.editing ? m.id : null, e);
      if (Z.hoverDeselected) { Z.hoverDeselected = null; redraw(); }
      return;
    }
    setHover(m ? m.id : null, e);
    // 取消过的选区：只有鼠标压回它上面，虚线才临时高亮。
    // 用 mask 命中而不是 parts，画笔/钢笔自圈出来的选区同样能被重新悬停到。
    const hovered = pickRegion(p.x, p.y);
    const hd = hovered && hovered.deselected ? hovered : null;
    if (Z.hoverDeselected !== hd) { Z.hoverDeselected = hd; redraw(); }
    return;
  }
  if (Z.tool === 'pen' && Z.pen) { Z.hoverPt = [p.x, p.y]; redraw(); }
}

function zonePenHover(v) { Z.hoverPt = v; redraw(); }

function zonePointerUp() {
  if (Z._pan) { Z._pan = null; cv.classList.remove('panning'); return; }
  if (Z._stroke) {
    const pts = Z._stroke, add = Z._strokeAdd, before = Z._strokeBefore;
    Z._stroke = null; Z._strokeBefore = null;
    // 画笔/橡皮改过形状 → 完成时不得把用户擦掉的内部再补回来
    if (Z.active) Z.active.userEdited = true;
    zonePush({ t: 'stroke', pts, w: Z.brush, add }, true);
    if (before && Z.active) zoneTransferAdjacency(Z.active, before, add);
  }
}

function zonePenCommit() {
  if (!Z.pen || Z.pen.length < 3) { Z.pen = null; Z.hoverPt = null; redraw(); return; }
  if (!Z.editing || Z.editing.pinned) {
    Z.pen = null; Z.hoverPt = null; redraw();
    showCenterToast('请进入编辑选区状态后使用');
    return;
  }
  setActiveRegion(Z.editing);
  const path = new Path2D();
  path.moveTo(Z.pen[0][0], Z.pen[0][1]);
  for (let i = 1; i < Z.pen.length; i++) path.lineTo(Z.pen[i][0], Z.pen[i][1]);
  path.closePath();
  const add = Z.penAdd;
  const before = cloneMask(Z.mask);
  Z.pen = null; Z.hoverPt = null;
  uPush();
  if (Z.active) Z.active.userEdited = true;   // 钢笔手改形状，完成时尊重结果
  zonePush({ t: 'path', path, add });
  zoneTransferAdjacency(Z.active, before, add);
  hud(`已按「${add ? '增加' : '减去'}选区」合成路径 · 相邻选区已同步`);
}

/* ---------- 画笔范围预览圈 ----------
 * 圈直径 = 涂抹直径（位图像素）× 实际显示比例，所以圈的最外沿就是真实涂抹边界，
 * 所见即所得；画出画布之外的部分不算在圈里。
 * 实际显示比例 = 画布元素显示宽度 / 位图宽度，getBoundingClientRect 已含 CSS 收缩
 * 与视图缩放（transform），用它一个比值即可，不能只乘 Z.view.z。 */
let brushGhostShown = false, brushGhostPt = { x: 0, y: 0 };
function brushScreenScale() {
  const r = cv.getBoundingClientRect();
  if (!r.width || !cv.width) return 1;
  return r.width / cv.width;
}
function showBrushGhost(x, y) {
  const el = $('#brushGhost');
  if (!el) return;
  brushGhostPt = { x, y };
  const d = Math.max(6, Z.brush || 28) * brushScreenScale();
  el.style.width = el.style.height = d.toFixed(1) + 'px';
  el.style.left = x + 'px';
  el.style.top = y + 'px';
  el.classList.remove('hide');
  brushGhostShown = true;
}
/* 只挪位置、不改直径：空格拖动画布时画布在动、鼠标位置即圈位置，
   fixed 定位的圈要跟着鼠标走，但不能因为 view 缩放而被重算尺寸。 */
function moveBrushGhost(x, y) {
  if (!brushGhostShown) return;
  brushGhostPt = { x, y };
  const el = $('#brushGhost');
  if (!el) return;
  el.style.left = x + 'px';
  el.style.top = y + 'px';
}
function hideBrushGhost() {
  $('#brushGhost')?.classList.add('hide');
  brushGhostShown = false;
}
function refreshBrushGhost() {
  if (brushGhostShown) showBrushGhost(brushGhostPt.x, brushGhostPt.y);
}

/* ---------- 绑定 ---------- */
(function initZone() {
  const ui = $('#zoneUI');
  if (!ui) return;

  ui.addEventListener('click', (e) => {
    const toolBtn = e.target.closest('[data-ztool]');
    if (toolBtn) {
      const t = toolBtn.dataset.ztool;
      // 画笔 / 橡皮：不必先去右键菜单找「编辑」。当前有选中选区时直接进入编辑态，
      // 点一下工具就能在画布上涂抹；没有选区才提示先选。
      if (t === 'brush' || t === 'eraser') {
        if (!Z.editing) {
          const r = Z.active || Z.hoverRegion || null;
          if (!r || r.pinned) {
            showCenterToast(r && r.pinned ? '选区已固定，请先解除固定' : '先在画布上点选一个选区，再使用画笔/橡皮');
            return;
          }
          enterRegionEdit(r);
          hud(`已进入「${r.nameC || '选区'}」编辑 · 直接涂抹即可，完成后点选区中间的「完成」`);
        }
        zoneSetTool(t);
        return;
      }
      if (t === 'pen') {
        const pop = $('#penModePop');
        if (pop && !pop.classList.contains('hide')) { pop.classList.add('hide'); return; }
        zoneSetTool('pen');
        if (pop && pop._show) pop._show();
        return;
      }
      if (t === 'invert') {
        if (!Z.active) ensureActiveRegion();
        if (Z.active.pinned) { showCenterToast('固定选区不能反选'); return; }
        uPush();
        Z.active.userEdited = true;      // 反选是用户主动改形状，完成后不再补洞
        zonePush({ t: 'invert' });
        hud('已反选当前选区 · 虚线随选区更新');
        return;
      }
      zoneSetTool(t);
      return;
    }
    const eb = e.target.closest('[data-zedit]');
    if (eb) {
      if (eb.dataset.zedit === 'done') finishRegionEdit();
      else resetRegionEdit();
      return;
    }
    const act = e.target.closest('[data-zact]');
    if (act) {
      const a = act.dataset.zact;
      if (a === 'reset') zoneResetSteps();
      else if (a === 'download') zoneDownload();
      else if (a === 'done') zoneDone();
      return;
    }
    const zv = e.target.closest('[data-zview]');
    if (zv) {
      const v = zv.dataset.zview;
      if (v === 'in') zoneZoomStep(1.2);
      else if (v === 'out') zoneZoomStep(1 / 1.2);
      else if (v === 'fit') zoneFit();
      else if (v === 'one') zoneOne();
      return;
    }
    const lb = e.target.closest('[data-zlive]');
    if (lb) {
      if (lb.dataset.zlive === 'edit') { $('#zoneLive')?.classList.add('hide'); zoneEnter(); }
      else { zoneExit(true); $('#zoneLive')?.classList.add('hide'); }
    }
  });

  // 编辑浮层不在 #zoneUI 内，单独绑定「完成 / 重置」
  const editBox = $('#zoneEditBox');
  if (editBox) editBox.addEventListener('click', (e) => {
    const b = e.target.closest('[data-zedit]');
    if (!b) return;
    if (b.dataset.zedit === 'done') finishRegionEdit();
    else resetRegionEdit();
  });

  const brush = $('#zBrush'), bv = $('#zBrushVal');
  let brushDragging = false;
  const syncBrush = () => {
    Z.brush = parseInt(brush.value, 10) || 28;
    if (bv) bv.textContent = Z.brush;
    const min = parseInt(brush.min, 10) || 6, max = parseInt(brush.max, 10) || 160;
    const pct = ((Z.brush - min) / (max - min)) * 100;
    brush.style.setProperty('--p', pct.toFixed(1) + '%');
    refreshBrushGhost();                  // 拉杆数值变化时范围圈实时跟着变
  };
  /* 拉杆只在自己的区域内响应拖动：上下各放宽 12px、左右各 6px 作为可拖动范围。
     一旦指针离开这个范围就立刻结束拖动，不会因为拖远把数值拽到两端。 */
  const brushHitRect = () => {
    const r = brush.getBoundingClientRect();
    return { l: r.left - 6, r: r.right + 6, t: r.top - 12, b: r.bottom + 12 };
  };
  const brushValueFromX = (x) => {
    const r = brush.getBoundingClientRect();
    const k = 6;                                   // 滑块半径：两端留出行程
    const span = Math.max(1, r.width - k * 2);
    const t = Math.min(1, Math.max(0, (x - r.left - k) / span));
    const min = parseInt(brush.min, 10) || 6, max = parseInt(brush.max, 10) || 160;
    return Math.round(min + t * (max - min));
  };
  const endBrushDrag = () => {
    if (!brushDragging) return;
    brushDragging = false;
    hideBrushGhost();
  };
  if (brush) {
    brush.addEventListener('input', syncBrush);    // 键盘方向键等原生路径
    brush.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return;
      e.preventDefault();                          // 关掉原生拖动，改由区域内自绘拖动
      brushDragging = true;
      try { brush.setPointerCapture(e.pointerId); } catch (_) {}
      brush.value = String(brushValueFromX(e.clientX));
      syncBrush();
      showBrushGhost(e.clientX, e.clientY);
    });
    brush.addEventListener('pointermove', (e) => {
      if (!brushDragging) return;
      const h = brushHitRect();
      if (e.clientX < h.l || e.clientX > h.r || e.clientY < h.t || e.clientY > h.b) {
        endBrushDrag();                            // 拖出拉杆区域 → 立即停止接管
        return;
      }
      brush.value = String(brushValueFromX(e.clientX));
      syncBrush();
      showBrushGhost(e.clientX, e.clientY);
    });
    brush.addEventListener('pointerup', endBrushDrag);
    brush.addEventListener('pointercancel', endBrushDrag);
    brush.addEventListener('lostpointercapture', endBrushDrag);
    syncBrush();
  }

  const fold = $('#zpFold');
  if (fold) fold.addEventListener('click', () => {
    const box = $('#zonePrevBox');
    if (!box) return;
    box.classList.toggle('fold');
    fold.textContent = box.classList.contains('fold') ? '+' : '−';
  });

  const toolZone = $('#toolZone');
  if (toolZone) toolZone.addEventListener('click', () => {
    if (Z.on) { zoneDone(); return; }   // 编辑中再点 = 完成；已完成再点 = 返回编辑
    zoneEnter();
  });

  // 键盘：Enter 闭合钢笔 / Esc 退出 / Ctrl+Z 撤销 / [ ] 调笔刷
  window.addEventListener('keydown', (e) => {
    if (genAnimActive()) return;              // 生成加载中：画布/结构分割快捷键锁定
    if (e.key === 'Escape') {
      $('#penModePop')?.classList.add('hide');
      $('#zoneResetPop')?.classList.add('hide');
      $('#zoneCtx')?.classList.add('hide');
      if (Z.mergeFrom) {
        Z.mergeFrom = null; hideCenterToast();
        hud('已取消合并选区'); return;
      }
    }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
      const tag = e.target && e.target.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || (e.target && e.target.isContentEditable)) return;
      e.preventDefault();
      if (e.shiftKey) uRedo(); else uUndo();
      return;
    }
    if (!Z.on && !Z.finalized) return;
    if (e.key === 'Enter' && Z.on && Z.tool === 'pen') { zonePenCommit(); e.preventDefault(); return; }
    if (e.key === 'Escape') {
      if (Z.on && Z.pen) { Z.pen = null; redraw(); return; }
      if (Z.on) { zoneExit(false); hud('已退出结构分割（选区保留）'); return; }
      return;
    }
    if (!Z.on) return;
    if (e.key === '[') { if (brush) { brush.value = Math.max(6, Z.brush - 6); syncBrush(); } }
    if (e.key === ']') { if (brush) { brush.value = Math.min(160, Z.brush + 6); syncBrush(); } }
  });

  // 双击闭合钢笔
  cv.addEventListener('dblclick', () => {
    if (Z.on && Z.tool === 'pen' && Z.pen && Z.pen.length > 2) zonePenCommit();
  });

  syncZoneBtns();
  syncGenButtons();   // 初始就把三处生成按钮设为正确的锁定态（避免看着能点、点了没反应）
})();

/* ================================================================
   双页面：面料填充 / 色系替换
   两个页面共用中间画布（cv/S/Z），右栏各自一套、互不互通。
   切换时用快照保存当前页的完整工作状态，恢复目标页，做到「切换不丢」。
   ================================================================ */
function _imgToUrl(im) {
  if (!im) return null;
  try {
    if (im.tagName === 'IMG' && im.src) return im.src;
    const c = document.createElement('canvas');
    c.width = im.naturalWidth || im.width || 1;
    c.height = im.naturalHeight || im.height || 1;
    c.getContext('2d').drawImage(im, 0, 0);
    return c.toDataURL('image/png');
  } catch (_) { return null; }
}
function _urlToImg(url) {
  return new Promise((res) => {
    if (!url) return res(null);
    const im = new Image();
    im.onload = () => res(im);
    im.onerror = () => res(null);
    im.src = url;
  });
}

/* 上传过程中用户切到了别的页：把新图只写进「发起页」的快照，绝不碰当前页。
 * 新图 = 新坐标系，所以该页原有的分割/选区/填充按原流程一并作废。 */
function stashShoeToPage(page, W, H, dataUrl, note) {
  if (page !== 'original' && page !== 'recolor' && page !== 'pattern' && page !== 'material') return;
  const base = pageSnapshots[page] || {};
  pageSnapshots[page] = {
    ...base,
    W, H,
    shoeUrl: dataUrl, lastDataUrl: dataUrl, imageId: null,
    lastResult: null, cmpAfter: null, cmpBases: [], cmpIdx: 0, cmpPos: 50,
    resultVisible: false, cmpVisible: false,
    shoeMode: 'single', shoeMeta: `${W}×${H}${note || ''}`,
    pendingQueue: [], refUrl: null, refPendingName: null,
    masks: [], sel: [], canvasUrl: null, hasImage: true,
    Z: {
      on: false, finalized: false,
      tool: (base.Z && base.Z.tool) || 'auto', brush: (base.Z && base.Z.brush) || 28,
      _seq: 0, penAdd: true,
      view: { z: 1, x: 0, y: 0 }, regions: [], activeId: null,
    },
    quality: base.quality || '2k',
  };
}

/* 保存当前页面工作状态（纯数据，含所有 canvas 的 dataURL）
 * 两个板块彻底分开：上传鞋图 / 结构分割 / 选区 / 面料 / 色系 / 结果，全部按页存快照。
 * 切页时先 capture 当前页，切到目标页时 restore 目标页自己的快照；目标页没用过就是空白。 */
function capturePage() {
  const regions = (Z.regions || []).map((r) => {
    let maskUrl = null;
    try { maskUrl = r.mask ? r.mask.toDataURL('image/png') : null; } catch (_) {}
    let mat = null;
    if (r.mat) {
      mat = {
        imgUrl: _imgToUrl(r.mat.img),
        scale: r.mat.scale, ox: r.mat.ox, oy: r.mat.oy,
        rot: r.mat.rot, opacity: r.mat.opacity, bright: r.mat.bright,
        mode: r.mat.mode, name: r.mat.name, category: r.mat.category,
        pack: r.mat.pack,
        pat: !!r.mat.__pat,
        // 2026-12-08：这几个字段决定材质页是否走纯文字（不送参考小样）。
        // 以前没存，切页恢复后 prompt 丢失 → 后端退回送参考图 → AI 照抄材质小样
        // 的纹理（金色鞋跟出现玳瑁黑斑）。必须跟页面快照一起走。
        prompt: r.mat.prompt || '',
        textOnly: !!r.mat.textOnly,
        hasAlpha: !!r.mat.hasAlpha,
        translucent: !!r.mat.translucent,
      };
    }
    return {
      id: r.id, color: r.color, nameC: r.nameC, nameE: r.nameE,
      bbox: r.bbox, areaPct: r.areaPct, pinned: r.pinned, parts: r.parts || [],
      maskUrl, mat,
      // 色系页的填充内容，必须跟本页走
      grad: r.grad ? JSON.parse(JSON.stringify(r.grad)) : null,
      // 手改过形状的标记也要跟页走：丢了它，「完成」会再把抠掉的块补回来
      userEdited: !!r.userEdited,
    };
  });
  /* 机器结构分割结果（S.masks）也要跟页面走：否则切页后旧页的轮廓仍能命中点击 */
  const masks = (S.masks || []).map((m) => ({
    id: m.id, nameC: m.nameC, nameE: m.nameE, classId: m.classId, color: m.color,
    pts: (m.pts || []).map((p) => [p[0], p[1]]), areaPct: m.areaPct, bbox: m.bbox,
  }));
  let canvasUrl = null;
  try { if (S.img) canvasUrl = cv.toDataURL('image/png'); } catch (_) {}
  return {
    W: S.W, H: S.H,
    shoeUrl: _imgToUrl(S.img),
    lastDataUrl: S.lastDataUrl,
    imageId: S.imageId,
    lastResult: S.lastResult,
    cmpAfter: S.cmpAfter,
    cmpBases: (S.cmpBases || []).map((b) => ({ src: b.src, label: b.label })),
    cmpIdx: S.cmpIdx, cmpPos: S.cmpPos,
    resultTitle: $('#resultTitle')?.textContent || '',
    resultInfo: $('#resultInfo')?.textContent || '',
    resultVisible: !$('#result')?.classList.contains('hide'),
    cmpVisible: !$('#cmp')?.classList.contains('hide'),
    shoeMode: S.shoeMode,
    pendingQueue: (S.pendingQueue || []).map((m) => ({
      imgUrl: _imgToUrl(m.img), name: m.name,
    })),
    refPendingName: S.refPendingMat ? S.refPendingMat.name : null,
    showOutline: S.showOutline, showLabels: S.showLabels,
    masks, sel: [...(S.sel || [])], refUrl: _imgToUrl(S.refImg),
    Z: {
      on: Z.on, finalized: Z.finalized, tool: Z.tool, brush: Z.brush,
      _seq: Z._seq, penAdd: Z.penAdd,
      view: { z: Z.view.z, x: Z.view.x, y: Z.view.y },
      regions,
      activeId: Z.active ? Z.active.id : null,
    },
    canvasUrl,
    hasImage: !!S.img,
    shoeMeta: $(pageMetaSel())?.textContent || '',
    quality: getQuality(),
  };
}

/* 从快照恢复工作状态 */
function pageMasksFrom(list) {
  return (list || []).map((m, i) => {
    const pts = (m.pts || []).map((p) => [p[0], p[1]]);
    const p = new Path2D();
    if (pts.length > 2) {
      p.moveTo(pts[0][0], pts[0][1]);
      for (let k = 1; k < pts.length; k++) p.lineTo(pts[k][0], pts[k][1]);
      p.closePath();
    }
    return {
      id: m.id == null ? i : m.id,
      nameC: m.nameC, nameE: m.nameE, classId: m.classId,
      color: m.color || PALETTE[i % PALETTE.length],
      path: p, pts,
      areaPct: m.areaPct == null ? 0 : m.areaPct,
      bbox: m.bbox || [0, 0, S.W, S.H],
      mat: null, layer: null, layerKey: '',
    };
  });
}
/* 参考图缩略图按当前页面各自的窗口刷新（面料填充用 canvas，#recolor 用 img，图案页用 1:1 卡） */
function applyPageRefThumb(url, img) {
  if (ACTIVE_PAGE === 'pattern') {
    try { window.patPageShowCard && window.patPageShowCard('pat', url || null); } catch (_) {}
    return;
  }
  if (ACTIVE_PAGE === 'material') {
    try { window.matPageShowCard && window.matPageShowCard('mat', url || null); } catch (_) {}
    return;
  }
  if (ACTIVE_PAGE === 'recolor') {
    const box = $('#dropRefR');
    const thumb = box && box.querySelector('.sb-thumb');
    if (box) box.classList.toggle('has-img', !!url);
    if (thumb) {
      if (url) { thumb.src = url; thumb.classList.remove('hide'); }
      else { thumb.removeAttribute('src'); thumb.classList.add('hide'); }
    }
    return;
  }
  const box = $('#dropRef'), cv2 = $('#refThumb');
  if (box) box.classList.toggle('has-img', !!url);
  if (cv2) cv2.classList.toggle('hide', !url);
  if (url && img) drawRefThumb();
}
async function restorePage(snap) {
  // 空快照也可能是「去过但没传图」的空页对象；只要没有底图就按空白页处理，
  // 否则会跳过清空，画布上残留上一页的图 —— 表现就是两页图片「同步」。
  if (!snap || !snap.shoeUrl || !snap.W || !snap.H) {
    // 该页面没有上传图：清空画布到初始态（另一个页面的上传图/分割/选区一律不留在本页）
    zoneExit(true);
    $('#result')?.classList.add('hide');
    $('#cmp')?.classList.add('hide');
    $('#btnBase')?.classList.add('hide');
    $('#resultImg')?.classList.add('hide');
    $('#zoneUI')?.classList.add('hide');
    $('#zoneLive')?.classList.add('hide');
    S.W = S.H = 0; S.img = null; S.masks = []; S.sel.clear();
    S.hoverId = S.lockId = null; S.imageId = null;
    S.lastDataUrl = null; S.lastResult = null;
    S.cmpAfter = null; S.cmpBases = []; S.cmpIdx = 0; S.cmpPos = 50;
    S.shoeMode = 'single';
    S.press = null; S.refImg = null; S.refView = null; S.refPendingMat = null;
    S.pendingQueue = [];
    S.dragMat = null; S.pan = null; S.panning = null; S.spaceDown = false; S.overCanvas = false;
    Z.regions = []; Z.active = null; Z.finalized = false; Z.on = false;
    Z.mask = null; Z.mctx = null; Z.hist = []; Z.hi = -1;
    Z.editing = null; Z.editBase = null; Z.mergeFrom = null; Z.pen = null;
    Z.hoverRegion = null; Z.deselectGuard = false; Z.hoverDeselected = null;
    try { cv.width = 1; cv.height = 1; } catch (_) {}
    cv.classList.remove('on', 'zone-brush', 'zone-pen', 'zone-move');
    $('#empty')?.classList.remove('hide');
    try { setShoePreview(null); } catch (_) {}
    try { applyPageRefThumb(null); } catch (_) {}
    try { renderPendingBar(); } catch (_) {}
    try { syncFillProgress(); } catch (_) {}
    return;
  }
  const shoeImg = await _urlToImg(snap.shoeUrl);
  S.W = snap.W; S.H = snap.H;
  S.img = shoeImg;
  try { setShoePreview(snap.shoeUrl || null); } catch (_) {}
  S.lastDataUrl = snap.lastDataUrl;
  S.imageId = snap.imageId;
  S.lastResult = snap.lastResult;
  S.shoeMode = snap.shoeMode || 'single';
  S.showOutline = !!snap.showOutline;
  S.showLabels = snap.showLabels !== false;

  // 待选队列
  const pq = [];
  for (const m of (snap.pendingQueue || [])) {
    const im = await _urlToImg(m.imgUrl);
    if (im) pq.push({ img: im, name: m.name });
  }
  S.pendingQueue = pq;

  // 机器分割结果 + 点选集合 + 参考图：全部按页面各自恢复
  S.masks = pageMasksFrom(snap.masks);
  S.sel = new Set(snap.sel || []);
  S.hoverId = S.lockId = null;
  S.refImg = await _urlToImg(snap.refUrl);
  S.refView = null;
  S.refPendingMat = snap.refPendingName
    ? (pq.find((m) => m.name === snap.refPendingName) || null) : null;
  try { applyPageRefThumb(snap.refUrl, S.refImg); } catch (_) {}
  S.masks.forEach((m) => { try { renderLayer(m); } catch (_) {} });

  // 选区
  const regions = [];
  for (const d of (snap.Z.regions || [])) {
    const r = makeRegionObj(d.id, d.color);
    r.nameC = d.nameC; r.nameE = d.nameE;
    r.bbox = d.bbox; r.areaPct = d.areaPct; r.pinned = !!d.pinned;
    r.parts = d.parts || [];
    r.userEdited = !!d.userEdited;   // 手改形状的标记随快照还原
    const maskImg = await _urlToImg(d.maskUrl);
    if (maskImg && S.W && S.H) {
      if (r.mask.width !== S.W || r.mask.height !== S.H) {
        r.mask.width = S.W; r.mask.height = S.H;
        r.mctx = r.mask.getContext('2d', { willReadFrequently: true });
      }
      try { r.mctx.clearRect(0, 0, S.W, S.H); r.mctx.drawImage(maskImg, 0, 0); } catch (_) {}
      // 历史不跨页复用：只把本页当前形状作为撤销起点，切回来不会出现别的页的笔画
      r.hist = [{ t: 'image', img: maskImg }]; r.hi = 0;
    }
    if (d.mat) {
      const matImg = await _urlToImg(d.mat.imgUrl);
      if (matImg) {
        // 兜底：旧快照/localStorage 里没存 prompt 时，按 name/pack 从材质库查回，
        // 保证材质页仍能走纯文字通道（否则 prompt 空 → 送参考图 → AI 照抄纹理）。
        let _prompt = d.mat.prompt || '';
        let _textOnly = !!d.mat.textOnly;
        if (!_prompt) {
          const _lib = (S.matSamples || S.matsamples || []);
          const _hit = _lib.find((p) =>
            (d.mat.pack && p.img && p.img.__pack === d.mat.pack)
            || (d.mat.name && p.name === d.mat.name))
            || null;
          if (_hit) {
            _prompt = _hit.img && _hit.img.__prompt ? _hit.img.__prompt : (_hit.prompt || '');
            _textOnly = _textOnly || !!(_hit.img && _hit.img.__text_only);
          }
        }
        r.mat = {
          img: matImg, scale: d.mat.scale, ox: d.mat.ox, oy: d.mat.oy,
          rot: d.mat.rot, opacity: d.mat.opacity, bright: d.mat.bright,
          mode: d.mat.mode, name: d.mat.name, category: d.mat.category,
          pack: d.mat.pack,
          __pat: !!d.mat.pat,
          prompt: _prompt,
          textOnly: _textOnly,
          hasAlpha: !!d.mat.hasAlpha,
          translucent: !!d.mat.translucent,
        };
        // 图片对象的自定义属性在「URL→Image」往返后会丢，重新挂回去，
        // 供 groupKey / fabSrc / 后续再次快照使用。
        try { matImg.__prompt = _prompt; matImg.__text_only = _textOnly;
              matImg.__pack = d.mat.pack || ''; } catch (_) {}
        if (r.bbox) { try { renderRegionLayer(r); } catch (_) {} }
      }
    }
    // 色系页专属填充必须一起恢复，否则切回来颜色/渐变全部消失
    if (d.grad) r.grad = JSON.parse(JSON.stringify(d.grad));
    r._tint = null;
    if (r._ct) r._ct.dirty = true;
    try { zoneContourReset(r); } catch (_) {}
    if (r.bbox && (r.mat || r.grad)) { try { renderRegionLayer(r); } catch (_) {} }
    regions.push(r);
  }
  Z.regions = regions;
  Z.on = snap.Z.on; Z.finalized = snap.Z.finalized;
  Z.tool = snap.Z.tool || 'auto'; Z.brush = snap.Z.brush || 28;
  Z._seq = snap.Z._seq || 0; Z.penAdd = snap.Z.penAdd !== false;
  Z.view = snap.Z.view || { z: 1, x: 0, y: 0 };
  Z.active = regions.find((r) => r.id === snap.Z.activeId) || null;
  Z.mask = Z.active ? Z.active.mask : null;
  Z.mctx = Z.active ? Z.active.mctx : null;
  Z.hist = Z.active ? (Z.active.hist || []) : [];
  Z.hi = Z.active ? (Z.active.hi ?? -1) : -1;
  Z.editing = null; Z.editBase = null; Z.mergeFrom = null; Z.pen = null;
  Z.penStart = null; Z.hoverPt = null;

  if (shoeImg && S.W && S.H) {
    cv.width = S.W; cv.height = S.H;
    cv.classList.add('on');
    $('#empty').classList.add('hide');
    if (snap.canvasUrl) {
      const cvs = await _urlToImg(snap.canvasUrl);
      if (cvs) { try { ctx.clearRect(0, 0, S.W, S.H); ctx.drawImage(cvs, 0, 0); } catch (_) {} }
    } else {
      try { ctx.clearRect(0, 0, S.W, S.H); ctx.drawImage(shoeImg, 0, 0); } catch (_) {}
    }
  }
  const metaSel = pageMetaSel();
  const meta = $(metaSel); if (meta) meta.textContent = snap.shoeMeta || '';
  // 结果弹窗（含对比状态）也按页隔离，不把另一页的生成结果带过来
  if (snap.resultVisible && snap.lastResult) {
    if (snap.cmpVisible && snap.cmpAfter) {
      try { showCompare(snap.cmpAfter, snap.cmpBases || [], snap.resultTitle, snap.resultInfo); } catch (_) {}
      try { applyCmpBase(snap.cmpIdx || 0); setCmp(snap.cmpPos == null ? 50 : snap.cmpPos); } catch (_) {}
    } else {
      try { showResult(snap.lastResult, snap.resultTitle, snap.resultInfo); } catch (_) {}
    }
  } else {
    $('#result')?.classList.add('hide');
    $('#cmp')?.classList.add('hide');
    $('#btnBase')?.classList.add('hide');
  }
  S.cmpAfter = snap.cmpAfter || null;
  S.cmpBases = (snap.cmpBases || []).map((b) => ({ src: b.src, label: b.label }));
  S.cmpIdx = snap.cmpIdx || 0;
  S.cmpPos = snap.cmpPos == null ? 50 : snap.cmpPos;
  if (snap.quality) {
    const qbox = $(pageQualitySel());
    if (qbox) qbox.querySelectorAll('button').forEach((b) => {
      b.classList.toggle('on', b.dataset.q === snap.quality);
    });
  }
  try { zoneApplyView(); } catch (_) {}
  try { redraw(); } catch (_) {}
  try { syncCur(); } catch (_) {}
  try { renderPendingBar(); } catch (_) {}
  try { syncGenButtons(); } catch (_) {}
}

let pageSwitching = false;
async function switchPage(target) {
  if (pageSwitching) return;                 // 恢复是异步的，连点必须排队等上一次完成
  if (target === ACTIVE_PAGE) return;
  if (target !== 'original' && target !== 'recolor' && target !== 'pattern' && target !== 'material') return;
  if (S.busy || S.genRunning) { hud('正在生成成片，请等本次完成后再切换板块'); return; }
  pageSwitching = true;
  try {
    const from = ACTIVE_PAGE;
    /* 三个板块完全分开：先把当前页的上传图 / 分割 / 选区 / 填充 / 结果整体存快照，
       再切到目标页并恢复目标页自己的快照。目标页尚未使用过 → 空白，不继承另一页任何内容。 */
    try { pageSnapshots[from] = capturePage(); } catch (e) { console.warn('[switchPage] 保存页面快照失败', e); }
    ACTIVE_PAGE = target;
    $('#pageOriginal').classList.toggle('hide', target !== 'original');
    $('#pageRecolor').classList.toggle('hide', target !== 'recolor');
    $('#pagePattern').classList.toggle('hide', target !== 'pattern');
    $('#pageMaterial').classList.toggle('hide', target !== 'material');
    document.querySelectorAll('#pageTabs button, #pageTabsRecolor button, #pageTabsPattern button, #pageTabsMaterial button').forEach((b) => {
      b.classList.toggle('on', b.dataset.page === target);
    });
    hud(target === 'recolor' ? '色系替换页面（独立画布）'
      : (target === 'material' ? '材质替换页面（独立画布）'
        : (target === 'pattern' ? '图案替换页面（独立画布）' : '面料填充页面（独立画布）')));
    try { await restorePage(pageSnapshots[target]); } catch (e) { console.warn('[switchPage] 恢复页面快照失败', e); }
    try {
      const big = $('#empty .big');
      if (big) big.textContent = (target === 'pattern' || target === 'material') ? '拖入鞋子款式图开始' : '拖入鞋图开始';
    } catch (_) {}
    try { syncZoneBtns(); } catch (_) {}
  } finally {
    pageSwitching = false;
  }
}

/* 页面切换按钮 */
document.querySelectorAll('#pageTabs button, #pageTabsRecolor button, #pageTabsPattern button, #pageTabsMaterial button').forEach((b) => {
  b.addEventListener('click', () => switchPage(b.dataset.page));
});

/* 色系 / 图案页独立画质按钮 */
document.querySelectorAll('#genQualityR button').forEach((b) => {
  b.addEventListener('click', () => {
    document.querySelectorAll('#genQualityR button').forEach((x) => x.classList.remove('on'));
    b.classList.add('on');
  });
});
document.querySelectorAll('#genQualityP button').forEach((b) => {
  b.addEventListener('click', () => {
    document.querySelectorAll('#genQualityP button').forEach((x) => x.classList.remove('on'));
    b.classList.add('on');
  });
});
/* 材质替换页独立画质按钮 */
document.querySelectorAll('#genQualityM button').forEach((b) => {
  b.addEventListener('click', () => {
    document.querySelectorAll('#genQualityM button').forEach((x) => x.classList.remove('on'));
    b.classList.add('on');
  });
});

/* getQuality：按当前页面读对应控件 */
const _origGetQuality = (typeof getQuality === 'function') ? getQuality : null;
getQuality = function () {
  const box = $(pageQualitySel());
  if (box) {
    const on = box.querySelector('button.on');
    if (on && on.dataset.q) return on.dataset.q;
  }
  return _origGetQuality ? _origGetQuality() : '2k';
};

/* 色系页鞋图上传（单图/多图）：复用主流程的 loadShoeFromSrc */
async function loadRecolorShoe(src, isMulti) {
  if (!src) return;
  await loadShoeFromSrc(src);
  const p = pageMetaSel();
  const el = $(p); if (el) el.textContent = `${S.W}×${S.H}`;
}
/* 色系页参考图：只作为取色源，独立存 S.refImg + 缩略图，不进面料待选队列 */
async function loadRecolorRef(src) {
  const img = new Image();
  img.crossOrigin = 'anonymous';
  await new Promise((res, rej) => { img.onload = res; img.onerror = () => rej(new Error('图片格式不受支持')); img.src = src; });
  S.refImg = img;
  const box = $('#dropRefR');
  const thumb = box && box.querySelector('.sb-thumb');
  if (box) box.classList.add('has-img');
  if (thumb) { try { thumb.src = src; thumb.classList.remove('hide'); } catch (_) {} }
  hud('参考图已载入，可在「色系调整」取色');
}
function bindRecolorPick(boxSel, inputSel, btnSel, multi, isRef) {
  const box = $(boxSel), input = $(inputSel), btn = $(btnSel);
  if (!box || !input) return;
  const load = async (src) => {
    try {
      if (isRef) await loadRecolorRef(src);
      else await loadRecolorShoe(src, multi);
    } catch (err) { hud('载入失败：' + (err.message || err)); }
  };
  box.addEventListener('click', (e) => {
    if (e.target === btn) return;
    input.click();
  });
  if (btn) btn.addEventListener('click', (e) => { e.stopPropagation(); input.click(); });
  ['dragenter', 'dragover'].forEach((ev) => box.addEventListener(ev, (e) => {
    e.preventDefault(); box.classList.add('over');
  }));
  ['dragleave', 'drop'].forEach((ev) => box.addEventListener(ev, (e) => {
    e.preventDefault(); box.classList.remove('over');
  }));
  box.addEventListener('drop', async (e) => {
    const dt = e.dataTransfer;
    const f = firstDroppedFile(dt);
    if (f && isImageFile(f)) { await load(await readAsDataUrl(f)); return; }
    const url = pickDragUrl(dt);
    if (url) { await load(url); return; }
    hud('没有识别到图片文件，请从资源管理器把图片拖进来，或点击窗口选择文件');
  });
  input.addEventListener('change', async (e) => {
    const f = e.target.files && e.target.files[0];
    e.target.value = '';
    if (!f || !isImageFile(f)) return;
    await load(await readAsDataUrl(f));
  });
}
bindRecolorPick('#dropShoeR', '#shoeInputR', '#btnPickShoeR', false, false);
bindRecolorPick('#dropShoeMultiR', '#shoeInputR', '#btnPickShoe2R', true, false);
bindRecolorPick('#dropRefR', '#refInputR', '#btnPickRefR', false, true);

/* 色系页单图/多图模式切换 */
(function initRecolorModes() {
  const boxWrap = $('#shoeBoxesR');
  if (!boxWrap) return;
  document.querySelectorAll('#shoeModeTabsR button').forEach((b) => {
    b.addEventListener('click', () => {
      document.querySelectorAll('#shoeModeTabsR button').forEach((x) => x.classList.remove('on'));
      b.classList.add('on');
      const multi = b.dataset.shoeMode === 'multi';
      boxWrap.classList.toggle('multi', multi);
      boxWrap.classList.toggle('single', !multi);
      S.shoeMode = b.dataset.shoeMode;
      hud(multi ? '色系替换·多图模式：主图 + 参考图共用同一套色系与调整参数' : '色系替换·单图模式');
    });
  });
})();

/* 色系页生成按钮：与面料页同一套入口，由 doGenerate 按 ACTIVE_PAGE 分流到色系方案 */
$('#footGenR')?.addEventListener('click', requestGenerate);
// 画布工具栏「生成」在色系页同样走 requestGenerate；原绑定已能处理，无需拦截。
// （保留一个空监听仅为兼容旧代码引用，不做 stopImmediatePropagation。）

/* 色系页清空按钮 */
$('#footClearR')?.addEventListener('click', () => {
  if (S.img || (Z.regions && Z.regions.length)) {
    clearCanvas();
    const el = $('#shoeMetaR'); if (el) el.textContent = '';
    hud('色系替换页面已清空');
  } else {
    hud('画布本来就是空的');
  }
});

/* 左栏「我的作品」点击：色系替换页直接加载为底图 */
(function patchWorksClick() {
  const list = $('#workList');
  if (!list) return;
  list.addEventListener('click', (e) => {
    const item = e.target.closest('.work-item');
    if (!item || ACTIVE_PAGE !== 'recolor') return;
    // 找到对应作品（按缩略图 src 匹配）
    const img = item.querySelector('.work-thumb');
    const src = img && img.src;
    const w = works.find((x) => (x.thumb === src) || (x.src === src));
    const use = (w && (w.src || w.thumb)) || src;
    if (use) {
      e.stopPropagation();
      loadRecolorShoe(use, false);
      hud('已将作品加载为色系替换底图');
    }
  }, true);
})();

/* ================================================================
   图案替换页：独立板块（上传鞋图 / 图案库 / 图案调整 / 预览 / 生成）
   —— 与面料填充、色系替换共用画布交互，但数据、缓存、生图链路全隔离。
   ================================================================ */
(function initPatternPage() {
  const page = $('#pagePattern');
  if (!page) return;

  /* ---------- 鞋图上传（单图 / 多图） ---------- */
  async function loadPatternShoe(src) {
    if (!src) return;
    await loadShoeFromSrc(src);
    const el = $('#shoeMetaP'); if (el) el.textContent = `${S.W}×${S.H}`;
  }
  function bindPatternShoePick(boxSel, inputSel, btnSel) {
    const box = $(boxSel), input = $(inputSel), btn = $(btnSel);
    if (!box || !input) return;
    const load = async (src) => {
      try { await loadPatternShoe(src); }
      catch (err) { hud('载入失败：' + (err.message || err)); }
    };
    box.addEventListener('click', (e) => { if (e.target === btn) return; input.click(); });
    if (btn) btn.addEventListener('click', (e) => { e.stopPropagation(); input.click(); });
    ['dragenter', 'dragover'].forEach((ev) => box.addEventListener(ev, (e) => {
      e.preventDefault(); box.classList.add('over');
    }));
    ['dragleave', 'drop'].forEach((ev) => box.addEventListener(ev, (e) => {
      e.preventDefault(); box.classList.remove('over');
    }));
    box.addEventListener('drop', async (e) => {
      const dt = e.dataTransfer;
      const f = firstDroppedFile(dt);
      if (f && isImageFile(f)) { await load(await readAsDataUrl(f)); return; }
      const url = pickDragUrl(dt);
      if (url) { await load(url); return; }
      hud('没有识别到图片文件，请从资源管理器把图片拖进来，或点击窗口选择文件');
    });
    input.addEventListener('change', async (e) => {
      const f = e.target.files && e.target.files[0];
      e.target.value = '';
      if (!f || !isImageFile(f)) return;
      await load(await readAsDataUrl(f));
    });
  }
  /* 上传卡改为「鞋子款式图片 + 图案图片」两张 1:1 卡（左鞋右图案）：
     点击 / 拖拽 / 从作品选择 / 示例图片 / 删除 / 剪裁统一由卡片自己处理，
     不再使用旧的单图-多图模式与 .sb-thumb 缩略图。 */

  /* ---------- 示例图：图案示例图（点一下 = 填入图案卡 + 按原逻辑填当前选区） ---------- */
  function renderPatGrid() {
    const g = $('#patGrid');
    if (!g) return;
    g.innerHTML = '';
    const list = (S.patSamples && S.patSamples.length) ? S.patSamples : (S.pats || []);
    list.slice(0, 4).forEach((pat) => {
      const d = document.createElement('div');
      d.className = 'ob-thumb';
      d.title = pat.category && !String(pat.name).startsWith(pat.category)
        ? `${pat.category} · ${pat.name}` : pat.name;
      const im = document.createElement('img');
      im.src = pat.img.src || pat.img.toDataURL();
      im.alt = pat.name || '';
      d.appendChild(im);
      d.addEventListener('click', async () => {
        try { await setCardImage('pat', im.src, pat.name); } catch (_) {}
        applyPattern(pat);
      });
      g.appendChild(d);
    });
  }
  function applyPattern(pat) {
    if (!pat || !pat.img) return;
    if (!Z.finalized) {
      hud('请先完成结构分割，再点选区填图案');
      return;
    }
    const r = Z.active || (Z.regions.length === 1 ? Z.regions[0] : null);
    if (!r || !r.bbox) {
      hud('请先在画布上点选一个选区，再点图案填入');
      return;
    }
    fillPatternRegion(r, pat.img, pat.name);
  }
  function addPattern(img, name) {
    const pat = { img, name: name || img.__name || '图案', category: '自定义' };
    S.pats.unshift(pat);
    renderPatGrid();
    return pat;
  }
  function loadPatternFromSrc(src, name, applyNow) {
    return new Promise((res, rej) => {
      const img = new Image();
      img.onload = () => {
        img.__name = name || '图案';
        const pat = addPattern(img, name);
        // 同时作为本页「图案图片」卡的预览（只写图案页，绝不碰其他页）
        if (ACTIVE_PAGE === 'pattern') {
          S.refImg = img;
          try { showCard('pat', src); } catch (_) {}
        }
        if (applyNow !== false && ACTIVE_PAGE === 'pattern') applyPattern(pat);
        res(pat);
      };
      img.onerror = () => rej(new Error('图案格式不受支持'));
      img.src = src;
    });
  }
  function loadPatternFile(file) {
    if (!file) return Promise.resolve(null);
    if (!isImageFile(file)) { hud(`「${file.name || '未知文件'}」不是图片，已跳过`); return Promise.resolve(null); }
    const name = String(file.name || '图案').replace(/\.[^.]+$/, '').slice(0, 24) || '图案';
    return readAsDataUrl(file)
      .then((src) => loadPatternFromSrc(src, name))
      .catch(() => { hud(`「${file.name || '文件'}」读取失败，请另存为 JPG/PNG 再试`); return null; });
  }

  /* ---------- 上传卡：鞋子款式图片（左） / 图案图片（右）（1:1 卡） ---------- */
  const CARDS = {
    cloth: { box: $('#dropShoeP'), input: $('#shoeInputP'), cn: '鞋子款式' },
    pat: { box: $('#dropPatP'), input: $('#patInputP'), cn: '图案' },
  };
  const cardSrc = { pat: null, cloth: null };
  const CLOTH_SAMPLES = [
    // tags：示例图弹窗顶部标签筛选用（小白鞋 / 平底鞋），一款可带多个标签；
    // 厚底（豹纹潮鞋）不算平底，只出现在「全部」里
    { src: 'onbody/shoe-1.png', name: 'D&G 粉色爱心滑板鞋', tags: ['小白鞋', '平底鞋'] },
    { src: 'onbody/shoe-2.png', name: 'Kate Spade 美乐蒂滑板鞋', tags: ['小白鞋', '平底鞋'] },
    { src: 'onbody/shoe-3.png', name: 'NUOSMIQ 浅蓝德训鞋', tags: ['平底鞋'] },
    { src: 'onbody/shoe-4.png', name: 'KENZO 牛仔德训鞋', tags: ['平底鞋'] },
    { src: 'onbody/shoe-5.png', name: 'Via Marte 米白小白鞋', tags: ['小白鞋', '平底鞋'] },
    { src: 'onbody/shoe-6.png', name: 'Kate Spade 米奇小白鞋', tags: ['小白鞋', '平底鞋'] },
    { src: 'onbody/shoe-7.png', name: 'Buffalo 豹纹潮鞋', tags: [] },
  ];
  const imgFromSrc = (src) => new Promise((res, rej) => {
    const i = new Image();
    i.onload = () => res(i);
    i.onerror = () => rej(new Error('图片读取失败'));
    i.src = src;
  });

  function cardOf(kind) {
    const c = CARDS[kind];
    return c && c.box ? c.box.closest('.ob-card') : null;
  }
  function showCard(kind, src) {
    const card = cardOf(kind);
    if (!card) return;
    const drop = card.querySelector('.ob-drop');
    const box = card.querySelector('.ob-img');
    const im = box && box.querySelector('img');
    cardSrc[kind] = src || null;
    if (src) {
      if (im) im.src = src;
      drop.classList.add('hide');
      box.classList.remove('hide');
    } else {
      if (im) im.removeAttribute('src');
      if (box) { box.classList.add('hide'); box.classList.remove('show-ops'); }
      drop.classList.remove('hide');
    }
    // 只有鞋子款式 + 图案两张卡都就位时才隐藏示例图；只上传其中一张（包括只上传图案）保持原样。
    // 删除任意一张图片 / 清空时恢复显示。所有入口（上传、拖拽、作品、示例图）都走 showCard。
    const samplesWrap = $('#patternSamplesWrap');
    if (samplesWrap) samplesWrap.classList.toggle('hide', !!(cardSrc.pat && cardSrc.cloth));
    renderCrops();
  }
  window.patPageShowCard = showCard;

  function renderCrops() {
    const wrap = $('#obCrops');
    if (!wrap) return;
    wrap.innerHTML = '';
    ['pat', 'cloth'].forEach((k) => {
      if (!cardSrc[k]) return;
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'ob-crop-btn';
      b.dataset.obCrop = k;
      b.innerHTML = '<svg class="ob-ico" style="width:14px;height:14px"><use href="#obIcoCrop"/></svg>剪裁图片(非必选)';
      wrap.appendChild(b);
    });
  }

  /* 统一入口：图案卡只记录图案；鞋子款式卡同时进画布（主图） */
  function setCardImage(kind, src, name) {
    return new Promise((res, rej) => {
      const probe = new Image();
      probe.onload = async () => {
        showCard(kind, src);
        if (kind === 'pat') {
          probe.__name = name || '图案';
          S.refImg = probe;
          res({ src, name });
          return;
        }
        try { await loadPatternShoe(src); res({ src, name }); }
        catch (e) { rej(e); }
      };
      probe.onerror = () => rej(new Error('图片格式不受支持'));
      probe.src = src;
    });
  }
  window.patPageSetImage = setCardImage;

  Object.keys(CARDS).forEach((kind) => {
    const { box, input, cn } = CARDS[kind];
    if (!box || !input) return;

    box.addEventListener('click', (e) => {
      if (e.target.closest('.ob-work-btn')) return;
      input.click();
    });
    box.querySelector('.ob-work-btn')?.addEventListener('click', (e) => {
      e.stopPropagation();
      openWorksPick(kind === 'pat' ? 'patP' : 'clothP');
    });

    input.addEventListener('change', async () => {
      const f = input.files && input.files[0];
      input.value = '';
      if (!f) return;
      if (!isImageFile(f)) { hud('请选择图片文件（jpg / png）'); return; }
      try {
        if (kind === 'pat') {
          await loadPatternFile(f);       // 入图案库 + 设 S.refImg + 填当前选区
        } else {
          const src = await readAsDataUrl(f);
          await setCardImage('cloth', src, String(f.name || '').replace(/\.[^.]+$/, '').slice(0, 24));
        }
        hud(`已上传${cn}图片`);
      } catch (err) {
        hud(`${cn}图片读取失败：${err.message}`);
      }
    });

    ['dragenter', 'dragover'].forEach((ev) => box.addEventListener(ev, (e) => {
      e.preventDefault();
      box.classList.add('over');
    }));
    ['dragleave', 'dragend'].forEach((ev) => box.addEventListener(ev, () => box.classList.remove('over')));
    box.addEventListener('drop', async (e) => {
      e.preventDefault();
      box.classList.remove('over');
      const f = firstDroppedFile(e.dataTransfer);
      if (!f) { hud('请拖入一张图片'); return; }
      if (!isImageFile(f)) { hud('请拖入图片文件（jpg / png）'); return; }
      try {
        if (kind === 'pat') {
          await loadPatternFile(f);
        } else {
          const src = await readAsDataUrl(f);
          await setCardImage('cloth', src, String(f.name || '').replace(/\.[^.]+$/, '').slice(0, 24));
        }
        hud(`已上传${cn}图片`);
      } catch (err) {
        hud(`${cn}图片读取失败：${err.message}`);
      }
    });
  });

  /* 悬浮操作：重新上传 / 我的作品 / 示例图片 / 删除图片 / 剪裁图片 */
  document.querySelectorAll('#pagePattern .ob-ops [data-ob-act]').forEach((btn) => {
    btn.addEventListener('click', async (e) => {
      e.stopPropagation();
      const card = btn.closest('.ob-card');
      const kind = card && card.dataset.obKind;
      if (!kind) return;
      const act = btn.dataset.obAct;
      if (act === 'reup') { CARDS[kind].input.click(); return; }
      if (act === 'works') { openWorksPick(kind === 'pat' ? 'patP' : 'clothP'); return; }
      if (act === 'sample') { openSampleModal(kind); return; }
      if (act === 'crop') { openCrop(kind); return; }
      if (act === 'del') {
        if (kind === 'pat') {
          S.refImg = null;
          showCard('pat', null);
          hud('已删除图案图片');
        } else {
          showCard('cloth', null);
          if (S.img || (Z.regions && Z.regions.length)) clearCanvas();
          hud('已删除鞋子款式图片');
        }
      }
    });
  });

  $('#obCrops')?.addEventListener('click', (e) => {
    const b = e.target.closest('[data-ob-crop]');
    if (b) openCrop(b.dataset.obCrop);
  });

  /* ---------- 示例图：鞋子款式示例图 ---------- */
  function renderClothGrid() {
    const g = $('#obGridCloth');
    if (!g) return;
    g.innerHTML = '';
    CLOTH_SAMPLES.slice(0, 4).forEach((it) => {
      const d = document.createElement('div');
      d.className = 'ob-thumb';
      d.title = it.name;
      const im = document.createElement('img');
      im.src = it.src;
      im.alt = it.name;
      d.appendChild(im);
      d.addEventListener('click', async () => {
        try {
          await setCardImage('cloth', it.src, it.name);
          hud(`已载入示例图「${it.name}」`);
        } catch (err) { hud('示例图载入失败：' + err.message); }
      });
      g.appendChild(d);
    });
  }

  /* ---------- 更多示例图弹窗（图案 / 鞋子款式，外壳照搬面料库） ---------- */
  const sm = $('#obSampleModal');
  let sampleTarget = 'pat', samplePick = null;
  // 标签筛选状态（每个入口各记各的）；'全部' = 不筛
  const sampleTag = { pat: '全部', cloth: '全部' };
  // 弹窗里显示的名字去掉括号说明
  const stripParen = (s) => String(s || '').replace(/[（(][^）)]*[）)]/g, '').replace(/\s{2,}/g, ' ').trim();
  // 鞋子款式用款型标签；图案用 index.json 的 category 当标签
  const CLOTH_TAGS = ['小白鞋', '平底鞋'];
  function sampleList(kind) {
    if (kind === 'pat') {
      return (S.patSamples || []).map((p) => ({
        src: p.img.src || p.img.toDataURL(), name: stripParen(p.name), pat: p,
        cat: p.category || '',
      }));
    }
    return CLOTH_SAMPLES;
  }
  function sampleTagsOf(kind, it) {
    if (kind === 'cloth') return it.tags || [];
    return it.cat ? [it.cat] : [];
  }
  function sampleTagNames(kind, items) {
    if (kind === 'cloth') return CLOTH_TAGS;
    const out = [];
    items.forEach((it) => { if (it.cat && !out.includes(it.cat)) out.push(it.cat); });
    return out;
  }

  /* 标签行：全部 + 各分类，样式与面料库 .fab-tag 一致（悬浮置顶由 .sm-tagwrap 负责） */
  function renderSampleTags(kind, items) {
    const box = $('#obSampleTags');
    if (!box) return;
    box.innerHTML = '';
    const row = document.createElement('div');
    row.className = 'fab-tagrow';
    const cur = sampleTag[kind] || '全部';
    const mk = (text, cls, on, tip) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'fab-tag' + (cls ? ' ' + cls : '') + (on ? ' on' : '');
      b.textContent = text;
      if (tip) b.title = tip;
      return b;
    };
    const all = mk('全部', 'fixed', cur === '全部', '显示全部示例图');
    all.addEventListener('click', () => {
      if (cur === '全部') return;
      sampleTag[kind] = '全部';
      renderSampleBody(kind);
    });
    row.appendChild(all);
    sampleTagNames(kind, items).forEach((t) => {
      const n = items.filter((it) => sampleTagsOf(kind, it).includes(t)).length;
      const b = mk(t, 'sys-tag', cur === t, n ? `只看「${t}」· ${n} 张` : `「${t}」下暂无示例图`);
      b.addEventListener('click', () => {
        if (cur === t) return;
        sampleTag[kind] = t;
        renderSampleBody(kind);
      });
      row.appendChild(b);
    });
    box.appendChild(row);
  }

  /* 按当前标签渲染 4 列方格；只重画网格，不动已选中的示例图 */
  function renderSampleBody(kind) {
    const grid = $('#obSampleGrid');
    if (!grid) return;
    const items = sampleList(kind);
    renderSampleTags(kind, items);
    const cur = sampleTag[kind] || '全部';
    const list = cur === '全部' ? items : items.filter((it) => sampleTagsOf(kind, it).includes(cur));
    grid.innerHTML = '';
    list.forEach((it) => grid.appendChild(sampleCell(it, grid)));
    if (!list.length) {
      const empty = document.createElement('div');
      empty.className = 'fab-empty';
      empty.textContent = cur === '全部' ? '还没有示例图' : `「${cur}」下还没有示例图`;
      grid.appendChild(empty);
    }
    if (samplePick) {
      grid.querySelectorAll('.fab-cell').forEach((c) => {
        c.classList.toggle('sel', c._sample === samplePick);
      });
    }
    const body = $('#obSampleBody');
    if (body) body.scrollTop = 0;
  }

  // 示例图格子：面料库 .fab-cell 外观（4 列大方格 / hover 放大 / 底部名称 /
  // hover 毛玻璃下载·选用 / 单击选中并弹小图预览）
  function sampleCell(it, grid) {
    const cell = document.createElement('div');
    cell.className = 'fab-cell';
    cell._sample = it;
    cell.title = it.name || '';
    const im = document.createElement('img');
    im.src = it.src;
    im.alt = it.name || '';
    im.draggable = false;
    cell.appendChild(im);
    const nm = document.createElement('span');
    nm.className = 'nm';
    nm.textContent = it.name || '';
    cell.appendChild(nm);
    const pick = document.createElement('span');
    pick.className = 'pick';
    pick.textContent = '✓';
    cell.appendChild(pick);
    const acts = document.createElement('div');
    acts.className = 'fab-acts';
    const mkAct = (act, label) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'glass-btn';
      b.dataset.act = act;
      b.textContent = label;
      b.addEventListener('click', (e) => {
        e.stopPropagation();
        if (act === 'download') downloadSample(it);
        else if (act === 'use') pickAndApply(it);
      });
      return b;
    };
    acts.appendChild(mkAct('download', '下载'));
    acts.appendChild(mkAct('use', '选用'));
    cell.appendChild(acts);
    cell.addEventListener('click', () => {
      grid.querySelectorAll('.fab-cell.sel').forEach((x) => x.classList.remove('sel'));
      cell.classList.add('sel');
      samplePick = it;
      openSamplePreview(it);
    });
    cell.addEventListener('dragstart', (e) => { e.preventDefault(); e.stopPropagation(); });
    return cell;
  }

  function downloadSample(it) {
    const a = document.createElement('a');
    a.href = it.src;
    a.download = (it.name || 'sample').replace(/[^\w\u4e00-\u9fa5.-]/g, '_') + '.png';
    document.body.appendChild(a); a.click(); a.remove();
    hud(`已下载：${it.name}`);
  }

  // 「选用」（格子毛玻璃键 / 预览弹窗）与底部「确定」共用：载入当前弹窗对应的卡片
  async function pickAndApply(it) {
    if (!it) return;
    const kind = sampleTarget;
    closeSampleModal();
    closeSamplePreview();
    try {
      await setCardImage(kind, it.src, it.name);
      if (kind === 'pat') {
        const pat = it.pat || { img: await imgFromSrc(it.src), name: it.name };
        applyPattern(pat);
      }
      hud(`已载入示例图「${it.name}」`);
    } catch (err) { hud('示例图载入失败：' + err.message); }
  }

  function openSampleModal(kind) {
    if (!sm) return;
    sampleTarget = kind;
    samplePick = null;
    const t = $('#obSampleTitle');
    if (t) t.textContent = kind === 'pat' ? '图案示例图' : '鞋子款式示例图';
    renderSampleBody(kind);
    sm.classList.remove('hide');
    const showNow = () => sm.classList.add('show');
    requestAnimationFrame(() => requestAnimationFrame(showNow));
    setTimeout(showNow, 80);
  }
  function closeSampleModal() {
    if (!sm || sm.classList.contains('hide')) return;
    sm.classList.remove('show');
    setTimeout(() => sm.classList.add('hide'), 200);
  }

  /* 大图预览（照搬面料库 previewModal，独立实例） */
  const opv = $('#obSamplePreviewModal');
  let previewSample = null;
  function mkSamplePvBtn(act, label) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'glass-btn';
    b.dataset.act = act;
    b.textContent = label;
    b.addEventListener('click', () => {
      const it = previewSample;
      if (!it) return;
      b.classList.add('hl');
      setTimeout(() => b.classList.remove('hl'), 200);
      if (act === 'download') downloadSample(it);
      else if (act === 'use') useSampleFromPreview(it);
    });
    return b;
  }
  function useSampleFromPreview(it) {
    if (!it) return;
    samplePick = it;
    const grid = $('#obSampleGrid');
    if (grid) {
      grid.querySelectorAll('.fab-cell').forEach((c) => {
        c.classList.toggle('sel', c._sample === it);
      });
    }
    pickAndApply(it);
  }
  function openSamplePreview(it) {
    if (!opv || !it) return;
    previewSample = it;
    const img = $('#obSamplePreviewImg');
    if (img) { img.src = it.src; img.alt = it.name || ''; img.draggable = false; }
    const bar = $('#obSamplePreviewBar');
    if (bar) {
      bar.innerHTML = '';
      bar.appendChild(mkSamplePvBtn('download', '下载'));
      bar.appendChild(mkSamplePvBtn('use', '选用'));
    }
    opv.classList.remove('hide', 'closing');
    requestAnimationFrame(() => requestAnimationFrame(() => opv.classList.add('show')));
    setTimeout(() => opv.classList.add('show'), 80);
  }
  function closeSamplePreview() {
    if (!opv || opv.classList.contains('hide')) return;
    opv.classList.remove('show');
    opv.classList.add('closing');
    setTimeout(() => { opv.classList.add('hide'); opv.classList.remove('closing'); }, 230);
    previewSample = null;
  }
  $('#obSamplePreviewClose')?.addEventListener('click', closeSamplePreview);
  opv?.addEventListener('click', (e) => { if (e.target === opv) closeSamplePreview(); });

  // 「更多示例图」按钮（图案 / 鞋子款式各一个）
  document.querySelectorAll('#pagePattern [data-ob-more]').forEach((b) => {
    b.addEventListener('click', () => openSampleModal(b.dataset.obMore));
  });
  $('#obSampleClose')?.addEventListener('click', closeSampleModal);
  $('#obSampleCancel')?.addEventListener('click', closeSampleModal);
  sm?.addEventListener('click', (e) => { if (e.target === sm) closeSampleModal(); });
  $('#obSampleOk')?.addEventListener('click', () => {
    if (!samplePick) { hud('请先点击一张示例图，在预览里点「选用」'); return; }
    pickAndApply(samplePick);
  });
  // Esc 关闭顺序：大图预览 → 示例图弹窗
  window.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape') return;
    if (opv && !opv.classList.contains('hide')) { closeSamplePreview(); return; }
    if (sm && !sm.classList.contains('hide')) closeSampleModal();
  });

  /* ---------- 方形裁切 ---------- */
  const cm = $('#obCropModal');
  const stage = $('#obCropStage');
  const cimg = $('#obCropImg');
  const zoomEl = $('#obCropZoom');
  let cropState = null;

  function openCrop(kind) {
    if (!cardSrc[kind] || !cm || !stage || !cimg) return;
    cropState = { kind, src: cardSrc[kind], zoom: 1, x: 0, y: 0, base: 1 };
    zoomEl.value = 1;
    cimg.onload = () => layoutCrop(true);
    cimg.src = cardSrc[kind];
    cm.classList.remove('hide');
    requestAnimationFrame(() => requestAnimationFrame(() => {
      cm.classList.add('show');
      layoutCrop(true);
    }));
  }
  function closeCrop() {
    if (!cm || cm.classList.contains('hide')) return;
    cm.classList.remove('show');
    setTimeout(() => cm.classList.add('hide'), 200);
    cropState = null;
  }
  function layoutCrop(reset) {
    const c = cropState;
    if (!c || !cimg.naturalWidth || !stage) return;
    const sw = stage.clientWidth, sh = stage.clientHeight;
    c.base = Math.max(sw / cimg.naturalWidth, sh / cimg.naturalHeight);
    if (reset) {
      c.x = (sw - cimg.naturalWidth * c.base) / 2;
      c.y = (sh - cimg.naturalHeight * c.base) / 2;
    }
    clampCrop();
    drawCrop();
  }
  function clampCrop() {
    const c = cropState;
    if (!c || !stage) return;
    const sw = stage.clientWidth, sh = stage.clientHeight;
    const s = c.base * c.zoom;
    const w = cimg.naturalWidth * s, h = cimg.naturalHeight * s;
    c.x = Math.min(0, Math.max(sw - w, c.x));
    c.y = Math.min(0, Math.max(sh - h, c.y));
  }
  function drawCrop() {
    const c = cropState;
    if (!c) return;
    const s = c.base * c.zoom;
    cimg.style.width = cimg.naturalWidth + 'px';
    cimg.style.height = cimg.naturalHeight + 'px';
    cimg.style.transformOrigin = '0 0';
    cimg.style.transform = `translate(${c.x}px,${c.y}px) scale(${s})`;
  }
  function applyCropZoom(z) {
    const c = cropState;
    if (!c || !stage) return;
    const sw = stage.clientWidth, sh = stage.clientHeight;
    const oldS = c.base * c.zoom;
    const newS = c.base * z;
    const cx = sw / 2, cy = sh / 2;
    c.x = cx - (cx - c.x) * (newS / oldS);
    c.y = cy - (cy - c.y) * (newS / oldS);
    c.zoom = z;
    clampCrop();
    drawCrop();
  }
  let cropDrag = null;
  stage?.addEventListener('pointerdown', (e) => {
    if (!cropState) return;
    cropDrag = { px: e.clientX, py: e.clientY, x: cropState.x, y: cropState.y };
    stage.classList.add('dragging');
    stage.setPointerCapture(e.pointerId);
  });
  stage?.addEventListener('pointermove', (e) => {
    if (!cropDrag || !cropState) return;
    cropState.x = cropDrag.x + (e.clientX - cropDrag.px);
    cropState.y = cropDrag.y + (e.clientY - cropDrag.py);
    clampCrop();
    drawCrop();
  });
  ['pointerup', 'pointercancel'].forEach((ev) => stage?.addEventListener(ev, (e) => {
    cropDrag = null;
    stage.classList.remove('dragging');
    try { stage.releasePointerCapture(e.pointerId); } catch (_) {}
  }));
  stage?.addEventListener('wheel', (e) => {
    if (!cropState) return;
    e.preventDefault();
    const next = Math.min(3, Math.max(1, cropState.zoom - e.deltaY * 0.0015));
    zoomEl.value = next;
    applyCropZoom(next);
  }, { passive: false });
  zoomEl?.addEventListener('input', () => applyCropZoom(parseFloat(zoomEl.value) || 1));
  $('#obCropClose')?.addEventListener('click', closeCrop);
  $('#obCropCancel')?.addEventListener('click', closeCrop);
  cm?.addEventListener('click', (e) => { if (e.target === cm) closeCrop(); });
  $('#obCropOk')?.addEventListener('click', async () => {
    const c = cropState;
    if (!c || !stage) return;
    const sw = stage.clientWidth;
    const s = c.base * c.zoom;
    const sx = -c.x / s, sy = -c.y / s;
    const size = sw / s;
    const kind = c.kind;
    try {
      const im = await imgFromSrc(c.src);
      const out = 1024;
      const cv2 = document.createElement('canvas');
      cv2.width = out; cv2.height = out;
      const g = cv2.getContext('2d');
      g.imageSmoothingEnabled = true;
      g.imageSmoothingQuality = 'high';
      g.drawImage(im, sx, sy, size, size, 0, 0, out, out);
      const url = cv2.toDataURL('image/png');
      closeCrop();
      await setCardImage(kind, url, '裁切图');
      hud('已应用方形裁切');
    } catch (err) {
      hud('裁切失败：' + err.message);
    }
  });

  // 「上传图案」隐藏输入（保留旧入口：多选批量入图案库）
  const patUpload = $('#patUploadP');
  patUpload?.addEventListener('change', async (e) => {
    const fs = [...(e.target.files || [])];
    e.target.value = '';
    if (!fs.length) return;
    for (const f of fs) await loadPatternFile(f);
  });

  function clearPatternUpload() {
    S.refImg = null;
    showCard('pat', null);
    hud('已删除图案图片');
  }
  // 供通用的上传窗口按钮条（bindShoeBoxActions）调用
  window.clearPatternUpload = clearPatternUpload;

  // 图案示例图索引（存到 S.patSamples，上传的自定义图案不会混进示例区）
  (async () => {
    try {
      const idx = await (await fetch('patterns/index.json', { cache: 'no-store' })).json();
      const list = idx.map((it) => {
        const img = new Image();
        img.src = 'patterns/' + encodeURIComponent(it.file);
        img.__name = it.name || '';
        return { img, name: it.name || '', category: it.category || '' };
      });
      S.patSamples = list;
      S.pats = (S.pats || []).concat(list);
      renderPatGrid();
      await Promise.all(list.map((p) => new Promise((res) => {
        if (p.img.complete && p.img.naturalWidth) return res();
        p.img.onload = res; p.img.onerror = res;
      })));
      hud(`示例图 · 图案 ${list.length} 款 · 鞋子款式 ${CLOTH_SAMPLES.length} 款`);
    } catch (e) {
      console.warn('图案示例图加载失败', e);
      hud('图案示例图加载失败：' + (e.message || e));
    }
  })();
  renderClothGrid();

  /* ---------- 生成 / 清空 ---------- */
  $('#footGenP')?.addEventListener('click', requestGenerate);
  $('#footClearP')?.addEventListener('click', () => {
    const had = !!(S.img || (Z.regions && Z.regions.length) || cardSrc.pat || cardSrc.cloth);
    if (!had) { hud('画布本来就是空的'); return; }
    if (S.img || (Z.regions && Z.regions.length)) clearCanvas();
    S.refImg = null;
    showCard('pat', null);
    showCard('cloth', null);
    const el = $('#shoeMetaP'); if (el) el.textContent = '';
    hud('图案替换页面已清空');
  });

  /* ---------- 效果图预览（本地合成，不是 AI 成片） ---------- */
  $('#btnEffectPreviewP')?.addEventListener('click', async () => {
    const { on } = genUnlocked();
    if (!on) {
      const why = genBlockReason();
      hud('无法预览：' + why);
      genLockedDialog(why);
      return;
    }
    if (fillAllMaskHoles(Z.regions)) redraw();
    const groups = buildGroups();
    if (!groups.length) { hud('没有可预览的图案选区'); return; }
    const btn = $('#btnEffectPreviewP');
    busy(true, '图案预览合成中…');
    if (btn) { btn.classList.add('is-busy'); btn.textContent = '生成预览中…'; }
    hud('正在生成图案替换效果图预览…');
    try {
      // 与「成片锚点」同一套物理引擎（server.py: api_pattern_preview）：
      // 预览 = 送模型的 TARGET = AI 要照抄的那张，三者同源，预览才可信。
      // 旧实现走 /api/render（面料 PBR 路径），平铺几何与旋转枢轴都和图案引擎不同，
      // 会出现「预览一个样、成片一个样」。
      const d = await postJSONWithBaseRetry('/api/pattern_preview', {
        module: 'pattern',
        image_id: S.imageId,
        base: S.imageId ? null : S.lastDataUrl,
        groups,
        preview_max_side: 1400,
      }, 120000);
      if (!d || d.ok === false || !d.image) throw new Error((d && d.msg) || '后端未返回预览图');
      showCompare(d.image, [{ label: '原图', src: originalDataURL() }],
        '图案替换预览（与成片锚点同源）',
        `${d.width || S.W}×${d.height || S.H} · ${groups.length} 组图案 · ${d.ms || 0}ms · 确定性物理渲染，非 AI 成片`);
      hud('效果图预览已生成 · ' + (d.ms || 0) + 'ms · 非 AI 成片');
    } catch (err) {
      const msg = String((err && err.message) || err);
      hud('预览失败：' + msg);
      segFail('效果图预览失败', msg, {
        title: '预览失败', retryLabel: '重试预览',
        onRetry: () => { clearFail(); $('#btnEffectPreviewP')?.click(); },
      });
    } finally {
      busy(false);
      if (btn) { btn.classList.remove('is-busy'); btn.textContent = '效果图预览'; }
    }
  });

  // 初始化：确保图案库/画质/按钮状态都按本页口径刷新
  renderPatGrid();
})();


/* ================================================================
   材质替换页：图案替换页的镜像板块（上传鞋图 + 材质图 → 分割 → 填入 → 生成）
   —— 去掉了「图案应用 / 效果图预览」；其余交互与图案替换一致。
   ================================================================ */
(function initMaterialPage() {
  const page = $('#pageMaterial');
  if (!page) return;

  /* ---------- 鞋图上传（单图 / 多图） ---------- */
  async function loadMaterialShoe(src) {
    if (!src) return;
    await loadShoeFromSrc(src);
    const el = $('#shoeMetaM'); if (el) el.textContent = `${S.W}×${S.H}`;
  }
  function bindMaterialShoePick(boxSel, inputSel, btnSel) {
    const box = $(boxSel), input = $(inputSel), btn = $(btnSel);
    if (!box || !input) return;
    const load = async (src) => {
      try { await loadMaterialShoe(src); }
      catch (err) { hud('载入失败：' + (err.message || err)); }
    };
    box.addEventListener('click', (e) => { if (e.target === btn) return; input.click(); });
    if (btn) btn.addEventListener('click', (e) => { e.stopPropagation(); input.click(); });
    ['dragenter', 'dragover'].forEach((ev) => box.addEventListener(ev, (e) => {
      e.preventDefault(); box.classList.add('over');
    }));
    ['dragleave', 'drop'].forEach((ev) => box.addEventListener(ev, (e) => {
      e.preventDefault(); box.classList.remove('over');
    }));
    box.addEventListener('drop', async (e) => {
      const dt = e.dataTransfer;
      const f = firstDroppedFile(dt);
      if (f && isImageFile(f)) { await load(await readAsDataUrl(f)); return; }
      const url = pickDragUrl(dt);
      if (url) { await load(url); return; }
      hud('没有识别到图片文件，请从资源管理器把图片拖进来，或点击窗口选择文件');
    });
    input.addEventListener('change', async (e) => {
      const f = e.target.files && e.target.files[0];
      e.target.value = '';
      if (!f || !isImageFile(f)) return;
      await load(await readAsDataUrl(f));
    });
  }
  /* 上传卡改为「鞋子款式图片 + 材质图片」两张 1:1 卡（左鞋右材质）：
     点击 / 拖拽 / 从作品选择 / 示例图片 / 删除 / 剪裁统一由卡片自己处理，
     不再使用旧的单图-多图模式与 .sb-thumb 缩略图。 */

  /* ---------- 示例图：材质示例图（点一下 = 填入材质卡 + 按原逻辑填当前选区） ---------- */
  function renderMatGrid() {
    const g = $('#matSamplesGrid');
    if (!g) return;
    g.innerHTML = '';
    const list = (S.matSamples && S.matSamples.length) ? S.matSamples : (S.matsamples || []);
    // 快捷格：每个材质分类先各取 1 张（鞋带/鞋底/金属都能看到），再按顺序补满 4 格
    const picked = [];
    const seenCat = new Set();
    list.forEach((p) => {
      const c = p.category || '';
      if (!seenCat.has(c)) { seenCat.add(c); picked.push(p); }
    });
    list.forEach((p) => { if (picked.length < 4 && picked.indexOf(p) === -1) picked.push(p); });
    picked.slice(0, 4).forEach((pat) => {
      const d = document.createElement('div');
      d.className = 'ob-thumb';
      d.title = (pat.category && !String(pat.name).startsWith(pat.category)
        ? `${pat.category} · ${pat.name}` : pat.name)
        + (pat.img && pat.img.__text_only ? '（纯文字·只发文字指令）'
          : (pat.img && pat.img.__prompt ? '（带预埋提示词）' : ''));
      const im = document.createElement('img');
      im.src = pat.img.src || pat.img.toDataURL();
      im.alt = pat.name || '';
      d.appendChild(im);
      d.addEventListener('click', async () => {
        try { await setCardImage('mat', im.src, pat.name); } catch (_) {}
        applyMaterial(pat);
      });
      g.appendChild(d);
    });
  }
  function applyMaterial(pat) {
    if (!pat || !pat.img) return;
    if (!Z.finalized) {
      hud('请先完成结构分割，再点选区填材质');
      return;
    }
    const r = Z.active || (Z.regions.length === 1 ? Z.regions[0] : null);
    if (!r || !r.bbox) {
      hud('请先在画布上点选一个选区，再点材质填入');
      return;
    }
    fillPatternRegion(r, pat.img, pat.name);
    // 该材质自带预埋提示词：生成时直接执行这段指令，不再走默认文案
    if (pat.img && pat.img.__text_only) {
      hud(`${pat.name} · 纯文字材质：生成只发原图+选区边界+文字指令，不送参考小样`);
    } else if (pat.img && pat.img.__prompt) {
      hud(`${pat.name} · 已启用预埋提示词，生成时按该材质专用指令执行`);
    }
  }
  function addMaterial(img, name) {
    const pat = { img, name: name || img.__name || '材质', category: '自定义' };
    S.matsamples.unshift(pat);
    renderMatGrid();
    return pat;
  }
  function loadMaterialFromSrc(src, name, applyNow) {
    return new Promise((res, rej) => {
      const img = new Image();
      img.onload = () => {
        img.__name = name || '材质';
        const pat = addMaterial(img, name);
        // 同时作为本页「材质图片」卡的预览（只写材质页，绝不碰其他页）
        if (isPatternWork()) {
          S.refImg = img;
          try { showCard('mat', src); } catch (_) {}
        }
        if (applyNow !== false && isPatternWork()) applyMaterial(pat);
        res(pat);
      };
      img.onerror = () => rej(new Error('材质格式不受支持'));
      img.src = src;
    });
  }
  function loadMaterialFile(file) {
    if (!file) return Promise.resolve(null);
    if (!isImageFile(file)) { hud(`「${file.name || '未知文件'}」不是图片，已跳过`); return Promise.resolve(null); }
    const name = String(file.name || '材质').replace(/\.[^.]+$/, '').slice(0, 24) || '材质';
    return readAsDataUrl(file)
      .then((src) => loadMaterialFromSrc(src, name))
      .catch(() => { hud(`「${file.name || '文件'}」读取失败，请另存为 JPG/PNG 再试`); return null; });
  }

  /* ---------- 上传卡：鞋子款式图片（左） / 材质图片（右）（1:1 卡） ---------- */
  const CARDS = {
    cloth: { box: $('#dropShoeM'), input: $('#shoeInputM'), cn: '鞋子款式' },
    mat: { box: $('#dropMatM'), input: $('#matInputM'), cn: '材质' },
  };
  const cardSrc = { mat: null, cloth: null };
  const CLOTH_SAMPLES = [
    // tags：示例图弹窗顶部标签筛选用（小白鞋 / 平底鞋），一款可带多个标签；
    // 厚底（豹纹潮鞋）不算平底，只出现在「全部」里
    { src: 'onbody/shoe-1.png', name: 'D&G 粉色爱心滑板鞋', tags: ['小白鞋', '平底鞋'] },
    { src: 'onbody/shoe-2.png', name: 'Kate Spade 美乐蒂滑板鞋', tags: ['小白鞋', '平底鞋'] },
    { src: 'onbody/shoe-3.png', name: 'NUOSMIQ 浅蓝德训鞋', tags: ['平底鞋'] },
    { src: 'onbody/shoe-4.png', name: 'KENZO 牛仔德训鞋', tags: ['平底鞋'] },
    { src: 'onbody/shoe-5.png', name: 'Via Marte 米白小白鞋', tags: ['小白鞋', '平底鞋'] },
    { src: 'onbody/shoe-6.png', name: 'Kate Spade 米奇小白鞋', tags: ['小白鞋', '平底鞋'] },
    { src: 'onbody/shoe-7.png', name: 'Buffalo 豹纹潮鞋', tags: [] },
  ];
  const imgFromSrc = (src) => new Promise((res, rej) => {
    const i = new Image();
    i.onload = () => res(i);
    i.onerror = () => rej(new Error('图片读取失败'));
    i.src = src;
  });

  function cardOf(kind) {
    const c = CARDS[kind];
    return c && c.box ? c.box.closest('.ob-card') : null;
  }
  function showCard(kind, src) {
    const card = cardOf(kind);
    if (!card) return;
    const drop = card.querySelector('.ob-drop');
    const box = card.querySelector('.ob-img');
    const im = box && box.querySelector('img');
    cardSrc[kind] = src || null;
    if (src) {
      if (im) im.src = src;
      drop.classList.add('hide');
      box.classList.remove('hide');
    } else {
      if (im) im.removeAttribute('src');
      if (box) { box.classList.add('hide'); box.classList.remove('show-ops'); }
      drop.classList.remove('hide');
    }
    // 只有鞋子款式 + 材质两张卡都就位时才隐藏示例图；只上传其中一张（包括只上传材质）保持原样。
    // 删除任意一张图片 / 清空时恢复显示。所有入口（上传、拖拽、作品、示例图）都走 showCard。
    const samplesWrap = $('#materialSamplesWrap');
    if (samplesWrap) samplesWrap.classList.toggle('hide', !!(cardSrc.mat && cardSrc.cloth));
    renderCrops();
  }
  window.matPageShowCard = showCard;

  function renderCrops() {
    const wrap = $('#obCropsM');
    if (!wrap) return;
    wrap.innerHTML = '';
    ['mat', 'cloth'].forEach((k) => {
      if (!cardSrc[k]) return;
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'ob-crop-btn';
      b.dataset.obCrop = k;
      b.innerHTML = '<svg class="ob-ico" style="width:14px;height:14px"><use href="#obIcoCrop"/></svg>剪裁图片(非必选)';
      wrap.appendChild(b);
    });
  }

  /* 统一入口：材质卡只记录材质；鞋子款式卡同时进画布（主图） */
  function setCardImage(kind, src, name) {
    return new Promise((res, rej) => {
      const probe = new Image();
      probe.onload = async () => {
        showCard(kind, src);
        if (kind === 'mat') {
          probe.__name = name || '材质';
          S.refImg = probe;
          res({ src, name });
          return;
        }
        try { await loadMaterialShoe(src); res({ src, name }); }
        catch (e) { rej(e); }
      };
      probe.onerror = () => rej(new Error('图片格式不受支持'));
      probe.src = src;
    });
  }
  window.matPageSetImage = setCardImage;

  Object.keys(CARDS).forEach((kind) => {
    const { box, input, cn } = CARDS[kind];
    if (!box || !input) return;

    box.addEventListener('click', (e) => {
      if (e.target.closest('.ob-work-btn')) return;
      input.click();
    });
    box.querySelector('.ob-work-btn')?.addEventListener('click', (e) => {
      e.stopPropagation();
      openWorksPick(kind === 'mat' ? 'matM' : 'clothM');
    });

    input.addEventListener('change', async () => {
      const f = input.files && input.files[0];
      input.value = '';
      if (!f) return;
      if (!isImageFile(f)) { hud('请选择图片文件（jpg / png）'); return; }
      try {
        if (kind === 'mat') {
          await loadMaterialFile(f);       // 入材质库 + 设 S.refImg + 填当前选区
        } else {
          const src = await readAsDataUrl(f);
          await setCardImage('cloth', src, String(f.name || '').replace(/\.[^.]+$/, '').slice(0, 24));
        }
        hud(`已上传${cn}图片`);
      } catch (err) {
        hud(`${cn}图片读取失败：${err.message}`);
      }
    });

    ['dragenter', 'dragover'].forEach((ev) => box.addEventListener(ev, (e) => {
      e.preventDefault();
      box.classList.add('over');
    }));
    ['dragleave', 'dragend'].forEach((ev) => box.addEventListener(ev, () => box.classList.remove('over')));
    box.addEventListener('drop', async (e) => {
      e.preventDefault();
      box.classList.remove('over');
      const f = firstDroppedFile(e.dataTransfer);
      if (!f) { hud('请拖入一张图片'); return; }
      if (!isImageFile(f)) { hud('请拖入图片文件（jpg / png）'); return; }
      try {
        if (kind === 'mat') {
          await loadMaterialFile(f);
        } else {
          const src = await readAsDataUrl(f);
          await setCardImage('cloth', src, String(f.name || '').replace(/\.[^.]+$/, '').slice(0, 24));
        }
        hud(`已上传${cn}图片`);
      } catch (err) {
        hud(`${cn}图片读取失败：${err.message}`);
      }
    });
  });

  /* 悬浮操作：重新上传 / 我的作品 / 示例图片 / 删除图片 / 剪裁图片 */
  document.querySelectorAll('#pageMaterial .ob-ops [data-ob-act]').forEach((btn) => {
    btn.addEventListener('click', async (e) => {
      e.stopPropagation();
      const card = btn.closest('.ob-card');
      const kind = card && card.dataset.obKind;
      if (!kind) return;
      const act = btn.dataset.obAct;
      if (act === 'reup') { CARDS[kind].input.click(); return; }
      if (act === 'works') { openWorksPick(kind === 'mat' ? 'matM' : 'clothM'); return; }
      if (act === 'sample') { openSampleModal(kind); return; }
      if (act === 'crop') { openCrop(kind); return; }
      if (act === 'del') {
        if (kind === 'mat') {
          S.refImg = null;
          showCard('mat', null);
          hud('已删除材质图片');
        } else {
          showCard('cloth', null);
          if (S.img || (Z.regions && Z.regions.length)) clearCanvas();
          hud('已删除鞋子款式图片');
        }
      }
    });
  });

  $('#obCropsM')?.addEventListener('click', (e) => {
    const b = e.target.closest('[data-ob-crop]');
    if (b) openCrop(b.dataset.obCrop);
  });

  /* ---------- 示例图：鞋子款式示例图 ---------- */
  function renderClothGrid() {
    const g = $('#obGridClothM');
    if (!g) return;
    g.innerHTML = '';
    CLOTH_SAMPLES.slice(0, 4).forEach((it) => {
      const d = document.createElement('div');
      d.className = 'ob-thumb';
      d.title = it.name;
      const im = document.createElement('img');
      im.src = it.src;
      im.alt = it.name;
      d.appendChild(im);
      d.addEventListener('click', async () => {
        try {
          await setCardImage('cloth', it.src, it.name);
          hud(`已载入示例图「${it.name}」`);
        } catch (err) { hud('示例图载入失败：' + err.message); }
      });
      g.appendChild(d);
    });
  }

  /* ---------- 更多示例图弹窗 ---------- */
  const sm = $('#matSampleModal');
  let sampleTarget = 'mat', samplePick = null;
  // 标签筛选状态（每个入口各记各的）；'全部' = 不筛
  const sampleTag = { mat: '全部', cloth: '全部' };
  // 标签定义：照搬面料库「全部 + 若干分类标签，点一下筛选」
  const SAMPLE_TAGS = { cloth: ['小白鞋', '平底鞋'], mat: ['鞋带', '鞋底', '鞋跟'] };
  // 材质示例图的标签由 index.json 的 category 映射而来
  // （金属材质暂无对应标签，只在「全部」里出现，不会被藏掉）
  const MAT_CAT_TAG = { '鞋带材质': '鞋带', '鞋底材质': '鞋底', '鞋跟': '鞋跟' };
  function sampleTagsOf(kind, it) {
    if (kind === 'cloth') return it.tags || [];
    return (it.pat && MAT_CAT_TAG[it.pat.category]) ? [MAT_CAT_TAG[it.pat.category]] : [];
  }
  // 弹窗里显示的名字去掉括号说明（用户要求：不要括号内容）
  const stripParen = (s) => String(s || '').replace(/[（(][^）)]*[）)]/g, '').replace(/\s{2,}/g, ' ').trim();
  // 方格/大图都是正方形 cover 裁切；个别竖构图主体在下半部（高透亚克力鞋跟），
  // 需要把取景推到最下才看得到鞋跟
  const SAMPLE_FOCUS = { '高透亚克力': 'center bottom' };
  function sampleList(kind) {
    if (kind === 'mat') {
      return (S.matSamples || []).map((p) => ({
        src: p.img.src || p.img.toDataURL(), name: stripParen(p.name), pat: p,
      }));
    }
    return CLOTH_SAMPLES;
  }
  // 示例图格子：照搬面料库草稿格 .fab-cell 的外观（4 列大方格 / hover 放大 / 底部名称 /
  // hover 毛玻璃三键 / 单击选中 / 双击大图预览）。数据仍是各自的示例图，不改变载入流程。
  function sampleCell(it, grid) {
    const cell = document.createElement('div');
    cell.className = 'fab-cell';
    cell._sample = it;
    cell.title = it.name || '';
    const im = document.createElement('img');
    im.src = it.src;
    im.alt = it.name || '';
    im.draggable = false;
    if (SAMPLE_FOCUS[it.name]) im.style.objectPosition = SAMPLE_FOCUS[it.name];
    cell.appendChild(im);
    const nm = document.createElement('span');
    nm.className = 'nm';
    nm.textContent = it.name || '';
    cell.appendChild(nm);
    // 选中勾角标（与面料库选中态同一套 .pick / .sel 样式）
    const pick = document.createElement('span');
    pick.className = 'pick';
    pick.textContent = '✓';
    cell.appendChild(pick);
    // hover 毛玻璃两键：下载 / 选用（示例图为内置只读数据，无删除键，同面料库系统面料）
    const acts = document.createElement('div');
    acts.className = 'fab-acts';
    const mkAct = (act, label) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'glass-btn';
      b.dataset.act = act;
      b.textContent = label;
      b.addEventListener('click', (e) => {
        e.stopPropagation();
        if (act === 'download') downloadSample(it);
        else if (act === 'use') pickAndApply(it);
      });
      return b;
    };
    acts.appendChild(mkAct('download', '下载'));
    acts.appendChild(mkAct('use', '选用'));
    cell.appendChild(acts);
    // 单击 = 选中 + 打开大图预览（照搬面料库：点格子就弹小窗，小窗里点「选用」才载入）
    cell.addEventListener('click', () => {
      grid.querySelectorAll('.fab-cell.sel').forEach((x) => x.classList.remove('sel'));
      cell.classList.add('sel');
      samplePick = it;
      openSamplePreview(it);
    });
    cell.addEventListener('dragstart', (e) => { e.preventDefault(); e.stopPropagation(); });
    return cell;
  }

  function downloadSample(it) {
    const src = it.src;
    const a = document.createElement('a');
    a.href = src;
    a.download = (it.name || 'sample').replace(/[^\w\u4e00-\u9fa5.-]/g, '_') + '.png';
    document.body.appendChild(a); a.click(); a.remove();
    hud(`已下载：${it.name}`);
  }

  // 「选用」（格子毛玻璃键 / 预览弹窗）与底部「确定」共用：载入当前弹窗对应的卡片
  async function pickAndApply(it) {
    if (!it) return;
    const kind = sampleTarget;
    closeSampleModal();
    closeSamplePreview();
    try {
      await setCardImage(kind, it.src, it.name);
      if (kind === 'mat') {
        const pat = it.pat || { img: await imgFromSrc(it.src), name: it.name };
        applyMaterial(pat);
      }
      hud(`已载入示例图「${it.name}」`);
    } catch (err) { hud('示例图载入失败：' + err.message); }
  }

  /* 标签行：全部 + 各分类，样式与面料库 .fab-tag 完全一致（悬浮置顶由 CSS 负责） */
  function renderSampleTags(kind, items) {
    const box = $('#matSampleTags');
    if (!box) return;
    box.innerHTML = '';
    const row = document.createElement('div');
    row.className = 'fab-tagrow';
    const cur = sampleTag[kind] || '全部';
    const mk = (text, cls, on, tip) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'fab-tag' + (cls ? ' ' + cls : '') + (on ? ' on' : '');
      b.textContent = text;
      if (tip) b.title = tip;
      return b;
    };
    const all = mk('全部', 'fixed', cur === '全部', '显示全部示例图');
    all.addEventListener('click', () => {
      if (cur === '全部') return;
      sampleTag[kind] = '全部';
      renderSampleBody(kind);
    });
    row.appendChild(all);
    (SAMPLE_TAGS[kind] || []).forEach((t) => {
      const n = items.filter((it) => sampleTagsOf(kind, it).includes(t)).length;
      const b = mk(t, 'sys-tag', cur === t, n ? `只看「${t}」· ${n} 张` : `「${t}」下暂无示例图`);
      b.addEventListener('click', () => {
        if (cur === t) return;
        sampleTag[kind] = t;
        renderSampleBody(kind);
      });
      row.appendChild(b);
    });
    box.appendChild(row);
  }

  /* 按当前标签渲染（标签行 + 分组方格）；只重画网格，不动已选中的示例图 */
  function renderSampleBody(kind) {
    const grid = $('#matSampleGrid');
    if (!grid) return;
    const items = sampleList(kind);
    renderSampleTags(kind, items);
    const cur = sampleTag[kind] || '全部';
    const list = cur === '全部' ? items : items.filter((it) => sampleTagsOf(kind, it).includes(cur));
    grid.innerHTML = '';
    // 材质库按分类分组展示（鞋带材质 / 鞋底材质 / 金属材质 / 鞋跟），每组一个小标题；
    // 鞋子款式示例没有分类，仍平铺成 4 列方格。
    const order = [];
    const byCat = new Map();
    list.forEach((it) => {
      const cat = (kind === 'mat' && it.pat) ? (it.pat.category || '') : '';
      if (!byCat.has(cat)) { byCat.set(cat, []); order.push(cat); }
      byCat.get(cat).push(it);
    });
    const grouped = order.some((c) => !!c);
    grid.classList.toggle('ob-mstack', grouped);
    order.forEach((cat) => {
      let host = grid;
      if (cat) {
        const sec = document.createElement('div');
        sec.className = 'ob-mgroup';
        const t = document.createElement('div');
        t.className = 'ob-mgtitle';
        const label = document.createElement('span');
        label.textContent = cat;
        const cnt = document.createElement('i');
        cnt.textContent = String(byCat.get(cat).length);
        t.appendChild(label); t.appendChild(cnt);
        const inner = document.createElement('div');
        inner.className = 'fab-grid';
        sec.appendChild(t); sec.appendChild(inner);
        grid.appendChild(sec);
        host = inner;
      }
      byCat.get(cat).forEach((it) => host.appendChild(sampleCell(it, grid)));
    });
    if (!list.length) {
      const empty = document.createElement('div');
      empty.className = 'fab-empty';
      empty.textContent = cur === '全部' ? '还没有示例图' : `「${cur}」下还没有示例图`;
      grid.appendChild(empty);
    }
    // 换标签后保留上次的勾选（选中的图被筛掉也照样记得，点「确定」仍可载入）
    if (samplePick) {
      grid.querySelectorAll('.fab-cell').forEach((c) => {
        c.classList.toggle('sel', c._sample === samplePick);
      });
    }
    const body = $('#matSampleBody');
    if (body) body.scrollTop = 0;   // 换标签回到顶部，避免停在半空
  }

  function openSampleModal(kind) {
    if (!sm) return;
    sampleTarget = kind;
    samplePick = null;
    const t = $('#matSampleTitle');
    if (t) t.textContent = kind === 'mat' ? '材质示例图' : '鞋子款式示例图';
    renderSampleBody(kind);
    sm.classList.remove('hide');
    const showNow = () => sm.classList.add('show');
    requestAnimationFrame(() => requestAnimationFrame(showNow));
    setTimeout(showNow, 80);   // 后台标签页里 rAF 会被暂停，兜底保证弹窗可见
  }

  /* ---------- 示例图大图预览（照搬面料库 previewModal，独立实例） ---------- */
  const spv = $('#matSamplePreviewModal');
  let previewSample = null;
  // 底部按键每次打开按当前示例图重建（同面料库 openPreview 的 bar.innerHTML = ''），
  // 按下有 .hl 高亮反馈
  function mkSamplePvBtn(act, label) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'glass-btn';
    b.dataset.act = act;
    b.textContent = label;
    b.addEventListener('click', () => {
      const it = previewSample;
      if (!it) return;
      b.classList.add('hl');
      setTimeout(() => b.classList.remove('hl'), 200);
      if (act === 'download') downloadSample(it);
      else if (act === 'use') useSampleFromPreview(it);
    });
    return b;
  }
  // 「选用」= 选中这张示例图并载入上传卡片（同面料库：一步到位，用完关窗）
  function useSampleFromPreview(it) {
    if (!it) return;
    samplePick = it;
    const grid = $('#matSampleGrid');
    if (grid) {
      grid.querySelectorAll('.fab-cell').forEach((c) => {
        c.classList.toggle('sel', c._sample === it);
      });
    }
    pickAndApply(it);
  }
  function openSamplePreview(it) {
    if (!spv || !it) return;
    previewSample = it;
    const img = $('#matSamplePreviewImg');
    if (img) {
      img.src = it.src; img.alt = it.name || ''; img.draggable = false;
      img.style.objectPosition = SAMPLE_FOCUS[it.name] || '';   // 竖构图主体在下半部时把图往上推
    }
    const bar = $('#matSamplePreviewBar');
    if (bar) {
      bar.innerHTML = '';
      bar.appendChild(mkSamplePvBtn('download', '下载'));
      bar.appendChild(mkSamplePvBtn('use', '选用'));
    }
    spv.classList.remove('hide', 'closing');
    requestAnimationFrame(() => requestAnimationFrame(() => spv.classList.add('show')));
    setTimeout(() => spv.classList.add('show'), 80);
  }
  function closeSamplePreview() {
    if (!spv || spv.classList.contains('hide')) return;
    spv.classList.remove('show');
    spv.classList.add('closing');
    setTimeout(() => { spv.classList.add('hide'); spv.classList.remove('closing'); }, 230);
    previewSample = null;
  }
  $('#matSamplePreviewClose')?.addEventListener('click', closeSamplePreview);
  spv?.addEventListener('click', (e) => { if (e.target === spv) closeSamplePreview(); });
  function closeSampleModal() {
    if (!sm || sm.classList.contains('hide')) return;
    sm.classList.remove('show');
    setTimeout(() => sm.classList.add('hide'), 200);
  }
  // 「更多示例图」按钮（材质 / 鞋子款式各一个）
  document.querySelectorAll('#pageMaterial [data-ob-more]').forEach((b) => {
    b.addEventListener('click', () => openSampleModal(b.dataset.obMore));
  });
  $('#matSampleClose')?.addEventListener('click', closeSampleModal);
  $('#matSampleCancel')?.addEventListener('click', closeSampleModal);
  sm?.addEventListener('click', (e) => { if (e.target === sm) closeSampleModal(); });
  $('#matSampleOk')?.addEventListener('click', () => {
    if (!samplePick) { hud('请先选择一张示例图'); return; }
    pickAndApply(samplePick);
  });
  // Esc 关闭顺序：大图预览 → 示例图弹窗
  window.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape') return;
    if (spv && !spv.classList.contains('hide')) { closeSamplePreview(); return; }
    if (sm && !sm.classList.contains('hide')) closeSampleModal();
  });

  /* ---------- 方形裁切 ---------- */
  const cm = $('#matCropModal');
  const stage = $('#matCropStage');
  const cimg = $('#matCropImg');
  const zoomEl = $('#matCropZoom');
  let cropState = null;

  function openCrop(kind) {
    if (!cardSrc[kind] || !cm || !stage || !cimg) return;
    cropState = { kind, src: cardSrc[kind], zoom: 1, x: 0, y: 0, base: 1 };
    zoomEl.value = 1;
    cimg.onload = () => layoutCrop(true);
    cimg.src = cardSrc[kind];
    cm.classList.remove('hide');
    requestAnimationFrame(() => requestAnimationFrame(() => {
      cm.classList.add('show');
      layoutCrop(true);
    }));
  }
  function closeCrop() {
    if (!cm || cm.classList.contains('hide')) return;
    cm.classList.remove('show');
    setTimeout(() => cm.classList.add('hide'), 200);
    cropState = null;
  }
  function layoutCrop(reset) {
    const c = cropState;
    if (!c || !cimg.naturalWidth || !stage) return;
    const sw = stage.clientWidth, sh = stage.clientHeight;
    c.base = Math.max(sw / cimg.naturalWidth, sh / cimg.naturalHeight);
    if (reset) {
      c.x = (sw - cimg.naturalWidth * c.base) / 2;
      c.y = (sh - cimg.naturalHeight * c.base) / 2;
    }
    clampCrop();
    drawCrop();
  }
  function clampCrop() {
    const c = cropState;
    if (!c || !stage) return;
    const sw = stage.clientWidth, sh = stage.clientHeight;
    const s = c.base * c.zoom;
    const w = cimg.naturalWidth * s, h = cimg.naturalHeight * s;
    c.x = Math.min(0, Math.max(sw - w, c.x));
    c.y = Math.min(0, Math.max(sh - h, c.y));
  }
  function drawCrop() {
    const c = cropState;
    if (!c) return;
    const s = c.base * c.zoom;
    cimg.style.width = cimg.naturalWidth + 'px';
    cimg.style.height = cimg.naturalHeight + 'px';
    cimg.style.transformOrigin = '0 0';
    cimg.style.transform = `translate(${c.x}px,${c.y}px) scale(${s})`;
  }
  function applyCropZoom(z) {
    const c = cropState;
    if (!c || !stage) return;
    const sw = stage.clientWidth, sh = stage.clientHeight;
    const oldS = c.base * c.zoom;
    const newS = c.base * z;
    const cx = sw / 2, cy = sh / 2;
    c.x = cx - (cx - c.x) * (newS / oldS);
    c.y = cy - (cy - c.y) * (newS / oldS);
    c.zoom = z;
    clampCrop();
    drawCrop();
  }
  let cropDrag = null;
  stage?.addEventListener('pointerdown', (e) => {
    if (!cropState) return;
    cropDrag = { px: e.clientX, py: e.clientY, x: cropState.x, y: cropState.y };
    stage.classList.add('dragging');
    stage.setPointerCapture(e.pointerId);
  });
  stage?.addEventListener('pointermove', (e) => {
    if (!cropDrag || !cropState) return;
    cropState.x = cropDrag.x + (e.clientX - cropDrag.px);
    cropState.y = cropDrag.y + (e.clientY - cropDrag.py);
    clampCrop();
    drawCrop();
  });
  ['pointerup', 'pointercancel'].forEach((ev) => stage?.addEventListener(ev, (e) => {
    cropDrag = null;
    stage.classList.remove('dragging');
    try { stage.releasePointerCapture(e.pointerId); } catch (_) {}
  }));
  stage?.addEventListener('wheel', (e) => {
    if (!cropState) return;
    e.preventDefault();
    const next = Math.min(3, Math.max(1, cropState.zoom - e.deltaY * 0.0015));
    zoomEl.value = next;
    applyCropZoom(next);
  }, { passive: false });
  zoomEl?.addEventListener('input', () => applyCropZoom(parseFloat(zoomEl.value) || 1));
  $('#matCropClose')?.addEventListener('click', closeCrop);
  $('#matCropCancel')?.addEventListener('click', closeCrop);
  cm?.addEventListener('click', (e) => { if (e.target === cm) closeCrop(); });
  $('#matCropOk')?.addEventListener('click', async () => {
    const c = cropState;
    if (!c || !stage) return;
    const sw = stage.clientWidth;
    const s = c.base * c.zoom;
    const sx = -c.x / s, sy = -c.y / s;
    const size = sw / s;
    const kind = c.kind;
    try {
      const im = await imgFromSrc(c.src);
      const out = 1024;
      const cv2 = document.createElement('canvas');
      cv2.width = out; cv2.height = out;
      const g = cv2.getContext('2d');
      g.imageSmoothingEnabled = true;
      g.imageSmoothingQuality = 'high';
      g.drawImage(im, sx, sy, size, size, 0, 0, out, out);
      const url = cv2.toDataURL('image/png');
      closeCrop();
      await setCardImage(kind, url, '裁切图');
      hud('已应用方形裁切');
    } catch (err) {
      hud('裁切失败：' + err.message);
    }
  });

  // 「上传材质」隐藏输入（保留旧入口：多选批量入材质库）
  const patUpload = $('#matUploadM');
  patUpload?.addEventListener('change', async (e) => {
    const fs = [...(e.target.files || [])];
    e.target.value = '';
    if (!fs.length) return;
    for (const f of fs) await loadMaterialFile(f);
  });

  function clearMatUpload() {
    S.refImg = null;
    showCard('mat', null);
    hud('已删除材质图片');
  }
  // 供通用的上传窗口按钮条（bindShoeBoxActions）调用
  window.clearMatUpload = clearMatUpload;

  // 材质示例图索引（存到 S.matSamples，上传的自定义材质不会混进示例区）
  // 库目录 web/materials/，按 category 分为「鞋带材质 / 鞋底材质 / 金属材质 / 鞋跟」四组，
  // 分组顺序即 index.json 的条目顺序，新增分类只要在条目里写 category 即可
  (async () => {
    try {
      const idx = await (await fetch('materials/index.json', { cache: 'no-store' })).json();
      const list = idx.map((it) => {
        const img = new Image();
        img.src = 'materials/' + encodeURIComponent(it.file);
        img.__name = it.name || '';
        // 预埋提示词：该材质自带专用生成指令，填入选区时会随数据流到后端
        img.__prompt = it.prompt || '';
        // 纯文字材质标记：条目文字规格已完整，生成时不送小样（材质页专用）
        img.__text_only = !!it.text_only;
        // 透明标记：只有材质库显式标 translucent 的条目才走本地透明渲染
        img.__translucent = !!it.translucent;
        return { img, name: it.name || '', category: it.category || '', prompt: it.prompt || '', translucent: !!it.translucent, textOnly: !!it.text_only };
      });
      S.matSamples = list;
      S.matsamples = (S.matsamples || []).concat(list);
      renderMatGrid();
      await Promise.all(list.map((p) => new Promise((res) => {
        if (p.img.complete && p.img.naturalWidth) return res();
        p.img.onload = res; p.img.onerror = res;
      })));
      hud(`示例图 · 材质 ${list.length} 款 · 鞋子款式 ${CLOTH_SAMPLES.length} 款`);
    } catch (e) {
      console.warn('材质示例图加载失败', e);
      hud('材质示例图加载失败：' + (e.message || e));
    }
  })();
  renderClothGrid();

  /* ---------- 生成 / 清空 ---------- */
  $('#footGenM')?.addEventListener('click', requestGenerate);
  $('#footClearM')?.addEventListener('click', () => {
    const had = !!(S.img || (Z.regions && Z.regions.length) || cardSrc.mat || cardSrc.cloth);
    if (!had) { hud('画布本来就是空的'); return; }
    if (S.img || (Z.regions && Z.regions.length)) clearCanvas();
    S.refImg = null;
    showCard('mat', null);
    showCard('cloth', null);
    const el = $('#shoeMetaM'); if (el) el.textContent = '';
    hud('材质替换页面已清空');
  });

  // 初始化：确保材质库/画质/按钮状态都按本页口径刷新
  renderMatGrid();
  window.matPageRefreshSamples = renderMatGrid;
})();

/* ================================================================
   色系替换页：潘通色系库 + 色系调整（图像取色）
   原生 JS 移植自 chroma-pantone-picker，沿用本页深色 UI 风格。
   色值仅展示/记录，不参与生成。
   ================================================================ */
(function initPantone() {
  if (!$('#pantoneGrid')) return;

  /* ---------- 颜色换算（CIE Lab，与 5173 原版一致） ---------- */
  function hexToRgb(hex) {
    let v = String(hex || '').replace('#', '');
    if (v.length === 3) v = v.split('').map((c) => c + c).join('');
    const n = parseInt(v, 16);
    return { r: (n >> 16) & 255, g: (n >> 8) & 255, b: n & 255 };
  }
  function rgbToHex(r, g, b) {
    return '#' + [r, g, b].map((v) => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, '0')).join('').toUpperCase();
  }
  function hexToLab(hex) {
    const { r, g, b } = hexToRgb(hex);
    const lin = [r, g, b].map((c) => {
      const ch = c / 255;
      return ch > 0.04045 ? ((ch + 0.055) / 1.055) ** 2.4 : ch / 12.92;
    });
    const x = (lin[0] * 0.4124 + lin[1] * 0.3576 + lin[2] * 0.1805) / 0.95047;
    const y = lin[0] * 0.2126 + lin[1] * 0.7152 + lin[2] * 0.0722;
    const z = (lin[0] * 0.0193 + lin[1] * 0.1192 + lin[2] * 0.9505) / 1.08883;
    const f = [x, y, z].map((v) => (v > 0.008856 ? Math.cbrt(v) : (7.787 * v) + (16 / 116)));
    return { l: 116 * f[1] - 16, a: 500 * (f[0] - f[1]), b: 200 * (f[1] - f[2]) };
  }
  function distRgb(a, b) {
    return Math.sqrt((a.r - b.r) ** 2 + (a.g - b.g) ** 2 + (a.b - b.b) ** 2);
  }
  function familyOf(hex) {
    const { r, g, b } = hexToRgb(hex);
    const max = Math.max(r, g, b), min = Math.min(r, g, b), delta = max - min;
    const light = (max + min) / 2 / 255;
    if (delta < 14 || light < 0.24) return 'neutral';
    let h;
    if (max === r) h = 60 * (((g - b) / delta) % 6);
    else if (max === g) h = 60 * ((b - r) / delta + 2);
    else h = 60 * ((r - g) / delta + 4);
    if (h < 0) h += 360;
    if (h < 14 || h >= 345) return 'red';
    if (h < 40) return 'orange';
    if (h < 68) return 'yellow';
    if (h < 160) return 'green';
    if (h < 195) return 'cyan';
    if (h < 255) return 'blue';
    if (h < 290) return 'purple';
    if (h < 330) return 'pink';
    return 'red';
  }

  /* ---------- 从图片像素提取主色（与 5173 extractPalette 一致） ---------- */
  function extractPalette(imageData, limit = 5) {
    const { data: pixels, width, height } = imageData;
    const step = Math.max(4, Math.floor(Math.min(width, height) / 150));
    const bins = new Map();
    for (let y = 0; y < height; y += step) {
      for (let x = 0; x < width; x += step) {
        const i = (y * width + x) * 4;
        if (pixels[i + 3] < 200) continue;
        const r = pixels[i], g = pixels[i + 1], b = pixels[i + 2];
        const key = Math.round(r / 24) + '-' + Math.round(g / 24) + '-' + Math.round(b / 24);
        const bin = bins.get(key) || { count: 0, r: 0, g: 0, b: 0 };
        bin.count++; bin.r += r; bin.g += g; bin.b += b;
        bins.set(key, bin);
      }
    }
    const cand = [...bins.values()]
      .map((bin) => ({ count: bin.count, r: Math.round(bin.r / bin.count), g: Math.round(bin.g / bin.count), b: Math.round(bin.b / bin.count) }))
      .sort((a, b) => b.count - a.count).slice(0, 80);
    const picked = [];
    for (const th of [70, 45, 25, 0]) {
      for (const c of cand) {
        if (picked.includes(c)) continue;
        if (picked.every((p) => distRgb(p, c) > th)) { picked.push(c); if (picked.length === limit) break; }
      }
      if (picked.length === limit) break;
    }
    return picked.map(({ r, g, b }) => rgbToHex(r, g, b));
  }

  /* ---------- 状态 ---------- */
  let PT_DATA = null;          // 原始色库数据
  let ALL_COLORS = [];         // 全部色样（带 lib）
  let lib = 'ALL', fam = 'ALL', keyword = '';
  let shown = 0;               // 已渲染数量
  const PAGE = 120;            // 每批加载
  let currentSwatch = null;    // 当前选中的潘通色（展示用）
  let pickSrc = 'canvas';      // 取色源：canvas / ref
  let currentPick = null;      // 当前取到的色（hex）
  let pickPalette = [];        // 自动色板
  let pickedColors = [];       // 提取色系：已选用颜色
  let pickedColorsG = [];      // 渐变色系：已选用颜色（与提取互不相通）
  let ptPicked = [];           // 色系库弹窗底部「已选用色系」：独立清单，不与上面两个互通
  let ptPending = [];          // 色系替换页「潘通色系库」下方待选取：独立队列，
                               // 与弹窗已选、自定义提取/渐变的待选取都不互通

  /* 提取色系替换：吸管开关。只有点按钮开启后，画布才变吸管并允许取色。 */
  const pmEyeBtn = $('#pmEyeBtn');
  const pmEyeBtnG = $('#pmEyeBtnG');
  function setPmEye(active) {
    pmEyeActive = !!active;
    [pmEyeBtn, pmEyeBtnG].forEach((b) => b?.classList.toggle('on', pmEyeActive));
    cv.classList.toggle('picking-eye', pmEyeActive);
    ['#pmEyeHint', '#pmEyeHintG'].forEach((sel) => {
      const el = $(sel);
      if (el) el.textContent = pmEyeActive ? '已开启 · 点击画布鞋图取色' : '未开启 · 点击启用';
    });
    const hint = $('#pickHint');
    if (hint) hint.textContent = pmEyeActive
      ? '吸管已开启：在中间画布鞋图上点击取色；再点一次吸管或按 Esc 取消。'
      : (pickSrc === 'ref'
        ? '多图参考图模式：吸管仅支持中间画布，请切回「中间画布」；主色窗仍取上传鞋图。'
        : '在自定义色系里点「画布吸管」后，点击中间画布鞋图取色；也可从画布底部主色窗口中选。');
    const live = $('#pickLiveInfo');
    if (!pmEyeActive && live && /吸管|取样/.test(live.textContent)) live.textContent = '未开启吸管';
    if (pmEyeActive) cv.style.cursor = '';   // 交还给 .picking-eye 的吸管光标
    /* 参考图浮窗：吸管开启时同步换成取色光标 */
    const rf = $('#refFloat'); if (rf) rf.classList.toggle('picking', pmEyeActive);
  }
  [pmEyeBtn, pmEyeBtnG].forEach((btn) => btn?.addEventListener('click', () => {
    if (!pmEyeActive && pickSrc !== 'canvas') { hud('请先把取色源切回「中间画布」'); return; }
    setPmEye(!pmEyeActive);
    hud(pmEyeActive ? '吸管已开启：点击画布鞋图取色' : '吸管已关闭');
  }));
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && pmEyeActive) setPmEye(false);
  });

  /* ---------- 最近潘通匹配 ---------- */
  function closestPantone(hex, libraryId) {
    if (!ALL_COLORS.length) return null;
    const catalog = (libraryId && libraryId !== 'ALL')
      ? ALL_COLORS.filter((c) => c.lib === libraryId)
      : ALL_COLORS;
    const list = catalog.length ? catalog : ALL_COLORS;
    const src = hexToLab(hex);
    let best = list[0], min = Infinity;
    for (let i = 0; i < list.length; i++) {
      const c = list[i];
      if (c.l == null || c.a == null || c.b == null) continue;
      const d = Math.sqrt((src.l - c.l) ** 2 + (src.a - c.a) ** 2 + (src.b - c.b) ** 2);
      if (d < min) { min = d; best = c; }
    }
    if (!best) return null;
    return {
      code: best.c, name: best.n, hex: best.x, lib: best.lib,
      similarity: Math.max(0, Math.min(100, Math.round(100 - min * 1.35))),
    };
  }

  /* ---------- 选中色详情渲染：只保留色块 + 潘通色号 ---------- */
  function renderSelected(el, hex, match) {
    if (!el) return;
    if (!hex) { el.classList.add('hide'); return; }
    el.classList.remove('hide');
    const code = match ? match.code : '';
    el.innerHTML =
      '<div class="pt-top"><span class="pt-dot" style="background:' + hex + '"></span>'
      + '<span><b>' + (code ? 'PANTONE ' + code : hex) + '</b></span></div>';
    el.dataset.hex = hex;
  }
  function escapeHtml(s) {
    return String(s || '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }
  document.addEventListener('click', (e) => {
    const b = e.target.closest('[data-pt-act]');
    if (!b) return;
    const el = b.closest('.pt-selected');
    if (!el || !el.dataset.hex) return;
    const code = el.querySelector('b')?.textContent || '';
    const text = b.dataset.ptAct === 'copyhex' ? el.dataset.hex : (code.replace('PANTONE ', '') || el.dataset.hex);
    copyText(text);
    hud('已复制 ' + text);
  });
  function copyText(text) {
    try {
      if (navigator.clipboard && window.isSecureContext) { navigator.clipboard.writeText(text); return; }
    } catch (_) {}
    const ta = document.createElement('textarea');
    ta.value = text; ta.style.position = 'fixed'; ta.style.opacity = '0';
    document.body.appendChild(ta); ta.select();
    try { document.execCommand('copy'); } catch (_) {}
    ta.remove();
  }

  /* ---------- 色库筛选 + 渲染 ---------- */
  let filterCache = { key: null, list: [] };
  function filteredColors() {
    const q = keyword.trim().toLowerCase();
    const key = lib + '|' + fam + '|' + q;
    if (filterCache.key === key) return filterCache.list;
    const list = ALL_COLORS.filter((c) => {
      if (lib !== 'ALL' && c.lib !== lib) return false;
      if (fam !== 'ALL' && familyOf(c.x) !== fam) return false;
      if (!q) return true;
      return (c.c || '').toLowerCase().includes(q) || (c.n || '').toLowerCase().includes(q);
    });
    filterCache = { key, list };
    return list;
  }
  function makeSwatch(c) {
    const cell = document.createElement('div');
    cell.className = 'pt-swatch' + (currentSwatch && currentSwatch.c === c.c && currentSwatch.lib === c.lib ? ' on' : '');
    cell.title = 'PANTONE ' + c.c + ' · ' + c.n + ' · ' + c.x + ' · ' + c.lib;
    cell.dataset.code = c.c; cell.dataset.lib = c.lib; cell.dataset.hex = c.x; cell.dataset.name = c.n;
    cell.innerHTML = '<span class="bar" style="background:' + c.x + '"></span><span class="lbl">' + escapeHtml(c.c) + '</span>';
    return cell;
  }
  function renderGrid(reset) {
    const grids = [$('#pantoneGrid'), $('#ptInlineGrid')].filter(Boolean);
    if (!grids.length) return;
    const count = $('#ptCount'), inlineCount = $('#ptInlineCount');
    const moreRows = [$('#ptMoreRow')].filter(Boolean);
    if (reset) { grids.forEach((g) => { g.innerHTML = ''; }); shown = 0; }
    const list = filteredColors();
    if (!list.length) {
      grids.forEach((g) => { g.innerHTML = '<div class="pantone-empty">没有匹配的色样</div>'; });
      moreRows.forEach((r) => r.classList.add('hide'));
      if (count) count.textContent = '共 0 色';
      if (inlineCount) inlineCount.textContent = '共 0 色';
      return;
    }
    const end = Math.min(shown + PAGE, list.length);
    grids.forEach((g) => {
      const frag = document.createDocumentFragment();
      for (let i = shown; i < end; i++) frag.appendChild(makeSwatch(list[i]));
      g.appendChild(frag);
    });
    shown = end;
    const label = '共 ' + list.length + ' 色 · 已显示 ' + Math.min(shown, list.length);
    if (count) count.textContent = label;
    if (inlineCount) inlineCount.textContent = label;
    moreRows.forEach((r) => r.classList.toggle('hide', shown >= list.length));
  }
  function resetAndRender() {
    renderGrid(true);
    try { $('#pantoneGrid').scrollTop = 0; } catch (_) {}
    try { $('#ptInlineGrid').scrollTop = 0; } catch (_) {}
  }

  /* ---------- 加载数据 ---------- */
  function loadData() {
    fetch('dsd-pantone.json?v=20261203f')
      .then((r) => { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); })
      .then((d) => {
        PT_DATA = d;
        // 新版潘通色库（3023 色）统一替代旧 pantone-fhi.json，作为色号匹配数据源
        ALL_COLORS = (d.match || []).map((c) => ({ ...c }));
        filterCache = { key: null, list: [] };
        resetAndRender();
        // 数据就绪后渲染色号匹配工具（无取色时用默认色展示）
        renderMatchTool(currentPick || pmSource || '#0F4C81');
        // 色库就绪后把取色器各色标重新吸附到真实潘通色
        try { gpSnapAll(); gpRender(); } catch (_) { /* 取色器尚未挂载 */ }
      })
      .catch((err) => {
        const grid = $('#pantoneGrid');
        if (grid) grid.innerHTML = '<div class="pantone-empty">色库加载失败：' + escapeHtml(err.message || err) + '</div>';
        const c = $('#ptCount'); if (c) c.textContent = '';
      });
  }

  /* ---------- 弹窗开关（仿面料库） ---------- */
  const ptModal = $('#pantoneModal');
  let ptCloseTimer = null;
  const openPt = () => {
    if (!ptModal) return;
    if (ptCloseTimer) { clearTimeout(ptCloseTimer); ptCloseTimer = null; }
    ptModal.classList.remove('hide');
    requestAnimationFrame(() => requestAnimationFrame(() => ptModal.classList.add('show')));
  };
  const closePt = () => {
    if (!ptModal || ptModal.classList.contains('hide')) return;
    ptModal.classList.remove('show');
    ptCloseTimer = setTimeout(() => { ptModal.classList.add('hide'); ptCloseTimer = null; }, 260);
  };
  $('#btnOpenPantone')?.addEventListener('click', openPt);
  $('#btnClosePantone')?.addEventListener('click', closePt);
  ptModal?.addEventListener('click', (e) => { if (e.target === ptModal) closePt(); });
  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && ptModal && !ptModal.classList.contains('hide')) closePt();
  });

  /* ---------- 色库事件 ---------- */
  $('#ptSearch')?.addEventListener('input', (e) => { keyword = e.target.value || ''; resetAndRender(); });
  document.querySelectorAll('#ptFamilyChips button').forEach((b) => {
    b.addEventListener('click', () => {
      document.querySelectorAll('#ptFamilyChips button').forEach((x) => x.classList.remove('on'));
      b.classList.add('on'); fam = b.dataset.fam; resetAndRender();
    });
  });
  $('#ptMore')?.addEventListener('click', () => renderGrid(false));
  /* 右栏色库预览窗：滚动到底自动追加，不再需要「加载更多」按钮 */
  $('#ptInlineGrid')?.addEventListener('scroll', (e) => {
    const g = e.currentTarget;
    if (!g || g.scrollHeight - g.scrollTop - g.clientHeight > 40) return;
    if (shown >= filteredColors().length) return;
    renderGrid(false);
  }, { passive: true });
  function renderSwatchSelected() {
    if (!currentSwatch) return;
    const info = { code: currentSwatch.c, name: currentSwatch.n, lib: currentSwatch.lib };
    // 右栏按钮下方展示当前选中色（只留色块 + 潘通色号）
    renderSelected($('#ptSelected'), currentSwatch.x, info);
  }
  /* 渐变页潘通色卡底部 HEX 行对应的目标（每行一个已选色 / 渐变端点） */
  let gpCardTargets = [];
  /* 渐变页「已选用色系」列表：当前点中的那一行（-1 = 未点选，下载不可用） */
  let gpPickedSel = -1;
  let gpListItems = [];       // 与列表 DOM 一一对应的颜色条目（色号/名称/hex）
  /* 把一款已选色解析成潘通色号 + 名称 + 色值，供渐变潘通色卡显示/下载共用 */
  function gpColorInfo(c) {
    const pi = c && c.pi ? c.pi : null;
    let code = pi && pi.code ? String(pi.code).replace(/^PANTONE\s*/i, '') : '';
    let name = pi && pi.name ? pi.name : '';
    let lib = pi && pi.lib ? pi.lib : '';
    const hex = c && c.x ? c.x : '#000000';
    if (!code || !name) {
      const m = closestPantoneFull(hex, lib || pmLib);
      if (m) {
        code = code || m.code;
        name = name || m.name;
        lib = lib || m.lib;
      }
    }
    return {
      code: code || 'CUSTOM',
      name: name || '自定义色',
      lib: lib || '',
      hex: hex,
    };
  }
  /* 已选用色系列表（弹窗底部固定栏）：色块 + 色号，点选复用，× 删除 */
  function colorLabel(c) {
    if (!c.custom) return 'PANTONE ' + c.c + ' · ' + (c.n || '');
    const base = c.n || '自定义色系';
    return (c.codes && c.codes.length) ? base + ' · ' + c.codes.join(' + ') : base;
  }
  /* 统一的一行「色系 + HEX/R/G/B」：460x30，左侧色系(带删除)，右侧 HEX 输入。
     每款已选色系一行，与已选列表强绑定、顺序一一对应。 */
  let pmCardTargets = [];
  let pmActivePick = -1;              // 提取页当前点选中的那一行（-1 = 未选）
  /* 提取页色系行名称：不再用「CW01 / 提取色系」，统一改成该色最接近的潘通色号 */
  const _pmCodeCache = new Map();
  function pmPantoneOf(c) {
    if (!c) return { code: 'CUSTOM', name: '', lib: '', hex: '#000000' };
    const hex = (/^#/.test(c.x || '') ? c.x : '#000000').toUpperCase();
    const key = hex + '|' + (pmLib || '');
    if (_pmCodeCache.has(key)) return _pmCodeCache.get(key);
    let info = gpColorInfo(c);
    if (!info || info.code === 'CUSTOM' || !info.code) {
      const m = ALL_COLORS.length ? closestPantoneFull(hex, pmLib) : null;
      info = m
        ? { code: m.code, name: m.name || '', lib: m.lib || '', hex }
        : { code: 'CUSTOM', name: '', lib: '', hex };
    }
    _pmCodeCache.set(key, info);
    return info;
  }
  function renderHexRows(box, arr, tab) {
    if (!box) return [];
    box.innerHTML = '';
    const targets = [];
    arr.forEach((c, i) => {
      const hex = (/^#/.test(c.x || '') ? c.x : '#000000').toUpperCase();
      const info = tab === 'grad' ? gpColorInfo(c) : pmPantoneOf(c);
      const rgb = hexToRgb(hex);
      const row = document.createElement('div');
      row.className = 'card-hex-row';
      row.dataset.chrRow = String(i);
      row.dataset.chrTab = tab;
      const left = document.createElement('div');
      left.className = 'chr-left';
      const chip = document.createElement('i');
      chip.className = 'chr-chip'; chip.style.background = hex;
      const code = document.createElement('span');
      code.className = 'chr-code';
      /* 提取页只显示色号（不写 PANTONE）；渐变页保留 PANTONE 前缀 */
      const codeTxt = String(info.code || 'CUSTOM');
      code.textContent = tab === 'extract' ? codeTxt : ('PANTONE ' + codeTxt);
      code.title = (tab === 'extract' ? '' : 'PANTONE ') + codeTxt + (info.lib ? ' ' + info.lib : '')
        + (info.name ? ' · ' + info.name : '') + ' · ' + hex;
      const lib = document.createElement('span');
      lib.className = 'chr-lib';
      lib.textContent = info.lib || '';
      const del = document.createElement('button');
      del.type = 'button'; del.className = 'chr-del'; del.textContent = '×';
      del.dataset.chrDel = String(i); del.dataset.chrTab = tab; del.title = '删除该色系';
      left.append(chip, code, lib, del);
      const right = document.createElement('div');
      right.className = 'chr-right';
      [['hex', hex, 'HEX'], ['r', rgb.r, 'R'], ['g', rgb.g, 'G'], ['b', rgb.b, 'B']].forEach(([k, v, lbl]) => {
        const label = document.createElement('label');
        label.className = 'gp-in' + (k === 'hex' ? ' gp-hex' : '');
        const inp = document.createElement('input');
        inp.type = 'text'; inp.value = v; inp.spellcheck = false;
        inp.setAttribute('data-chr-' + k, String(i));
        inp.setAttribute('data-chr-tab', tab);
        const sp = document.createElement('span'); sp.textContent = lbl;
        /* 标签在前、输入框在后：HEX / R / G / B 左右并排，不上下两栏 */
        label.append(sp, inp); right.appendChild(label);
      });
      row.append(left, right);
      if (tab === 'extract' && i === pmActivePick) row.classList.add('on');
      if (tab === 'grad' && i === gpPickedSel) row.classList.add('on');
      box.appendChild(row);
      targets.push({ hex, setHex: (h) => { c.x = h; } });
    });
    return targets;
  }
  /* 提取页行高亮：只改行状态，不重建 DOM（避免点击时抖动/失焦） */
  function syncCardActive() {
    const box = $('#pmCardList');
    if (!box) return;
    box.querySelectorAll('.card-hex-row').forEach((row, i) => {
      row.classList.toggle('on', i === pmActivePick);
    });
  }
  /* 点击已提取色系的一行：切换当前颜色（取色窗口 + 潘通色卡随即变成该色） */
  function pmSelectPicked(i) {
    const c = pickedColors[i];
    if (!c || !/^#/.test(c.x || '')) return;
    pmActivePick = i;
    currentSwatch = { ...c };
    currentPick = String(c.x).toUpperCase();
    pmSource = currentPick;
    hsv = hexToHsv(currentPick);
    syncPickerUi();
    try { refreshPickedBadge(); } catch (_) {}
    renderMatchTool(currentPick);
    renderSwatchSelected();
    syncCardActive();
    syncCWFoot();
    syncCwDownloadState();
    const info = pmPantoneOf(c);
    hud('已切换到 PANTONE ' + info.code + ' · ' + currentPick);
  }
  function pmRenderCardList() {
    if (pmActivePick >= pickedColors.length) pmActivePick = pickedColors.length - 1;
    if (pmActivePick < 0 && pickedColors.length) {
      const i = pickedColors.findIndex((c) => String(c.x || '').toUpperCase() === String(currentPick || '').toUpperCase());
      pmActivePick = i >= 0 ? i : -1;
    }
    pmCardTargets = renderHexRows($('#pmCardList'), pickedColors, 'extract');
    syncCwDownloadState();
  }
  function cardTarget(tab, i) { return (tab === 'grad' ? gpCardTargets : pmCardTargets)[Number(i)]; }
  /* 编辑后只刷新“另一边”，正在输入的那一行不重建，避免失焦 */
  function syncAfterCardEdit(tab, hex, rowEl) {
    if (rowEl) {
      const chip = rowEl.querySelector('.chr-chip'); if (chip) chip.style.background = hex;
      const hi = rowEl.querySelector('[data-chr-hex]'); if (hi) hi.value = hex;
      /* 改了 HEX：把这一行的潘通色号就地换掉（不重建行，输入框不失焦） */
      const info = tab === 'grad' ? gpColorInfo({ x: hex }) : pmPantoneOf({ x: hex });
      const codeEl = rowEl.querySelector('.chr-code');
      if (codeEl) {
        const t = String(info.code || 'CUSTOM');
        codeEl.textContent = tab === 'extract' ? t : ('PANTONE ' + t);
      }
      const libEl = rowEl.querySelector('.chr-lib');
      if (libEl) libEl.textContent = info.lib || '';
    }
    if (tab === 'grad') {
      gpRenderSelected(true);          // 只更新色卡文字，保留正在编辑的 HEX 行
    } else {
      renderPickedGrid('extract');     // 更新页面已选与渐变侧，保留提取 HEX 行
    }
    renderSwatchSelected();
    redraw();
  }
  ['#pmCardList', '#gpCardList'].forEach((sel) => {
    const box = $(sel);
    if (!box) return;
    box.addEventListener('change', (e) => {
      const el = e.target;
      if (!el.hasAttribute('data-chr-hex')) return;
      let h = String(el.value || '').trim();
      if (!h.startsWith('#')) h = '#' + h;
      const t = cardTarget(el.dataset.chrTab, el.getAttribute('data-chr-hex'));
      if (!/^#[0-9a-fA-F]{6}$/.test(h)) { if (t) el.value = t.hex; return; }
      if (!t) return;
      h = h.toUpperCase(); t.setHex(h);
      syncAfterCardEdit(el.dataset.chrTab, h, el.closest('.card-hex-row'));
    });
    ['r', 'g', 'b'].forEach((k) => {
      box.addEventListener('input', (e) => {
        const el = e.target;
        if (!el.hasAttribute('data-chr-' + k)) return;
        const t = cardTarget(el.dataset.chrTab, el.getAttribute('data-chr-' + k));
        if (!t) return;
        const cur = hexToRgb(t.hex);
        const nv = gpClamp(parseInt(el.value, 10) || 0, 0, 255);
        const nr = k === 'r' ? nv : cur.r, ng = k === 'g' ? nv : cur.g, nb = k === 'b' ? nv : cur.b;
        const h = gpHexOf(nr, ng, nb).toUpperCase();
        t.setHex(h);
        syncAfterCardEdit(el.dataset.chrTab, h, el.closest('.card-hex-row'));
      });
    });
    box.addEventListener('click', (e) => {
      const del = e.target.closest('[data-chr-del]');
      if (del) {
        const arr = del.dataset.chrTab === 'grad' ? pickedColorsG : pickedColors;
        const idx = Number(del.dataset.chrDel);
        arr.splice(idx, 1);
        if (del.dataset.chrTab !== 'grad') {
          if (pmActivePick === idx) pmActivePick = -1;
          else if (pmActivePick > idx) pmActivePick -= 1;
        } else {
          if (gpPickedSel === idx) gpPickedSel = -1;
          else if (gpPickedSel > idx) gpPickedSel -= 1;
        }
        renderPickedGrid(); renderSwatchSelected(); redraw();
        hud('已删除该色系');
        return;
      }
      /* 两页整行都可点：提取页切当前颜色，渐变页选中该色系（高亮 + 点亮「下载」） */
      if (e.target.closest('input')) return;
      const row = e.target.closest('.card-hex-row');
      if (!row) return;
      const i = Number(row.dataset.chrRow);
      if (row.dataset.chrTab === 'grad') { gpSelectPicked(i); return; }
      if (i === pmActivePick) return;
      pmSelectPicked(i);
    });
  });
  /* 色系库弹窗底部「已选用色系」：只看自己这一份 ptPicked，
     与「提取色系」「渐变色系」两个工具的已选列表完全隔离 */
  function renderPickedGrid(skip) {
    const ext = $('#ptPickedList');
    if (ext) {
      ext.innerHTML = '';
      ptPicked.forEach((c, i) => {
        const el = document.createElement('div');
        el.className = 'pt-pick' + (currentSwatch && currentSwatch.x === c.x ? ' on' : '');
        el.title = colorLabel(c) + ' · ' + c.x;
        el.innerHTML = '<span class="chip" style="background:' + c.x + '"></span>'
          + '<span class="code">' + escapeHtml(c.c) + '</span><span class="x" data-ptx="' + i + '">×</span>';
        el.dataset.i = i;
        ext.appendChild(el);
      });
    }
    renderPendingColors();
    if (skip !== 'extract') { try { pmRenderCardList(); } catch (_) {} }
    if (skip !== 'grad') { try { gpRenderSelected(); } catch (_) {} }
  }
  /* 右栏「潘通色系库」下方：待选取色系 = 面料页「待填充」的同款列表。
     它只认自己的 ptPending 队列，与弹窗底部「已选用色系」ptPicked、
     以及自定义色系弹窗里的「提取 / 渐变已选色系」都不互通：
     任何一边的增删、当前色，都不会带到另一边。 */
  function renderPendingColors() {
    const bar = $('#ptPendingBar');
    if (!bar) return;
    bar.innerHTML = '';
    if (!ptPending.length) { bar.classList.add('hide'); return; }
    bar.classList.remove('hide');
    ptPending.forEach((c, i) => {
      const row = document.createElement('div');
      row.className = 'pending-item pt-pending-item';
      row.dataset.ptPendingI = String(i);
      const chip = document.createElement('span');
      chip.className = 'pt-pending-chip';
      chip.style.background = c.x;
      chip.title = '按住拖到画布选区填色';
      const sp = document.createElement('span');
      sp.textContent = (i + 1) + '. ' + (c.c ? 'PANTONE ' + c.c : (c.n || '色系')) + (c.n ? ' · ' + c.n : '');
      sp.title = colorLabel(c) + ' · ' + c.x;
      const add = document.createElement('button');
      add.type = 'button'; add.className = 'pending-add'; add.textContent = '添加';
      add.title = '选中选区后，把这款色系添加到该选区';
      add.dataset.ptAdd = String(i);
      const del = document.createElement('button');
      del.type = 'button'; del.className = 'pending-del'; del.title = '从待选取色系移除';
      del.textContent = '×'; del.dataset.ptDel = String(i);
      row.append(chip, sp, add, del);
      bar.appendChild(row);
    });
    syncPendingActive();
  }
  /* 同色号+同色值只进一次；色系库选用色系时调用，不碰自定义的任何状态。 */
  function addPtPending(c) {
    if (!c || !/^#/.test(c.x || '')) return;
    if (ptPending.some((p) => p.x === c.x && p.c === c.c)) return;
    ptPending.push({ ...c });
    renderPendingColors();
  }
  /* 与面料页待填充同一套点击口径：× 移除、「添加」显式填充；
     点行本身不做任何事，也不改当前色，避免和自定义色系串台。 */
  $('#ptPendingBar')?.addEventListener('click', (e) => {
    const del = e.target.closest('[data-pt-del]');
    if (del) {
      ptPending.splice(Number(del.dataset.ptDel), 1);
      renderPendingColors();
      hud('已从待选取色系移除一款');
      return;
    }
    const add = e.target.closest('[data-pt-add]');
    if (!add) return;
    const c = ptPending[Number(add.dataset.ptAdd)];
    if (!c) return;
    if (!Z.finalized) { hud('先点「完成」进入填充步骤'); return; }
    const r = Z.active;
    if (!r) { hud('先点一个选区，再点对应色系旁边的「添加」'); return; }
    const label = c.c ? (c.c + (c.lib ? ' ' + c.lib : '')) : '';
    applyPickToActiveRegion(c.x, label, true);
    hud('已把「' + (c.c || c.n || '色系') + '」添加到「' + (r.nameC || '选区') + '」· 列表保留');
  });
  function onPickedListClick(e) {
    const x = e.target.closest('[data-ptx]');
    if (x) {
      e.stopPropagation();
      ptPicked.splice(Number(x.dataset.ptx), 1);
      renderPickedGrid();
      return;
    }
    const el = e.target.closest('.pt-pick');
    if (!el) return;
    const c = ptPicked[Number(el.dataset.i)];
    if (!c) return;
    currentSwatch = { ...c };
    if (/^#/.test(c.x)) { currentPick = c.x; refreshPickMatch(currentPick); }
    renderPickedGrid(); renderSwatchSelected(); syncCWFoot();
  }
  document.querySelectorAll('.pt-picked-list').forEach((el) => el.addEventListener('click', onPickedListClick));

  /* 色块小弹窗：点色块 → 预览 → 选用 / 下载 */
  const ptColorModal = $('#ptColorModal');
  let ptColorCur = null, ptColorTimer = null;
  function openPtColor(c) {
    if (!ptColorModal) return;
    ptColorCur = c;
    if (ptColorTimer) { clearTimeout(ptColorTimer); ptColorTimer = null; }
    $('#ptcChip').style.background = c.x;
    const info = $('#ptcInfo');
    if (info) {
      const rgb = hexToRgb(c.x);
      const lab = (c.l != null && c.a != null && c.b != null)
        ? { l: c.l, a: c.a, b: c.b }
        : hexToLab(c.x);
      info.innerHTML =
        '<p class="ptc-code">PANTONE ' + escapeHtml(c.c)
        + (c.lib ? ' <span>' + escapeHtml(c.lib) + '</span>' : '') + '</p>'
        + '<p class="ptc-name">' + escapeHtml(c.n || '') + '</p>'
        + '<div class="ptcvals">'
        + '<div><span>HEX</span><b>' + escapeHtml(String(c.x).toUpperCase()) + '</b></div>'
        + '<div><span>RGB</span><b>' + rgb.r + ', ' + rgb.g + ', ' + rgb.b + '</b></div>'
        + '<div><span>LAB</span><b>' + lab.l.toFixed(1) + ' / ' + lab.a.toFixed(1) + ' / ' + lab.b.toFixed(1) + '</b></div>'
        + '</div>';
    }
    ptColorModal.classList.remove('hide');
    requestAnimationFrame(() => requestAnimationFrame(() => ptColorModal.classList.add('show')));
  }
  function closePtColor() {
    if (!ptColorModal || ptColorModal.classList.contains('hide')) return;
    ptColorModal.classList.remove('show');
    ptColorTimer = setTimeout(() => { ptColorModal.classList.add('hide'); ptColorTimer = null; }, 240);
    ptColorCur = null;
  }
  $('#btnClosePtColor')?.addEventListener('click', closePtColor);
  ptColorModal?.addEventListener('click', (e) => { if (e.target === ptColorModal) closePtColor(); });
  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && ptColorModal && !ptColorModal.classList.contains('hide')) closePtColor();
  });
  /* 色系库同款色卡 PNG：600×850，上方色块 + 下方白底信息区 */
  function downloadPantoneCard(c) {
    if (!c) return;
    const cv2 = document.createElement('canvas');
    cv2.width = 600; cv2.height = 850;
    const cx = cv2.getContext('2d');
    const rgb2 = hexToRgb(c.x);
    const lab2 = (c.l != null && c.a != null && c.b != null)
      ? { l: c.l, a: c.a, b: c.b } : hexToLab(c.x);
    cx.fillStyle = c.x; cx.fillRect(0, 0, 600, 480);
    cx.fillStyle = '#ffffff'; cx.fillRect(0, 480, 600, 370);
    cx.fillStyle = 'rgba(0,0,0,.08)'; cx.fillRect(0, 480, 600, 1);
    cx.textAlign = 'left';
    cx.fillStyle = '#4f8a00';
    cx.font = '800 34px "Segoe UI", Arial, sans-serif';
    const codeTxt = 'PANTONE ' + c.c;
    cx.fillText(codeTxt, 56, 552);
    if (c.lib) {
      const cw = cx.measureText(codeTxt).width;
      cx.fillStyle = '#9a9a9a';
      cx.font = '600 18px "Segoe UI", Arial, sans-serif';
      cx.fillText(c.lib, 56 + cw + 10, 552);
    }
    cx.fillStyle = '#666666';
    cx.font = '20px "Segoe UI", Arial, sans-serif';
    cx.fillText(c.n || '', 56, 592);
    const rows2 = [
      ['HEX', String(c.x).toUpperCase()],
      ['RGB', rgb2.r + ', ' + rgb2.g + ', ' + rgb2.b],
      ['LAB', lab2.l.toFixed(1) + ' / ' + lab2.a.toFixed(1) + ' / ' + lab2.b.toFixed(1)],
    ];
    let ty = 650;
    rows2.forEach(([k, v]) => {
      cx.textAlign = 'left';
      cx.fillStyle = '#9a9a9a';
      cx.font = '19px "Segoe UI", Arial, sans-serif';
      cx.fillText(k, 56, ty);
      cx.textAlign = 'right';
      cx.fillStyle = '#222222';
      cx.font = '600 19px "Segoe UI", Arial, sans-serif';
      cx.fillText(v, 544, ty);
      ty += 47;
    });
    const fileName = 'PANTONE-' + String(c.c || 'CARD').replace(/[^\w\u4e00-\u9fa5.-]/g, '_') + '.png';
    if (typeof downloadDataURL === 'function') downloadDataURL(cv2.toDataURL('image/png'), fileName);
    else { const a = document.createElement('a'); a.href = cv2.toDataURL('image/png'); a.download = fileName; a.click(); }
  }

  ptColorModal?.addEventListener('click', (e) => {
    const b = e.target.closest('[data-ptc-act]');
    if (!b || !ptColorCur) return;
    const c = ptColorCur;
    if (b.dataset.ptcAct === 'use') {
      /* 色系库选用：分别进「弹窗底部已选用」和「页面待选取」两份独立队列；
         自定义弹窗的提取/渐变已选色系与当前色一概不碰。 */
      if (!ptPicked.some((p) => p.x === c.x && p.c === c.c)) ptPicked.push({ ...c });
      addPtPending(c);
      currentSwatch = { ...c };
      renderPickedGrid(); renderSwatchSelected();
      hud('已选用 PANTONE ' + c.c);
      closePtColor();
    } else if (b.dataset.ptcAct === 'download') {
      downloadPantoneCard(c);
    }
  });

  function onGridClick(e) {
    const cell = e.target.closest('.pt-swatch');
    if (!cell) return;
    document.querySelectorAll('.pt-swatch').forEach((x) => x.classList.remove('on'));
    cell.classList.add('on');
    const c = { c: cell.dataset.code, lib: cell.dataset.lib, x: cell.dataset.hex, n: cell.dataset.name };
    currentSwatch = c;
    renderSwatchSelected();
    openPtColor(c);
  }
  $('#pantoneGrid')?.addEventListener('click', onGridClick);
  $('#ptInlineGrid')?.addEventListener('click', onGridClick);

  /* ---------- 图像取色：色板 + 悬停取样 ---------- */
  /* ---------- 色号匹配工具（完整版，移植 5173） ---------- */
  let pmLib = 'ALL';           // 匹配所用色库（独立于色系库筛选 lib）
  let pmSource = null;         // 当前提取色 hex
  let pmCurMatch = null;       // 当前提取色对应的潘通匹配（供下载色卡使用）
  let hsv = { h: 210, s: 1, v: 1 };

  function hexToHsv(hex) {
    const { r, g, b } = hexToRgb(hex);
    const rr = r / 255, gg = g / 255, bb = b / 255;
    const max = Math.max(rr, gg, bb), min = Math.min(rr, gg, bb), d = max - min;
    let h = 0;
    if (d) {
      if (max === rr) h = 60 * (((gg - bb) / d) % 6);
      else if (max === gg) h = 60 * ((bb - rr) / d + 2);
      else h = 60 * ((rr - gg) / d + 4);
      if (h < 0) h += 360;
    }
    return { h, s: max ? d / max : 0, v: max };
  }
  function hsvToRgb({ h, s, v }) {
    const c = v * s, x = c * (1 - Math.abs((h / 60) % 2 - 1)), m = v - c;
    let r = 0, g = 0, b = 0;
    if (h < 60) { r = c; g = x; }
    else if (h < 120) { r = x; g = c; }
    else if (h < 180) { g = c; b = x; }
    else if (h < 240) { g = x; b = c; }
    else if (h < 300) { r = x; b = c; }
    else { r = c; b = x; }
    return { r: Math.round((r + m) * 255), g: Math.round((g + m) * 255), b: Math.round((b + m) * 255) };
  }
  function isLight(hex) {
    const { r, g, b } = hexToRgb(hex);
    return (r * 299 + g * 587 + b * 114) / 1000 > 150;
  }
  function closestPantoneFull(hex, libraryId) {
    if (!ALL_COLORS.length) return null;
    const catalog = (libraryId && libraryId !== 'ALL')
      ? ALL_COLORS.filter((c) => c.lib === libraryId) : ALL_COLORS;
    const list = catalog.length ? catalog : ALL_COLORS;
    const src = hexToLab(hex);
    let best = list[0], min = Infinity;
    for (let i = 0; i < list.length; i++) {
      const c = list[i];
      if (c.l == null || c.a == null || c.b == null) continue;
      const d = Math.sqrt((src.l - c.l) ** 2 + (src.a - c.a) ** 2 + (src.b - c.b) ** 2);
      if (d < min) { min = d; best = c; }
    }
    if (!best) return null;
    return {
      code: best.c, name: best.n, hex: best.x, lib: best.lib, distance: min,
      similarity: Math.max(0, Math.min(100, Math.round(100 - min * 1.35))),
    };
  }

  function renderMatchTool(hex) {
    const $id = (s) => $('#' + s);
    const hero = $id('pmHero');
    const src = hex || '#0F4C81';
    const m = closestPantoneFull(src, pmLib);
    pmCurMatch = m;
    if (hero) {
      hero.style.background = m ? m.hex : '#222';
      hero.classList.toggle('light', m ? isLight(m.hex) : false);
    }
    const setTxt = (id, v) => { const e = $id(id); if (e) e.textContent = v; };
    setTxt('pmHeroCode', m ? m.code + ' ' + m.lib : '—');
    setTxt('pmHeroName', m ? (m.name || 'Fashion, Home + Interiors') : '—');
    setTxt('pmPct', m ? m.similarity : 0);
    setTxt('pmDE', m ? m.distance.toFixed(1) : '0.0');
    const tr = $id('pmTrack'); if (tr) tr.style.width = (m ? m.similarity : 0) + '%';
    const sc = $id('pmSrcChip'); if (sc) sc.style.background = src;
    const mc = $id('pmMatchChip'); if (mc) mc.style.background = m ? m.hex : '#222';
    setTxt('pmSrcHex', src);
    setTxt('pmMatchHex', m ? m.hex : '—');
    syncPmRgba(src);
    if (!pmSource || hex) {
      hsv = hexToHsv(src);
      syncPickerUi();
    }
  }
  function syncPickerUi() {
    const sv = $('#pmSV'), svc = $('#pmSVCursor'), hc = $('#pmHueCursor');
    const pure = hsvToRgb({ h: hsv.h, s: 1, v: 1 });
    if (sv) sv.style.background = '#' + rgbToHex(pure.r, pure.g, pure.b).slice(1);
    if (svc) { svc.style.left = (hsv.s * 100) + '%'; svc.style.top = ((1 - hsv.v) * 100) + '%'; }
    if (hc) hc.style.left = (hsv.h / 360 * 100) + '%';
  }
  function applyHsv() {
    const { r, g, b } = hsvToRgb(hsv);
    const hex = rgbToHex(r, g, b);
    pmSource = hex;
    currentPick = hex;
    const chip = $('#pickLiveChip'); if (chip) chip.style.background = hex;
    const info = $('#pickLiveInfo'); if (info) info.innerHTML = '<b>' + hex + '</b> · 微调色';
    refreshPickMatch(hex);
  }
  function setField(id, v) { const el = $('#' + id); if (el && document.activeElement !== el) el.value = v; }
  function syncPmRgba(hex) {
    const h = String(hex || '').toUpperCase();
    const c = hexToRgb(h);
    setField('gpHex', h);
    setField('gpR', c.r);
    setField('gpG', c.g);
    setField('gpB', c.b);
  }
  function applyExtractHex(v, inputEl) {
    let h = String(v || '').trim();
    if (!h.startsWith('#')) h = '#' + h;
    if (!/^#[0-9a-fA-F]{6}$/.test(h)) { if (inputEl) inputEl.value = pmSource || '#0F4C81'; return; }
    h = h.toUpperCase();
    hsv = hexToHsv(h);
    syncPickerUi();
    pmSource = h;
    refreshPickMatch(h);
  }
  function applyExtractRgb(ch, raw) {
    const cur = hexToRgb(pmSource || '#0F4C81');
    const nv = gpClamp(parseInt(raw, 10) || 0, 0, 255);
    const nr = ch === 'R' ? nv : cur.r;
    const ng = ch === 'G' ? nv : cur.g;
    const nb = ch === 'B' ? nv : cur.b;
    const hex = rgbToHex(nr, ng, nb).toUpperCase();
    hsv = hexToHsv(hex);
    syncPickerUi();
    pmSource = hex;
    refreshPickMatch(hex);
  }
  function refreshPickMatch(hex) {
    if (hex) pmSource = hex;
    renderMatchTool(hex || pmSource);
  }

  /* 色库切换 */
  document.querySelectorAll('#pmLibs button').forEach((b) => {
    b.addEventListener('click', () => {
      document.querySelectorAll('#pmLibs button').forEach((x) => x.classList.remove('on'));
      b.classList.add('on');
      pmLib = b.dataset.lib;
      renderMatchTool(pmSource);
      if (ALL_COLORS.length) { gpSnapAll(); gpRender(); }
    });
  });
  /* 顶部重置：重置自定义色系窗口的所有操作 */
  $('#pmResetBtn')?.addEventListener('click', cwResetAll);
  /* SV 面板拖拽 */
  (function bindSv() {
    const box = $('#pmSV'); if (!box) return;
    let dragging = false;
    const move = (e) => {
      const r = box.getBoundingClientRect();
      if (!r.width || !r.height) return;
      const s = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
      const v = 1 - Math.max(0, Math.min(1, (e.clientY - r.top) / r.height));
      hsv.s = s; hsv.v = v; syncPickerUi(); applyHsv();
    };
    box.addEventListener('pointerdown', (e) => { dragging = true; box.setPointerCapture(e.pointerId); move(e); });
    box.addEventListener('pointermove', (e) => { if (dragging) move(e); });
    box.addEventListener('pointerup', () => { dragging = false; });
    box.addEventListener('pointercancel', () => { dragging = false; });
  })();
  /* 色相条拖拽 */
  (function bindHue() {
    const box = $('#pmHue'); if (!box) return;
    let dragging = false;
    const move = (e) => {
      const r = box.getBoundingClientRect();
      if (!r.width) return;
      hsv.h = Math.max(0, Math.min(360, (e.clientX - r.left) / r.width * 360));
      syncPickerUi(); applyHsv();
    };
    box.addEventListener('pointerdown', (e) => { dragging = true; box.setPointerCapture(e.pointerId); move(e); });
    box.addEventListener('pointermove', (e) => { if (dragging) move(e); });
    box.addEventListener('pointerup', () => { dragging = false; });
    box.addEventListener('pointercancel', () => { dragging = false; });
  })();
  /* ================= 色系替换第 2 步：选择颜色（D.SD 定向换色同款） =================
     色块 + HEX 输入 → 弹层「RGB / 潘通色」两套取色；确认后进入本页原有的
     ptPicked / addPtPending 队列，并同步 currentSwatch / currentPick / 选区。 */
  (function initDsdColorPicker() {
    const pop = $('#dsdPickerPop');
    const trigger = $('#dsdColorTrigger');
    if (!pop || !trigger) return;

    /* 参考站 RGB 面板的预置色（27 色） */
    const PREDEFINE = [
      '#B7B7B7', '#999999', '#666666', '#333333', '#000000', '#7F8C8D', '#ED4A64',
      '#369F85', '#FCD347', '#E47E31', '#BE3B31', '#8D49AB', '#3B99D8', '#FFF276',
      '#A7D9A9', '#7BC0F8', '#8D97D3', '#C57ED0', '#F07992', '#FFEB3A', '#81C784',
      '#41A5F6', '#5C6BC0', '#AB47BC', '#FF0000', '#438EDB'
    ];
    let dsTab = 'rgb', dsSort = '1', dsCat = 0, dsData = null, dsLoading = null;
    let dsHsv = { h: 0, s: 1, v: 1 };
    let dsDraft = null;          // { x, code, name, source: 'rgb'|'pantone' }
    let dsSwatchList = [];       // 当前渲染出来的色卡（filtered）
    let dsTipTimer = null;

    function hsvToRgb(h, s, v) {
      h = ((h % 360) + 360) % 360; s = Math.max(0, Math.min(1, s)); v = Math.max(0, Math.min(1, v));
      const c = v * s, x = c * (1 - Math.abs((h / 60) % 2 - 1)), m = v - c;
      let r = 0, g = 0, b = 0;
      if (h < 60) { r = c; g = x; } else if (h < 120) { r = x; g = c; }
      else if (h < 180) { g = c; b = x; } else if (h < 240) { g = x; b = c; }
      else if (h < 300) { r = x; b = c; } else { r = c; b = x; }
      return { r: Math.round((r + m) * 255), g: Math.round((g + m) * 255), b: Math.round((b + m) * 255) };
    }
    function rgbToHsv(r, g, b) {
      r /= 255; g /= 255; b /= 255;
      const max = Math.max(r, g, b), min = Math.min(r, g, b), d = max - min;
      let h = 0;
      if (d) {
        if (max === r) h = 60 * (((g - b) / d) % 6);
        else if (max === g) h = 60 * ((b - r) / d + 2);
        else h = 60 * ((r - g) / d + 4);
        if (h < 0) h += 360;
      }
      return { h, s: max ? d / max : 0, v: max };
    }
    function rgbHex(r, g, b) {
      return '#' + [r, g, b].map((n) => Math.max(0, Math.min(255, Math.round(n))).toString(16).padStart(2, '0')).join('').toUpperCase();
    }
    function parseColor(value) {
      let v = String(value || '').trim();
      if (!v) return null;
      let m = v.match(/^#?([0-9a-f]{3})$/i);
      if (m) return '#' + m[1].split('').map((c) => c + c).join('').toUpperCase();
      m = v.match(/^#?([0-9a-f]{6})$/i);
      if (m) return '#' + m[1].toUpperCase();
      m = v.match(/^rgba?\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*(\d{1,3})\s*(?:,[^)]*)?\)$/i);
      if (m) return rgbHex(+m[1], +m[2], +m[3]);
      return null;
    }

    /* ---------- 草稿态 → 界面 ---------- */
    function syncUi() {
      const hex = dsDraft && dsDraft.x ? dsDraft.x : '';
      const chip = $('#dsdColorChip'), empty = $('#dsdColorEmpty'), block = $('#dsdColorBlock');
      if (chip) chip.style.background = hex || 'transparent';
      if (block) block.classList.toggle('dsd-has-value', !!hex);
      if (empty) empty.style.display = hex ? 'none' : '';
      const main = $('#dsdColorInput'); if (main) main.value = hex;
      const hexIn = $('#dsdHexInput'); if (hexIn) hexIn.value = hex;
      const sv = $('#dsdSv');
      if (sv) sv.style.backgroundColor = rgbHex(...Object.values(hsvToRgb(dsHsv.h, 1, 1)));
      const cur = $('#dsdSvCursor');
      if (cur) {
        cur.style.left = (dsHsv.s * 100) + '%';
        cur.style.top = ((1 - dsHsv.v) * 100) + '%';
      }
      const ht = $('#dsdHueThumb'); if (ht) ht.style.top = (dsHsv.h / 360 * 100) + '%';
      const info = $('#dsdColorInfo');
      if (info) {
        if (!hex) { info.textContent = ''; info.classList.add('hide'); }
        else {
          const d = dsDraft;
          info.innerHTML = d && d.source === 'pantone' && d.code
            ? 'PANTONE <b>' + escapeHtml(d.code) + '</b> · ' + escapeHtml(d.name || '') + ' · ' + hex
            : '自定义色 · <b>' + hex + '</b>';
          info.classList.remove('hide');
        }
      }
      document.querySelectorAll('#dsdSwatches .sw').forEach((el) => {
        el.classList.toggle('cur', !!hex && el.dataset.hex === hex && dsDraft.source === 'pantone');
      });
    }
    function setDraft(hex, code, name, source) {
      const x = parseColor(hex);
      if (!x) return;
      dsDraft = { x, code: code || '', name: name || '', source: source || 'rgb' };
      if (dsDraft.source === 'rgb') {
        const { r, g, b } = hexToRgb(x);
        dsHsv = rgbToHsv(r, g, b);
      }
      syncUi();
    }
    function clearDraft() {
      dsDraft = null;
      syncUi();
    }
    function applyHsv() {
      const { r, g, b } = hsvToRgb(dsHsv.h, dsHsv.s, dsHsv.v);
      dsDraft = { x: rgbHex(r, g, b), code: '', name: '', source: 'rgb' };
      syncUi();
    }

    /* ---------- 弹层定位 / 显隐 ---------- */
    function placePop() {
      const r = trigger.getBoundingClientRect();
      const w = pop.offsetWidth || 314, h = pop.offsetHeight || 360;
      let left = Math.min(Math.max(8, r.left - 8), Math.max(8, window.innerWidth - w - 8));
      let top = r.bottom + 5;
      if (top + h > window.innerHeight - 8) top = Math.max(8, r.top - h - 5);
      pop.style.left = left + 'px'; pop.style.top = top + 'px';
    }
    function openPop() {
      pop.classList.remove('hide');
      placePop();
      if (dsTab === 'pantone') loadData();
    }
    function closePop() {
      pop.classList.add('hide');
      hideTip();
    }
    function hideTip() { $('#dsdSwatchTip')?.classList.add('hide'); }

    trigger.addEventListener('click', () => {
      if (!pop.classList.contains('hide')) { closePop(); return; }
      openPop();
    });
    document.addEventListener('pointerdown', (e) => {
      if (pop.classList.contains('hide')) return;
      if (pop.contains(e.target) || trigger.contains(e.target) || $('#dsdColorBlock')?.contains(e.target)) return;
      closePop();
    });
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && !pop.classList.contains('hide')) closePop(); });
    window.addEventListener('resize', () => { if (!pop.classList.contains('hide')) placePop(); });
    /* 侧栏/页面滚动时弹层跟随触发按钮重新定位（捕获阶段可覆盖内部滚动容器） */
    window.addEventListener('scroll', () => { if (!pop.classList.contains('hide')) placePop(); }, true);

    /* ---------- RGB 面板 ---------- */
    const svBox = $('#dsdSv'), hueBox = $('#dsdHue');
    function svMove(e) {
      const r = svBox.getBoundingClientRect();
      dsHsv.s = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
      dsHsv.v = Math.max(0, Math.min(1, 1 - (e.clientY - r.top) / r.height));
      applyHsv();
    }
    if (svBox) {
      let dragging = false;
      svBox.addEventListener('pointerdown', (e) => { dragging = true; try { svBox.setPointerCapture(e.pointerId); } catch (_) {} svMove(e); });
      svBox.addEventListener('pointermove', (e) => { if (dragging) svMove(e); });
      svBox.addEventListener('pointerup', () => { dragging = false; });
      svBox.addEventListener('pointercancel', () => { dragging = false; });
    }
    if (hueBox) {
      let dragging = false;
      const hueMove = (e) => {
        const r = hueBox.getBoundingClientRect();
        dsHsv.h = Math.max(0, Math.min(360, (e.clientY - r.top) / r.height * 360));
        applyHsv();
      };
      hueBox.addEventListener('pointerdown', (e) => { dragging = true; try { hueBox.setPointerCapture(e.pointerId); } catch (_) {} hueMove(e); });
      hueBox.addEventListener('pointermove', (e) => { if (dragging) hueMove(e); });
      hueBox.addEventListener('pointerup', () => { dragging = false; });
      hueBox.addEventListener('pointercancel', () => { dragging = false; });
    }
    const pre = $('#dsdPredefine');
    if (pre) {
      PREDEFINE.forEach((hex) => {
        const b = document.createElement('button');
        b.type = 'button'; b.style.background = hex; b.title = hex;
        b.addEventListener('click', () => setDraft(hex, '', '', 'rgb'));
        pre.appendChild(b);
      });
    }

    /* ---------- HEX 输入（参考站支持 HEX / rgb() / rgba()） ---------- */
    [['#dsdColorInput', 'main'], ['#dsdHexInput', 'pop']].forEach(([sel]) => {
      const el = $(sel); if (!el) return;
      const apply = () => {
        const x = parseColor(el.value);
        if (x) setDraft(x, '', '', 'rgb');
        else { el.value = dsDraft ? dsDraft.x : ''; if (String(el.value || '').trim()) hud('色值无效，请输入 #RRGGBB 或 rgb(...)'); }
      };
      el.addEventListener('change', apply);
      el.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); apply(); } });
    });

    /* ---------- 页签 ---------- */
    $('#dsdTabs')?.addEventListener('click', (e) => {
      const b = e.target.closest('[data-dsdtab]'); if (!b) return;
      dsTab = b.dataset.dsdtab;
      document.querySelectorAll('#dsdTabs button').forEach((x) => x.classList.toggle('on', x === b));
      document.querySelectorAll('[data-dsdpane]').forEach((p) => p.classList.toggle('hide', p.dataset.dsdpane !== dsTab));
      if (dsTab === 'pantone') loadData(); else hideTip();
      placePop();
    });
    document.querySelectorAll('[data-dsdsort]').forEach((b) => {
      b.addEventListener('click', () => {
        dsSort = b.dataset.dsdsort;
        document.querySelectorAll('[data-dsdsort]').forEach((x) => x.classList.toggle('on', x === b));
        renderSwatches();
      });
    });

    /* ---------- 潘通色库：色系 / 排序 / 色卡 / 搜索 ---------- */
    function loadData() {
      if (dsData) { renderSwatches(); return; }
      if (dsLoading) return dsLoading;
      const box = $('#dsdSwatches');
      if (box) box.innerHTML = '<div class="pantone-empty">色库加载中…</div>';
      dsLoading = fetch('dsd-pantone.json?v=20261203f')
        .then((r) => { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); })
        .then((d) => {
          dsData = d;
          const cats = $('#dsdCats');
          if (cats) {
            cats.innerHTML = '';
            dsData.categories.forEach((c, i) => {
              const b = document.createElement('button');
              b.type = 'button'; b.className = 'cat' + (i === 0 ? ' cur' : '');
              b.title = c.name + ' · ' + c.count + ' 色';
              b.dataset.i = String(i);
              (c.preview || []).slice(0, 3).forEach((hex) => {
                const i2 = document.createElement('i'); i2.style.background = '#' + hex; b.appendChild(i2);
              });
              cats.appendChild(b);
            });
          }
          renderSwatches();
          dsLoading = null;
        })
        .catch((err) => {
          dsLoading = null;
          if (box) box.innerHTML = '<div class="pantone-empty">色库加载失败：' + escapeHtml(err.message || err) + '</div>';
        });
      return dsLoading;
    }
    $('#dsdCats')?.addEventListener('click', (e) => {
      const b = e.target.closest('.cat'); if (!b || !dsData) return;
      dsCat = Number(b.dataset.i) || 0;
      document.querySelectorAll('#dsdCats .cat').forEach((x) => x.classList.toggle('cur', x === b));
      const s = $('#dsdSearch'); if (s) s.value = '';
      hideTip(); renderSwatches();
    });
    function renderSwatches() {
      if (!dsData) return;
      const box = $('#dsdSwatches'); if (!box) return;
      const group = (dsData.groups[dsSort] || [])[dsCat] || { colors: [] };
      const q = String($('#dsdSearch')?.value || '').trim().toLowerCase();
      dsSwatchList = group.colors.filter((c) => !q || (c[1] || '').toLowerCase().includes(q) || (c[2] || '').includes(q) || (c[3] || '').toLowerCase().includes(q));
      const frag = document.createDocumentFragment();
      dsSwatchList.forEach((c, i) => {
        const b = document.createElement('button');
        b.type = 'button'; b.className = 'sw'; b.dataset.i = String(i); b.dataset.hex = '#' + c[0];
        b.style.background = '#' + c[0]; b.title = c[1] + ' · ' + c[2];
        if (dsDraft && dsDraft.source === 'pantone' && dsDraft.code === c[1]) b.classList.add('cur');
        frag.appendChild(b);
      });
      box.innerHTML = ''; box.appendChild(frag);
    }
    $('#dsdSwatches')?.addEventListener('click', (e) => {
      const b = e.target.closest('.sw'); if (!b) return;
      const c = dsSwatchList[Number(b.dataset.i)]; if (!c) return;
      setDraft('#' + c[0], c[1], c[2] || c[3], 'pantone');
    });
    $('#dsdSwatches')?.addEventListener('pointerover', (e) => {
      const b = e.target.closest('.sw'); if (!b) return;
      const c = dsSwatchList[Number(b.dataset.i)]; if (!c) return;
      const tip = $('#dsdSwatchTip'); if (!tip) return;
      $('#dsdTipChip').style.background = '#' + c[0];
      $('#dsdTipName').textContent = c[2] || c[3] || '';
      $('#dsdTipCode').textContent = c[1] || '';
      tip.classList.remove('hide');
      const r = b.getBoundingClientRect();
      let x = r.right + 10, y = r.top - 8;
      if (x + 116 > window.innerWidth) x = r.left - 116;
      if (y + 132 > window.innerHeight) y = window.innerHeight - 136;
      tip.style.left = Math.max(4, x) + 'px'; tip.style.top = Math.max(4, y) + 'px';
      clearTimeout(dsTipTimer);
    });
    $('#dsdSwatches')?.addEventListener('pointerout', () => {
      clearTimeout(dsTipTimer);
      dsTipTimer = setTimeout(hideTip, 120);
    });
    $('#dsdSwatches')?.addEventListener('scroll', hideTip, { passive: true });
    function searchCode() {
      if (!dsData) return;
      const el = $('#dsdSearch');
      const q = String(el?.value || '').trim().toUpperCase();
      if (!q) { renderSwatches(); return; }
      const groups = dsData.groups[dsSort] || [];
      for (let gi = 0; gi < groups.length; gi++) {
        const list = groups[gi].colors;
        const idx = list.findIndex((c) => String(c[1]).toUpperCase() === q || String(c[1]).toUpperCase().startsWith(q));
        if (idx >= 0) {
          const c = list[idx];
          dsCat = gi;
          document.querySelectorAll('#dsdCats .cat').forEach((x) => x.classList.toggle('cur', Number(x.dataset.i) === gi));
          if (el) el.value = c[1];
          renderSwatches();
          const cur = $('#dsdSwatches .sw.cur');
          if (cur) cur.scrollIntoView({ block: 'nearest' });
          setDraft('#' + c[0], c[1], c[2] || c[3], 'pantone');
          return;
        }
      }
      renderSwatches();
    }
    $('#dsdSearch')?.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); searchCode(); } });
    $('#dsdSearch')?.addEventListener('blur', searchCode);
    $('#dsdSearch')?.addEventListener('input', () => { hideTip(); renderSwatches(); });

    /* ---------- 清空 / 确定 ---------- */
    $('#dsdClearRgb')?.addEventListener('click', clearDraft);
    $('#dsdClearPantone')?.addEventListener('click', clearDraft);
    function commitDraft() {
      if (!dsDraft || !dsDraft.x) { hud('请先点击色盘选择颜色'); return; }
      const hex = dsDraft.x.toUpperCase();
      const isPt = dsDraft.source === 'pantone' && !!dsDraft.code;
      const c = isPt
        ? { c: dsDraft.code, x: hex, n: dsDraft.name || '', lib: 'TCX' }
        : { c: '', x: hex, n: hex + ' 自定义色', custom: true };
      if (!ptPicked.some((p) => p.x === c.x && p.c === c.c)) ptPicked.push({ ...c });
      addPtPending(c);
      currentSwatch = { ...c };
      currentPick = hex;
      renderPickedGrid(); renderSwatchSelected();
      try { refreshPickMatch(hex); } catch (_) {}
      try { setPick(hex); } catch (_) {}
      try { syncCWFoot(); } catch (_) {}
      try { if (Z.finalized && Z.active && Z.active.bbox) applyPickToActiveRegion(hex, colorLabel(c), true); } catch (_) {}
      syncUi();
      closePop();
      hud(isPt ? '已选用 PANTONE ' + c.c : '已选用 ' + hex);
    }
    $('#dsdConfirmRgb')?.addEventListener('click', commitDraft);
    $('#dsdConfirmPantone')?.addEventListener('click', commitDraft);

    /* 初始：若画布已有取色，回填到色块与输入框 */
    if (currentPick) setDraft(currentPick, '', '', 'rgb'); else syncUi();
  })();

  /* ================= 自定义色系弹窗：提取色系替换 / 渐变色系替换 ================= */
  const cwModal = $('#cwModal');
  let cwTimer = null, cwTabCur = 'extract', cwIsOpen = false;

  /* 选区在两个工具之间的同步：取选区真实内容（渐变起点色 / 渐变本体）
     切换页时把它带过去，保证「提取色系」和「渐变色系」看到的是同一个选区、同一份内容 */
  function cwRegionHex(r) {
    if (!r || !r.grad || !r.grad.stops || !r.grad.stops.length) return null;
    const s = r.grad.stops.slice().sort((a, b) => (a.l || 0) - (b.l || 0))[0];
    const hx = s && s.px ? String(s.px) : '';
    return /^#/i.test(hx) ? hx.toUpperCase() : null;
  }
  function cwSyncFromActive(tab) {
    const r = (typeof Z !== 'undefined' && Z.active) || null;
    if (!r || !r.grad) return false;
    if (tab === 'grad') { gradLoadRegion(r); return true; }
    const hex = cwRegionHex(r);
    if (!hex) return false;
    pmSource = hex; currentPick = hex;
    return true;
  }
  /* 暴露给画布层：点选区时把该选区的颜色同步到提取页 */
  cwHooks.regionHex = cwRegionHex;
  cwHooks.syncFromActive = cwSyncFromActive;
  cwHooks.syncExtractFromRegion = (r) => {
    const hx = cwRegionHex(r);
    if (!hx) return null;
    pmSource = hx; currentPick = hx;
    if (cwIsOpen) renderMatchTool(hx);
    return hx;
  };
  /* 切换工具时：目标页的已选色系如果还是空的，就把当前选区的真实内容带过来。
     这样「提取页已填色、渐变页还没编辑」时切过去不会是一张白板。 */
  function cwSeedLists(tab) {
    const r = (typeof Z !== 'undefined' && Z) ? Z.active : null;
    const stops = (r && r.grad && r.grad.stops)
      ? r.grad.stops.slice().sort((a, b) => (a.l || 0) - (b.l || 0)) : [];
    if (!stops.length) return;
    if (tab === 'grad') {
      if (pickedColorsG.length) return;
      const seen = new Set();
      stops.forEach((s) => {
        const hex = String(s.px || '').toUpperCase();
        if (!/^#/.test(hex) || seen.has(hex)) return;
        seen.add(hex);
        const m = s.pc ? { code: s.pc, name: s.pname || '', lib: s.plib || '' } : closestPantoneFull(hex, pmLib);
        pickedColorsG.push({
          c: 'CG' + String(pickedColorsG.length + 1).padStart(2, '0'),
          n: '选区色系', x: hex, custom: true,
          pi: m ? { code: String(m.code || '').replace(/^PANTONE\s*/i, ''), name: m.name || '', lib: m.lib || '' } : null,
        });
      });
    } else {
      if (pickedColors.length) return;
      const hex = String(stops[0].px || '').toUpperCase();
      if (!/^#/.test(hex)) return;
      const m = closestPantoneFull(hex, pmLib);
      pickedColors.push({
        c: 'CW01', n: '选区色系', x: hex, custom: true,
        pi: m ? { code: String(m.code || '').replace(/^PANTONE\s*/i, ''), name: m.name || '', lib: m.lib || '' } : null,
      });
      pmActivePick = -1;
    }
  }
  function cwSwitch(tab) {
    cwTabCur = (tab === 'grad') ? 'grad' : 'extract';
    cwLastTab = cwTabCur;
    if (cwTabCur !== 'extract') setPmEye(false);   // 切到渐变页先关掉画布吸管，渐变吸管保持原样
    if (cwTabCur !== 'extract') { try { closeRefFloat(); } catch (_) {} }   // 参考图浮窗属于提取页
    setGradToolActive(cwTabCur === 'grad');        // 渐变页 = 画布选区渐变工具（出现拉杆）
    cwSyncFromActive(cwTabCur);                    // 先把当前选区内容同步到本页
    cwSeedLists(cwTabCur);                          // 本页还是空的就补上选区真实色系
    document.querySelectorAll('#cwTabs button').forEach((b) => {
      b.classList.toggle('on', b.dataset.cwtab === cwTabCur);
    });
    document.querySelectorAll('.cwpane').forEach((p) => {
      p.classList.toggle('hide', p.dataset.cwpane !== cwTabCur);
    });
    if (cwTabCur === 'extract') {
      renderMatchTool(pmSource || currentPick || '#0F4C81');
      try { pmRenderCardList(); } catch (_) {}
      try { renderPickedGrid('extract'); } catch (_) {}
    }
    if (cwTabCur === 'grad') {
      /* 只补色号，不改颜色：切标签页不能把当前选区的色悄悄吸附成别的色 */
      if (ALL_COLORS && ALL_COLORS.length) gpTagAllKeepHex();
      try { syncGradResetBtn(); } catch (_) {}
      try { gpRenderSelected(); } catch (_) {}
    }
    syncCwDownloadState();
    requestAnimationFrame(() => {
      if (cwTabCur === 'grad') gpLayout();
      syncCWFoot();
    });
  }
  /* 本次弹窗会话快照：供「取消」一键回滚；「完成」后状态原样保留 */
  let cwSession = null;
  let cwLastTab = 'extract';   // 记住上次所在工具，重新进入不跳回提取页
  function cwStateSnapshot() {
    return {
      regs: Z.regions.map((r) => ({
        id: r.id,
        grad: r.grad ? JSON.parse(JSON.stringify(r.grad)) : null,
        mat: r.mat ? { ...r.mat } : null,
      })),
      picked: pickedColors.map((c) => ({ ...c, codes: c.codes ? c.codes.slice() : null, pi: c.pi ? { ...c.pi } : null })),
      pickedG: pickedColorsG.map((c) => ({ ...c, codes: c.codes ? c.codes.slice() : null, pi: c.pi ? { ...c.pi } : null })),
      pick: currentPick,
      pm: pmSource,
      swatch: currentSwatch ? { ...currentSwatch } : null,
      gp: {
        stops: JSON.parse(JSON.stringify(GP.stops)),
        active: GP.active, mode: GP.mode, type: GP.type, angle: GP.angle,
        center: GP.center,
        byType: (function () {
          try { gpStashTypeState(); return JSON.parse(JSON.stringify(GP.byType)); } catch (_) { return null; }
        })(),
      },
      tab: cwTabCur,
    };
  }
  function cwTakeSession() { cwSession = cwStateSnapshot(); }
  function cwApplyState(s) {
    if (!s) return;
    const map = new Map((s.regs || []).map((x) => [x.id, x]));
    Z.regions.forEach((r) => {
      const snap = map.get(r.id);
      if (!snap) return;
      r.grad = snap.grad ? JSON.parse(JSON.stringify(snap.grad)) : null;
      r.mat = snap.mat ? { ...snap.mat } : null;
      if (r.mat || r.grad) renderRegionLayer(r);
    });
    pickedColors = (s.picked || []).map((c) => ({ ...c }));
    pickedColorsG = (s.pickedG || []).map((c) => ({ ...c }));
    currentPick = s.pick;
    pmSource = s.pm;
    currentSwatch = s.swatch ? { ...s.swatch } : null;
    GP.stops = s.gp.stops;
    GP.active = s.gp.active;
    GP.mode = s.gp.mode;
    GP.type = s.gp.type;
    GP.angle = s.gp.angle;
    if (s.gp.center != null) GP.center = s.gp.center;
    if (s.gp.byType) {
      try { GP.byType = JSON.parse(JSON.stringify(s.gp.byType)); } catch (_) { /* 旧快照没有分类型状态 */ }
    }
    try { syncGradResetBtn(); } catch (_) {}
    try { gpTagAllKeepHex(); gpPaintSquare(); gpRender(); } catch (_) { /* 取色器未初始化时忽略 */ }
    renderPickedGrid(); renderSwatchSelected();
    if (pmSource || currentPick) renderMatchTool(pmSource || currentPick);
    redraw(); syncGenButtons();
  }
  function cwRollbackSession() {
    if (!cwSession) return;
    cwApplyState(cwSession);
    cwSession = null;
  }
  /* 重置（两页同一个口径）：清空所有已选色系 + 清掉所有选区上的色系操作；
     结构选区本身保留。线性 / 径向点重置都是这一个动作。 */
  function cwResetAll() {
    Z.regions.forEach((r) => {
      r.grad = null;
      r.mat = null;
      r.layer = null;                 // 丢弃填充缓存层，redraw 时不再画旧颜色
      r._tint = null;
      if (r._ct) r._ct.dirty = true;
    });
    pickedColors = [];
    pickedColorsG = [];
    gpListItems = [];
    gpPickedSel = -1;
    pmActivePick = -1;
    currentPick = null; pmSource = null; currentSwatch = null;
    pmCurMatch = null;
    GP.mode = 'grad'; GP.type = 'linear'; GP.angle = 90; GP.center = 0.5;
    GP.stops = JSON.parse(JSON.stringify(GP_DEFAULT));
    GP.active = 0;
    /* 线性 / 径向两份独立状态一起归零 */
    if (GP.byType) {
      ['linear', 'radial'].forEach((t) => {
        GP.byType[t] = {
          angle: 90, center: 0.5, active: 0,
          stops: JSON.parse(JSON.stringify(GP_DEFAULT)), picked: [], sel: -1,
        };
      });
    }
    try { syncGradResetBtn(); } catch (_) {}
    gpSnapAll(); gpPaintSquare(); gpRender();
    try { gradClearEdit(); gradHide(); } catch (_) { /* 渐变工具未初始化时忽略 */ }
    setPmEye(false);
    try { renderPickedGrid(); } catch (_) {}
    try { renderSwatchSelected(); } catch (_) {}
    try { pmRenderCardList(); } catch (_) {}
    try { gpRenderSelected(); } catch (_) {}
    syncCWFoot(); syncCwDownloadState();
    redraw(); syncGenButtons();
    cwSession = null;                 // 旧会话作废：再点「取消」不会把清掉的内容回滚回来
    cwTakeSession();
    hud('已清除所有色系与选区操作');
  }
  function cwOpen(tab) {
    if (!cwModal) return;
    /* 结构分割没点「完成」不允许进自定义色系：画布还没有可用选区，
       这时取色/渐变都无处落地，容易做出无效操作 */
    if ((typeof Z !== 'undefined') && (Z.on || !Z.finalized)) {
      showCenterToast('请先完成结构分割，再使用自定义色系', true);
      return;
    }
    if (cwTimer) { clearTimeout(cwTimer); cwTimer = null; }
    cwTakeSession();           // 只拍快照，不重置任何状态：完成后的操作与色系原样保留
    cwLastTab = tab || cwLastTab;
    cwIsOpen = true;
    cwModal.classList.remove('hide');
    cwSwitch(cwLastTab);
    syncPickDock();            // 显示主色窗口并重算 10 个主色
    requestAnimationFrame(() => requestAnimationFrame(() => {
      cwModal.classList.add('show');
      if (cwTabCur === 'grad') gpLayout();
    }));
  }
  function cwClose() {
    if (!cwModal || cwModal.classList.contains('hide')) return;
    cwIsOpen = false;
    setPmEye(false);
    setGradToolActive(false);
    try { closeRefFloat(); } catch (_) { /* 参考图浮窗未初始化时忽略 */ }
    syncPickDock();
    cwModal.classList.remove('show');
    cwTimer = setTimeout(() => { cwModal.classList.add('hide'); cwTimer = null; }, 260);
  }
  $('#btnCustomCW')?.addEventListener('click', () => cwOpen());
  document.querySelectorAll('#cwTabs button').forEach((b) => {
    b.addEventListener('click', () => cwSwitch(b.dataset.cwtab));
  });
  /* 只有底部「取消 / 完成」能关闭：遮罩点击、Esc 都不关闭 */

  /* ---------- 取色器（原生复刻 react-best-gradient-color-picker 3.0.14） ---------- */
  const gpClamp = (v, a, b) => Math.min(b, Math.max(a, v));
  function gpHsv2Rgb(h, s, v) {
    const c = v * s, x = c * (1 - Math.abs(((h / 60) % 2) - 1)), m = v - c;
    let r = 0, g = 0, b = 0;
    if (h < 60) { r = c; g = x; }
    else if (h < 120) { r = x; g = c; }
    else if (h < 180) { g = c; b = x; }
    else if (h < 240) { g = x; b = c; }
    else if (h < 300) { r = x; b = c; }
    else { r = c; b = x; }
    return { r: (r + m) * 255, g: (g + m) * 255, b: (b + m) * 255 };
  }
  function gpRgb2Hsv(r, g, b) {
    const rr = r / 255, gg = g / 255, bb = b / 255;
    const max = Math.max(rr, gg, bb), min = Math.min(rr, gg, bb), d = max - min;
    let h = 0;
    if (d) {
      if (max === rr) h = 60 * (((gg - bb) / d) % 6);
      else if (max === gg) h = 60 * ((bb - rr) / d + 2);
      else h = 60 * ((rr - gg) / d + 4);
      if (h < 0) h += 360;
    }
    return { h: h, s: max ? d / max : 0, v: max };
  }
  function gpHexOf(r, g, b) {
    return '#' + [r, g, b].map((v) => gpClamp(Math.round(v), 0, 255).toString(16).padStart(2, '0')).join('').toUpperCase();
  }
  function gpHexToStops(hex) {
    const { h, s, v } = gpRgb2Hsv(hexToRgb(hex).r, hexToRgb(hex).g, hexToRgb(hex).b);
    return { h: h, s: s, v: v };
  }

  // 默认色对：PANTONE 19-4054 TCX Nouveau Navy / 14-0340 TCX Acid Lime（吸附后色差为 0）
  const GP_DEFAULT = [
    { h: 219.5, s: 0.5766, v: 0.5373, a: 1, l: 0 },
    { h: 72.7, s: 0.7848, v: 0.8745, a: 1, l: 100 },
  ];
  const GP = {
    mode: 'grad', type: 'linear', angle: 90,
    active: 0, drag: null, w: 0, h: 210,
    center: 0.5,                     // 中心点在虚线 start→end 上的占比（0.5 = 正中）
    stops: JSON.parse(JSON.stringify(GP_DEFAULT)),
  };
  /* 线性 / 径向各存一份完全独立的状态（色标、中心占比、角度、已选用色系、选中行）：
     切换类型互不覆盖，重置也只清自己那一份。 */
  GP.byType = {
    linear: { angle: 90, center: 0.5, active: 0, stops: JSON.parse(JSON.stringify(GP_DEFAULT)), picked: [], sel: -1 },
    radial: { angle: 90, center: 0.5, active: 0, stops: JSON.parse(JSON.stringify(GP_DEFAULT)), picked: [], sel: -1 },
  };
  function gpTypeBucket(t) {
    const k = (t === 'radial') ? 'radial' : 'linear';
    if (!GP.byType[k]) {
      GP.byType[k] = { angle: 90, center: 0.5, active: 0, stops: JSON.parse(JSON.stringify(GP_DEFAULT)), picked: [], sel: -1 };
    }
    return GP.byType[k];
  }
  /* 把面板当前状态写回当前类型的那一份 */
  function gpStashTypeState() {
    const b = gpTypeBucket(GP.type);
    b.angle = GP.angle;
    b.center = (GP.center == null ? 0.5 : GP.center);
    b.active = GP.active;
    b.stops = GP.stops.map((s) => ({ ...s }));
    b.picked = pickedColorsG.map((c) => ({ ...c, pi: c.pi ? { ...c.pi } : null }));
    b.sel = gpPickedSel;
  }
  /* 把某一类型的那一份读回面板 */
  function gpRestoreTypeState(t) {
    const b = gpTypeBucket(t);
    GP.angle = b.angle == null ? 90 : b.angle;
    GP.center = b.center == null ? 0.5 : b.center;
    GP.stops = (b.stops && b.stops.length ? b.stops : JSON.parse(JSON.stringify(GP_DEFAULT))).map((s) => ({ ...s }));
    GP.active = Math.min(Math.max(0, b.active || 0), GP.stops.length - 1);
    pickedColorsG = (b.picked || []).map((c) => ({ ...c, pi: c.pi ? { ...c.pi } : null }));
    gpPickedSel = (b.sel == null ? -1 : b.sel);
    gpListItems = [];
  }
  /* 顶部「重置」键文案：明确当前清的是线性还是径向 */
  function syncGradResetBtn() {
    const b = $('#pmResetBtnG');
    if (!b) return;
    const radial = GP.type === 'radial';
    const span = b.querySelector('span');
    if (span) span.textContent = radial ? '重置径向' : '重置线性';
    b.title = radial
      ? '只重置径向渐变：清空径向的色系与选区上的径向填充，线性内容保留'
      : '只重置线性渐变：清空线性的色系与选区上的线性填充，径向内容保留';
  }
  /* 切换线性 / 径向：先把当前类型存好，再载入目标类型自己的内容 */
  function gpSwitchType(next) {
    const t = (next === 'radial') ? 'radial' : 'linear';
    if (t === GP.type) { syncGradResetBtn(); return; }
    gpStashTypeState();
    GP.type = t;
    gpRestoreTypeState(t);
    if (gradToolActive && Z.active) {
      const r = Z.active;
      /* 选区上还是另一种类型 / 已被重置：把这一类型自己的内容重新落到选区上，
         保证「面板显示什么，画布就是什么」 */
      if (r.grad) r.grad.handles = gradDefaultHandles(r, GP.type);
      else r.grad = gradMakeFromGP(r);
    }
    gpTagAllKeepHex();
    gpPaintSquare(); gpRender(); gpRenderSelected();
    syncGradResetBtn(); syncCwDownloadState();
    hud(t === 'radial' ? '已切到径向渐变（线性内容各自保留）' : '已切到线性渐变（径向内容各自保留）');
  }
  /* 按类型重置：只清当前类型的面板内容 + 选区内该类型的渐变，另一类型原样保留 */
  function cwResetGradType(type) {
    const t = (type === 'radial') ? 'radial' : 'linear';
    const label = t === 'radial' ? '径向' : '线性';
    let hit = 0;
    Z.regions.forEach((r) => {
      if (!r.grad || (r.grad.type || 'linear') !== t) return;
      r.grad = null;
      r.layer = null;                 // 丢弃填充缓存层，redraw 时重建
      r._tint = null;
      if (r._ct) r._ct.dirty = true;
      hit++;
    });
    const b = gpTypeBucket(t);
    b.angle = 90; b.center = 0.5; b.active = 0;
    b.stops = JSON.parse(JSON.stringify(GP_DEFAULT));
    b.picked = []; b.sel = -1;
    if (GP.type === t) {
      GP.angle = 90; GP.center = 0.5; GP.active = 0;
      GP.stops = JSON.parse(JSON.stringify(GP_DEFAULT));
      pickedColorsG = [];
      gpListItems = []; gpPickedSel = -1;
      gpSnapAll(); gpPaintSquare(); gpRender(); gpRenderSelected();
      try {
        if (gradToolActive && Z.active && Z.active.grad) gradShow(Z.active);
        else gradHide();
      } catch (_) { /* 渐变工具未初始化时忽略 */ }
    }
    try { syncGradRowActive(); } catch (_) {}
    redraw(); syncCWFoot(); syncCwDownloadState(); syncGradResetBtn();
    hud('已重置' + label + '渐变' + (hit ? '（清空 ' + hit + ' 个选区）' : '') + '，另一类型不受影响');
  }
  const GP_PRESETS = [
    ['#0F4C81', '#CBFF2E'], ['#101014', '#6F6F78'], ['#FF453A', '#FF9F0A'],
    ['#4A9EFF', '#B18CFF'], ['#FFD60A', '#FF9F0A'], ['#F2F2F2', '#FFFFFF'],
    ['#2E1A47', '#4A9EFF'], ['#8B5CF6', '#22D3EE'],
  ];
  const GP_SOLIDS = ['#0F4C81', '#CBFF2E', '#FF453A', '#FF9F0A', '#4A9EFF', '#FFFFFF', '#9A9AA8', '#101014'];
  let gpPresetMode = null;

  /* ---------- 潘通吸附：色标颜色恒等于某支 PANTONE 色的真实 hex ----------
     st.h/s/v 是用户操作的「自由色」（决定方形区圆点 / 色相条位置，保住手感），
     st.px 是吸附后的潘通 hex —— 所有着色与输出只用 st.px。 */
  function gpSnap(st) {
    if (!st) return;
    const c = gpHsv2Rgb(st.h, st.s, st.v);
    const raw = gpHexOf(c.r, c.g, c.b);
    const m = (ALL_COLORS && ALL_COLORS.length) ? closestPantoneFull(raw, pmLib) : null;
    st.praw = raw;
    if (!m) {
      st.px = raw; st.pc = ''; st.pname = ''; st.plib = ''; st.pde = 0;
      return;
    }
    st.px = String(m.hex || raw).toUpperCase();
    st.pc = m.code || '';
    st.pname = m.name || '';
    st.plib = m.lib || '';
    st.pde = m.distance || 0;
  }
  function gpSnapAll() { GP.stops.forEach(gpSnap); }
  /* 只补潘通色号 / 色名，保留原 hex：用于「提取页纯色 → 渐变页」的规范化，
     避免切换标签页时把用户选的色悄悄换成最近的潘通色 */
  function gpTagKeepHex(st) {
    if (!st) return;
    const raw = /^#/.test(String(st.px || '')) ? String(st.px).toUpperCase()
      : (() => { const c = gpHsv2Rgb(st.h, st.s, st.v); return gpHexOf(c.r, c.g, c.b); })();
    st.px = raw; st.praw = raw;
    const m = (ALL_COLORS && ALL_COLORS.length) ? closestPantoneFull(raw, pmLib) : null;
    if (!m) { st.pc = ''; st.pname = ''; st.plib = ''; st.pde = 0; return; }
    st.pc = m.code || ''; st.pname = m.name || ''; st.plib = m.lib || ''; st.pde = m.distance || 0;
  }
  /* 全部色标只补潘通信息、保留原 hex（切页 / 回滚时用，不能改颜色） */
  function gpTagAllKeepHex() {
    GP.stops.forEach((st) => {
      if (st && /^#/.test(String(st.px || ''))) {
        if (!st.pc) gpTagKeepHex(st);
        else st.px = String(st.px).toUpperCase();
      } else if (st) {
        gpTagKeepHex(st);
      }
    });
  }
  gpSnapAll();

  /* ================= 选区渐变拉杆（参考 CorelDRAW 交互式填充） ================= */
  const gradUI = $('#gradUI');
  const gradLine = $('#gradLine'), gradLineShadow = $('#gradLineShadow'), gradLineHit = $('#gradLineHit');
  const gradCircle = $('#gradCircle'), gradCircleShadow = $('#gradCircleShadow');
  const gradEditing = $('#gradEditing');
  let _gradSyncing = false;
  let gradEditPending = false;   // 端点色框处于编辑态（显示「编辑中」）
  let gradEditHandle = null;     // start | end
  let gradStopDragging = false;  // 色系窗口拖动中：暂停重建节点，避免丢失指针监听

  /* 拉杆中心占比（0.5 = 平分）：中心点落在 start→end 上的比例位置，
     拖动中心点只改这个比例，start / end 不动，于是两侧渐变的占比随之变化 */
  function gradCenterOf(r) {
    const k = (r && r.grad && r.grad.center != null) ? r.grad.center : 0.5;
    return Math.max(0.05, Math.min(0.95, k));
  }
  function gradDefaultHandles(r, type) {
    const b = (r && r.bbox) ? r.bbox : [0, 0, cv.width || 1, cv.height || 1];
    const w = Math.max(1, b[2] - b[0]), h = Math.max(1, b[3] - b[1]);
    const cx = (b[0] + b[2]) / 2, cy = (b[1] + b[3]) / 2;
    const kind = type || (r && r.grad && r.grad.type) || GP.type;
    if (kind === 'radial') {
      // 圆形拉杆以选区中心为圆心，半径取外接圆半径（初始阈值 80，小选区也保证可拖动）
      const radius = Math.max(80, Math.hypot(w, h) / 2);
      return {
        start: [cx, cy],
        mid: [cx + radius / 2, cy],
        end: [cx + radius, cy],
      };
    }
    /* 线性拉杆：中心点固定在选区正中，左右各 80px（标准长度，不随选区大小变化） */
    const angle = (r && r.grad && r.grad.angle != null) ? r.grad.angle : GP.angle;
    const rad = (angle || 90) * Math.PI / 180;
    const dx = Math.sin(rad), dy = -Math.cos(rad);
    const len = 80;
    return {
      start: [cx - dx * len, cy - dy * len],
      mid: [cx, cy],
      end: [cx + dx * len, cy + dy * len],
    };
  }
  /* 改角度时绕「当前中心点」旋转：保留用户已经拖出来的位置，不回到选区正中 */
  function gradRotateHandles(r, angle) {
    if (!r || !r.grad) return;
    const hs = r.grad.handles || (r.grad.handles = gradDefaultHandles(r, 'linear'));
    const k = gradCenterOf(r);
    const mid = [hs.start[0] + (hs.end[0] - hs.start[0]) * k,
                 hs.start[1] + (hs.end[1] - hs.start[1]) * k];
    const l1 = Math.hypot(mid[0] - hs.start[0], mid[1] - hs.start[1]) || 80;
    const l2 = Math.hypot(hs.end[0] - mid[0], hs.end[1] - mid[1]) || 80;
    const rad = (angle || 0) * Math.PI / 180;
    const dx = Math.sin(rad), dy = -Math.cos(rad);
    hs.start = [mid[0] - dx * l1, mid[1] - dy * l1];
    hs.end = [mid[0] + dx * l2, mid[1] + dy * l2];
    hs.mid = mid;
  }
  /* 两端色框直接显示选区当前的渐变色（编辑时实时变化） */
  function gradCommittedColors(r) {
    const stops = ((r && r.grad && r.grad.stops) || []).slice()
      .sort((a, z) => (a.l || 0) - (z.l || 0));
    const first = stops[0], last = stops[stops.length - 1] || first;
    return { start: first ? gpStopHex(first) : '#FFFFFF', end: last ? gpStopHex(last) : '#000000' };
  }
  /* 点击端点色框 → 右侧面板切到对应色标（首/末色标） */
  function gradStopIndex(which) {
    const sorted = GP.stops.map((s, i) => ({ s, i })).sort((a, z) => (a.s.l || 0) - (z.s.l || 0));
    if (!sorted.length) return 0;
    return which === 'end' ? sorted[sorted.length - 1].i : sorted[0].i;
  }
  function gradSetEditState(pending, handle) {
    gradEditPending = !!pending;
    gradEditHandle = handle || null;
    if (gradUI) gradUI.querySelectorAll('.grad-handle').forEach((h) => h.classList.remove('editing'));
    if (gradEditing) gradEditing.classList.add('hide');
  }
  function gradClearEdit() { gradSetEditState(false, null); }
  function gradCommitEdit() { gradClearEdit(); }
  function gradMakeFromGP(r) {
    return {
      mode: GP.mode, type: GP.type, angle: Math.round(GP.angle),
      stops: GP.stops.slice().map((s) => ({
        l: Math.round(s.l || 0), px: gpStopHex(s), pc: s.pc || '', a: s.a == null ? 1 : s.a,
        pname: s.pname || '', plib: s.plib || '', pde: s.pde || 0,
      })),
      handles: gradDefaultHandles(r),
      center: GP.center == null ? 0.5 : GP.center,
    };
  }
  function gradLoadRegion(r, resetHandles) {
    if (!r) return;
    gradClearEdit();                   // 换选区时收起编辑提示
    if (!r.grad) r.grad = gradMakeFromGP(r);
    else if (resetHandles) r.grad.handles = gradDefaultHandles(r, r.grad.type);
    /* 选区是另一种渐变类型时：先把当前类型存好，再切到选区自己的那一份（含已选列表） */
    const rType = (r.grad.type === 'radial') ? 'radial' : 'linear';
    if (rType !== GP.type) {
      gpStashTypeState();
      GP.type = rType;
      gpRestoreTypeState(rType);
    }
    _gradSyncing = true;
    GP.mode = r.grad.mode || 'grad';
    GP.type = r.grad.type || 'linear';
    GP.angle = r.grad.angle == null ? 90 : r.grad.angle;
    GP.center = r.grad.center == null ? 0.5 : r.grad.center;
    GP.stops = (r.grad.stops || []).map((s) => {
      const c = gpHexToStops(s.px || '#000000');
      return {
        h: c.h, s: c.s, v: c.v, a: s.a == null ? 1 : s.a, l: s.l || 0,
        px: s.px, pc: s.pc || '', pname: s.pname || '', plib: s.plib || '',
        pde: s.pde || 0, praw: s.px,
      };
    });
    if (!GP.stops.length) GP.stops = JSON.parse(JSON.stringify(GP_DEFAULT));
    /* 提取页应用到选区的纯色（单色标）在渐变页视作可编辑渐变：同色两端，
       这样选区在两页内容一致，拉杆与「添加节点」都可用。
       注意：只补潘通色号，不改 px —— 切页不能悄悄把用户选的色吸附成别的颜色 */
    if (GP.stops.length === 1) {
      const base = GP.stops[0];
      GP.mode = 'grad';
      GP.stops = [{ ...base, l: 0 }, { ...base, l: 100 }];
      GP.stops.forEach((s) => { if (!s.pc) gpTagKeepHex(s); });
    }
    if (GP.mode === 'solid') GP.mode = 'grad';
    GP.active = 0;
    /* 载入的选区内容写回该类型的存档（只写色标/角度/中心，不动它的已选列表） */
    {
      const bk = gpTypeBucket(GP.type);
      bk.angle = GP.angle; bk.center = GP.center; bk.active = GP.active;
      bk.stops = GP.stops.map((s) => ({ ...s }));
    }
    gpPaintSquare(); gpRender();
    _gradSyncing = false;
    /* 载入后把规范化（纯色→同色两端）的结果写回选区，保证画布拉杆节点与右侧一致 */
    if (gradToolActive) gradSyncToRegion(r);
    gradShow(r);
    redraw();                     // 同步选中态轮廓
  }
  function gradSyncToRegion(r) {
    if (_gradSyncing || !r || !r.grad) return;
    const hs = r.grad.handles;
    r.grad.mode = GP.mode;
    r.grad.type = GP.type;
    r.grad.angle = Math.round(GP.angle);
    r.grad.center = (GP.center == null ? 0.5 : GP.center);
    /* 顺序必须和 GP.stops 一一对应（不在这里排序）：画布上每个节点框用下标回指色标，
       一旦重排就会拖错节点。渐变渲染内部会自己按 l 排序。 */
    r.grad.stops = GP.stops.slice().map((s) => ({
      l: Math.round(s.l || 0), px: gpStopHex(s), pc: s.pc || '', a: s.a == null ? 1 : s.a,
      pname: s.pname || '', plib: s.plib || '', pde: s.pde || 0,
    }));
    if (hs) r.grad.handles = hs;
    renderRegionLayer(r); redraw(); gradShow(r);
  }
  function gradHide() { if (gradUI) gradUI.classList.add('hide'); }
  /* 拉杆描边自适应：采样虚线/范围圈经过的画布像素，取平均明暗决定黑 / 白 / 灰，
     再配一圈反向对比光晕，白鞋白底、黑鞋黑底都能看清拉杆位置 */
  let _gradToneSig = '', _gradTone = null;
  function gradToneOf(hs, radial, stops) {
    const q = (v) => Math.round(v / 6) * 6;          // 位置量化，拖动时少做无效采样
    const sig = [cv.width, cv.height, q(hs.start[0]), q(hs.start[1]), q(hs.end[0]), q(hs.end[1]),
      radial ? 'r' : 'l', (stops || []).map((s) => s && s.px ? s.px : '').join(',')].join('|');
    if (sig === _gradToneSig && _gradTone) return _gradTone;
    _gradToneSig = sig;
    let lum = null;
    try {
      if (!cv.width || !cv.height) throw new Error('no canvas');
      const g = cv.getContext('2d');
      const pts = [];
      if (radial) {
        const cx = hs.start[0], cy = hs.start[1];
        const rad = Math.hypot(hs.end[0] - cx, hs.end[1] - cy) * 0.98;
        for (let i = 0; i < 20; i++) {
          const a = (i / 20) * Math.PI * 2;
          pts.push([cx + Math.cos(a) * rad, cy + Math.sin(a) * rad]);
        }
      } else {
        for (let i = 0; i <= 20; i++) {
          const t = i / 20;
          pts.push([hs.start[0] + (hs.end[0] - hs.start[0]) * t,
                    hs.start[1] + (hs.end[1] - hs.start[1]) * t]);
        }
      }
      let sum = 0, n = 0;
      for (const [px, py] of pts) {
        const sx = Math.max(0, Math.min(cv.width - 1, Math.round(px)));
        const sy = Math.max(0, Math.min(cv.height - 1, Math.round(py)));
        const d = g.getImageData(sx, sy, 1, 1).data;
        if (!d[3]) continue;                          // 透明区域不参与平均
        sum += (0.2126 * d[0] + 0.7152 * d[1] + 0.0722 * d[2]) / 255;
        n++;
      }
      if (n) lum = sum / n;
    } catch (_) { lum = null; }
    let tone;
    if (lum == null) tone = { line: '#ffffff', halo: 'rgba(0,0,0,.55)', ring: '#ffffffe0' };
    else if (lum > 0.62) tone = { line: '#101318', halo: 'rgba(255,255,255,.92)', ring: '#101318d9' };
    else if (lum < 0.34) tone = { line: '#ffffff', halo: 'rgba(0,0,0,.6)', ring: '#ffffffe0' };
    else tone = { line: '#d7dbe0', halo: 'rgba(0,0,0,.58)', ring: '#d7dbe0e6' };
    _gradTone = tone;
    return tone;
  }
  function gradShow(r) {
    if (!gradUI || !r || !r.grad || !gradToolActive) { gradHide(); return; }
    const hs = r.grad.handles || (r.grad.handles = gradDefaultHandles(r));
    if (!hs.start || !hs.end || !cv.width || !cv.height) { gradHide(); return; }
    /* 先显示容器再量尺寸：隐藏态 getBoundingClientRect 为 0，会导致首帧位置偏移、下一帧跳到中心 */
    if (gradUI.classList.contains('hide')) gradUI.classList.remove('hide');
    /* 线性：中心点按存下来的占比落在虚线上（默认 0.5 = 正中），拖过之后保持用户的位置 */
    const k = (r.grad.type === 'radial') ? 0.5 : gradCenterOf(r);
    hs.mid = [hs.start[0] + (hs.end[0] - hs.start[0]) * k,
              hs.start[1] + (hs.end[1] - hs.start[1]) * k];
    const cr = cv.getBoundingClientRect(), ur = gradUI.getBoundingClientRect();
    if (!cr.width || !cr.height) { gradHide(); return; }
    const ox = cr.left - ur.left, oy = cr.top - ur.top;
    const sx = (x) => ox + x * cr.width / cv.width;
    const sy = (y) => oy + y * cr.height / cv.height;
    const pos = {
      start: [sx(hs.start[0]), sy(hs.start[1])],
      mid: [sx(hs.mid[0]), sy(hs.mid[1])],
      end: [sx(hs.end[0]), sy(hs.end[1])],
    };
    const colors = gradCommittedColors(r);
    const radial = r.grad.type === 'radial';
    /* 拉杆颜色随画布明暗切换（黑/白/灰 + 反向光晕） */
    const tone = gradToneOf(hs, radial, r.grad.stops);
    gradUI.style.setProperty('--gr-line', tone.line);
    gradUI.style.setProperty('--gr-halo', tone.halo);
    gradUI.style.setProperty('--gr-ring', tone.ring);
    gradUI.querySelectorAll('.grad-handle').forEach((h) => {
      const which = h.dataset.h;
      h.style.left = pos[which][0] + 'px';
      h.style.top = pos[which][1] + 'px';
      if (which === 'start') h.style.background = colors.start;
      else if (which === 'end') h.style.background = colors.end;
      h.classList.toggle('editing', gradEditPending && gradEditHandle === which);
    });
    [gradLine, gradLineShadow, gradLineHit].forEach((ln) => {
      if (!ln) return;
      ln.setAttribute('x1', pos.start[0]); ln.setAttribute('y1', pos.start[1]);
      ln.setAttribute('x2', pos.end[0]);   ln.setAttribute('y2', pos.end[1]);
    });
    gradUI.classList.toggle('radial', radial);
    if (radial) {
      const radius = Math.max(1, Math.hypot(pos.end[0] - pos.start[0], pos.end[1] - pos.start[1]));
      [gradCircle, gradCircleShadow].forEach((c) => {
        if (!c) return;
        c.setAttribute('cx', pos.start[0]); c.setAttribute('cy', pos.start[1]);
        c.setAttribute('r', radius);
      });
    }
    /* 拉杆虚线上的色系窗口：每个渐变色标一个，按 l 百分比落在 start→end 线段上，可拖动改位置。
       首/末两个色标正好落在两端色框下面，不再重复画（否则点两端色框会点到节点框，看起来像多出色框） */
    const stopsBox = $('#gradStops');
    if (stopsBox) {
      const all = r.grad.stops || [];
      const order = all.map((_, i) => i).sort((a, b) => (all[a].l || 0) - (all[b].l || 0));
      const ends = new Set();
      if (order.length > 1) { ends.add(order[0]); ends.add(order[order.length - 1]); }
      const sig = all.length + '#' + all.map((s) => String(s.pc || s.px || '')).join('|');
      if (stopsBox.dataset.sig !== sig) {
        stopsBox.dataset.sig = sig;
        stopsBox.innerHTML = '';
        all.forEach((s, i) => {
          if (ends.has(i)) return;
          const el = document.createElement('div');
          el.className = 'grad-stop';
          el.dataset.si = String(i);          // 稳定键：对应 r.grad.stops 原始下标
          el.title = '拖动改变该色系在选区中的位置';
          el.style.background = s.px || '#fff';
          const code = document.createElement('b');
          code.textContent = s.pc ? String(s.pc).replace(/^PANTONE\s*/i, '') : '';
          el.appendChild(code);
          stopsBox.appendChild(el);
        });
      }
      /* 按原始下标定位节点，拖动改变 l 后颜色不会串位；位置随中心占比映射，和实际渐变一致。
         落在中心点（或与别的节点重叠）时，沿虚线法向往上错开一格：
         中心点按约定永远在最上层，不错开的话新加的节点正好被它压住，点不到也拖不动。 */
      const placed = [[pos.mid[0], pos.mid[1]], [pos.start[0], pos.start[1]], [pos.end[0], pos.end[1]]];
      const dirX = pos.end[0] - pos.start[0], dirY = pos.end[1] - pos.start[1];
      const dlen = Math.hypot(dirX, dirY) || 1;
      const nx = dirY / dlen, ny = -dirX / dlen;          // 法向单位向量（水平拉杆时朝正上方）
      all.forEach((s, i) => {
        if (ends.has(i)) return;
        const el = stopsBox.querySelector('.grad-stop[data-si="' + i + '"]');
        if (!el) return;
        const t = Math.max(0, Math.min(1, gradMapL(s.l || 0, k) / 100));
        let px = pos.start[0] + (pos.end[0] - pos.start[0]) * t;
        let py = pos.start[1] + (pos.end[1] - pos.start[1]) * t;
        const near = (x, y) => placed.some((q) => Math.hypot(q[0] - x, q[1] - y) < 15);
        let step = 0;
        while (step < 4 && near(px, py)) {
          step++;
          px += nx * 18; py += ny * 18;
        }
        el.classList.toggle('shift', step > 0);
        if (step > 0) {
          /* 错开时补一根小立杆指回虚线，避免看起来像漂在外面的孤立方块 */
          el.style.setProperty('--st-a', (Math.atan2(-ny, -nx) * 180 / Math.PI).toFixed(1) + 'deg');
        }
        el.style.left = px + 'px';
        el.style.top = py + 'px';
        placed.push([px, py]);
      });
    }
    if (gradEditing) {
      const ep = (gradEditPending && (gradEditHandle === 'start' || gradEditHandle === 'end'))
        ? pos[gradEditHandle] : null;
      if (ep) {
        gradEditing.style.left = ep[0] + 'px';
        gradEditing.style.top = (ep[1] + 16) + 'px';
        gradEditing.classList.remove('hide');
      } else {
        gradEditing.classList.add('hide');
      }
    }
  }
  function setGradToolActive(on) {
    gradToolActive = !!on;
    if (!gradToolActive) { gradClearEdit(); gradHide(); return; }
    if (Z.active && Z.active.grad) gradShow(Z.active); else gradHide();
  }
  function gradBindHandles() {
    if (!gradUI) return;
    /* 拖虚线（含加宽的透明命中区）/ 范围圈：整体平移拉杆，按住线拖到哪就在哪 */
    gradUI.addEventListener('pointerdown', (e) => {
      const lineEl = e.target.closest('.grad-line, .grad-line-hit, .grad-circle');
      if (!lineEl) return;
      if (!gradToolActive || !Z.active || !Z.active.grad) return;
      e.preventDefault(); e.stopPropagation();
      const r = Z.active;
      const hs = r.grad.handles || (r.grad.handles = gradDefaultHandles(r));
      const p0 = toImg(e);
      const s0 = hs.start.slice(), e0 = hs.end.slice();
      lineEl.classList.add('dragging');
      try { lineEl.setPointerCapture(e.pointerId); } catch (_) {}
      const move = (ev) => {
        const p = toImg(ev);
        const dx = p.x - p0.x, dy = p.y - p0.y;
        hs.start = [s0[0] + dx, s0[1] + dy];
        hs.end = [e0[0] + dx, e0[1] + dy];
        syncCWFoot();
        renderRegionLayer(r); redraw(); gradShow(r);
      };
      const up = () => {
        lineEl.classList.remove('dragging');
        lineEl.removeEventListener('pointermove', move);
        lineEl.removeEventListener('pointerup', up);
        lineEl.removeEventListener('pointercancel', up);
      };
      lineEl.addEventListener('pointermove', move);
      lineEl.addEventListener('pointerup', up);
      lineEl.addEventListener('pointercancel', up);
    });
    /* 虚线上的色系窗口：拖动时按指针在线段 start→end 上的投影改该色标 l（0~100） */
    gradUI.addEventListener('pointerdown', (e) => {
      const stop = e.target.closest('.grad-stop');
      if (!stop || !gradToolActive || !Z.active || !Z.active.grad) return;
      e.preventDefault(); e.stopPropagation();
      const r = Z.active;
      /* data-si 是 r.grad.stops 原始下标，拖动改 l 后仍指向同一颜色 */
      const target = r.grad.stops[Number(stop.dataset.si)];
      if (!target) return;
      const hs = r.grad.handles || (r.grad.handles = gradDefaultHandles(r));
      stop.classList.add('dragging');
      gradStopDragging = true;
      try { stop.setPointerCapture(e.pointerId); } catch (_) {}
      /* 拿指针在线段上的投影换算成 l：先记下按下瞬间的差值，
         这样按住色号文字（比色框宽）拖动时节点不会先跳一下 */
      const lAt = (p) => {
        const vx = hs.end[0] - hs.start[0], vy = hs.end[1] - hs.start[1];
        const denom = vx * vx + vy * vy || 1;
        const t = ((p.x - hs.start[0]) * vx + (p.y - hs.start[1]) * vy) / denom;
        return gradUnmapL(Math.max(0, Math.min(1, t)) * 100, gradCenterOf(r));
      };
      const lOff = (target.l || 0) - lAt(toImg(e));
      const move = (ev) => {
        const l = Math.max(0, Math.min(100, lAt(toImg(ev)) + lOff));
        target.l = Math.round(l);
        /* r.grad.stops 与 GP.stops 在加载/同步时按同一顺序建立，按原始下标对应 */
        const si = Number(stop.dataset.si);
        if (GP.stops[si]) GP.stops[si].l = target.l;
        syncCWFoot();
        renderRegionLayer(r); redraw(); gradShow(r);
      };
      const up = () => {
        stop.classList.remove('dragging');
        gradStopDragging = false;
        stop.removeEventListener('pointermove', move);
        stop.removeEventListener('pointerup', up);
        stop.removeEventListener('pointercancel', up);
        /* 松手后把面板切到这个节点：单击 / 拖完都有明确反馈（改色、看色号） */
        const si2 = r.grad.stops.indexOf(target);
        if (si2 >= 0) {
          GP.active = si2;
          gpPaintSquare();
          gpRender();
        }
      };
      stop.addEventListener('pointermove', move);
      stop.addEventListener('pointerup', up);
      stop.addEventListener('pointercancel', up);
    });
    gradUI.addEventListener('pointerdown', (e) => {
      const h = e.target.closest('.grad-handle');
      if (!h || !gradToolActive || !Z.active || !Z.active.grad) return;
      e.preventDefault(); e.stopPropagation();
      const r = Z.active, which = h.dataset.h;
      if (which === 'start' || which === 'end') {
        gradEditPending = true;
        gradEditHandle = which;
        GP.active = gradStopIndex(which);
        gpPaintSquare();
        gpRender();                    // 右侧面板切到该端点色标，改色实时作用到色框和选区
        gradShow(r);
      }
      h.classList.add('dragging');
      try { h.setPointerCapture(e.pointerId); } catch (_) {}
      /* 按下点相对色框中心 / 中心点的偏移：色框外扩了命中区，按住边缘拖动时不能先跳一下 */
      const pDown = toImg(e);
      const kOf = (p, hs) => {
        const vx = hs.end[0] - hs.start[0], vy = hs.end[1] - hs.start[1];
        const denom = vx * vx + vy * vy || 1;
        return ((p.x - hs.start[0]) * vx + (p.y - hs.start[1]) * vy) / denom;
      };
      const hsNow = r.grad.handles || (r.grad.handles = gradDefaultHandles(r));
      const off = { x: pDown.x - (hsNow[which] ? hsNow[which][0] : pDown.x),
                    y: pDown.y - (hsNow[which] ? hsNow[which][1] : pDown.y) };
      const kDown = (r.grad.type === 'radial') ? 0.5 : kOf(pDown, hsNow);
      const kBase = gradCenterOf(r);            // 按下瞬间的占比：每帧都以它为基准算增量，避免越拖越快
      const move = (ev) => {
        const p = toImg(ev);
        const hs = r.grad.handles || (r.grad.handles = gradDefaultHandles(r));
        if (which === 'mid') {
          if (r.grad.type === 'radial') {
            /* 径向：中心点拖动 = 平移整个范围圈 */
            const cx = (hs.start[0] + hs.end[0]) / 2, cy = (hs.start[1] + hs.end[1]) / 2;
            const dx = (p.x - off.x) - cx, dy = (p.y - off.y) - cy;
            hs.start = [hs.start[0] + dx, hs.start[1] + dy];
            hs.end = [hs.end[0] + dx, hs.end[1] + dy];
          } else {
            /* 线性：中心点只沿虚线左右滑，改两侧渐变的占比（两端色框不动） */
            const k = Math.max(0.05, Math.min(0.95, kBase + (kOf(p, hs) - kDown)));
            r.grad.center = k;
            GP.center = k;
            gpRefreshGradPreviews();
          }
        } else {
          hs[which] = [p.x - off.x, p.y - off.y];
          const dx = hs.end[0] - hs.start[0], dy = hs.end[1] - hs.start[1];
          let deg = Math.atan2(dx, -dy) * 180 / Math.PI;
          if (deg < 0) deg += 360;
          r.grad.angle = Math.round(deg);
          _gradSyncing = true;
          GP.angle = deg;
          gpSet('gpAngle', Math.round(deg));
          _gradSyncing = false;
          syncCWFoot();
        }
        const k2 = (r.grad.type === 'radial') ? 0.5 : gradCenterOf(r);
        hs.mid = [hs.start[0] + (hs.end[0] - hs.start[0]) * k2,
                  hs.start[1] + (hs.end[1] - hs.start[1]) * k2];
        renderRegionLayer(r); redraw(); gradShow(r);
      };
      const up = () => {
        h.classList.remove('dragging');
        h.removeEventListener('pointermove', move);
        h.removeEventListener('pointerup', up);
        h.removeEventListener('pointercancel', up);
      };
      h.addEventListener('pointermove', move);
      h.addEventListener('pointerup', up);
      h.addEventListener('pointercancel', up);
    });
  }
  gradBindHandles();
  gradUiController = { load: gradLoadRegion, show: gradShow, hide: gradHide, clearEdit: gradClearEdit };
  new MutationObserver(() => { if (gradToolActive && Z.active) gradShow(Z.active); })
    .observe(cv, { attributes: true, attributeFilter: ['style'] });
  window.addEventListener('resize', () => { if (gradToolActive && Z.active) gradShow(Z.active); });

  /* 当前色标的潘通详情（色号 / 色名 / ΔE） */
  function gpRenderMatch() {
    const st = GP.stops[GP.active] || GP.stops[0];
    const chip = $('#gpMatchChip'), code = $('#gpMatchCode');
    const nm = $('#gpMatchName'), de = $('#gpMatchDE');
    if (!st || !chip) return;
    chip.style.background = gpStopHex(st);
    if (code) code.textContent = st.pc ? ('PANTONE ' + st.pc + (st.plib ? ' ' + st.plib : '')) : '未吸附到潘通色';
    if (nm) nm.textContent = st.pc ? (st.pname || '—') : '请先载入潘通色库';
    if (de) {
      de.textContent = st.pc ? (st.pde || 0).toFixed(1) : '—';
      // 色差偏大时高亮提醒：潘通色卡里没有更接近的颜色
      if (de.parentElement) de.parentElement.classList.toggle('far', !!st.pc && (st.pde || 0) > 10);
    }
  }

  /* 色标实际颜色：一律用吸附到的潘通色 hex，保证渐变里每个颜色都是真实潘通色 */
  function gpStopHex(st) {
    if (!st) return '#000000';
    if (st.px) return st.px;
    const c = gpHsv2Rgb(st.h, st.s, st.v);
    return gpHexOf(c.r, c.g, c.b);
  }
  function gpStopRgba(st) {
    const hex = gpStopHex(st);
    const a = Math.round(st.a * 100) / 100;
    // 不透明时直接输出潘通色 hex，交给下游（生图/取色）时一眼就是潘通色值
    if (a >= 1) return hex;
    const { r, g, b } = hexToRgb(hex);
    return 'rgba(' + Math.round(r) + ', ' + Math.round(g) + ', ' + Math.round(b) + ', ' + a + ')';
  }
  function gpBarValue() {
    return 'linear-gradient(90deg, ' + gradMappedStops(GP.stops, GP.center)
      .map((s) => gpStopRgba(s) + ' ' + Math.round(s.l) + '%').join(', ') + ')';
  }
  /* 中心点拖动时只刷渐变预览（渐变条 / 潘通色卡 / 底部预览），不重建整块面板 */
  function gpRefreshGradPreviews() {
    const fill = $('#gpBarFill');
    if (fill && GP.mode !== 'solid') fill.style.background = gpBarValue();
    /* 面板渐变条上的节点跟着中心占比一起挪，和渐变底色保持对应 */
    const bar = $('#gpBar');
    if (bar) {
      bar.querySelectorAll('[data-gp-handle]').forEach((el) => {
        const s = GP.stops[Number(el.dataset.gpHandle)];
        if (s) el.style.left = gradMapL(s.l, GP.center) + '%';
      });
    }
    const hero = $('#gpHero');
    if (hero) hero.style.background = gpCardValue();
    syncCWFoot();
  }
  function gpValue() {
    const cur = GP.stops[GP.active] || GP.stops[0];
    if (!cur) return '#000';
    if (GP.mode === 'solid') return gpStopRgba(cur);
    const parts = gradMappedStops(GP.stops, GP.center)
      .map((s) => gpStopRgba(s) + ' ' + Math.round(s.l) + '%').join(', ');
    return GP.type === 'radial' ? 'radial-gradient(circle, ' + parts + ')' : 'linear-gradient(' + Math.round(GP.angle) + 'deg, ' + parts + ')';
  }
  /* 渐变页潘通色卡：线性固定左右渐变，径向为圆形中心扩散 */
  function gpCardValue() {
    const sorted = gradMappedStops(GP.stops, GP.center);
    if (!sorted.length) return '#000';
    if (GP.mode === 'solid') return gpStopRgba(GP.stops[0]);
    const parts = sorted.map((s) => gpStopRgba(s) + ' ' + Math.round(s.l) + '%').join(', ');
    return GP.type === 'radial' ? 'radial-gradient(circle, ' + parts + ')' : 'linear-gradient(90deg, ' + parts + ')';
  }
  function gpRenderCard() {
    const hero = $('#gpHero');
    if (!hero) return;
    hero.style.background = gpCardValue();
    gpRenderSelected();
  }
  /* 渐变潘通色卡 + 色卡下方的「已选用色系」列表 + HEX 行：
     列表每行 = 一个已选色系（色块 + 色号 + 名称），点单个高亮，点中后「下载」才可用；
     尚未选用时回退显示渐变两端色标，作为当前选区的真实内容。 */
  /* 渐变页「已选用色系」：与提取页完全同一套列表（#gpCardList 每款一行）。
     列表只放真正选用的色系；选区只有渐变、没选过色系时保持空，不回退两端。 */
  function gpRenderSelected(skipHex) {
    const hexList = $('#gpCardList');
    if (!hexList) return;
    const colors = pickedColorsG.slice();
    gpListItems = colors.map((c) => gpColorInfo(c));
    if (gpPickedSel >= colors.length) gpPickedSel = colors.length - 1;

    /* 底部 HEX 行：只绑定已选色系，每款一行（左色系+删除，右 HEX/R/G/B） */
    if (!skipHex) gpCardTargets = renderHexRows(hexList, colors, 'grad');
    if (skipHex) syncGradRowActive();
    renderHeroTx();
    syncCwDownloadState();
  }
  /* 渐变页行高亮：只切行状态，不重建 DOM（点行时不抖动） */
  function syncGradRowActive() {
    const box = $('#gpCardList');
    if (!box) return;
    box.querySelectorAll('.card-hex-row').forEach((row, i) => {
      row.classList.toggle('on', i === gpPickedSel);
    });
  }
  /* 色卡里的单个节点信息：优先用色标自带潘通号/色名，缺什么就用色值就近匹配补齐 */
  function gpNodeInfo(st) {
    const hex = gpStopHex(st);
    const needMatch = !st || !st.pc || !st.pname;
    const m = (needMatch && ALL_COLORS.length) ? closestPantoneFull(hex, pmLib) : null;
    const code = (st && st.pc) ? String(st.pc).replace(/^PANTONE\s*/i, '') : (m ? m.code : 'CUSTOM');
    const name = (st && st.pname) ? st.pname : (m ? (m.name || '') : '');
    const lib = (st && st.plib) ? st.plib : (m ? (m.lib || '') : '');
    return { code, lib, name: name || '自定义色', hex };
  }
  /* 色卡左侧文字自动适配：节点越多字号越小，整段塞进色卡内，绝不出现滚动条 */
  function fitHeroTx(box, force) {
    const b = box || $('#gpHeroTx');
    if (!b) return;
    const avail = b.clientHeight;
    if (!avail) return;                 // 页签隐藏（0 高）时量不到，切页 / 布局时再算
    const key = b.childElementCount + ':' + avail + ':' + b.clientWidth;
    if (!force && b.dataset.fitKey === key) return;
    b.dataset.fitKey = key;
    b.style.setProperty('--ght-k', '1');
    let k = 1;
    for (let i = 0; i < 4; i++) {
      const need = b.scrollHeight;
      if (!need || need <= avail) break;
      k = Math.max(0.4, Math.min(1, k * (avail / need)));
      b.style.setProperty('--ght-k', String(Math.round(k * 1000) / 1000));
    }
  }
  /* 渐变潘通色卡左侧文字：与提取色卡同一套内容与字体（PANTONE® 小标 + 色号 + 名称），整体缩小；
     拉杆上每加一个节点，这里同步多一行 */
  function renderHeroTx() {
    const box = $('#gpHeroTx'), hero = $('#gpHero');
    if (!box) return;
    const stops = (GP.mode === 'solid'
      ? [GP.stops[GP.active] || GP.stops[0]]
      : GP.stops.slice().sort((a, b) => (a.l || 0) - (b.l || 0))).filter(Boolean);
    /* 颜色/色号没变就不重建 DOM（拖中心点时每帧都会走到这里） */
    const sig = GP.mode + '#' + stops.map((st) => [st.pc, st.px, st.pname].join(':')).join('|');
    if (box.dataset.sig !== sig) {
      box.dataset.sig = sig;
      box.innerHTML = '';
      stops.forEach((st) => {
        const it = gpNodeInfo(st);
        const row = document.createElement('div');
        row.className = 'ght-row';
        const lab = document.createElement('span');
        lab.className = 'ght-lab';
        lab.innerHTML = 'PANTONE<sup>®</sup>';
        const b = document.createElement('b');
        b.textContent = it.code + (it.lib ? ' ' + it.lib : '');
        const small = document.createElement('small');
        small.textContent = it.name || '—';
        row.append(lab, b, small);
        box.appendChild(row);
      });
    }
    fitHeroTx(box);
    if (hero) {
      let sum = 0, n = 0;
      stops.forEach((st) => {
        const c = hexToRgb(gpStopHex(st));
        sum += (0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b) / 255;
        n++;
      });
      hero.classList.toggle('light', n ? (sum / n) > 0.62 : false);
    }
  }
  /* 下载按钮状态：只有点中列表里的某一款，「下载」才高亮可用 */
  function syncCwDownloadState() {
    const btnE = $('#cwDownloadBtn');
    if (btnE) {
      const ok = pmActivePick >= 0 && pmActivePick < pickedColors.length;
      btnE.disabled = !ok;
      btnE.classList.toggle('on', ok);
      btnE.title = ok ? '下载选中的这一款色卡' : '先点选一个已提取色系';
    }
    const btnG = $('#cwDownloadBtnG');
    if (btnG) {
      const ok = gpPickedSel >= 0 && gpPickedSel < gpListItems.length;
      btnG.disabled = !ok;
      btnG.classList.toggle('on', ok);
      btnG.title = ok ? '下载选中的这一款色卡' : '先点选一个已选用色系';
    }
  }
  /* 点「已选用色系」里的某一行：高亮该行，并把「下载」点亮；再点一次取消（与提取页同一套操作） */
  function gpSelectPicked(i) {
    const row = document.querySelector('#gpCardList .card-hex-row[data-chr-row="' + i + '"]');
    if (!row) return;
    gpPickedSel = (gpPickedSel === i) ? -1 : i;
    syncGradRowActive();
    syncCwDownloadState();
    const it = gpListItems[i];
    hud(gpPickedSel < 0 ? '已取消选择' : ('已选中 PANTONE ' + (it ? it.code : '') + '，可点「下载」'));
  }
  /* 渐变页 SV 取色窗口：与提取页同款交互，驱动当前激活色标 */
  function gpSyncPickerUi() {
    const st = GP.stops[GP.active] || GP.stops[0];
    if (!st) return;
    const sv = $('#gpSV'), svc = $('#gpSVCursor'), hc = $('#gpHueCursor');
    const pure = gpHsv2Rgb(st.h, 1, 1);
    if (sv) sv.style.background = gpHexOf(pure.r, pure.g, pure.b);
    if (svc) { svc.style.left = (st.s * 100) + '%'; svc.style.top = ((1 - st.v) * 100) + '%'; }
    if (hc) hc.style.left = (st.h / 360 * 100) + '%';
  }
  (function bindGpSv() {
    const box = $('#gpSV'); if (!box) return;
    let dragging = false;
    const move = (e) => {
      const st = GP.stops[GP.active] || GP.stops[0];
      const r = box.getBoundingClientRect();
      if (!st || !r.width || !r.height) return;
      st.s = gpClamp((e.clientX - r.left) / r.width, 0, 1);
      st.v = gpClamp(1 - (e.clientY - r.top) / r.height, 0, 1);
      gpSnap(st); gpSyncPickerUi(); gpRender();
    };
    box.addEventListener('pointerdown', (e) => { dragging = true; box.setPointerCapture(e.pointerId); move(e); });
    box.addEventListener('pointermove', (e) => { if (dragging) move(e); });
    box.addEventListener('pointerup', () => { dragging = false; });
    box.addEventListener('pointercancel', () => { dragging = false; });
  })();
  (function bindGpHue() {
    const box = $('#gpHue'); if (!box) return;
    let dragging = false;
    const move = (e) => {
      const st = GP.stops[GP.active] || GP.stops[0];
      const r = box.getBoundingClientRect();
      if (!st || !r.width) return;
      st.h = gpClamp((e.clientX - r.left) / r.width * 360, 0, 360);
      gpSnap(st); gpSyncPickerUi(); gpRender();
    };
    box.addEventListener('pointerdown', (e) => { dragging = true; box.setPointerCapture(e.pointerId); move(e); });
    box.addEventListener('pointermove', (e) => { if (dragging) move(e); });
    box.addEventListener('pointerup', () => { dragging = false; });
    box.addEventListener('pointercancel', () => { dragging = false; });
  })();
  function gpSet(id, v) {
    const el = document.getElementById(id);
    if (el && document.activeElement !== el) el.value = v;
  }
  function gpLayout() {
    const cv = $('#gpSq');
    if (!cv) return;
    const wrap = cv.parentElement;
    const w = Math.max(140, Math.round(wrap.clientWidth || 430));
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    cv.width = Math.round(w * dpr);
    cv.height = Math.round(GP.h * dpr);
    cv.style.height = GP.h + 'px';
    const ctx = cv.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    GP.w = w;
    gpPaintSquare();
    gpRender();
    fitHeroTx($('#gpHeroTx'), true);
  }
  function gpPaintSquare() {
    const cv = $('#gpSq');
    if (!cv || !GP.w) return;
    const ctx = cv.getContext('2d');
    const w = GP.w, h = GP.h;
    const st = GP.stops[GP.active] || GP.stops[0];
    if (!st) return;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = 'hsl(' + st.h + ', 100%, 50%)';
    ctx.fillRect(0, 0, w, h);
    let g = ctx.createLinearGradient(0, 0, w, 0);
    g.addColorStop(0, '#ffffff');
    g.addColorStop(1, 'rgba(255,255,255,0)');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, w, h);
    g = ctx.createLinearGradient(0, 0, 0, h);
    g.addColorStop(0, 'rgba(0,0,0,0)');
    g.addColorStop(1, '#000000');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, w, h);
  }
  function gpRenderPresets() {
    const box = $('#gpPresets');
    if (!box) return;
    box.innerHTML = '';
    const pnMatch = (hex) => (ALL_COLORS && ALL_COLORS.length) ? closestPantoneFull(hex, pmLib) : null;
    const pnHex = (hex) => { const m = pnMatch(hex); return m ? String(m.hex).toUpperCase() : hex; };
    const pnTitle = (hex) => {
      const m = pnMatch(hex);
      return pnHex(hex) + (m ? ' · PANTONE ' + m.code + ' ' + m.lib + ' · ΔE ' + m.distance.toFixed(1) : '');
    };
    const make = (bg, title, grad, onClick) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.style.background = bg;
      b.title = title;
      if (grad) b.className = 'grad';
      b.addEventListener('click', onClick);
      box.appendChild(b);
    };
    if (GP.mode === 'solid') {
      GP_SOLIDS.forEach((hex) => {
        make(pnHex(hex), pnTitle(hex), false, () => {
          const st = GP.stops[GP.active];
          if (!st) return;
          const c = gpHexToStops(hex);
          st.h = c.h; st.s = c.s; st.v = c.v;
          gpSnap(st);
          gpPaintSquare(); gpRender();
        });
      });
    } else {
      GP_PRESETS.forEach((arr) => {
        make('linear-gradient(90deg, ' + pnHex(arr[0]) + ' 0%, ' + pnHex(arr[1]) + ' 100%)', arr.map(pnTitle).join(' → '), true, () => {
          GP.stops = arr.map((hex, i) => {
            const c = gpHexToStops(hex);
            return { h: c.h, s: c.s, v: c.v, a: 1, l: arr.length === 2 ? (i === 0 ? 0 : 100) : (i / (arr.length - 1)) * 100 };
          });
          GP.active = 0;
          GP.angle = 90;
          gpSnapAll();
          gpPaintSquare(); gpRender();
        });
      });
    }
  }
  function gpRender() {
    const st = GP.stops[GP.active] || GP.stops[0];
    if (!st) return;
    document.querySelectorAll('#gpMode button').forEach((b) => b.classList.toggle('on', b.dataset.gpmode === GP.mode));
    document.querySelectorAll('#gpType button').forEach((b) => b.classList.toggle('on', b.dataset.gptype === GP.type));

    const isSolid = GP.mode === 'solid';
    const typeSeg = $('#gpType');
    if (typeSeg) {
      typeSeg.style.opacity = isSolid ? '.4' : '1';
      typeSeg.style.pointerEvents = isSolid ? 'none' : '';
    }
    const bar = $('#gpBar');
    const fill = $('#gpBarFill');
    if (bar) {
      bar.style.opacity = isSolid ? '.35' : '1';
      bar.style.pointerEvents = isSolid ? 'none' : '';
    }
    if (fill) fill.style.background = isSolid ? gpStopRgba(st) : gpBarValue();
    gpRenderCard();
    gpSyncPickerUi();

    if (bar) {
      bar.querySelectorAll('.gp-handle').forEach((n) => n.remove());
      if (!isSolid) {
        GP.stops.forEach((s, i) => {
          const el = document.createElement('div');
          el.className = 'gp-handle' + (i === GP.active ? ' on' : '');
          el.style.left = gradMapL(s.l, GP.center) + '%';
          el.style.background = gpStopHex(s);
          el.dataset.gpHandle = String(i);
          el.title = 'PANTONE ' + (s.pc || '—') + ' ' + (s.plib || '')
            + ' · ' + Math.round(s.l) + '%';
          bar.appendChild(el);
        });
      }
    }

    const c = hexToRgb(gpStopHex(st));
    const sqDot = $('#gpSqDot');
    if (sqDot) {
      sqDot.style.left = (st.s * 100) + '%';
      sqDot.style.top = ((1 - st.v) * 100) + '%';
    }
    const hd = $('#gpHueDot');
    if (hd) hd.style.left = (st.h / 360 * 100) + '%';
    const ad = $('#gpAlphaDot');
    if (ad) ad.style.left = (st.a * 100) + '%';
    const af = $('#gpAlphaFill');
    if (af) {
      const r = Math.round(c.r), g = Math.round(c.g), b = Math.round(c.b);
      af.style.background = 'linear-gradient(to right, rgba(' + r + ',' + g + ',' + b + ',0), rgb(' + r + ',' + g + ',' + b + '))';
    }

    gpSet('gpHex', gpStopHex(st));
    gpSet('gpR', Math.round(c.r));
    gpSet('gpG', Math.round(c.g));
    gpSet('gpB', Math.round(c.b));
    gpSet('gpA', Math.round(st.a * 100));
    gpSet('gpAngle', Math.round(GP.angle));
    gpSet('gpStop', Math.round(st.l));

    if (gpPresetMode !== GP.mode) { gpPresetMode = GP.mode; gpRenderPresets(); }
    gpRenderMatch();
    syncCWFoot();
    if (gradToolActive && Z.active && Z.active.grad) gradSyncToRegion(Z.active);  // 面板改色 → 同步选区渐变
  }
  function syncCWFoot() {
    const prev = $('#cwPrev'), val = $('#cwVal');
    if (!prev || !val) return;
    if (cwTabCur === 'grad') {
      prev.style.background = gpValue();
      const sorted = GP.stops.slice().sort((a, b) => a.l - b.l);
      const st = GP.stops[GP.active] || GP.stops[0];
      const codes = (GP.mode === 'solid' ? [st] : sorted)
        .map((x) => (x && x.pc) ? x.pc + (x.plib ? ' ' + x.plib : '') : '—');
      val.textContent = (GP.mode === 'solid' ? '纯色' : (GP.type === 'radial' ? '径向渐变' : '线性渐变 ' + Math.round(GP.angle) + '°'))
        + ' · ' + (GP.mode === 'solid' ? 1 : GP.stops.length) + ' 色标 · PANTONE ' + codes.join(' → ');
    } else {
      const hex = (pmSource || currentPick || '#0F4C81');
      prev.style.background = /^#/.test(hex) ? hex : '#222';
      const m = closestPantoneFull(hex, pmLib);
      val.textContent = (/^#/.test(hex) ? hex : '—') + (m ? ' · PANTONE ' + m.code + ' ' + m.lib + ' · ΔE ' + m.distance.toFixed(1) : '');
    }
  }

  /* 主色窗口 / 画布取色后：当前渐变色标同步为该色（自动吸附成潘通色） */
  function gpApplyHex(hex) {
    const st = GP.stops[GP.active];
    if (!st || !/^#[0-9a-fA-F]{6}$/i.test(String(hex || ''))) return;
    const c = gpHexToStops(hex);
    st.h = c.h; st.s = c.s; st.v = c.v;
    gpSnap(st);
    gpPaintSquare();
    gpRender();
  }

  /* 方形取色区拖拽 */
  (function bindGpSquare() {
    const box = $('#gpSq');
    if (!box) return;
    let dragging = false;
    const move = (e) => {
      const r = box.getBoundingClientRect();
      const st = GP.stops[GP.active];
      if (!r.width || !r.height || !st) return;
      st.s = gpClamp((e.clientX - r.left) / r.width, 0, 1);
      st.v = gpClamp(1 - (e.clientY - r.top) / r.height, 0, 1);
      gpSnap(st);
      gpRender();
    };
    box.addEventListener('pointerdown', (e) => {
      dragging = true;
      try { box.setPointerCapture(e.pointerId); } catch (err) { /* noop */ }
      move(e);
      e.preventDefault();
    });
    box.addEventListener('pointermove', (e) => { if (dragging) move(e); });
    box.addEventListener('pointerup', () => { dragging = false; });
    box.addEventListener('pointercancel', () => { dragging = false; });
  })();

  /* 色相 / 不透明度滑块 */
  function gpBindSlider(sel, apply) {
    const box = $(sel);
    if (!box) return;
    let dragging = false;
    const move = (e) => {
      const r = box.getBoundingClientRect();
      if (!r.width) return;
      apply(gpClamp((e.clientX - r.left) / r.width, 0, 1));
    };
    box.addEventListener('pointerdown', (e) => {
      dragging = true;
      try { box.setPointerCapture(e.pointerId); } catch (err) { /* noop */ }
      move(e);
      e.preventDefault();
    });
    box.addEventListener('pointermove', (e) => { if (dragging) move(e); });
    box.addEventListener('pointerup', () => { dragging = false; });
    box.addEventListener('pointercancel', () => { dragging = false; });
  }
  gpBindSlider('#gpHue', (t) => {
    const st = GP.stops[GP.active];
    if (!st) return;
    st.h = t * 360;
    gpSnap(st);
    gpPaintSquare();
    gpRender();
  });
  gpBindSlider('#gpAlpha', (t) => {
    const st = GP.stops[GP.active];
    if (!st) return;
    st.a = t;
    gpRender();
  });

  /* 取渐变条某位置的插值颜色（用于新增节点时给新色标一个中间色） */
  function gpSampleAt(l) {
    const sorted = GP.stops.slice().sort((a, b) => a.l - b.l);
    if (!sorted.length) return null;
    const first = sorted[0], last = sorted[sorted.length - 1];
    if (l <= first.l) return { h: first.h, s: first.s, v: first.v, a: first.a == null ? 1 : first.a };
    if (l >= last.l) return { h: last.h, s: last.s, v: last.v, a: last.a == null ? 1 : last.a };
    for (let i = 0; i < sorted.length - 1; i++) {
      const a = sorted[i], b = sorted[i + 1];
      if (l >= a.l && l <= b.l) {
        const t = (b.l === a.l) ? 0 : (l - a.l) / (b.l - a.l);
        const ca = hexToRgb(gpStopHex(a)), cb = hexToRgb(gpStopHex(b));
        const hsv = gpHexToStops(gpHexOf(
          Math.round(ca.r + (cb.r - ca.r) * t),
          Math.round(ca.g + (cb.g - ca.g) * t),
          Math.round(ca.b + (cb.b - ca.b) * t)
        ));
        const aa = (a.a == null ? 1 : a.a) + ((b.a == null ? 1 : b.a) - (a.a == null ? 1 : a.a)) * t;
        return { h: hsv.h, s: hsv.s, v: hsv.v, a: aa };
      }
    }
    return null;
  }
  /* 在指定位置插入一个色标：拉杆与画布选区拉杆随即多出一个节点 */
  function gpAddStop(l) {
    const c = gpSampleAt(l)
      || (GP.stops[0] ? { h: GP.stops[0].h, s: GP.stops[0].s, v: GP.stops[0].v, a: 1 } : { h: 0, s: 0, v: 0, a: 1 });
    const st = { h: c.h, s: c.s, v: c.v, a: c.a, l: gpClamp(l, 0, 100) };
    GP.stops.push(st);
    GP.active = GP.stops.length - 1;
    /* 取样色与某个已有色标完全一致（纯色渐变加节点）时直接沿用它的潘通色，
       否则吸附会把同色节点变成另一个近似色，渐变上出现一道接缝 */
    const rawRgb = gpHsv2Rgb(st.h, st.s, st.v);
    const rawHex = gpHexOf(rawRgb.r, rawRgb.g, rawRgb.b);
    const same = GP.stops.find((s, i) => i !== GP.stops.length - 1 && gpStopHex(s) === rawHex);
    if (same) {
      st.px = gpStopHex(same); st.pc = same.pc || ''; st.pname = same.pname || '';
      st.plib = same.plib || ''; st.pde = same.pde || 0; st.praw = rawHex;
    } else {
      gpSnap(st);
    }
    gpPaintSquare();
    gpRender();
    return st;
  }
  /* 「+」添加节点：插在最大的空隙中间，位置均匀不重叠 */
  $('#gpAddNode')?.addEventListener('click', () => {
    if (GP.mode === 'solid') { hud('纯色模式不支持添加节点'); return; }
    const sorted = GP.stops.slice().sort((a, b) => a.l - b.l);
    let bestL = 50, bestGap = -1;
    for (let i = 0; i < sorted.length - 1; i++) {
      const gap = sorted[i + 1].l - sorted[i].l;
      if (gap > bestGap) { bestGap = gap; bestL = (sorted[i].l + sorted[i + 1].l) / 2; }
    }
    if (bestGap < 1) { hud('节点已满'); return; }
    gpAddStop(Math.round(bestL));
    if (Z.active && Z.active.grad) gradShow(Z.active);
    hud('已添加色系节点');
  });

  /* 渐变条：只拖动已有色标，点击空白处不新增节点（新增只能用「+」） */
  (function bindGpBar() {    const bar = $('#gpBar');
    if (!bar) return;
    let dragIdx = -1;
    let dragOff = 0;                // 按下点与节点实际位置的差值：按住边缘拖也不会先跳
    const posToL = (e) => {
      const r = bar.getBoundingClientRect();
      const v = gpClamp(((e.clientX - r.left) / r.width) * 100, 0, 100);
      /* 面板渐变条按中心占比显示，指针位置要逆映射回原始 l 才跟手 */
      return gradUnmapL(v, GP.center);
    };
    bar.addEventListener('pointerdown', (e) => {
      const h = e.target.closest('[data-gp-handle]');
      if (!h) { e.preventDefault(); return; }   // 空白处不加节点，避免误触
      dragIdx = Number(h.dataset.gpHandle);
      GP.active = dragIdx;
      dragOff = (GP.stops[dragIdx] ? (GP.stops[dragIdx].l || 0) : 0) - posToL(e);
      try { bar.setPointerCapture(e.pointerId); } catch (err) { /* noop */ }
      gpRender();
      e.preventDefault();
    });
    bar.addEventListener('pointermove', (e) => {
      if (dragIdx < 0) return;
      const st = GP.stops[dragIdx];
      if (!st) return;
      st.l = gpClamp(posToL(e) + dragOff, 0, 100);
      gpRender();
    });
    const up = () => { dragIdx = -1; };
    bar.addEventListener('pointerup', up);
    bar.addEventListener('pointercancel', up);
    window.addEventListener('pointerup', up);
  })();

  /* 模式 / 渐变类型 / 工具 */
  document.querySelectorAll('#gpMode button').forEach((b) => {
    b.addEventListener('click', () => { GP.mode = b.dataset.gpmode; gpRender(); });
  });
  document.querySelectorAll('#gpType button').forEach((b) => {
    b.addEventListener('click', () => gpSwitchType(b.dataset.gptype));
  });
  /* 渐变页顶部重置键：线性 / 径向分开，只重置当前类型 */
  $('#pmResetBtnG')?.addEventListener('click', () => cwResetGradType(GP.type));
  syncGradResetBtn();

  /* 数值输入 */
  $('#gpAngle')?.addEventListener('input', (e) => {
    GP.angle = gpClamp(parseFloat(e.target.value) || 0, 0, 360);
    if (gradToolActive && Z.active && Z.active.grad && GP.type !== 'radial') {
      gradRotateHandles(Z.active, GP.angle);   // 绕当前中心点转，不回正中间
    }
    gpRender();
  });
  $('#gpStop')?.addEventListener('input', (e) => {
    const st = GP.stops[GP.active];
    if (!st) return;
    st.l = gpClamp(parseFloat(e.target.value) || 0, 0, 100);
    gpRender();
  });
  $('#gpDel')?.addEventListener('click', () => {
    if (GP.stops.length <= 2) { hud('渐变至少保留 2 个色标'); return; }
    GP.stops.splice(GP.active, 1);
    GP.active = Math.max(0, GP.active - 1);
    gpPaintSquare(); gpRender();
  });
  /* HEX / RGBA 输入：提取页控制提取色，渐变页控制当前色标 */
  $('#gpHex')?.addEventListener('change', (e) => {
    let v = String(e.target.value || '').trim();
    if (!v.startsWith('#')) v = '#' + v;
    if (!/^#[0-9a-fA-F]{6}$/.test(v)) {
      if (cwTabCur === 'extract') e.target.value = pmSource || '#0F4C81';
      else gpRender();
      return;
    }
    v = v.toUpperCase();
    if (cwTabCur === 'extract') { applyExtractHex(v, e.target); return; }
    const c = gpHexToStops(v);
    const st = GP.stops[GP.active];
    if (!st) return;
    st.h = c.h; st.s = c.s; st.v = c.v;
    gpSnap(st);
    gpPaintSquare(); gpRender();
  });
  ['R', 'G', 'B'].forEach((ch) => {
    const el = document.getElementById('gp' + ch);
    if (!el) return;
    el.addEventListener('input', (e) => {
      const nv = gpClamp(parseInt(e.target.value, 10) || 0, 0, 255);
      if (cwTabCur === 'extract') { applyExtractRgb(ch, e.target.value); return; }
      const st = GP.stops[GP.active];
      if (!st) return;
      const cur = gpHsv2Rgb(st.h, st.s, st.v);
      const nr = ch === 'R' ? nv : Math.round(cur.r);
      const ng = ch === 'G' ? nv : Math.round(cur.g);
      const nb = ch === 'B' ? nv : Math.round(cur.b);
      const hsv2 = gpRgb2Hsv(nr, ng, nb);
      st.h = hsv2.h; st.s = hsv2.s; st.v = hsv2.v;
      gpSnap(st);
      gpPaintSquare(); gpRender();
    });
  });
  window.addEventListener('resize', () => {
    if (cwModal && !cwModal.classList.contains('hide') && cwTabCur === 'grad') gpLayout();
  });

  /* 底部：取消（回滚本次会话全部操作后退出）/ 完成（保留全部操作后退出） */
  $('#cwCancelBtn')?.addEventListener('click', () => {
    cwRollbackSession();
    hud('已取消自定义色系操作');
    cwClose();
  });
  $('#cwDoneBtn')?.addEventListener('click', () => {
    cwSession = null;
    hud('自定义色系操作已保存');
    cwClose();
  });

  /* 选用：按当前工具写入各自独立的已选列表。
     pi 保存潘通色号/名称/色库，供色卡显示与下载共用；渐变选用不改写提取侧 currentPick。 */
  function cwPushColor(value, label, codes, pi, tab) {
    const target = tab === 'grad' ? pickedColorsG : pickedColors;
    /* 同一色系只保留一条：重复选用不再重复入列 */
    const hx = String(value || '').toUpperCase();
    if (target.some((c) => String(c.x || '').toUpperCase() === hx)) {
      hud('该色系已在列表中');
      return false;
    }
    const idx = target.filter((c) => c.custom).length + 1;
    const code = (tab === 'grad' ? 'CG' : 'CW') + String(idx).padStart(2, '0');
    target.push({ c: code, n: label, x: value, custom: true, codes: codes || null, pi: pi || null });
    if (tab !== 'grad' && /^#/.test(value)) {
      currentPick = value;
      pmActivePick = target.length - 1;    // 新选用的色系自动成为当前高亮行
    }
    renderPickedGrid();
    renderSwatchSelected();
    syncCWFoot();
    hud('已选用 ' + label);
    return true;
  }
  function useCurrentColor() {
    if (cwTabCur === 'grad') {
      /* 与提取色系一致：两端色系各入列（渐变由两个色系组成），并应用到当前选区；
         两端按位置排序，保证「上下两排」的顺序稳定。 */
      const ends = gpEndStops();
      if (!ends.length) { hud('请先取一个颜色'); return; }
      ends.forEach((st) => {
        const hex = gpStopHex(st);
        if (!/^#/.test(hex)) return;
        const pi = st && st.pc
          ? { code: st.pc, name: st.pname || '', lib: st.plib || '' }
          : null;
        cwPushColor(hex, '渐变色系', pi ? [pi.code] : null, pi, 'grad');
      });
      applyPickToActiveRegion(gpStopHex(ends[0]));
      return;
    }
    const hex = (pmSource || currentPick || '');
    if (!/^#/.test(hex)) { hud('请先在画布或色系库取一个颜色'); return; }
    cwPushColor(hex, '提取色系', null, null, 'extract');
    applyPickToActiveRegion(hex);
  }
  ['#cwUseBtn', '#cwUseBtnG'].forEach((sel) => $(sel)?.addEventListener('click', useCurrentColor));
  /* 渐变页两端色标（按位置排序），单色标时只取一个 */
  function gpEndStops() {
    const sorted = GP.stops.slice().sort((a, b) => (a.l || 0) - (b.l || 0));
    if (!sorted.length) return [];
    const uniq = sorted.filter((s, i) => i === 0 || gpStopHex(s) !== gpStopHex(sorted[i - 1]));
    return uniq.length === 1 ? [uniq[0]] : [uniq[0], uniq[uniq.length - 1]];
  }
  /* 提取页「下载」：只下载当前点中的那一款已提取色系（未点选时按钮置灰不可用） */
  $('#cwDownloadBtn')?.addEventListener('click', () => {
    const c = pickedColors[pmActivePick];
    if (!c) { hud('先点选一个已提取色系'); syncCwDownloadState(); return; }
    const info = pmPantoneOf(c);
    downloadPantoneCard({
      c: info.code || 'CUSTOM',
      lib: info.lib || '',
      x: info.hex,
      n: info.name || '提取色',
    });
    hud('已下载 PANTONE ' + (info.code || 'CUSTOM') + ' 色卡 PNG');
  });
  /* 渐变页「下载」：只下载「已选用色系」里点中的那一款（未点选时按钮置灰不可用） */
  $('#cwDownloadBtnG') && ($('#cwDownloadBtnG').onclick = () => {
    const it = gpListItems[gpPickedSel];
    if (!it) { hud('先点选一个已选用色系'); syncCwDownloadState(); return; }
    downloadPantoneCard({ c: it.code || 'CUSTOM', lib: it.lib || '', x: it.hex, n: it.name || '渐变色系' });
    hud('已下载 PANTONE ' + (it.code || 'CUSTOM') + ' 色卡 PNG');
  });

  /* 主色窗口：只在「色系替换页 + 自定义色系弹窗打开」时显示 */
  function syncPickDock() {
    const dock = $('#pickPalDock');
    if (!dock) return;
    const show = cwIsOpen && typeof ACTIVE_PAGE !== 'undefined' && ACTIVE_PAGE === 'recolor';
    dock.classList.toggle('hide', !show);
    if (show) rebuildPalette();
  }
  syncPickDock();
  const _origSwitchPagePt = (typeof switchPage === 'function') ? switchPage : null;
  if (_origSwitchPagePt) {
    window.switchPage = async function (...args) {
      const r = _origSwitchPagePt.apply(this, args);
      if (r && typeof r.then === 'function') await r;
      if (ACTIVE_PAGE !== 'recolor') { setPmEye(false); setGradToolActive(false); }
      syncPickDock();
      return r;
    };
  }
  function renderPalette(colors) {
    pickPalette = colors || [];
    const box = $('#pickPalette');
    if (!box) return;
    const cnt = $('#pickPalCount'); if (cnt) cnt.textContent = pickPalette.length ? '(' + pickPalette.length + ')' : '';
    if (!pickPalette.length) {
      box.innerHTML = '<div class="pantone-empty">载入鞋图后自动生成色板</div>';
      return;
    }
    box.innerHTML = '';
    pickPalette.forEach((hex) => {
      const el = document.createElement('div');
      el.className = 'pick-pal' + (currentPick === hex ? ' on' : '');
      el.title = hex;
      el.dataset.hex = hex;
      el.innerHTML = '<span class="chip" style="background:' + hex + '"></span><span class="hex">' + hex + '</span>';
      box.appendChild(el);
    });
  }
  /* 提取色系页：选中选区后，选色即刻写入该选区（纯色），无需再点「选用该色系」。
     渐变页由色框端点色驱动 r.grad，这里不介入。
     force=true 供右栏「已选用色系」待填充列表调用：即使自定义色系窗口停在渐变标签，
     点色系「添加」也按纯色填进选区（与面料页待填充一致）。 */
  function applyPickToActiveRegion(hex, label, force) {
    if (typeof ACTIVE_PAGE === 'undefined' || ACTIVE_PAGE !== 'recolor') return;
    if (!force && cwTabCur !== 'extract') return;
    if (!Z.finalized || !Z.active || !Z.active.bbox) return;
    if (!/^#[0-9a-fA-F]{6}$/i.test(String(hex || ''))) return;
    const r = Z.active;
    uPush();
    r.mat = null;              // 色系页只改色：清掉可能残留的面料，保证两页数据互斥
    r.grad = {
      mode: 'solid', type: 'linear', angle: 90,
      stops: [{ l: 0, px: String(hex).toUpperCase(), pc: label || '', a: 1 }],
      handles: null,
    };
    renderRegionLayer(r);
    redraw();
    syncGenButtons();
    const nm = r.nameC || r.nameE || '选区';
    hud('已把 ' + String(hex).toUpperCase() + ' 应用到「' + nm + '」');
    if (gradToolActive) { setGradToolActive(false); }
  }
  $('#pickPalette')?.addEventListener('click', (e) => {
    const el = e.target.closest('.pick-pal');
    if (!el) return;
    setPick(el.dataset.hex);
    applyPickToActiveRegion(el.dataset.hex);
  });
  function setPick(hex) {
    if (!hex) return;
    currentPick = hex;
    document.querySelectorAll('.pick-pal').forEach((x) => x.classList.toggle('on', x.dataset.hex === hex));
    const chip = $('#pickLiveChip'); if (chip) chip.style.background = hex;
    const info = $('#pickLiveInfo'); if (info) info.innerHTML = '<b>' + hex + '</b> · 已选色';
    refreshPickMatch(hex);
    gpApplyHex(hex);   // 渐变色系同步选用该色（自动吸附成潘通色）
    refreshPickedBadge();
  }

  /* ============ 已选色系：画布预览区色标 + 拖拽到选区填色 ============
     选完色后在画布左上显示可拖拽色标；按住色标（或右栏第2步色块 / 待上色列表的色块）
     拖到画布选区，松开即把该色填进命中选区。ghost 跟随鼠标，悬停选区高亮描边。 */
  function refreshPickedBadge() {
    const badge = $('#pickedColorBadge');
    if (!badge) return;
    const show = !!(currentPick && /^#/.test(currentPick)) &&
      typeof ACTIVE_PAGE !== 'undefined' && ACTIVE_PAGE === 'recolor';
    badge.classList.toggle('hide', !show);
    if (!show) return;
    const chip = $('#pcbChip'); if (chip) chip.style.background = currentPick;
    const txt = $('#pcbTxt');
    if (txt) {
      const label = currentSwatch && currentSwatch.c
        ? ('PANTONE ' + currentSwatch.c) : String(currentPick).toUpperCase();
      txt.textContent = label + ' · 拖到选区填色';
      txt.title = label + ' ' + currentPick;
    }
  }
  // 切页时同步色标显隐
  const _origSwitchPageBadge = (typeof switchPage === 'function') ? switchPage : null;
  if (_origSwitchPageBadge) {
    const _prev = window.switchPage;
    window.switchPage = async function (...args) {
      const r = _prev ? _prev.apply(this, args) : _origSwitchPageBadge.apply(this, args);
      if (r && typeof r.then === 'function') await r;
      refreshPickedBadge();
      return r;
    };
  }

  (function initColorDragFill() {
    const ghost = $('#colorDragGhost'), gchip = $('#cdgChip');
    if (!ghost) return;
    const THRESH = 5;  // 超过 5px 才算拖拽，否则保留原点击行为
    let pending = null; // { hex, label, badgeEl, pointerId, x0, y0, active }
    let drag = null;    // 已进入拖拽态

    function showGhost(hex, x, y) {
      if (gchip) gchip.style.background = hex;
      ghost.style.left = x + 'px'; ghost.style.top = y + 'px';
      ghost.classList.remove('hide');
    }
    function hideGhost() {
      ghost.classList.add('hide');
      if (cv) cv.classList.remove('canvas-fill-target');
    }
    function overCanvas(x, y) {
      if (!cv || !cv.classList.contains('on')) return false;
      const r = cv.getBoundingClientRect();
      return x >= r.left && x <= r.right && y >= r.top && y <= r.bottom;
    }
    function regionAt(clientX, clientY) {
      if (!Z.finalized) return null;
      const p = toImg({ clientX, clientY });
      return pickRegion(p.x, p.y);
    }

    function onMove(e) {
      if (!pending || e.pointerId !== pending.pointerId) return;
      if (!pending.active) {
        if (Math.hypot(e.clientX - pending.x0, e.clientY - pending.y0) < THRESH) return;
        pending.active = true;
        drag = pending;
        if (pending.badgeEl) pending.badgeEl.classList.add('dragging');
      }
      e.preventDefault();
      showGhost(drag.hex, e.clientX, e.clientY);
      if (overCanvas(e.clientX, e.clientY) && regionAt(e.clientX, e.clientY)) cv.classList.add('canvas-fill-target');
      else cv.classList.remove('canvas-fill-target');
    }
    function cleanup() {
      hideGhost();
      if (pending && pending.badgeEl) pending.badgeEl.classList.remove('dragging');
      pending = null; drag = null;
      try { window.removeEventListener('pointermove', onMove, true); window.removeEventListener('pointerup', onUp, true); window.removeEventListener('pointercancel', onCancel, true); } catch (_) {}
    }
    function onUp(e) {
      if (!pending || e.pointerId !== pending.pointerId) return;
      const d = drag, wasActive = pending && pending.active;
      cleanup();
      if (!wasActive || !d) return;   // 纯点击：不处理，交给原有 click
      if (!overCanvas(e.clientX, e.clientY)) return;
      if (!Z.finalized) { hud('先点「完成」进入填充步骤，再拖色系到选区填色'); return; }
      const r = regionAt(e.clientX, e.clientY);
      if (!r) { hud('这里没有选区，拖到虚线选区上填色'); return; }
      setActiveRegion(r);
      applyPickToActiveRegion(d.hex, d.label || '', true);
      hud('已把「' + (d.label || d.hex) + '」填入「' + (r.nameC || '选区') + '」');
    }
    function onCancel(e) { if (pending && e.pointerId === pending.pointerId) cleanup(); }

    function startDrag(e, hex, label, badgeEl) {
      if (!hex || !/^#[0-9a-fA-F]{6}$/.test(hex)) return;
      if (typeof ACTIVE_PAGE !== 'undefined' && ACTIVE_PAGE !== 'recolor') return;
      if (e.button !== undefined && e.button !== 0) return;
      pending = { hex: String(hex).toUpperCase(), label: label || '', badgeEl,
        pointerId: e.pointerId, x0: e.clientX, y0: e.clientY, active: false };
      window.addEventListener('pointermove', onMove, true);
      window.addEventListener('pointerup', onUp, true);
      window.addEventListener('pointercancel', onCancel, true);
    }

    // 1) 画布浮动色标
    $('#pickedColorBadge')?.addEventListener('pointerdown', (e) => {
      startDrag(e, currentPick, currentSwatch && currentSwatch.c ? ('PANTONE ' + currentSwatch.c) : '', $('#pickedColorBadge'));
    });
    // 2) 右栏第2步已选色块（已选色时拖动；未选色时保留打开弹层）
    $('#dsdColorBlock')?.addEventListener('pointerdown', (e) => {
      if (currentPick && /^#/.test(currentPick)) {
        startDrag(e, currentPick, currentSwatch && currentSwatch.c ? ('PANTONE ' + currentSwatch.c) : '');
      }
    });
    // 3) 待上色列表里的色块（按住色块可拖，按钮「添加/×」保留原点击）
    $('#ptPendingBar')?.addEventListener('pointerdown', (e) => {
      const chipEl = e.target.closest('.pt-pending-chip');
      if (!chipEl) return;
      const row = chipEl.closest('[data-pt-pending-i]');
      const idx = row ? Number(row.dataset.ptPendingI) : -1;
      const c = idx >= 0 ? ptPending[idx] : null;
      if (c) startDrag(e, c.x, c.c ? ('PANTONE ' + c.c) : (c.n || ''), chipEl);
    });
  })();

  /* 取色源切换 */
  document.querySelectorAll('#pickSrcTabs button').forEach((b) => {
    b.addEventListener('click', () => {
      document.querySelectorAll('#pickSrcTabs button').forEach((x) => x.classList.remove('on'));
      b.classList.add('on');
      pickSrc = b.dataset.src;
      setPmEye(false);   // 切换取色源时关掉吸管，并按新源刷新提示
      rebuildPalette();
    });
  });

  /* 只从上传鞋图 S.img 取像素：离屏缓存，绕开画布上的结构分割虚线 / 填充叠层 */
  let _pickImgCanvas = null, _pickImgRef = null;
  function shoeSourceCanvas() {
    if (!S.img || !S.img.width) return null;
    if (_pickImgCanvas && _pickImgRef === S.img) return _pickImgCanvas;
    const c = document.createElement('canvas');
    c.width = S.img.naturalWidth || S.img.width;
    c.height = S.img.naturalHeight || S.img.height;
    const cctx = c.getContext('2d', { willReadFrequently: true });
    cctx.drawImage(S.img, 0, 0, c.width, c.height);
    _pickImgCanvas = c; _pickImgRef = S.img;
    return c;
  }
  function sourceImageData() {
    const c = shoeSourceCanvas();
    if (!c) return null;
    try { return c.getContext('2d').getImageData(0, 0, c.width, c.height); } catch (_) { return null; }
  }
  function shoePixelAt(x, y) {
    const c = shoeSourceCanvas();
    if (!c || !cv.width || !cv.height) return null;
    const sx = Math.round(x / cv.width * c.width);
    const sy = Math.round(y / cv.height * c.height);
    if (sx < 0 || sy < 0 || sx >= c.width || sy >= c.height) return null;
    try { return c.getContext('2d').getImageData(sx, sy, 1, 1).data; } catch (_) { return null; }
  }
  function rebuildPalette() {
    const d = sourceImageData();
    if (!d) { renderPalette([]); return; }
    renderPalette(extractPalette(d, 10));
  }

  /* 画布吸管：只有点了提取色系页的吸管按钮，才允许在画布鞋图上取色 */
  function bindCanvasPick() {
    const target = $('#cv');
    if (!target) return;
    let raf = 0;
    function sample(e, commit) {
      if (typeof ACTIVE_PAGE === 'undefined' || ACTIVE_PAGE !== 'recolor') return;
      if (!pmEyeActive) return;                 // 未开启吸管：不取色、不悬停预览
      if (pickSrc !== 'canvas') { setPmEye(false); return; }
      if (!S.img) return;
      const rect = target.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const x = Math.round((e.clientX - rect.left) / rect.width * cv.width);
      const y = Math.round((e.clientY - rect.top) / rect.height * cv.height);
      if (x < 0 || y < 0 || x >= cv.width || y >= cv.height) return;
      const px = shoePixelAt(x, y);             // 取上传鞋图像素，不含结构虚线
      if (!px) return;
      const hex = rgbToHex(px[0], px[1], px[2]);
      const chip = $('#pickLiveChip'); if (chip) chip.style.background = hex;
      const info = $('#pickLiveInfo'); if (info) info.innerHTML = '<b>' + hex + '</b>' + (commit ? ' · 已取样' : ' · 吸管中（点击取样）');
      if (commit) {
        setPick(hex);
        applyPickToActiveRegion(hex);           // 选中选区时吸管取色直接应用
        setPmEye(false);                        // 取一次后自动收起吸管
      }
    }
    target.addEventListener('mousemove', (e) => {
      if (raf) return;
      raf = requestAnimationFrame(() => { raf = 0; sample(e, false); });
    });
    target.addEventListener('click', (e) => {
      if (!pmEyeActive) return;
      e.preventDefault(); e.stopPropagation();
      sample(e, true);
    });
  }
  bindCanvasPick();

  /* ---------- 参考图色系：浮窗 + 从参考图取色 ---------- */
  /* 参考图像素：离屏缓存，只读一次；取色坐标按「图片原始像素」算 */
  let _refPickCanvas = null, _refPickRef = null;
  function refSourceCanvas() {
    const img = (typeof S !== 'undefined') ? S.refImg : null;
    const nw = img && (img.naturalWidth || img.width);
    const nh = img && (img.naturalHeight || img.height);
    if (!img || !nw || !nh) return null;
    if (_refPickCanvas && _refPickRef === img) return _refPickCanvas;
    const c = document.createElement('canvas');
    c.width = nw; c.height = nh;
    try { c.getContext('2d', { willReadFrequently: true }).drawImage(img, 0, 0, nw, nh); } catch (_) { return null; }
    _refPickCanvas = c; _refPickRef = img;
    return c;
  }
  const refFloat = $('#refFloat');
  const rfBody = $('#rfBody');
  const rfImg = $('#rfImg');
  let refOpen = false;
  let refRect = null;              // 浮窗位置/尺寸（相对 .wrap），关掉再开沿用上次
  let refZoom = { s: 1, x: 0, y: 0 };   // 滚轮缩放：s 缩放倍数，x/y 相对居中的平移
  /* 图片在浮窗里的实际显示区域（object-fit: contain 会留边，缩放/平移后再叠加） */
  function refImgRect() {
    if (!rfBody || !rfImg) return null;
    const br = rfBody.getBoundingClientRect();
    const nw = rfImg.naturalWidth || 1, nh = rfImg.naturalHeight || 1;
    if (!br.width || !br.height) return null;
    const k = Math.min(br.width / nw, br.height / nh);
    const w = nw * k * refZoom.s, h = nh * k * refZoom.s;
    const cx = br.left + br.width / 2 + refZoom.x;
    const cy = br.top + br.height / 2 + refZoom.y;
    return { x: cx - w / 2, y: cy - h / 2, w, h, nw, nh };
  }
  function applyRefZoom() {
    if (!rfImg) return;
    rfImg.style.transform = 'translate(' + refZoom.x.toFixed(1) + 'px,' + refZoom.y.toFixed(1) + 'px) scale(' + refZoom.s.toFixed(3) + ')';
  }
  /* 缩放后限制平移量：至少留 40px 图像在窗口里，不会把参考图甩丢 */
  function clampRefZoom() {
    if (!rfBody || !rfImg) return;
    const br = rfBody.getBoundingClientRect();
    const nw = rfImg.naturalWidth || 1, nh = rfImg.naturalHeight || 1;
    if (!br.width || !br.height) return;
    const k = Math.min(br.width / nw, br.height / nh);
    const mx = Math.max(0, nw * k * refZoom.s / 2 - 40);
    const my = Math.max(0, nh * k * refZoom.s / 2 - 40);
    refZoom.x = Math.max(-mx, Math.min(mx, refZoom.x));
    refZoom.y = Math.max(-my, Math.min(my, refZoom.y));
  }
  function resetRefZoom() {
    refZoom = { s: 1, x: 0, y: 0 };
    applyRefZoom();
  }
  function refFloatHost() { return refFloat ? refFloat.parentElement : null; }
  function clampRefRect(rect) {
    const host = refFloatHost();
    if (!host) return rect;
    const HW = host.clientWidth, HH = host.clientHeight;
    const w = Math.max(170, Math.min(rect.w, Math.max(170, HW - 8)));
    const h = Math.max(150, Math.min(rect.h, Math.max(150, HH - 8)));
    const l = Math.max(-w + 60, Math.min(rect.l, HW - 60));
    const t = Math.max(0, Math.min(rect.t, HH - 34));
    return { l, t, w, h };
  }
  function applyRefRect(rect) {
    if (!refFloat) return;
    const r2 = clampRefRect(rect);
    refRect = r2;
    refFloat.style.left = r2.l + 'px';
    refFloat.style.top = r2.t + 'px';
    refFloat.style.width = r2.w + 'px';
    refFloat.style.height = r2.h + 'px';
  }
  function defaultRefRect() {
    const host = refFloatHost();
    const HW = host ? host.clientWidth : 900, HH = host ? host.clientHeight : 700;
    const w = Math.max(260, Math.min(380, Math.round(HW * 0.34)));
    const h = Math.max(220, Math.min(360, Math.round(HH * 0.5)));
    return { l: Math.round((HW - w) / 2), t: Math.round((HH - h) / 2) - 20, w, h };
  }
  function syncRefFloatImage() {
    if (!rfImg) return;
    const img = (typeof S !== 'undefined') ? S.refImg : null;
    const src = (img && (img.currentSrc || img.src)) || '';
    if (src && rfImg.getAttribute('src') !== src) rfImg.setAttribute('src', src);
  }
  function openRefFloat() {
    if (!refFloat) return;
    const c = refSourceCanvas();
    if (!c) { hud('请先在多图模式上传参考图'); return; }
    syncRefFloatImage();
    resetRefZoom();
    applyRefRect(refRect || defaultRefRect());
    refFloat.classList.remove('hide');
    refOpen = true;
    $('#pmRefBtn')?.classList.add('on');
    refFloat.classList.toggle('picking', pmEyeActive);
    refFloat.classList.add('on');            // 打开即视为当前操作对象
  }
  function closeRefFloat() {
    if (!refFloat || refFloat.classList.contains('hide')) return;
    refFloat.classList.add('hide');
    refOpen = false;
    $('#pmRefBtn')?.classList.remove('on');
  }
  /* 按钮状态：只有「多图模式 + 已上传参考图」才高亮可用 */
  function syncRefBtn() {
    const btn = $('#pmRefBtn');
    if (!btn) return;
    const multi = !!(typeof S !== 'undefined' && S.shoeMode === 'multi');
    const has = !!refSourceCanvas();
    const ok = multi && has;
    btn.disabled = !ok;
    btn.classList.toggle('ready', ok);
    btn.title = ok
      ? '打开参考图窗口：用吸管从参考图上取色'
      : (multi ? '请先在多图模式上传参考图' : '切换到多图模式并上传参考图后可用');
    if (!ok) closeRefFloat();
  }
  $('#pmRefBtn')?.addEventListener('click', () => {
    if (refOpen) { closeRefFloat(); return; }
    openRefFloat();
  });
  $('#rfClose')?.addEventListener('click', () => closeRefFloat());

  /* 拖动浮窗：按住标题栏移动 */
  (function bindRefDrag() {
    const head = $('#rfHead');
    if (!head || !refFloat) return;
    head.addEventListener('pointerdown', (e) => {
      if (e.target.closest('.rf-close')) return;
      e.preventDefault(); e.stopPropagation();
      const sx = e.clientX, sy = e.clientY;
      const r0 = refRect || defaultRefRect();
      try { head.setPointerCapture(e.pointerId); } catch (_) {}
      const move = (ev) => {
        applyRefRect({ l: r0.l + (ev.clientX - sx), t: r0.t + (ev.clientY - sy), w: r0.w, h: r0.h });
      };
      const up = () => {
        head.removeEventListener('pointermove', move);
        head.removeEventListener('pointerup', up);
        head.removeEventListener('pointercancel', up);
      };
      head.addEventListener('pointermove', move);
      head.addEventListener('pointerup', up);
      head.addEventListener('pointercancel', up);
    });
  })();

  /* 四角缩放：对角固定，最小 170×150 */
  (function bindRefResize() {
    if (!refFloat) return;
    refFloat.querySelectorAll('.rf-grip').forEach((grip) => {
      grip.addEventListener('pointerdown', (e) => {
        e.preventDefault(); e.stopPropagation();
        const corner = grip.dataset.rfCorner;
        const sx = e.clientX, sy = e.clientY;
        const r0 = refRect || defaultRefRect();
        try { grip.setPointerCapture(e.pointerId); } catch (_) {}
        const move = (ev) => {
          const dx = ev.clientX - sx, dy = ev.clientY - sy;
          let l = r0.l, t = r0.t, w = r0.w, h = r0.h;
          if (corner.includes('e')) w = r0.w + dx;
          if (corner.includes('s')) h = r0.h + dy;
          if (corner.includes('w')) { w = r0.w - dx; l = r0.l + dx; }
          if (corner.includes('n')) { h = r0.h - dy; t = r0.t + dy; }
          if (w < 170) { if (corner.includes('w')) l = r0.l + (r0.w - 170); w = 170; }
          if (h < 150) { if (corner.includes('n')) t = r0.t + (r0.h - 150); h = 150; }
          applyRefRect({ l, t, w, h });
        };
        const up = () => {
          grip.removeEventListener('pointermove', move);
          grip.removeEventListener('pointerup', up);
          grip.removeEventListener('pointercancel', up);
        };
        grip.addEventListener('pointermove', move);
        grip.addEventListener('pointerup', up);
        grip.addEventListener('pointercancel', up);
      });
    });
  })();

  /* 点击浮窗（含边框）→ 高亮加重 + 闪一下；点到浮窗外面才取消高亮 */
  (function bindRefActive() {
    if (!refFloat) return;
    document.addEventListener('pointerdown', (e) => {
      const inside = refFloat.contains(e.target);
      refFloat.classList.toggle('on', inside);
      if (!inside) return;
      refFloat.classList.remove('tap');
      void refFloat.offsetWidth;          // 重排一次，让连续点击也能重新播放闪烁
      refFloat.classList.add('tap');
      setTimeout(() => refFloat.classList.remove('tap'), 320);
    }, true);
  })();

  /* 滚轮缩放参考图（以指针所在位置为中心），拖拽平移，双击回到适应大小 */
  (function bindRefZoom() {
    if (!rfBody || !rfImg) return;
    rfBody.addEventListener('wheel', (e) => {
      if (!refFloat || refFloat.classList.contains('hide')) return;
      /* 滚轮只作用于参考图浮窗：阻止冒泡到 #stage 的 wheel（它会缩放画布/选区） */
      e.preventDefault();
      e.stopPropagation();
      const br = rfBody.getBoundingClientRect();
      if (!br.width || !br.height) return;
      const px = e.clientX - (br.left + br.width / 2);
      const py = e.clientY - (br.top + br.height / 2);
      const old = refZoom.s;
      const next = Math.max(1, Math.min(8, old * (e.deltaY < 0 ? 1.16 : 1 / 1.16)));
      if (Math.abs(next - old) < 0.001) return;
      const ratio = next / old;
      /* 指针下的那个像素点保持不动，缩放才跟手 */
      refZoom.x = px - (px - refZoom.x) * ratio;
      refZoom.y = py - (py - refZoom.y) * ratio;
      refZoom.s = next;
      if (next <= 1.001) { refZoom.s = 1; refZoom.x = 0; refZoom.y = 0; }
      clampRefZoom();
      applyRefZoom();
    }, { passive: false });

    let pan = null;
    rfBody.addEventListener('pointerdown', (e) => {
      if (pmEyeActive || e.button !== 0) return;   // 吸管取色时不拖动
      e.stopPropagation();                        // 浮窗内的操作不外溢到画布选区
      pan = { x: e.clientX, y: e.clientY, ox: refZoom.x, oy: refZoom.y };
      refFloat.classList.add('panning');
      try { rfBody.setPointerCapture(e.pointerId); } catch (_) { /* noop */ }
    });
    rfBody.addEventListener('pointermove', (e) => {
      if (!pan) return;
      refZoom.x = pan.ox + (e.clientX - pan.x);
      refZoom.y = pan.oy + (e.clientY - pan.y);
      clampRefZoom();
      applyRefZoom();
    });
    const endPan = () => {
      if (!pan) return;
      pan = null;
      refFloat.classList.remove('panning');
    };
    rfBody.addEventListener('pointerup', endPan);
    rfBody.addEventListener('pointercancel', endPan);
    rfBody.addEventListener('dblclick', () => { if (!pmEyeActive) resetRefZoom(); });
  })();

  /* 浮窗里取色：吸管开启时点击/悬停即从参考图取样，行为和画布吸管一致 */
  (function bindRefPick() {
    if (!rfBody) return;
    let raf = 0;
    function sample(e, commit) {
      if (!pmEyeActive) return;
      const R = refImgRect();
      const c = refSourceCanvas();
      if (!R || !c) return;
      const nx = Math.round((e.clientX - R.x) / R.w * R.nw);
      const ny = Math.round((e.clientY - R.y) / R.h * R.nh);
      if (nx < 0 || ny < 0 || nx >= R.nw || ny >= R.nh) return;
      let px;
      try { px = c.getContext('2d').getImageData(nx, ny, 1, 1).data; } catch (_) {
        if (commit) hud('参考图跨域，无法取色，请重新上传本地图片');
        return;
      }
      if (!px) return;
      const hex = rgbToHex(px[0], px[1], px[2]);
      const chip = $('#pickLiveChip'); if (chip) chip.style.background = hex;
      const info = $('#pickLiveInfo');
      if (info) info.innerHTML = '<b>' + hex + '</b>' + (commit ? ' · 已取样（参考图）' : ' · 参考图取色中（点击取样）');
      if (commit) {
        setPick(hex);
        applyPickToActiveRegion(hex);
        setPmEye(false);
      }
    }
    rfBody.addEventListener('mousemove', (e) => {
      if (!pmEyeActive || raf) return;
      raf = requestAnimationFrame(() => { raf = 0; sample(e, false); });
    });
    rfBody.addEventListener('click', (e) => {
      if (!pmEyeActive) return;
      e.preventDefault(); e.stopPropagation();
      sample(e, true);
    });
  })();

  /* 参考图 / 多图模式变化时刷新按钮状态（参考图由侧栏上传，跨闭包，这里低频轮询） */
  syncRefBtn();
  let _refWatchImg = null, _refWatchMode = null;
  setInterval(() => {
    const img = (typeof S !== 'undefined') ? S.refImg : null;
    const mode = (typeof S !== 'undefined') ? S.shoeMode : null;
    if (img !== _refWatchImg || mode !== _refWatchMode) {
      _refWatchImg = img; _refWatchMode = mode;
      syncRefBtn();
      if (refOpen) syncRefFloatImage();
    }
  }, 600);
  window.addEventListener('resize', () => {
    if (!refOpen) return;
    applyRefRect(refRect || defaultRefRect());
    clampRefZoom();
    applyRefZoom();
  });

  /* ---------- 第四步「效果图预览」：本地快速合成 + 可移动/缩放的浮窗 ----------
     与 AI「生成图片」区别：这里走 /api/render（不调模型），只把各选区色卡一次性
     铺进原图并保留原图明暗/结构线，秒级出「大致效果」，用来先确认配色对不对。 */
  (function initEffectPreview() {
    const box = $('#fxFloat'), head = $('#fxHead'), body = $('#fxBody'), img = $('#fxImg');
    if (!box || !head || !body || !img) return;
    let rect = null, zoom = { s: 1, x: 0, y: 0 }, generating = false;
    const host = () => box.parentElement;
    const clampRect = (r) => {
      const h = host(); if (!h) return r;
      const HW = h.clientWidth, HH = h.clientHeight;
      const w = Math.max(220, Math.min(r.w, Math.max(220, HW - 8)));
      const ht = Math.max(180, Math.min(r.h, Math.max(180, HH - 8)));
      return {
        l: Math.max(-w + 60, Math.min(r.l, HW - 60)),
        t: Math.max(0, Math.min(r.t, HH - 34)),
        w, h: ht,
      };
    };
    const applyRect = (r) => {
      rect = clampRect(r);
      box.style.left = rect.l + 'px'; box.style.top = rect.t + 'px';
      box.style.width = rect.w + 'px'; box.style.height = rect.h + 'px';
    };
    const defaultRect = () => {
      /* 默认窗口 500×500，居中。画布更小时再按可用空间收缩（clampRect 兜底）。 */
      const h = host(), HW = h ? h.clientWidth : 900, HH = h ? h.clientHeight : 700;
      const w = Math.min(500, Math.max(220, HW - 8));
      const ht = Math.min(500, Math.max(180, HH - 8));
      return { l: Math.round((HW - w) / 2), t: Math.round((HH - ht) / 2), w, h: ht };
    };
    const applyZoom = () => {
      img.style.transform = 'translate(' + zoom.x.toFixed(1) + 'px,' + zoom.y.toFixed(1) + 'px) scale(' + zoom.s.toFixed(3) + ')';
    };
    const clampZoom = () => {
      const br = body.getBoundingClientRect();
      const nw = img.naturalWidth || rect.w, nh = img.naturalHeight || rect.h;
      if (!br.width || !br.height) return;
      const k = Math.min(br.width / nw, br.height / nh);
      const mx = Math.max(0, nw * k * zoom.s / 2 - 40), my = Math.max(0, nh * k * zoom.s / 2 - 40);
      zoom.x = Math.max(-mx, Math.min(mx, zoom.x));
      zoom.y = Math.max(-my, Math.min(my, zoom.y));
    };
    const resetZoom = () => { zoom = { s: 1, x: 0, y: 0 }; applyZoom(); };
    /* 关闭后忘掉手动改过的尺寸，下次打开回到默认 500×500 */
    const close = () => { box.classList.add('hide'); box.classList.remove('on', 'tap'); rect = null; };
    const open = (src) => {
      if (!src) return;
      img.setAttribute('src', src);
      resetZoom();
      applyRect(rect || defaultRect());
      box.classList.remove('hide');
      box.classList.add('on');
      hud('效果图预览已生成 · 可拖动 / 四角缩放 / 滚轮缩放');
    };

    /* 拖动标题栏移动 */
    head.addEventListener('pointerdown', (e) => {
      if (e.target.closest('#fxClose')) return;
      e.preventDefault(); e.stopPropagation();
      const sx = e.clientX, sy = e.clientY, r0 = rect || defaultRect();
      try { head.setPointerCapture(e.pointerId); } catch (_) {}
      const move = (ev) => applyRect({ l: r0.l + ev.clientX - sx, t: r0.t + ev.clientY - sy, w: r0.w, h: r0.h });
      const up = () => {
        head.removeEventListener('pointermove', move);
        head.removeEventListener('pointerup', up);
        head.removeEventListener('pointercancel', up);
      };
      head.addEventListener('pointermove', move);
      head.addEventListener('pointerup', up);
      head.addEventListener('pointercancel', up);
    });

    /* 四角缩放 */
    box.querySelectorAll('.rf-grip').forEach((grip) => {
      grip.addEventListener('pointerdown', (e) => {
        e.preventDefault(); e.stopPropagation();
        const c = grip.dataset.rfCorner, sx = e.clientX, sy = e.clientY, r0 = rect || defaultRect();
        try { grip.setPointerCapture(e.pointerId); } catch (_) {}
        const move = (ev) => {
          const dx = ev.clientX - sx, dy = ev.clientY - sy;
          let l = r0.l, t = r0.t, w = r0.w, ht = r0.h;
          if (c.includes('e')) w = r0.w + dx;
          if (c.includes('s')) ht = r0.h + dy;
          if (c.includes('w')) { w = r0.w - dx; l = r0.l + dx; }
          if (c.includes('n')) { ht = r0.h - dy; t = r0.t + dy; }
          if (w < 220) { if (c.includes('w')) l = r0.l + (r0.w - 220); w = 220; }
          if (ht < 180) { if (c.includes('n')) t = r0.t + (r0.h - 180); ht = 180; }
          applyRect({ l, t, w, h: ht });
        };
        const up = () => {
          grip.removeEventListener('pointermove', move);
          grip.removeEventListener('pointerup', up);
          grip.removeEventListener('pointercancel', up);
        };
        grip.addEventListener('pointermove', move);
        grip.addEventListener('pointerup', up);
        grip.addEventListener('pointercancel', up);
      });
    });

    /* 点浮窗边框/内部 → 高亮加重并闪一下；点外面才取消 */
    document.addEventListener('pointerdown', (e) => {
      if (box.classList.contains('hide')) return;
      const inside = box.contains(e.target);
      box.classList.toggle('on', inside);
      if (!inside) return;
      box.classList.remove('tap');
      void box.offsetWidth;
      box.classList.add('tap');
      setTimeout(() => box.classList.remove('tap'), 320);
    }, true);

    /* 滚轮只缩放预览图，不冒泡到画布 */
    body.addEventListener('wheel', (e) => {
      if (box.classList.contains('hide')) return;
      e.preventDefault(); e.stopPropagation();
      const br = body.getBoundingClientRect();
      if (!br.width || !br.height) return;
      const px = e.clientX - (br.left + br.width / 2), py = e.clientY - (br.top + br.height / 2);
      const old = zoom.s;
      const next = Math.max(0.5, Math.min(8, old * (e.deltaY < 0 ? 1.16 : 1 / 1.16)));
      if (Math.abs(next - old) < 0.001) return;
      const ratio = next / old;
      zoom.x = px - (px - zoom.x) * ratio;
      zoom.y = py - (py - zoom.y) * ratio;
      zoom.s = next;
      clampZoom(); applyZoom();
    }, { passive: false });

    /* 按住图片拖动平移 / 双击复位 */
    let pan = null;
    body.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return;
      e.stopPropagation();
      pan = { x: e.clientX, y: e.clientY, ox: zoom.x, oy: zoom.y };
      box.classList.add('panning');
      try { body.setPointerCapture(e.pointerId); } catch (_) {}
    });
    body.addEventListener('pointermove', (e) => {
      if (!pan) return;
      zoom.x = pan.ox + e.clientX - pan.x;
      zoom.y = pan.oy + e.clientY - pan.y;
      clampZoom(); applyZoom();
    });
    const endPan = () => { pan = null; box.classList.remove('panning'); };
    body.addEventListener('pointerup', endPan);
    body.addEventListener('pointercancel', endPan);
    body.addEventListener('dblclick', () => resetZoom());
    $('#fxClose')?.addEventListener('click', close);
    window.addEventListener('resize', () => {
      if (box.classList.contains('hide')) return;
      applyRect(rect || defaultRect()); clampZoom(); applyZoom();
    });

    /* 预览诊断：直接读 buildColorGroups 留下的构建记录，把「哪块没参与、为什么」说清楚。
       用户最常见的困惑是「鞋面没效果」「鞋头出现方块」——前者可能是残留面料/轮廓丢失
       导致选区被悄悄跳过，后者是选区本身画成了矩形（mask 填满 bbox）。 */
    function previewDiagnosis() {
      const all = (Z.regions || []);
      const named = (r) => r && (r.nameC || r.nameE || '选区');
      const diag = window.__colorGroupDiag || [];
      const applied = diag.filter((x) => !x.why);
      const skipped = diag.filter((x) => x.why);
      const lines = [];

      /* 全量口径：diag 只记录「有 grad/mat 的选区」，根本没填色的选区不会出现在里面。
         这正是「鞋面只变一半」最容易踩的坑 —— 下半是另一块没填色的选区，
         诊断条却说「已应用 2 块」，让人以为整片鞋面都参与了。 */
      const filled = all.filter((r) => !!r.grad);
      const unfilled = all.filter((r) => !r.grad);
      lines.push({ text: '选区共 ' + all.length + ' 块 · 已填色 ' + filled.length
        + ' 块 · 未填色 ' + unfilled.length + ' 块' });
      lines.push({ text: '已应用 ' + applied.length + ' 块：' + (applied.map((x) => x.name).join('、') || '无') });
      if (unfilled.length) {
        lines.push({
          text: '未填色 ' + unfilled.length + ' 块（保持原图不变）：'
            + unfilled.map(named).join('、') + ' · 点选区名可定位后再补色',
          regions: unfilled,
          warn: true,
        });
      }
      if (skipped.length) {
        lines.push({
          text: '未参与 ' + skipped.length + ' 块：'
            + skipped.map((x) => x.name + '（' + x.why + '）').join('、'),
          regions: all.filter((r) => skipped.some((s) => s.name === named(r))),
          warn: true,
        });
      }
      /* 每块的真实覆盖范围：bbox 是前端算的，mask 才是后端实际用的。
         两者对不上时一眼就能看出来，避免继续猜「为什么只覆盖一半」。 */
      const cover = (r) => {
        try {
          if (!r.mask || !r.bbox) return null;
          const [x0, y0, x1, y1] = r.bbox;
          const w = Math.max(1, x1 - x0), h = Math.max(1, y1 - y0);
          const c = document.createElement('canvas');
          c.width = 64; c.height = 64;
          const g = c.getContext('2d', { willReadFrequently: true });
          g.drawImage(r.mask, x0, y0, w, h, 0, 0, 64, 64);
          const d = g.getImageData(0, 0, 64, 64).data;
          let on = 0;
          for (let i = 3; i < d.length; i += 4) if (d[i] > 127) on++;
          return { pct: (on / (64 * 64) * 100).toFixed(0), box: [x0, y0, x1, y1].map(Math.round).join(',') };
        } catch (_) { return null; }
      };
      const cov = filled.map((r) => {
        const c = cover(r);
        return named(r) + (c ? ' [框 ' + c.box + ' · 覆盖 ' + c.pct + '%]' : '');
      }).filter(Boolean);
      if (cov.length) lines.push({ text: '覆盖范围：' + cov.join('；') });
      if (filled.length > 1) {
        lines.push({ text: '提示：分割常把整片鞋面切成皮革/网布/内衬多块。若想让整片鞋面统一换色，'
          + '在画布上右键选区 →「合并选区」，逐块合并后再预览，即可一次覆盖整片。' });
      }
      window.__fxDiagnosis = {
        regions: all.map((r) => ({ name: named(r), hasGrad: !!r.grad, bbox: r.bbox || null,
          areaPct: r.areaPct })),
        groups: (window.__fxGroups || []).map((g) => ({ name: g.name, color_spec: g.color_spec })),
      };
      const appliedRegions = all.filter((r) => applied.some((x) => x.name === named(r)));
      const boxy = appliedRegions.filter((r) => {
        try {
          const [x0, y0, x1, y1] = r.bbox || [];
          const w = x1 - x0, h = y1 - y0;
          if (!r.mask || w < 30 || h < 30) return false;
          const c = document.createElement('canvas');
          c.width = w; c.height = h;
          const g = c.getContext('2d', { willReadFrequently: true });
          g.drawImage(r.mask, -x0, -y0);
          const d = g.getImageData(0, 0, w, h).data;
          let on = 0;
          for (let i = 3; i < d.length; i += 4) if (d[i] > 127) on++;
          return on / (w * h) > 0.9;
        } catch (_) { return false; }
      });
      if (boxy.length) {
        lines.push({ text: '注意：' + boxy.map(named).join('、')
          + ' 的选区接近矩形，预览会呈现方块；请用自由选区沿结构线重描', warn: true });
      }
      return lines;
    }

    /* 点击按钮：先确认前三步完成（与生成图片同口径），再走后端本地合成 */
    async function doEffectPreview() {
      if (generating) return;
      const { on } = genUnlocked();
      if (!on) {
        const why = genBlockReason();
        hud('无法预览：' + why);
        genLockedDialog(why);
        return false;
      }
      /* 预览前把每个选区的内部孔洞补实：选区必须整片填满，
         不能让分割挖掉的 logo/网眼/内衬在效果图里留一块原色。
         这样画布显示和后端出图用的是同一份「填满」的选区。 */
      if (fillAllMaskHoles(Z.regions)) redraw();
      const groups = buildColorGroups(true);
      window.__fxGroups = groups;    // 诊断用：真实发给后端的色组
      if (!groups.length) { hud('没有可预览的色系选区'); return false; }
      const btn = $('#btnEffectPreviewR');
      generating = true;
      if (btn) { btn.classList.add('is-busy'); btn.textContent = '生成预览中…'; }
      hud('正在生成色系替换效果图预览…');
      try {
        /* 走 LAB 保纹理换色接口：只换色相饱和度，保留原图网眼/压纹/褶皱/明暗，
           不再是「纯色贴纸」。纯本地、不调 AI。 */
        const d = await postJSONWithBaseRetry('/api/color_preview', {
          module: 'color',
          image_id: S.imageId,
          base: S.imageId ? null : S.lastDataUrl,
          groups,
          texture: 0.9,          // 纹理起伏保留比例
          texture_cap: 26,       // 明度偏移上限，防过曝荧光
        }, 120000);
        if (!d || d.ok === false || !d.image) throw new Error((d && d.msg) || '后端未返回预览图');
        open(d.image);
        hud('效果图预览已生成 · ' + (d.ms || 0) + 'ms · 非 AI 成片');
      } catch (err) {
        const msg = String((err && err.message) || err);
        hud('预览失败：' + msg);
        segFail('效果图预览失败', msg, {
          title: '预览失败', retryLabel: '重试预览',
          onRetry: () => { clearFail(); doEffectPreview(); },
        });
      } finally {
        generating = false;
        if (btn) { btn.classList.remove('is-busy'); btn.textContent = '效果图预览'; }
      }
      return true;
    }
    $('#btnEffectPreviewR')?.addEventListener('click', doEffectPreview);
  })();

  /* 参考图上传后重建色板：监听参考图窗口变化 */
  const refBox = $('#dropRefR');
  if (refBox) {
    const mo = new MutationObserver(() => { if (pickSrc === 'ref') rebuildPalette(); });
    mo.observe(refBox, { attributes: true, attributeFilter: ['class'], subtree: true, childList: true });
  }

  /* 底图变化时重建色板：色板始终取上传鞋图 S.img（低频轮询即可） */
  let lastImg = null;
  setInterval(() => {
    const src = S.img;
    if (src !== lastImg) { lastImg = src; rebuildPalette(); }
  }, 800);

  /* ---------- 快照：色值字段 ---------- */
  const _origCapture = typeof capturePage === 'function' ? capturePage : null;
  const _origRestore = typeof restorePage === 'function' ? restorePage : null;
  // 用包装函数把色值并入快照（不改动原函数体）
  if (_origCapture) {
    window.capturePage = function () {
      const snap = _origCapture();
      snap.pantone = {
        swatch: currentSwatch, pick: currentPick, pickSrc: pickSrc,
        picked: pickedColors.slice(), pickedG: pickedColorsG.slice(),
        ptPicked: ptPicked.slice(),
        ptPending: ptPending.slice(),
      };
      if (snap && snap.Z && Array.isArray(snap.Z.regions)) {
        snap.Z.regions.forEach((d) => {
          const src = (Z.regions || []).find((x) => x.id === d.id);
          if (src && src.grad) d.grad = JSON.parse(JSON.stringify(src.grad));
        });
      }
      return snap;
    };
  }
  if (_origRestore) {
    window.restorePage = async function (...args) {
      const r = _origRestore.apply(this, args);
      if (r && typeof r.then === 'function') await r;
      const snap = args[0] || {};
      const p = snap.pantone || {};
      currentSwatch = p.swatch || null; currentPick = p.pick || null; pickSrc = p.pickSrc || 'canvas';
      try { refreshPickedBadge(); } catch (_) {}
      pickedColors = (p.picked || []).slice();
      pickedColorsG = (p.pickedG || []).slice();
      ptPicked = (p.ptPicked || []).slice();
      ptPending = (p.ptPending || []).slice();
      renderPickedGrid();
      const grads = (snap.Z && Array.isArray(snap.Z.regions)) ? snap.Z.regions.filter((d) => d.grad) : [];
      grads.forEach((d) => {
        const rr = (Z.regions || []).find((x) => x.id === d.id);
        if (!rr) return;
        rr.grad = JSON.parse(JSON.stringify(d.grad));
        renderRegionLayer(rr);
      });
      if (grads.length) redraw();
      if (gradToolActive && Z.active && Z.active.grad) gradLoadRegion(Z.active);
      else if (gradToolActive) gradHide();
      if (currentPick) setPick(currentPick);
      else refreshPickMatch(null);
      if (currentSwatch) {
        renderSwatchSelected();
      } else {
        const el = $('#ptSelected'); if (el) el.classList.add('hide');
      }
      return r;
    };
  }

  /* ---------- 启动 ---------- */
  $('#postProcess')?.addEventListener('change', syncPostProcessUi);
  $('#intentPrompt')?.addEventListener('change', () => { syncPostProcessUi(); syncPbrLandingUi(); });
  $('#pbrLanding')?.addEventListener('change', syncPbrLandingUi);
  syncPostProcessUi();
  syncPbrLandingUi();
  renderPickedGrid();
  renderMatchTool(pmSource);
  syncPickerUi();
  syncPickDock();
  loadData();
})();

