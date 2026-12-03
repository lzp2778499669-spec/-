# 面料 → PBR 包对照表（2026-12-01 更新）

材质库根目录：`material_kb/pbr/<pack>/`。每款面料在 `web/fabrics/index.json` 里的 `pack` 字段就是包名，
前端点这款面料时会把 `pbr_pack` 一起发给服务端 —— 本地合成用它出图，AI 链路把它的 `ao.png` 当凹凸参考送模型。

## 通道来源（用户提供的 7 通道包 → 本工程通道）

| 源文件 | 本工程 | 处理 |
|---|---|---|
| 文件夹里的底图 | `albedo.png` | 原样，不裁不缩 |
| `normal-map.png` | `normal.png` | 原样（保留 RGB） |
| `glossiness-map.png` | `roughness.png` | **255 − glossiness**（白=光滑 → 白=粗糙） |
| `displacement-map.png` | `height.png` | 原样 |
| `ao-map.png` | `ao.png` | 原样；源包缺此图时由 displacement 推（表内标注） |
| `reflection-map.png` | `reflection.png` | 原样留档（渲染暂未读） |
| `curvature-map.png` | `curvature.png` | 原样留档（渲染暂未读） |

## 24 款清单

| # | 面料 | pack | 分类 | albedo 尺寸 | tile | AO 来源 | 通道 | 体积 |
|---|---|---|---|---|---|---|---|---|
| 01 | 棕色压花皮革 | `leather_emboss` | 皮革 | 512×512 | 320 | ao-map | albedo/ao/curvature/height/normal/reflection/roughness | 2.3MB |
| 05 | 棕鳄纹方格皮革 | `leather_tile` | 皮革 | 413×387 | 360 | ao-map | albedo/ao/curvature/height/normal/reflection/roughness | 1.4MB |
| 19 | 焦糖麂皮（素面） | `suede_plain` | 麂皮 | 512×512 | 300 | ao-map | albedo/ao/curvature/height/normal/reflection/roughness | 2.4MB |
| 18 | 焦糖麂皮（方形绗缝） | `suede_quilt` | 麂皮 | 512×512 | 420 | ao-map | albedo/ao/curvature/height/normal/reflection/roughness | 2.3MB |
| 06 | 黑色网眼 | `mesh_black` | 网布 | 425×435 | 300 | ao-map | albedo/ao/curvature/height/normal/reflection/roughness | 1.6MB |
| 22 | 白色网眼 | `mesh_white` | 网布 | 512×512 | 300 | ao-map | albedo/ao/curvature/height/normal/reflection/roughness | 2.2MB |
| 07 | 蓝色华夫格 | `mesh_blue_waffle` | 网布 | 814×762 | 340 | ao-map | albedo/ao/curvature/height/normal/reflection/roughness | 2.7MB |
| 09 | 米白短毛 | `fur_cream` | 皮草 | 2048×2048 | 380 | 由 displacement 推导（源包缺 ao-map） | albedo/ao/curvature/height/normal/reflection/roughness | 38.4MB |
| 08 | 棕白横条毛 | `fur_stripe` | 皮草 | 2048×2048 | 380 | 由 displacement 推导（源包缺 ao-map） | albedo/ao/curvature/height/normal/reflection/roughness | 31.8MB |
| 02 | 深蓝牛仔皮革编织纹 | `leather_denim_weave` | 皮革 | 512×512 | 300 | ao-map | albedo/ao/curvature/height/normal/reflection/roughness | 2.3MB |
| 03 | 橙红荔枝纹皮革 | `leather_lychee_orange` | 皮革 | 512×512 | 300 | ao-map | albedo/ao/curvature/height/normal/reflection/roughness | 2.2MB |
| 04 | 棕橙漆皮皱纹 | `leather_patent_wrinkle` | 皮革 | 512×512 | 300 | ao-map | albedo/ao/curvature/height/normal/reflection/roughness | 2.3MB |
| 20 | 棕色磨砂麂皮 | `suede_matte_brown` | 麂皮 | 512×512 | 300 | 由 displacement 推导（源包缺 ao-map） | albedo/ao/curvature/height/normal/reflection/roughness | 2.2MB |
| 15 | 米白人字纹编织 | `textile_herringbone_cream` | 纺织 | 512×512 | 300 | ao-map | albedo/ao/curvature/height/normal/reflection/roughness | 1.2MB |
| 21 | 深蓝牛仔布纹 | `textile_denim_blue` | 纺织 | 512×512 | 300 | ao-map | albedo/ao/curvature/height/normal/reflection/roughness | 2.3MB |
| 13 | 米黄细纹亚麻布 | `textile_linen_beige` | 纺织 | 512×512 | 300 | ao-map | albedo/ao/curvature/height/normal/reflection/roughness | 2.2MB |
| 23 | 浅棕粗草编藤织 | `textile_straw_wicker` | 纺织 | 512×512 | 300 | ao-map | albedo/ao/curvature/height/normal/reflection/roughness | 2.3MB |
| 16 | 深棕人字纹麻编 | `textile_herringbone_brown` | 纺织 | 512×512 | 300 | ao-map | albedo/ao/curvature/height/normal/reflection/roughness | 2.2MB |
| 24 | 橙棕划痕皮革 | `leather_scratch_orange` | 皮革 | 512×512 | 300 | ao-map | albedo/ao/curvature/height/normal/reflection/roughness | 2.2MB |
| 10 | 棕褐荔枝纹皮革 | `leather_lychee_brown` | 皮革 | 512×512 | 300 | ao-map | albedo/ao/curvature/height/normal/reflection/roughness | 2.2MB |
| 14 | 米白立体肌理针织 | `textile_knit_cream` | 纺织 | 512×512 | 300 | ao-map | albedo/ao/curvature/height/normal/reflection/roughness | 2.1MB |
| 12 | 浅蓝亚麻布纹 | `textile_linen_lightblue` | 纺织 | 512×512 | 300 | ao-map | albedo/ao/curvature/height/normal/reflection/roughness | 2.2MB |
| 11 | 米白素色亚麻布 | `textile_linen_white` | 纺织 | 512×512 | 300 | ao-map | albedo/ao/height/normal/reflection/roughness | 1.8MB |
| 17 | 本白帆布织纹 | `textile_canvas_natural` | 纺织 | 512×512 | 300 | ao-map | albedo/ao/curvature/height/normal/reflection/roughness | 2.1MB |

## 第二批新增 7 款（2026-12-01 晚）

源目录：`Desktop\新建文件夹 (4)\新建文件夹\新建文件夹 (25)\`（7 个子目录，各含底图 + 7 通道）。
导入脚本：`_add_batch25.py`（全新款没有旧图可比指纹，`import_pbr_v2.py` 的自动匹配用不上，改成计划表写死）。

| 面料 | pack | 分类 | albedo 尺寸 | tile | AO 来源 | 通道 | 体积 |
|---|---|---|---|---|---|---|---|
| 银灰长毛皮草 | `fur_silver_long` | 皮草 | 512×512 | 320 | ao-map | albedo/ao/curvature/height/normal/reflection/roughness | 2.0MB |
| 米色纸绳编织 | `textile_rope_beige` | 纺织 | 512×512 | 320 | ao-map | albedo/ao/curvature/height/normal/reflection/roughness | 2.2MB |
| 酒红斜纹编织皮革 | `leather_basket_burgundy` | 皮革 | 512×512 | 320 | ao-map | albedo/ao/curvature/height/normal/reflection/roughness | 2.3MB |
| 米白短绒羊羔抓绒 | `fur_sherpa_cream` | 皮草 | 512×512 | 320 | ao-map | albedo/ao/curvature/height/normal/reflection/roughness | 1.7MB |
| 深棕短绒羊羔卷毛 | `fur_curly_brown` | 皮草 | 512×512 | 320 | ao-map | albedo/ao/curvature/height/normal/reflection/roughness | 2.1MB |
| 浅粉米短绒羊羔卷毛 | `fur_curly_blush` | 皮草 | 512×512 | 320 | ao-map | albedo/ao/curvature/height/normal/reflection/roughness | 2.1MB |
| 深灰长毛皮草 | `fur_gray_long` | 皮草 | 512×512 | 320 | ao-map | albedo/ao/curvature/height/normal/reflection/roughness | 2.1MB |

7 套 ao-map 齐全（无推导），渲染参数同首批：`reimpose=0.55 / nmix=0.8`。

## 说明

- 库内共 31 款（首批 24 + 第二批 7），**全部五通道齐全**（albedo/normal/roughness/ao/height），本地 PBR 合成 31/31 可走，不再有「缺 normal 回退 AI」的款。
- `mesh_blue_waffle` 不再有 `alpha.png`：旧 alpha 是上一版打孔图配套的，与新 albedo 的孔位相关度仅 -0.01（完全对不上），硬套会把孔切错位置，孔洞的深浅改由 normal+AO 表现。
- 3 套源包没有 `ao-map`（fur_cream / fur_stripe / suede_matte_brown），AO 由 `displacement` 的腔体近似推导，`pack.json` 里 `ao_derived: true`。
- AO 曝光差异极大（老包均值 ~0.75，新包 0.13~0.35），渲染改成「以 95 分位定标、按 0.55 强度只压暗凹陷」，避免整块面料发黑或出塑料白高光。
- 重新导入/新增包：`python import_pbr_v2.py --src "<源目录>"`（按底图像素自动匹配 pack，跳过对不上的）。
