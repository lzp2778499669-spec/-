# 项目长期规则（fabric_fill_local）

## 验收标准图（12-10 download.jpg，用户定为"正确"）
白底干净(无毛丝/条纹/色块)、毛贴面短密、条纹沿鞋面弧线收尖无矩形硬边、蓝网眼浅蓝细密为主深蓝只留外沿窄圈。

## 膨胀 EXPANSION（用户反复强调，勿改）
①送AI引导膨胀 b_masks/union=核心+ring16~48+fea6~18,全材质放开,永不缩小/关闭;②成品回贴=核心+intent_paste_pad(3px)羽化,延伸带核心外整条ring+fea全宽(不封顶)但过结构门控(AI真长出更密高频才贴,平色不贴),二值alpha+1.2px羽化。
- intent_paste_mode="expand";近白抑制=(_c_l<244)|(_c_det>1.5)。漏画>25%→_intent_local_regen裁出重画,禁平铺swatch补色。intent_paste_ring_fill默认关。
- 毛类飞毛restore_background_keep_flyaway串行也必须跑。🔴serial合并mask只能用真实回贴区region_mask,绝不用union/merge_mask。
- 编织组15:47起完全不送膨胀(不外扩/羽化/屏障),其他材质不变。禁:缩小/关闭送AI膨胀、改回strict、整圈无条件贴回、延伸带默认设0。
- 飞毛_hair(局部对比度)必须保留;build_flyaway_alpha选区外基础alpha恒0,非白鞋体才给surface_d(12px)延伸,白底base_min>=239一律0;选区外min(a,_hair)门控。

## 面料数值 SCALE/ROTATION（12-09 14:16"数值定死"）
四处一致:前端GEO_MIN0.05/MAX12(log10);server.clamp_geo_scale;_bake_swatch_geo(min_tile_px=48,不得用0.25下限);build_geom_lines HARD NUMBERS(前+末尾,vital)。scale=像素倍数;rot正=顺时针,负写counter-clockwise;PLACEMENT由前端mode决定。质感靠_sharpen_shrunk_unit不靠放大参考图。

## 编织 BRAID（12-09 15:47）
库面料只认index.json的braid标签;仅多图上传图用detectBraid。编织专属:不外扩/羽化/屏障,可覆盖缝线;prompt用build_braid_prompt(PHYSICAL STRUCTURE+强制PBR参考图);回贴/缝线/颜色与普通相同;单编织选区不排序,2+才排;与普通混选强制串行。15:55修复:b_baked_flags按真实状态、ring=0必须是0、release_region=false不给protect带。禁忌:勿扩散到普通材质、勿恢复旧极简/union回贴。

## 批次顺序/物理层次（12-09 17:40,五层）
server.LAYER_*:0编织 1平面薄料(麂皮/反毛/布纹/帆布/牛仔/亚麻/牛津/针织/华夫) 2网格 3皮革+羊羔绒/卷毛/摇粒绒 4带毛(长毛/短毛/横条毛/皮草,最后画)。同层按面积大到小;判定按名字文本不按键值;敏感词次序:羊羔绒→平面→毛→网→皮革(反毛排毛前,麂皮排皮革前);禁裸数字比较,用>=LAYER_FUR。唯一入口server.material_layer_rank()+serial_batch_order(),多组走_generate_serial。
交界不许直线:_pass门控两路放行(细节更密 或 _chg>20&_o_det>2);上层压边intent_v3_sib_soft_px=12(rank>=LAYER_FUR才收,16:08已停用);飞毛surface_d=12。不得把长毛改先画。

## prompt铁律
- 模板不得写死具体颜色/肌理,只能"Read EVERY property off image 2";选区=marked region(image3),允许collar lining,LOCKED ZONE只能是region外。INTENT_TWO_IMAGE_KNIT_PROMPT(server.py)与fabric_prompts.TWO_IMAGE_KNIT逐字相同。
- 牛仔/布纹/帆布独立键woven(MATERIAL_PLUGINS+MATERIAL_COMPACT),禁具体颜色及pebbled/leather词面;resolve_material_key的woven在suede/leather前、knit/mesh后;_NAME_HINTS canvas行排knit泛化"布"前;两图链路resolve_material_key=="woven"强制回4图/intent_v3。层级LAYER_FLAT。
- intent_prompt_budget默认9600;fit_prompt_budget只删不改序,vital段:ABSOLUTELY NO/JUDGE SUCCESS/READ AS FUR/[MICRO BREACH/GROW THE/ZEBRA/PASTED SWATCH;末尾判决段/MICRO BREACH/Image1-2权威段不许裁。
- 条纹/条带必须给条数:_band_cycle()在烘焙前b_swatches_raw上量,build_geom_lines输出BAND RHYTHM~N cycles;条纹毛写continuous pile whose BAND RHYTHM repeats,禁A PINSTRIPE HATCH;禁按周围毛簇定条宽。
- 强制保障_fcov<0.6先_intent_local_regen,补色texture=0.0(LAB换色不平铺)。

## 关键词识别
仅用于临时上传面料图:立体编织(皮革/针织/绳/藤/草/织带)算;牛仔/帆布/人字/亚麻/牛津/织纹/麻花不算。库面料一律braid标签。
