# 專案對照

主線實作以當下檔案為準。改碼前先讀對應腳本，不要憑這份文件猜行號。

## 腳本

| 檔案 | 角色 |
|------|------|
| `split_layers_ab_v2.py` | 泛用化 A/B。Mode B：Qwen 框／可見部位／遮擋／點／排除 → SAM 2 → ISNet；不走色塊切分。Mode A 保留舊分割。 |
| `split_layers.py` | 基線拆層。絕對像素常數、預設 `_drop_corner_marks`。只做對照，除非使用者指定改它。 |
| `remove_bg.py` | 整圖去背。提供 `defringe`、`harden_alpha`、`iter_inputs`、`get_session`。 |
| `docs/本地人物去背任務.md` | 切緣任務與舊 A/B 表（文件仍寫 `split_layers.py`；實作主線以 v2 為準）。 |
| `model_add.md` | Mode A 快速分離、Mode B Qwen → SAM → Matting。 |
| `使用指令.txt` | 常用 PowerShell 指令與 Qwen 下載指令（註明現在不要下）。 |


## 目錄

| 路徑 | 用途 |
|------|------|
| `data/` | 輸入圖。預設掃含子資料夾的全部支援副檔名。 |
| `output/` | PSD、CLIP、`output/<stem>/背景.png`、`人物1.png`… |
| `models/` | AnimeSegmenter、mask refiner、SAM 2 ONNX。首次 Mode A 會下載。 |
| `models/qwen3-vl-8b-uncensored/` | Mode B 權重。不自動下載。 |
| `.venv/` | uv 環境。 |

`data/`、`output/`、`models/` 在 `.gitignore` 裡。

## 主線 CLI（PowerShell）

指令不帶檔名。省略輸入時，腳本讀 `data/` 內全部圖片（含子資料夾），結果寫到 `output/`。

```powershell
uv sync
python remove_bg.py
python split_layers_ab_v2.py --mode a
python split_layers_ab_v2.py --mode b
python split_layers_ab_v2.py --profile path\to\profile.json
python split_layers_ab_v2.py --score 0.30 --refine-score 0.30
python split_layers_ab_v2.py --no-overlap-split
python split_layers_ab_v2.py --enable-limb-fix
python split_layers_ab_v2.py --enable-hand-fix
python split_layers_ab_v2.py --enable-legacy-patches
python split_layers_ab_v2.py --mode b --no-mask-retry
```

批次不要加 `-o`。不要在預設指令裡寫死任何檔名。

## v2 管線

Mode A：

1. `AnimeSegmenter.detect`
2. `_foreground_alpha`（`isnet-anime`）
3. `_keep_verified` → `_prepare_characters` + refine
4. `_absorb_residual` → `_assign_exclusive`
5. 可選 `_reassign_limbs`（limb／hand 開關）
6. `_cutout`：`harden_alpha` + `defringe`
7. `_inpaint_background` → `_save_psd`／圖層 PNG／`_save_clip`

Mode B：

1. `_QwenLocator` 取 `characters`（`bbox_2d`、`visible_parts`、`occlusion_relations`、`points.positive/negative`）與 `exclude`；舊 JSON 仍相容
2. 每人裁切後，SAM 2 吃語意正負點與可見部位點；缺正點才用 `_sample_positive_points`
3. `_evaluate_mask_quality`；缺部位、未通過且 `enable_mask_retry` 時改提示或擴大裁切重切
4. `_apply_exclude_boxes` 扣除排除框；人物遮罩也會扣排除區
5. `_assign_exclusive` 先依校準信心，信心接近再依遮擋與語意正點分配重疊像素，分數不跨人物轉移
6. `_prepare_characters(..., allow_overlap_split=False)`，ISNet 只修不確定區
7. `_absorb_residual(..., allow_new_instances=False)` → 未決前景不強制分配 → cutout／inpaint  
   Mode B 不跑 `_reassign_limbs`。Qwen 用完 `unload`。`--debug-dir` 可寫出階段遮罩。

工作解析度：Mode A 色塊切分用 `work_max_side`（預設 768）縮小。模型固定輸入尺寸（seg 640、refine 1024、SAM 1024）屬於權重規格，可以保留；後處理門檻不行改回絕對像素。

## PipelineConfig 要點

- 分數：`score_threshold`、`refine_threshold`、`low_score_*`
- 面積：`min_instance_area_ratio`、`*_area_ratio`
- 距離：`*_diag_ratio`、`min_seed_distance_width_ratio`
- 開關：`enable_overlap_split`、`enable_limb_fix`、`enable_hand_fix`、`enable_legacy_patches`
- Qwen：`qwen_min_pixels`、`qwen_max_pixels`、`qwen_max_new_tokens`、`crop_pad_ratio`、`qwen_sample_points`、`qwen_max_prompt_points`、`qwen_max_visible_parts`
- Mode B 品質：`enable_mask_retry`、`mask_min_own_cover`、`mask_max_foreign_hits`、`mask_min_fg_cover`、`mask_max_exclude_leak`、`mask_max_conflict_ratio`、`crop_retry_pad_ratio`

新參數沿用 ratio／開關，不要新增只對 2500px 圖成立的常數。若必須有下限（例如 kernel 至少 3），用 `max(下限, 比例換算)`，下限保持盡量小。

## 模型與硬體

- 分割：`Faor-Mati/anime-character-segmentation` 的 RTMDet + ISNet refiner ONNX，CPU ORT。
- 前景引導：rembg `isnet-anime`，快取在使用者目錄 `.u2net`。
- SAM 2：`sam2_hiera_tiny` encoder／decoder ONNX。
- Mode B：4-bit Qwen3-VL-8B uncensored。設計時以 RTX 4060 Ti 16GB 為上限；Qwen 與後段不要同時占滿顯存。
- 禁止改下載官方有審查 Qwen 來「先跑起來」。

Mode B 缺權重時應失敗並提示：

```powershell
huggingface-cli download huihui-ai/Huihui-Qwen3-VL-8B-Instruct-abliterated --local-dir models\qwen3-vl-8b-uncensored
```

## 日誌指標

跑完會印：

- 前景占比、人物圖層占比
- 人物不透明區與原圖平均差（應接近 0）
- 背景未遮區與原圖平均差（應接近 0）
- 每人分數、框、前層像素

指標用來抓回歸；好壞仍以圖層 PNG 邊緣為準。

## 不要做

- 指令或預設路徑寫死檔名；應讀 `data/` 內全部圖片
- 為單張測圖加檔名分支或色票規則
- 預設打開 `enable_legacy_patches`
- 把 See-through／Live2D 拆件／雲端去背接進預設路徑
- 使用者沒要求時下載 Qwen 或改 `split_layers.py` 取代 v2
- Mode B 用色塊或 Lab 規則拆人／派手
