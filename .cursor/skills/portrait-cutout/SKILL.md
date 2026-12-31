---
name: portrait-cutout
description: >-
  Guides local 2D character cutout and per-character layer splitting for this
  portrait-cutout repo, including Mode C v5, mask/edge quality, A/B experiments,
  and generalization-first code changes. Use when working on 去背, 拆層, split_layers,
  split_layers_c, base.py, remove_bg, 毛邊, 白邊, Mode C, Qwen, SAM, PSD/CLIP layers,
  or when editing pipeline thresholds and heuristics.
---

# 2D 人物去背／拆層

本機、開源、零 token。任務是把扁平圖拆成「背景 + 每個人一層」並輸出 PSD／PNG／CLIP，把切緣做乾淨。  
程式碼實作應該要以泛化性為目標，要讓模型可以通用，而不是寫死只解決一道題。

細節見 [reference.md](reference.md)。任務說明見 `docs/本地人物去背任務.md`、`model_add.md`。

## 分工（Mode C v5 主力架構）

| 層 | 負責 | 不負責 |
|----|------|--------|
| Qwen3-VL | 找出有哪些人、可見部位點、遮擋關係、排除對話框與音效字、正負點 | 最終 alpha、顏色或站位規則 |
| SAM 2 + ISNet | 把粗框與提示點變成人物遮罩與髮絲邊緣 | 判斷誰是誰、用色塊拆人 |
| 傳統數學 | 互斥分配、小洞填補、去溢色、背景修補、扣除 exclude 框 | 寫死顏色、HSV、上緣位置 |

Mode C **禁止**走 `_split_overlapping`／`_color_components`。人數以 Qwen 為準；點缺失時只退回框內幾何採樣，不退回色塊切分。缺 Qwen 時用 --hints-dir 重播人工核對的定位。

## 泛化性（改碼前必守）

這段優先於任何「先把這張測圖修好」的衝動。

1. **預設路徑必須對 `data/` 內任意支援圖檔可跑**（jpg／jpeg／png／webp／bmp，含子資料夾）。對外指令不帶檔名，直接讀 `data/`；不要寫死 `images.jpg` 或其他單檔名稱。
2. **禁止**依檔名、單一構圖、單一色票、固定像素座標寫 `if`。測圖裡出現過的粉紅對話框、天空、鋼索、屋頂，都不能變成預設規則。
3. **幾何門檻用相對量**：面積比例、對角線比例、寬高比例，經 `ScaleMetrics.from_shape` 換算。不要新增寫死的 `800`、`80px`、`24px` 這類絕對像素。
4. **可調參數進 `PipelineConfig`**，可用 `--profile` JSON 覆寫。不要在函式裡埋新的魔術常數。
5. **場景補丁預設關閉**，用 CLI／config 選擇開啟。`enable_legacy_patches`、`enable_limb_fix`、`enable_hand_fix` 就是這個模式。新啟發式也要 opt-in。
6. **排除干擾物走語意或模型輸出**（Mode C 的 `exclude` 框：對話框、音效字、浮空圖示），不要用「畫面上緣 + 粉紅」這類單圖規則。
7. **驗收至少覆蓋**：單人、多人重疊、複雜背景、非典型畫風。只有一張圖變好，不算完成。`data/` 圖不夠時，先向使用者要更多圖，不要把管線收斂到現有那一張。
8. **推論解析度與原圖尺寸解耦**：大圖（常見約 2500×2500）在工作解析度推理，遮罩再拉回原尺寸；輸出仍是原圖大小。
9. 改預設值之前，先在同一批圖、同一套後處理下做 A/B。勝出組合才能進預設。

反例（不要再做）：

- 預設只處理 `data/images.jpg`
- `_drop_corner_marks` 依粉紅 HSV + 上緣位置刪前景（基線 `split_layers.py` 仍有；v2 已關進 legacy）
- 為了讓某一張過關，把 `score_threshold` 或色票調成只適合那張
- Mode C 在 SAM 遮罩重疊時改回色塊切分

## 入口與多人驗證

目前拆層入口為 split_layers_c_v5.py，核心共用 base.py。舊版 A/B 腳本已移除。只要整體透明 PNG 時用 remove_bg.py。保留 data/ 原圖，不自行下載權重或提交變更。

在專案根目錄執行。以下假設 GPU 和本機模型齊全。第一次存下定位，第二次重播同一份定位，避免 Qwen 波動。兩次 masks-only 都略過複查。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe split_layers_c_v5.py --masks-only --debug-dir output/control
.\.venv\Scripts\python.exe split_layers_c_v5.py --masks-only --hints-dir output/control --debug-dir output/identity --identity-weight 0.15
```

- 先核對每張圖的 points.json，確認人數、第一正點、可見部位與排除框。缺人或手臂歸錯人時，先修定位。CPU 驗證需搭配 --cpu 和 --hints-dir。
- ModeCConfig.identity_weight 可經 --profile 或 --identity-weight 設定，範圍 0 到 1，預設 0。0.15 僅供試驗。多人整體候選先通過 SAM 分數、本人錨點、他人錨點排除與前景門檻，再按 SAM 分數加上權重乘（本人其餘正點命中率 − 他人部位與負點命中率 + 前景覆蓋率）排序。頭部及獨立部件維持原規則。提示錯誤可能放大誤切，前景模型漏掉髮絲時也可能偏好過小遮罩。
- 分開比對背景誤留、人物漏切和人物互換，尤其檢查交叉手臂、髮尾、衣袖及人物間空隙。沒有合適候選時，重排無法補救。可另做 --retry-overlap 或 --depth 對照，一次只改一個變因。
- 正式輸出移除 --masks-only，檢查 output/<stem>_c_v5/人物*.png、同名 PSD 和 CLIP。--preserve-original 改用 _c_v5_preserve 後綴。不同權重共用成品路徑，對照前先保留舊結果。確認原尺寸、透明邊緣、背景未遮區與每人一層，回報任何匯出失敗。
- 回覆使用繁體中文，列出可執行指令、結果路徑和未驗證項目。
