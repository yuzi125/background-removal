---
name: portrait-cutout
description: >-
  Guides local 2D character cutout and per-character layer splitting for this
  portrait-cutout repo, including Mode A/B, mask/edge quality, A/B experiments,
  and generalization-first code changes. Use when working on 去背, 拆層, split_layers,
  split_layers_ab_v2, remove_bg, 毛邊, 白邊, Mode A/B, Qwen, SAM, PSD/CLIP layers,
  or when editing pipeline thresholds and heuristics.
---

# 2D 人物去背／拆層

本機、開源、零 token。任務是把扁平圖拆成「背景 + 每個人一層」並輸出 PSD／PNG／CLIP，把切緣做乾淨。  
程式碼實作應該要以泛化性為目標，要讓模型可以通用，而不是寫死只解決一道題。

細節見 [reference.md](reference.md)。任務說明見 `docs/本地人物去背任務.md`、`model_add.md`。

## 泛化性（改碼前必守）

這段優先於任何「先把這張測圖修好」的衝動。

1. **預設路徑必須對 `data/` 內任意支援圖檔可跑**（jpg／jpeg／png／webp／bmp，含子資料夾）。對外指令不帶檔名，直接讀 `data/`；不要寫死 `images.jpg` 或其他單檔名稱。
2. **禁止**依檔名、單一構圖、單一色票、固定像素座標寫 `if`。測圖裡出現過的粉紅對話框、天空、鋼索、屋頂，都不能變成預設規則。
3. **幾何門檻用相對量**：面積比例、對角線比例、寬高比例，經 `ScaleMetrics.from_shape` 換算。不要新增寫死的 `800`、`80px`、`24px` 這類絕對像素。
4. **可調參數進 `PipelineConfig`**，可用 `--profile` JSON 覆寫。不要在函式裡埋新的魔術常數。
5. **場景補丁預設關閉**，用 CLI／config 選擇開啟。`enable_legacy_patches`、`enable_limb_fix`、`enable_hand_fix` 就是這個模式。新啟發式也要 opt-in。
6. **排除干擾物走語意或模型輸出**（Mode B 的 `exclude` 框：對話框、音效字、浮空圖示），不要用「畫面上緣 + 粉紅」這類單圖規則。
7. **驗收至少覆蓋**：單人、多人重疊、複雜背景、非典型畫風。只有一張圖變好，不算完成。`data/` 圖不夠時，先向使用者要更多圖，不要把管線收斂到現有那一張。
8. **推論解析度與原圖尺寸解耦**：大圖（常見約 2500×2500）在工作解析度推理，遮罩再拉回原尺寸；輸出仍是原圖大小。
9. 改預設值之前，先在同一批圖、同一套後處理下做 A/B。勝出組合才能進預設。

反例（不要再做）：

- 預設只處理 `data/images.jpg`
- `_drop_corner_marks` 依粉紅 HSV + 上緣位置刪前景（基線 `split_layers.py` 仍有；v2 已關進 legacy）
- 為了讓某一張過關，把 `score_threshold` 或色票調成只適合那張

## 入口怎麼選

| 使用者意圖 | 用哪個腳本 |
|------------|------------|
| 改拆層品質、A/B、泛化、Mode A/B | `split_layers_ab_v2.py`（主線） |
| 對照舊行為 | `split_layers.py`（基線，含絕對像素與預設角落補丁） |
| 只要整圖透明 PNG、不拆多人 | `remove_bg.py` |

不要把 Live2D 拆件、See-through 多語意圖層、雲端 LLM／Krene 混進這條管線。`remove_bg.py` 的 `defringe`／`harden_alpha`／`iter_inputs` 可重用，但 A/B 與驗收以拆層腳本為準。

環境：專案根目錄、`uv`、`.venv`。腳本在非 venv 的 Python 下會自行改跑 `.venv\Scripts\python.exe`。

去背／拆層指令一律不帶檔名，腳本預設掃描 `data/` 內全部圖片：

```powershell
uv sync
.\.venv\Scripts\Activate.ps1
python remove_bg.py
python split_layers_ab_v2.py
```

## 工作流程

```
Task Progress:
- [ ] 確認 data/ 有圖；沒有就先要圖，不要假設檔名
- [ ] 讀目前主線腳本與 PipelineConfig，確認這次要動哪一段
- [ ] 依泛化性規則改碼（相對門檻、config、補丁 opt-in）
- [ ] Mode A 先跑通；Mode B 缺權重就停，不要改下官方有審查版
- [ ] 看 output/<stem>/人物*.png 與指標
- [ ] 用 data/ 多張圖（或使用者提供的新圖）再跑一輪
```

### 1. 準備

- 不覆寫 `data/` 原圖。
- 批次不要加 `-o`，結果寫到 `output/`。
- 輸入大約 2500×2500 時，維持「縮小推理、遮罩放大回原圖」。

### 2. Mode A（預設，快速）

原圖 → AnimeSegmenter + `isnet-anime` 前景引導 → 精修 → 互斥歸屬 → cutout → 背景 inpaint → PSD／CLIP。

```powershell
python split_layers_ab_v2.py --mode a
```

適合人數清楚、背景單純的圖。先用這條建立對照。

### 3. Mode B（可選，語意定位）

原圖 → 本機 uncensored Qwen3-VL-8B 出人物框與排除框 → SAM 2 → 既有精修／cutout。

```powershell
python split_layers_ab_v2.py --mode b
```

- 權重目錄：`models/qwen3-vl-8b-uncensored`（或環境變數 `QWEN_VL_DIR`）。
- **使用者沒叫下載就不要下載。** 缺權重應印路徑與下載指令後結束。
- 下載指令見 `使用指令.txt`；HF id：`huihui-ai/Huihui-Qwen3-VL-8B-Instruct-abliterated`。
- Mode B 推論後必須 unload Qwen，再跑後段；全流程重用同一個 SAM 2。
- Qwen prompt 要維持通用（所有動漫／插畫人物 + 非人物前景干擾），不要改成只描述某一張測圖。

### 4. 改哪一段

毛邊多半在前景引導與 `_cutout`。人數錯、重疊切錯才動偵測／歸屬。

| 症狀 | 先動 |
|------|------|
| 白邊、黑邊、吃色 | `defringe`、半透明邊緣 |
| 鋸齒 | `harden_alpha` 過猛；保留 soft alpha |
| 漏髮絲／吃進背景 | 前景引導、refine |
| 兩人黏成一塊 | overlap split、互斥歸屬 |
| 對話框／音效字進人物層 | Mode B exclude，或通用的非人物排除；不要單圖色票 |
| 肢體／手被隔壁人吃掉 | 先確認是否該開 `--enable-limb-fix`／`--enable-hand-fix`，再開對應補正 |

一次只換一個變因。輸出檔名要能分開 A/B（v2 的 Mode B 預設 `<stem>_b.psd`）。

### 5. 驗收

以 `output/<stem>/人物*.png` 為準：

- [ ] 每人一層，背景另層；PSD 可開；CLIP 失敗要回報，不能假裝成功
- [ ] 邊緣少白暈／黑邊／吃色；是 soft 抗鋸齒，不是硬鋸齒
- [ ] 髮絲與服裝輪廓沒有大塊漏切
- [ ] 不依賴檔名或單圖補丁
- [ ] 無參數可跑完 `data/` 全部圖檔
- [ ] 日誌裡的前景占比、不透明區色差、背景未遮區色差沒有無故惡化

視覺檢查要打開 PNG，不能只看有沒有產出檔案。

## 改碼時的輸出要求

- Python：`pydantic` 做設定與工作物件，補型別，PEP 8。
- 新開關要同時出現在 `PipelineConfig`、CLI、必要時 `--profile`。
- 回覆用繁體中文，給可執行的 PowerShell 指令與實際輸出路徑。指令讀 `data/`，不寫死檔名。
- 使用者沒要求就不要 commit、不要下載 Qwen、不要把實驗腳本直接覆寫掉 `split_layers.py`。
