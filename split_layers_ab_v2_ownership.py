"""split_layers 的泛用化 A/B 實驗版（v2）：
- 集中管理設定（Pydantic PipelineConfig），支援 --profile 載入 JSON 設定檔。
- 所有後處理門檻改以影像對角線 / 面積比例換算，不再寫死絕對像素值。
- 針對特定圖片的啟發式補丁預設關閉，可透過 CLI flag 開啟。
- Mode B：Qwen3-VL 負責語意（人物框、可見部位、遮擋關係、排除框、正負點）；SAM 2 + ISNet 負責遮罩與髮絲；
  後段只做互斥、填洞、去溢色、背景修補。Mode B 不走色塊切分。
  SAM 遮罩先做品質驗證，未通過就改提示或裁切重切，不退回色塊規則。
- 全流程重用單一 SAM 2 實例，避免重複載入模型。

用法（PowerShell）::

    python split_layers_ab_v2.py
    python split_layers_ab_v2.py --mode a
    python split_layers_ab_v2.py --mode b
    python split_layers_ab_v2.py --mode b --preserve-original
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import subprocess
import sys
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

ROOT = Path(__file__).resolve().parent
_REEXEC_ENV = "PORTRAIT_CUTOUT_PYTHON"


def _reexec_with_venv() -> None:
    """目前的 Python 不是專案環境時，改用 .venv 重新執行同一條指令。"""
    if os.environ.get(_REEXEC_ENV) == "1":
        return
    venv_python = ROOT / ".venv" / "Scripts" / "python.exe"
    if not venv_python.is_file():
        return
    current = Path(sys.executable)
    try:
        same = current.resolve().samefile(venv_python.resolve())
    except OSError:
        same = str(current).casefold() == str(venv_python).casefold()
    if same:
        return
    os.environ[_REEXEC_ENV] = "1"
    raise SystemExit(subprocess.call([str(venv_python), *sys.argv]))


if __name__ == "__main__":
    _reexec_with_venv()

import cv2
import numpy as np
from onnxruntime import InferenceSession, SessionOptions
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, field_validator
from remove_bg import harden_alpha, iter_inputs

# ---------------------------------------------------------------------------
# 模型規格常數（與 ONNX 權重架構綁定，不宜更動）
# ---------------------------------------------------------------------------
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MODEL_DIR = ROOT / "models"
SEG_NAME = "anime_segmentor_rtmdet_e60_simplified.onnx"
REFINE_NAME = "mask_refiner_isnetdis_refine_last_simplified.onnx"
SEG_URL = (
    "https://huggingface.co/Faor-Mati/anime-character-segmentation"
    f"/resolve/main/{SEG_NAME}"
)
REFINE_URL = (
    "https://huggingface.co/Faor-Mati/anime-character-segmentation"
    f"/resolve/main/{REFINE_NAME}"
)
STRIDES = (8, 16, 32)
SAM_ENCODER_NAME = "sam2_hiera_tiny.encoder.onnx"
SAM_DECODER_NAME = "sam2_hiera_tiny.decoder.onnx"
SAM_URL = "https://huggingface.co/vietanhdev/segment-anything-2-onnx-models/resolve/main"
SAM_SIZE = 1024
SAM_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
SAM_STD = np.array([0.229, 0.224, 0.225], np.float32)

QWEN_HF_ID = "huihui-ai/Huihui-Qwen3-VL-8B-Instruct-abliterated"
QWEN_DIR_NAME = "qwen3-vl-8b-uncensored"
QWEN_PROMPT = (
    "Locate every anime or illustration character in this image, "
    "and also locate non-character foreground distractions to exclude "
    "(such as speech bubbles, sound-effect text, or floating icons). "
    "For each character, list only actually visible body parts. "
    "Do not guess hidden or occluded limbs. "
    "Give one point on each visible part, and put the head first if it is visible. "
    "Also give negative points on other characters or excluded objects that overlap this character. "
    "If characters overlap, identify each visible crossing limb with a point belonging to its actual owner. "
    "Do not infer a global front/back order; omit uncertain relations. "
    "Return ONLY a JSON object in this exact format: "
    '{"characters": [{"id": "character_1", "bbox_2d": [x1, y1, x2, y2], '
    '"label": "short description", '
    '"visible_parts": [{"part": "head", "point": [x, y]}, {"part": "torso", "point": [x, y]}], '
    '"points": {"positive": [[x, y]], "negative": [[x, y]]}, '
    '"occlusion_relations": [{"other_id": "character_2", "relation": "occludes"}]}], '
    '"exclude": [{"bbox_2d": [x1, y1, x2, y2], "label": "type"}]}. '
    "relation is one of occludes, occluded_by, or overlaps. "
    "bbox_2d and points use relative coordinates in [0, 1000], "
    "x1 y1 is top-left and x2 y2 is bottom-right. "
    "Visible-part points and positive points must lie inside that character bbox. "
    "No markdown, no explanation."
)


# ---------------------------------------------------------------------------
# 集中式設定（支援比例尺正規化與 JSON Profile）
# ---------------------------------------------------------------------------
class PipelineConfig(BaseModel):
    """所有可調參數的集中管理，優先使用比例而非絕對像素。"""

    # 偵測與精修門檻
    score_threshold: float = Field(default=0.30, ge=0.0, le=1.0)
    refine_threshold: float = Field(default=0.30, ge=0.0, le=1.0)
    box_nms_iou: float = Field(default=0.80, ge=0.0, le=1.0)
    mask_nms_iou: float = Field(default=0.50, ge=0.0, le=1.0)
    max_candidates: int = Field(default=20, ge=1)
    min_instance_area_ratio: float = Field(default=0.015, ge=0.0, le=1.0)

    # 非典型畫風低分驗證
    low_score_floor: float = Field(default=0.08, ge=0.0, le=1.0)
    low_score_min_area_ratio: float = Field(default=0.05, ge=0.0, le=1.0)
    low_score_min_inside: float = Field(default=0.85, ge=0.0, le=1.0)
    large_residual_area_ratio: float = Field(default=0.08, ge=0.0, le=1.0)
    residual_reach_ratio: float = Field(default=0.15, ge=0.0, le=1.0)

    # 後處理開關（特定場景補丁預設關閉，提高泛用性）
    enable_overlap_split: bool = True
    enable_limb_fix: bool = False
    enable_hand_fix: bool = False
    enable_legacy_patches: bool = False  # 包含 _drop_corner_marks_legacy

    # 比例化幾何參數（相對於影像面積或對角線）
    work_max_side: int = Field(default=768, ge=256)
    hole_fill_max_area_ratio: float = Field(default=0.0005, ge=0.0)
    dilate_kernel_diag_ratio: float = Field(default=0.004, ge=0.001)
    core_radius_diag_ratio: float = Field(default=0.015, ge=0.002)
    min_seed_distance_width_ratio: float = Field(default=0.18, ge=0.05)

    # 色塊切分參數
    color_link_delta: int = Field(default=36, ge=1, le=255)
    core_min_area_ratio: float = Field(default=0.0007, ge=0.0)
    core_min_fraction: float = Field(default=0.12, ge=0.0, le=1.0)

    # 肢體／手部補正參數（啟用對應開關時生效）
    limb_lab_match: float = Field(default=22.0, ge=1.0)
    limb_min_gain_area_ratio: float = Field(default=0.0007, ge=0.0)
    limb_score_min: float = Field(default=0.35, ge=0.0, le=1.0)
    limb_own_cover: float = Field(default=0.40, ge=0.0, le=1.0)
    limb_other_cover: float = Field(default=0.15, ge=0.0, le=1.0)
    limb_anchor_share: float = Field(default=0.55, ge=0.0, le=1.0)
    hand_gap_area_ratio: float = Field(default=0.0003, ge=0.0)
    outline_lightness: float = Field(default=100.0, ge=0.0, le=255.0)
    outline_reach_diag_ratio: float = Field(default=0.002, ge=0.001)
    hand_min_area_ratio: float = Field(default=0.002, ge=0.0)
    hand_max_area_ratio: float = Field(default=0.03, ge=0.0)
    hand_min_lightness: float = Field(default=185.0, ge=0.0, le=255.0)
    hand_score_min: float = Field(default=0.85, ge=0.0, le=1.0)
    hand_palm_ratio: float = Field(default=0.16, ge=0.01)
    hand_finger_share: float = Field(default=0.10, ge=0.0)
    hand_wrist_cos: float = Field(default=0.70, ge=-1.0, le=1.0)
    hand_wrist_match: float = Field(default=30.0, ge=1.0)
    hand_min_votes_area_ratio: float = Field(default=0.00005, ge=0.0)
    hand_vote_share: float = Field(default=0.55, ge=0.0, le=1.0)

    # Alpha 輸出與背景修補
    alpha_low: int = Field(default=16, ge=0, le=255)
    alpha_high: int = Field(default=230, ge=0, le=255)
    inpaint_radius: int = Field(default=3, ge=1)
    preserve_original: bool = False

    # Qwen3-VL / SAM 2 裁切參數
    qwen_min_pixels: int = 256 * 32 * 32
    qwen_max_pixels: int = 1280 * 32 * 32
    qwen_max_new_tokens: int = 2048
    crop_pad_ratio: float = Field(default=0.10, ge=0.0, le=0.5)
    crop_max_side: int = Field(default=1024, ge=256)
    qwen_min_box_area_ratio: float = Field(default=0.008, ge=0.0, le=1.0)
    qwen_sample_points: int = Field(default=3, ge=1, le=9)
    qwen_max_prompt_points: int = Field(default=8, ge=1, le=12)
    qwen_max_visible_parts: int = Field(default=6, ge=1, le=12)
    qwen_min_box_cover: float = Field(default=0.25, ge=0.0, le=1.0)
    enable_mask_retry: bool = True
    mask_min_own_cover: float = Field(default=1.0, ge=0.0, le=1.0)
    mask_max_foreign_hits: int = Field(default=0, ge=0)
    mask_min_fg_cover: float = Field(default=0.72, ge=0.0, le=1.0)
    mask_max_exclude_leak: float = Field(default=0.08, ge=0.0, le=1.0)
    mask_max_conflict_ratio: float = Field(default=0.22, ge=0.0, le=1.0)
    crop_retry_pad_ratio: float = Field(default=0.22, ge=0.0, le=0.6)
    assign_conf_margin: float = Field(default=0.08, ge=0.0, le=1.0)
    # Mode B 重疊歸屬／雜點／邊緣處理（起始值，需用實圖調整）
    assign_logit_margin: float = Field(default=1.0, ge=0.0)
    limit_to_foreground: bool = True
    island_min_area_ratio: float = Field(default=0.0001, ge=0.0, le=1.0)
    matte_radius_diag_ratio: float = Field(default=0.002, ge=0.0005)
    refine_uncertain_diag_ratio: float = Field(default=0.008, ge=0.001)
    refine_core_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    exclude_protect_diag_ratio: float = Field(default=0.012, ge=0.0)
    debug_dir: Path | None = None


@dataclass
class ScaleMetrics:
    """依據原圖尺寸換算出的像素門檻。"""

    height: int
    width: int
    area: int
    diag: float
    hole_fill_max_area: int
    core_radius: int
    core_min_area: int
    hand_gap_area: int
    outline_reach: int
    limb_min_gain: int
    hand_min_votes: int
    small_kernel: int
    med_kernel: int
    uncertain_kernel: int

    @classmethod
    def from_shape(cls, height: int, width: int, cfg: PipelineConfig) -> "ScaleMetrics":
        area = height * width
        diag = math.hypot(width, height)

        def odd(value: float, minimum: int = 3) -> int:
            k = max(minimum, int(round(value)))
            return k if k % 2 == 1 else k + 1

        return cls(
            height=height,
            width=width,
            area=area,
            diag=diag,
            hole_fill_max_area=max(64, int(area * cfg.hole_fill_max_area_ratio)),
            core_radius=max(4, int(round(diag * cfg.core_radius_diag_ratio))),
            core_min_area=max(100, int(area * cfg.core_min_area_ratio)),
            hand_gap_area=max(32, int(area * cfg.hand_gap_area_ratio)),
            outline_reach=max(2, int(round(diag * cfg.outline_reach_diag_ratio))),
            limb_min_gain=max(100, int(area * cfg.limb_min_gain_area_ratio)),
            hand_min_votes=max(15, int(area * cfg.hand_min_votes_area_ratio)),
            small_kernel=odd(diag * cfg.dilate_kernel_diag_ratio, 3),
            med_kernel=odd(diag * cfg.dilate_kernel_diag_ratio * 1.6, 5),
            uncertain_kernel=odd(diag * cfg.refine_uncertain_diag_ratio, 3),
        )


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 10_000_000:
        return
    partial = dest.with_suffix(dest.suffix + ".part")
    print(f"下載 {dest.name}", flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": "portrait-cutout"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as handle:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
    except OSError as exc:
        partial.unlink(missing_ok=True)
        raise SystemExit(f"模型下載失敗：{url}\n{exc}") from exc
    if partial.stat().st_size < 10_000_000:
        partial.unlink(missing_ok=True)
        raise SystemExit(f"模型檔不完整：{dest.name}")
    partial.replace(dest)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values.astype(np.float32), -50, 50)))


def _spatial_map(tensor: np.ndarray) -> np.ndarray:
    """把 ONNX 輸出收成 (H, W)。多類別時取第 0 類。"""
    array = tensor
    while array.ndim > 2:
        array = array[0]
    if array.ndim != 2:
        raise RuntimeError(f"無法解讀分數圖形狀 {tensor.shape}")
    return array


def _vector_at(tensor: np.ndarray, y: int, x: int) -> np.ndarray:
    """讀取 NCHW 輸出在單一錨點的通道向量。"""
    if tensor.ndim != 4:
        raise RuntimeError(f"無法解讀向量形狀 {tensor.shape}")
    return np.asarray(tensor[0, :, y, x], dtype=np.float32)


def _iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def _mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    inter = int(np.logical_and(mask_a, mask_b).sum())
    if inter == 0:
        return 0.0
    union = int(np.logical_or(mask_a, mask_b).sum())
    return inter / union if union else 0.0


def _nms_boxes(
    boxes: list[tuple[float, float, float, float]],
    scores: list[float],
    iou_threshold: float,
) -> list[int]:
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    kept: list[int] = []
    while order:
        current = order.pop(0)
        kept.append(current)
        order = [i for i in order if _iou(boxes[current], boxes[i]) < iou_threshold]
    return kept


def _local_peaks(probs: np.ndarray, threshold: float, limit: int) -> list[tuple[float, int, int]]:
    padded = np.pad(probs, 1, mode="constant")
    center = padded[1:-1, 1:-1]
    is_max = np.ones(center.shape, dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            neighbor = padded[1 + dy : 1 + dy + center.shape[0], 1 + dx : 1 + dx + center.shape[1]]
            is_max &= center >= neighbor
    ys, xs = np.nonzero(is_max & (center >= threshold))
    if ys.size == 0:
        return []
    values = center[ys, xs]
    order = np.argsort(values)[::-1][:limit]
    return [(float(values[i]), int(ys[i]), int(xs[i])) for i in order]


def _distance_to_box(
    anchor_x: float,
    anchor_y: float,
    deltas: np.ndarray,
) -> tuple[float, float, float, float]:
    left, top, right, bottom = (float(v) for v in deltas[:4])
    x1, y1 = anchor_x - left, anchor_y - top
    x2, y2 = anchor_x + right, anchor_y + bottom
    return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)


def _dynamic_mask(
    proto: np.ndarray,
    kernel: np.ndarray,
    anchor_x: float,
    anchor_y: float,
    stride: int,
    mask_stride: int = 8,
) -> np.ndarray:
    """用 1×1 dynamic conv 把原型特徵組成單人機率圖。proto 為 (C, H, W)。"""
    channels, height, width = proto.shape
    in_channels = channels + 2
    hidden = 8
    sizes = [hidden * in_channels, hidden * hidden, hidden, hidden, hidden, 1]
    if int(kernel.size) != sum(sizes):
        raise RuntimeError(
            f"動態卷積權重長度 {int(kernel.size)}，預期 {sum(sizes)}（原型通道 {channels}）"
        )
    parts = np.split(kernel.astype(np.float32), np.cumsum(sizes)[:-1])
    weights, biases = parts[:3], parts[3:]
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    coord_x = xx * mask_stride
    coord_y = yy * mask_stride
    scale = float(stride * mask_stride)
    rel_x = (anchor_x - coord_x) / scale
    rel_y = (anchor_y - coord_y) / scale
    feat = np.concatenate([rel_x[None], rel_y[None], proto.astype(np.float32)], axis=0)
    layer_in = (in_channels, hidden, hidden)
    layer_out = (hidden, hidden, 1)
    current = feat
    for index, (weight_flat, bias_flat, in_ch, out_ch) in enumerate(
        zip(weights, biases, layer_in, layer_out, strict=True)
    ):
        weight = weight_flat.reshape(out_ch, in_ch)
        bias = bias_flat.reshape(out_ch)
        current = np.einsum("oi,ihw->ohw", weight, current) + bias[:, None, None]
        if index < 2:
            current = np.maximum(current, 0.0)
    return _sigmoid(current[0])


def _letterbox(
    image: Image.Image,
    width: int,
    height: int,
    pad_value: tuple[int, int, int],
) -> tuple[Image.Image, int, int, int, int]:
    scale = min(width / image.width, height / image.height)
    new_w = max(1, int(round(image.width * scale)))
    new_h = max(1, int(round(image.height * scale)))
    resized = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
    pad_w = (width - new_w) // 2
    pad_h = (height - new_h) // 2
    canvas = Image.new("RGB", (width, height), pad_value)
    canvas.paste(resized, (pad_w, pad_h))
    return canvas, pad_w, pad_h, new_w, new_h


def _resize_pad(
    image: Image.Image,
    size: int,
    pad_value: int | tuple[int, int, int],
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    scale = size / max(image.size)
    new_w = max(1, int(image.width * scale))
    new_h = max(1, int(image.height * scale))
    resized = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
    pad_w = (size - resized.width) // 2
    pad_h = (size - resized.height) // 2
    canvas = Image.new(image.mode, (size, size), pad_value)
    canvas.paste(resized, (pad_w, pad_h))
    top, bottom = pad_h, size - resized.height - pad_h
    left, right = pad_w, size - resized.width - pad_w
    return canvas, (top, bottom, left, right)


def _fixed_side(shape: tuple[object, ...], index: int, default: int) -> int:
    value = shape[index]
    if isinstance(value, int) and value > 0:
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return default


def _proto_chw(proto: np.ndarray) -> np.ndarray:
    array = proto[0] if proto.ndim == 4 else proto
    if array.ndim != 3:
        raise RuntimeError(f"無法解讀 mask_proto 形狀 {proto.shape}")
    if array.shape[0] > 64 and array.shape[-1] <= 64:
        array = np.transpose(array, (2, 0, 1))
    return array.astype(np.float32)


def _resize_longest(array: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    height, width = array.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return array, 1.0
    scale = max_side / float(longest)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    interp = cv2.INTER_NEAREST if array.dtype == bool else cv2.INTER_AREA
    src = array.astype(np.uint8) if array.dtype == bool else array
    resized = cv2.resize(src, (new_w, new_h), interpolation=interp)
    if array.dtype == bool:
        resized = resized > 0
    return resized, scale


@dataclass
class CharacterMask:
    score: float
    prob: np.ndarray
    box: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    name: str = ""
    front_score: int = 0
    seeds: list[tuple[float, float]] = field(default_factory=list)
    image: Image.Image | None = field(default=None, repr=False)
    logit: np.ndarray | None = field(default=None, repr=False)
    retry_count: int = 0
    quality_reasons: tuple[str, ...] = ()
    character_id: str = ""
    occludes_ids: tuple[str, ...] = ()


@dataclass
class VisiblePart:
    """Qwen 標出的可見部位點。"""

    name: str
    point: tuple[float, float]


@dataclass
class OcclusionRelation:
    """人物之間的前後遮擋。"""

    other_id: str
    relation: str
    part: str = ""


@dataclass
class QwenCharacter:
    """Qwen 對單一人物的語意定位。"""

    box: tuple[float, float, float, float]
    positive: list[tuple[float, float]] = field(default_factory=list)
    negative: list[tuple[float, float]] = field(default_factory=list)
    character_id: str = ""
    label: str = ""
    parts: list[VisiblePart] = field(default_factory=list)
    occlusions: list[OcclusionRelation] = field(default_factory=list)
    occludes_ids: tuple[str, ...] = ()


@dataclass
class MaskQuality:
    """單人遮罩的可重用品質分數。reasons 空白代表通過。"""

    own_hits: int
    own_total: int
    foreign_hits: int
    box_cover: float
    fg_cover: float
    exclude_leak: float
    conflict_ratio: float
    area_ratio: float
    reasons: tuple[str, ...] = ()

    @property
    def own_cover(self) -> float:
        if self.own_total <= 0:
            return 1.0
        return self.own_hits / float(self.own_total)

    @property
    def passed(self) -> bool:
        return not self.reasons

    def rank(self) -> tuple[float, float, int, float, float, float, float, float]:
        return (
            1.0 if self.passed else 0.0,
            self.own_cover,
            -self.foreign_hits,
            -self.conflict_ratio,
            -self.exclude_leak,
            self.fg_cover,
            self.box_cover,
            self.area_ratio,
        )


class SplitJob(BaseModel):
    """單張圖的分層任務。"""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    input_path: Path
    output_psd: Path
    mode: Literal["a", "b"] = "a"
    config: PipelineConfig = Field(default_factory=PipelineConfig)

    @field_validator("input_path")
    @classmethod
    def input_must_be_image(cls, path: Path) -> Path:
        resolved = path.expanduser().resolve()
        if not resolved.is_file():
            raise ValueError(f"找不到圖片：{resolved}")
        if resolved.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"不支援的格式：{resolved.suffix}")
        return resolved

    @field_validator("output_psd")
    @classmethod
    def normalize_output(cls, path: Path) -> Path:
        return path.expanduser().resolve()


class AnimeSegmenter:
    """RTMDet 實例分割加上 ISNet 邊緣精修。"""

    def __init__(self) -> None:
        _download(SEG_URL, MODEL_DIR / SEG_NAME)
        _download(REFINE_URL, MODEL_DIR / REFINE_NAME)
        self.session = InferenceSession(str(MODEL_DIR / SEG_NAME), providers=["CPUExecutionProvider"])
        self.refine_session = InferenceSession(
            str(MODEL_DIR / REFINE_NAME),
            providers=["CPUExecutionProvider"],
        )
        seg_input = self.session.get_inputs()[0]
        self.seg_input = seg_input.name
        self.seg_h = _fixed_side(tuple(seg_input.shape), 2, 640)
        self.seg_w = _fixed_side(tuple(seg_input.shape), 3, 640)
        refine_input = self.refine_session.get_inputs()[0]
        self.refine_input = refine_input.name
        self.refine_size = _fixed_side(tuple(refine_input.shape), 2, 1024)

    def detect(
        self,
        image: Image.Image,
        score_threshold: float,
        cfg: PipelineConfig,
    ) -> list[CharacterMask]:
        rgb = image.convert("RGB")
        canvas, pad_w, pad_h, content_w, content_h = _letterbox(
            rgb, self.seg_w, self.seg_h, (114, 114, 114)
        )
        array = np.asarray(canvas)[:, :, ::-1].astype(np.float32)
        mean = np.array([123.675, 116.28, 103.53], np.float32)
        std = np.array([58.395, 57.12, 57.375], np.float32)
        blob = ((array - mean) / std).transpose(2, 0, 1)[None]
        names = [item.name for item in self.session.get_outputs()]
        outputs = dict(zip(names, self.session.run(names, {self.seg_input: blob}), strict=True))
        if "mask_proto" not in outputs:
            raise RuntimeError(f"分割模型缺少 mask_proto，輸出為：{', '.join(names)}")
        proto = _proto_chw(outputs["mask_proto"])

        candidates: list[tuple[float, int, int, int, tuple[float, float, float, float], np.ndarray]] = []
        for stride in STRIDES:
            score_key = f"scores.stride{stride}"
            box_key = f"bboxes.stride{stride}"
            coeff_key = f"coeffs.stride{stride}"
            if score_key not in outputs:
                continue
            peaks = _local_peaks(_sigmoid(_spatial_map(outputs[score_key])), score_threshold, cfg.max_candidates)
            for score, row, col in peaks:
                anchor_x = col * stride
                anchor_y = row * stride
                box = _distance_to_box(anchor_x, anchor_y, _vector_at(outputs[box_key], row, col))
                kernel = _vector_at(outputs[coeff_key], row, col)
                candidates.append((score, stride, row, col, box, kernel))
        if not candidates:
            return []

        candidates.sort(key=lambda item: item[0], reverse=True)
        candidates = candidates[: cfg.max_candidates]
        keep = _nms_boxes([item[4] for item in candidates], [item[0] for item in candidates], cfg.box_nms_iou)
        chosen = [candidates[index] for index in keep]

        mask_threshold = cfg.score_threshold
        detected: list[CharacterMask] = []
        binaries: list[np.ndarray] = []
        for score, stride, row, col, box, kernel in chosen:
            coarse = _dynamic_mask(proto, kernel, col * stride, row * stride, stride)
            prob = _prob_to_image(coarse, rgb.size, pad_w, pad_h, content_w, content_h, self.seg_w, self.seg_h)
            binary = prob >= mask_threshold
            if binaries and any(_mask_iou(binary, previous) >= cfg.mask_nms_iou for previous in binaries):
                continue
            if int(binary.sum()) < cfg.min_instance_area_ratio * prob.size:
                continue
            binaries.append(binary)
            x1 = (box[0] - pad_w) * rgb.width / content_w
            y1 = (box[1] - pad_h) * rgb.height / content_h
            x2 = (box[2] - pad_w) * rgb.width / content_w
            y2 = (box[3] - pad_h) * rgb.height / content_h
            detected.append(CharacterMask(score=score, prob=prob, box=(x1, y1, x2, y2)))
        return detected

    def refine(self, image: Image.Image, coarse: Image.Image) -> np.ndarray:
        rgb = image.convert("RGB")
        img_pad, (top, bottom, left, right) = _resize_pad(rgb, self.refine_size, (0, 0, 0))
        mask_pad, _pads = _resize_pad(coarse.convert("L"), self.refine_size, 0)
        img_np = np.asarray(img_pad).astype(np.float32) / 255.0
        seg_np = np.asarray(mask_pad).astype(np.float32) / 255.0
        blob = np.concatenate([img_np.transpose(2, 0, 1), seg_np[None]], axis=0)[None]
        logits = self.refine_session.run(None, {self.refine_input: blob})[0][0, 0]
        prob = _sigmoid(logits)
        cropped = prob[top : self.refine_size - bottom, left : self.refine_size - right]
        resized = Image.fromarray(np.clip(cropped * 255.0, 0, 255).astype(np.uint8))
        resized = resized.resize(rgb.size, Image.Resampling.BILINEAR)
        return np.asarray(resized, dtype=np.float32) / 255.0


def _prob_to_image(
    prob: np.ndarray,
    size: tuple[int, int],
    pad_w: int,
    pad_h: int,
    content_w: int,
    content_h: int,
    seg_w: int,
    seg_h: int,
) -> np.ndarray:
    mask = Image.fromarray(np.clip(prob * 255.0, 0, 255).astype(np.uint8))
    mask = mask.resize((seg_w, seg_h), Image.Resampling.BILINEAR)
    mask = mask.crop((pad_w, pad_h, pad_w + content_w, pad_h + content_h))
    mask = mask.resize(size, Image.Resampling.BILINEAR)
    return np.asarray(mask, dtype=np.float32) / 255.0


def _foreground_alpha(image: Image.Image) -> np.ndarray:
    from rembg import remove
    from remove_bg import get_session

    cut = remove(image.convert("RGB"), session=get_session("isnet-anime"))
    if not isinstance(cut, Image.Image):
        cut = Image.fromarray(np.asarray(cut))
    return np.asarray(cut.convert("RGBA").resize(image.size))[..., 3]


def _absorb_residual(
    chars: list[CharacterMask],
    foreground: np.ndarray,
    image: Image.Image,
    segmenter: AnimeSegmenter,
    cfg: PipelineConfig,
    metrics: ScaleMetrics,
    allow_new_instances: bool = True,
) -> list[CharacterMask]:
    height, width = foreground.shape
    image_area = height * width
    covered = np.zeros((height, width), dtype=bool)
    for char in chars:
        covered |= char.prob >= cfg.refine_threshold
    residual = ((foreground > 128) & ~covered).astype(np.uint8)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(residual, connectivity=8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (metrics.small_kernel, metrics.small_kernel))
    dilated = [cv2.dilate((char.prob >= cfg.refine_threshold).astype(np.uint8), kernel) > 0 for char in chars]
    mask_dist = []
    for char in chars:
        marker = np.where(char.prob >= cfg.refine_threshold, 0, 1).astype(np.uint8)
        mask_dist.append(cv2.distanceTransform(marker, cv2.DIST_L2, 5))
    large_area = int(cfg.large_residual_area_ratio * image_area)
    grown_kernel = np.ones((metrics.med_kernel * 2 - 1, metrics.med_kernel * 2 - 1), np.uint8)
    grown: list[CharacterMask] = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        component = labels == label
        if not dilated:
            continue
        overlaps = [int(np.count_nonzero(component & zone)) for zone in dilated]
        touching = [index for index, overlap in enumerate(overlaps) if overlap > 0]
        if not touching:
            continue
        if allow_new_instances and max(overlaps) * 2 < area:
            continue
        cx = min(max(int(round(float(centroids[label][0]))), 0), width - 1)
        cy = min(max(int(round(float(centroids[label][1]))), 0), height - 1)
        best = min(touching, key=lambda index: float(mask_dist[index][cy, cx]))
        if area >= large_area and allow_new_instances:
            print(f"殘差補上人物，面積 {area}", flush=True)
            coarse = Image.fromarray(component.astype(np.uint8) * 255)
            prob = segmenter.refine(image, coarse)
            keep = cv2.dilate(component.astype(np.uint8), grown_kernel) > 0
            grown.append(CharacterMask(score=0.0, prob=np.where(keep, prob, 0.0)))
            continue
        if not allow_new_instances:
            if len(touching) != 1:
                continue
            extra = np.where(component, foreground.astype(np.float32) / 255.0, 0.0)
            chars[touching[0]].prob = np.maximum(chars[touching[0]].prob, extra)
            continue
        adjacent = component & dilated[best]
        extra = np.where(adjacent, foreground.astype(np.float32) / 255.0, 0.0)
        chars[best].prob = np.maximum(chars[best].prob, extra)
    chars.extend(grown)
    return chars


def _inherit_semantics(prepared: list[CharacterMask], sources: list[CharacterMask]) -> None:
    unused = list(sources)
    for char in prepared:
        if not unused:
            break
        match = max(
            unused,
            key=lambda src: (
                sum(1 for seed in char.seeds if seed in src.seeds),
                _iou(char.box, src.box),
            ),
        )
        unused.remove(match)
        char.character_id = match.character_id
        char.occludes_ids = match.occludes_ids
        if not char.seeds:
            char.seeds = list(match.seeds)


def _character_seeds(char: CharacterMask) -> list[tuple[float, float]]:
    if char.seeds:
        return list(char.seeds)
    point = _deepest_point(char.prob >= 0.5)
    if point is None:
        return []
    return [(float(point[0]), float(point[1]))]


def _assign_exclusive(chars: list[CharacterMask], cfg: PipelineConfig) -> list[CharacterMask]:
    if not chars:
        return []
    probs = np.stack([char.prob for char in chars], axis=0)
    confs = np.stack([_assignment_confidence(char, cfg) for char in chars], axis=0)
    peak = probs.max(axis=0)
    valid = peak >= cfg.refine_threshold
    claimed = probs >= cfg.refine_threshold
    contested = claimed.sum(axis=0) >= 2
    seed_dist = []
    support = []
    height, width = peak.shape
    for char in chars:
        seeds = _character_seeds(char)
        marker = np.ones(peak.shape, dtype=np.uint8)
        for px, py in seeds:
            x = min(max(int(round(px)), 0), width - 1)
            y = min(max(int(round(py)), 0), height - 1)
            marker[y, x] = 0
        if not seeds:
            marker[char.prob >= cfg.refine_threshold] = 0
        seed_dist.append(cv2.distanceTransform(marker, cv2.DIST_L2, 5))
        support.append(_seed_component(char.prob >= cfg.refine_threshold, seeds))
    distances = np.stack(seed_dist, axis=0)
    supports = np.stack(support, axis=0)
    distances = np.where(claimed, distances, np.inf)
    winner = np.full(peak.shape, -1, dtype=np.int32)
    sole = claimed.sum(axis=0) == 1
    winner = np.where(sole, np.argmax(claimed, axis=0), winner)

    if np.any(contested):
        masked_conf = np.where(claimed, confs, -np.inf)
        best_conf = masked_conf.max(axis=0)
        best_idx = np.argmax(masked_conf, axis=0)
        ordered_conf = np.sort(masked_conf, axis=0)
        second_conf = ordered_conf[-2]
        delta = np.zeros_like(best_conf)
        valid_pair = contested & np.isfinite(best_conf) & np.isfinite(second_conf)
        np.subtract(best_conf, second_conf, out=delta, where=valid_pair)
        confident = valid_pair & (delta >= cfg.assign_conf_margin)
        winner = np.where(confident, best_idx, winner)

        undecided = contested & (winner < 0)
        if np.any(undecided):
            id_to_index = {
                char.character_id: index
                for index, char in enumerate(chars)
                if char.character_id
            }
            front = np.zeros_like(claimed)
            for index, char in enumerate(chars):
                targets = [
                    id_to_index[other_id]
                    for other_id in char.occludes_ids
                    if other_id in id_to_index
                ]
                if not targets:
                    continue
                covers_other = np.zeros(peak.shape, dtype=bool)
                covered_by_other = np.zeros(peak.shape, dtype=bool)
                for other in targets:
                    covers_other |= claimed[other]
                for other_index, other in enumerate(chars):
                    if char.character_id and char.character_id in other.occludes_ids:
                        covered_by_other |= claimed[other_index]
                front[index] = claimed[index] & covers_other & ~covered_by_other
            unique_front = undecided & (front.sum(axis=0) == 1)
            winner = np.where(unique_front, np.argmax(front, axis=0), winner)

        undecided = contested & (winner < 0)
        support_count = (supports & claimed).sum(axis=0)
        unique_support = undecided & (support_count == 1)
        winner = np.where(unique_support, np.argmax(supports & claimed, axis=0), winner)

        still = contested & (winner < 0)
        supported_claim = claimed & supports
        multi_support = still & (supported_claim.sum(axis=0) >= 2)
        support_dist = np.where(supported_claim, distances, np.inf)
        winner = np.where(multi_support, np.argmin(support_dist, axis=0), winner)
        # 信心接近且沒有語意佐證的爭議像素保持未決，不硬分給最近種子。

    kept: list[CharacterMask] = []
    min_area = cfg.min_instance_area_ratio * peak.size * 0.25
    for index, char in enumerate(chars):
        owned = (winner == index) & valid
        seeds = _character_seeds(char)
        owns_seed = _mask_point_hits(owned, seeds)
        if int(owned.sum()) < min_area and owns_seed == 0:
            continue
        if int(owned.sum()) == 0:
            continue
        char.prob = np.where(owned, char.prob, 0.0).astype(np.float32)
        if char.logit is not None:
            char.logit = np.where(owned, char.logit, -32.0).astype(np.float32)
        char.front_score += int(np.count_nonzero(owned & contested))
        ys, xs = np.nonzero(owned)
        char.box = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
        kept.append(char)
    named = sorted(kept, key=lambda char: (char.box[0], char.box[1]))
    for index, char in enumerate(named, start=1):
        char.name = f"人物{index}"
    return sorted(
        kept,
        key=lambda char: (
            len(char.occludes_ids),
            char.front_score,
            -int((char.prob > 0).sum()),
        ),
    )


def _anchored_region(mask: np.ndarray, seeds: list[tuple[float, float]]) -> np.ndarray:
    """Only components actually containing a supplied point; no fallback."""
    _, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    selected = set()
    h, w = mask.shape
    for px, py in seeds:
        x, y = int(round(px)), int(round(py))
        if 0 <= x < w and 0 <= y < h and labels[y, x] > 0:
            selected.add(int(labels[y, x]))
    return np.isin(labels, list(selected)) if selected else np.zeros_like(mask, dtype=bool)


def _assign_visible_ownership(
    chars: list[CharacterMask], cfg: PipelineConfig,
) -> tuple[list[CharacterMask], np.ndarray]:
    """Mode B: preserve uncertain pixels, never let global depth or distance force ownership.

    Scores from separately prompted SAM masks are not calibrated probabilities.
    The configured margin is a heuristic, not a guarantee of correctness.
    """
    if not chars:
        raise ValueError("No character masks")
    probs = np.stack([c.prob for c in chars])
    claimed = probs >= 0.5
    counts = claimed.sum(axis=0)
    winner = np.full(counts.shape, -1, dtype=np.int32)
    winner[counts == 1] = np.argmax(claimed, axis=0)[counts == 1]
    contested = counts > 1
    if len(chars) > 1 and np.any(contested):
        # 比較 logit，不比 sigmoid 機率：高信心時機率會飽和，差距永遠過不了門檻。
        confidence = np.stack([
            c.logit if c.logit is not None else (c.prob - 0.5) * 16.0 for c in chars
        ])
        confidence = np.where(claimed, confidence, -1e9)
        best = np.argmax(confidence, axis=0)
        top = np.sort(confidence, axis=0)[-2:]
        strong = contested & ((top[1] - top[0]) > cfg.assign_logit_margin)
        winner[strong] = best[strong]
    # Semantic anchors are not a region mask. Check each exact pixel for
    # disagreement, including a point claimed only by a different person.
    anchors: dict[tuple[int, int], set[int]] = {}
    h, w = winner.shape
    for i, char in enumerate(chars):
        for px, py in char.seeds:
            x, y = int(round(px)), int(round(py))
            if 0 <= x < w and 0 <= y < h and counts[y, x] > 0:
                anchors.setdefault((y, x), set()).add(i)
    for (y, x), ids in anchors.items():
        if len(ids) == 1:
            i = next(iter(ids))
            # A point can break a close tie, but should not override a strong
            # contradictory model decision. Flag that contradiction instead.
            if claimed[i, y, x] and winner[y, x] in (-1, i):
                winner[y, x] = i
            else:
                winner[y, x] = -1
        else:
            winner[y, x] = -1
    unresolved = (counts > 0) & (winner < 0)
    kept = []
    for i, char in enumerate(chars):
        owned = winner == i
        if not np.any(owned):
            print(f"人物 {char.character_id or i + 1} 無可確認像素", flush=True)
            continue
        # Keep assignment separate from matting confidence: no second threshold
        # or cross-person transfer is allowed to change the chosen ownership.
        char.prob = owned.astype(np.float32)
        if char.logit is not None:
            char.logit = np.where(owned, char.logit, -32.0).astype(np.float32)
        ys, xs = np.nonzero(owned)
        char.box = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
        kept.append(char)
    kept.sort(key=lambda c: (c.box[0], c.box[1]))
    for i, char in enumerate(kept, 1):
        char.name = f"人物{i}"
    return kept, unresolved


def _limit_to_foreground(
    chars: list[CharacterMask], foreground: np.ndarray, kernel_size: int,
) -> None:
    """歸屬前去掉跑到背景的遮罩。前景模型明顯漏掉整個人時不套用。"""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    allow = cv2.dilate((foreground > 16).astype(np.uint8), kernel) > 0
    for char in chars:
        claimed = char.prob >= 0.5
        if not np.any(claimed) or allow[claimed].mean() < 0.5:
            continue
        char.prob = np.where(allow, char.prob, 0.0).astype(np.float32)
        if char.logit is not None:
            char.logit = np.where(allow, char.logit, -32.0).astype(np.float32)


def _remove_islands(chars: list[CharacterMask], min_area: int, shape: tuple[int, int]) -> np.ndarray:
    """移出不含正點的小碎塊（最大塊一律保留），回傳移出的像素。"""
    removed = np.zeros(shape, dtype=bool)
    for char in chars:
        owned = char.prob > 0
        count, labels, stats, _ = cv2.connectedComponentsWithStats(owned.astype(np.uint8), connectivity=8)
        if count <= 2:
            continue
        drop = stats[:, cv2.CC_STAT_AREA] < min_area
        drop[0] = False
        drop[1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))] = False
        for px, py in char.seeds:
            x, y = int(round(px)), int(round(py))
            if 0 <= x < owned.shape[1] and 0 <= y < owned.shape[0]:
                drop[labels[y, x]] = False
        take = drop[labels]
        removed |= take
        char.prob = np.where(take, 0.0, char.prob).astype(np.float32)
    return removed


def _nearest_index(sources: np.ndarray) -> np.ndarray:
    """每個像素回傳最近 sources 像素的一維索引。"""
    _, labels = cv2.distanceTransformWithLabels(
        (~sources).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_5, labelType=cv2.DIST_LABEL_PIXEL,
    )
    lookup = np.zeros(int(labels.max()) + 1, dtype=np.int64)
    lookup[labels[sources]] = np.flatnonzero(sources)
    return lookup[labels]


def _matte_layers(
    rgb: np.ndarray,
    chars: list[CharacterMask],
    unresolved: np.ndarray,
    fringe: np.ndarray,
    radius: int,
) -> list[Image.Image]:
    """只處理人物與背景的交界帶：估 alpha 並去背景色。

    人物內部、人物之間的分界、待確認像素都不重畫。
    交界帶顏色無法用「前景＋背景混色」解釋時（例如黑色描線），保留原色與硬邊。
    """
    owners = np.zeros(rgb.shape[:2], dtype=np.int32)
    for index, char in enumerate(chars, start=1):
        owners[char.prob > 0] = index
    union = owners > 0
    color = rgb.copy()
    alpha = union.astype(np.float32)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
    core = cv2.erode(union.astype(np.uint8), kernel) > 0
    # 細髮絲、手指侵蝕後沒有核心，視為確定前景，避免整條消失。
    thin = union & ~(cv2.dilate(core.astype(np.uint8), kernel) > 0)
    sure_fg = core | thin
    sure_bg = ~(cv2.dilate((union | fringe).astype(np.uint8), kernel) > 0) & ~unresolved
    if np.any(sure_fg) and np.any(sure_bg):
        band = ~sure_fg & ~sure_bg & ~unresolved
        fg_at = _nearest_index(sure_fg)[band]
        bg_at = _nearest_index(sure_bg)[band]
        flat = rgb.reshape(-1, 3).astype(np.float32)
        pixel = rgb[band].astype(np.float32)
        front, back = flat[fg_at], flat[bg_at]
        span = front - back
        length = (span * span).sum(axis=1)
        mix = np.clip(((pixel - back) * span).sum(axis=1) / np.maximum(length, 1.0), 0.0, 1.0)
        residual = np.linalg.norm(pixel - back - mix[:, None] * span, axis=1)
        reliable = (length > 30.0**2) & (residual < 25.0)
        hard = (union | fringe)[band].astype(np.float32)
        value = np.where(reliable, mix, hard)
        value[value < 0.04] = 0.0
        value[value > 0.96] = 1.0
        alpha[band] = value
        # 半透明像素改用鄰近人物內部色，移除混入的背景色。
        soft = reliable & (value > 0.0) & (value < 1.0)
        color[band] = np.where(soft[:, None], front, pixel).astype(np.uint8)
        nearest_owner = owners.reshape(-1)[_nearest_index(union)[band]]
        owners[band] = np.where(value > 0, nearest_owner, 0)
    result = []
    for index in range(1, len(chars) + 1):
        layer_alpha = np.where(owners == index, np.round(alpha * 255.0), 0).astype(np.uint8)
        result.append(Image.fromarray(np.dstack([color, layer_alpha]), mode="RGBA"))
    return result


def _recover_unassigned_foreground(
    chars: list[CharacterMask],
    foreground: np.ndarray,
    cfg: PipelineConfig,
) -> int:
    """沿已分好的遮罩或語意正點，找回未分配的可見前景。"""
    height, width = foreground.shape
    unassigned = foreground > 128
    for char in chars:
        unassigned &= char.prob == 0
    if not np.any(unassigned) or not cfg.residual_reach_ratio:
        return 0

    count, labels = cv2.connectedComponents(unassigned.astype(np.uint8), connectivity=8)
    nearest = np.full(foreground.shape, np.inf, dtype=np.float32)
    owners = np.zeros(foreground.shape, dtype=np.int32)
    support_count = np.zeros(count, dtype=np.int32)
    kernel = np.ones((3, 3), dtype=np.uint8)
    candidates: list[tuple[int, np.ndarray, np.ndarray]] = []
    for index, char in enumerate(chars, start=1):
        body = (char.prob > 0).astype(np.uint8)
        if not np.any(body):
            continue
        # 只接受與本層相接，或有本人的 Qwen 正點佐證的連通區。
        touch = cv2.dilate(body, kernel) != 0
        supported = np.zeros(count, dtype=bool)
        supported[labels[touch]] = True
        for px, py in char.seeds:
            x, y = round(px), round(py)
            if 0 <= x < width and 0 <= y < height and labels[y, x] != 0:
                supported[labels[y, x]] = True
                body[y, x] = 1
        supported[0] = False
        if not np.any(supported):
            continue
        support_count[supported] += 1
        candidates.append((index, body, supported))

    for index, body, supported in candidates:
        char = chars[index - 1]
        x1, y1, x2, y2 = char.box
        reach = max(math.sqrt(2), cfg.residual_reach_ratio * math.hypot(
            x2 - x1 + 1, y2 - y1 + 1,
        ))
        distance = cv2.distanceTransform(1 - body, cv2.DIST_L2, cv2.DIST_MASK_5)
        unique = support_count[labels] == 1 if len(chars) >= 2 else supported[labels]
        take = supported[labels] & unique & (distance <= reach) & (distance < nearest)
        owners[take] = index
        nearest[take] = distance[take]

    for index, char in enumerate(chars, start=1):
        take = owners == index
        char.prob[take] = foreground[take].astype(np.float32) / 255.0
    return int(np.count_nonzero(owners))


def _cutout(rgb: np.ndarray, prob: np.ndarray, cfg: PipelineConfig) -> Image.Image:
    alpha = np.clip(prob * 255.0, 0, 255).astype(np.uint8)
    alpha = harden_alpha(alpha, cfg.alpha_low, cfg.alpha_high)
    # 半透明邊緣下方保留原圖色；疊回時上層也必須用同一個 RGB。
    return Image.fromarray(np.dstack([rgb, alpha]), mode="RGBA")


def _inpaint_background(
    rgb: np.ndarray,
    alphas: list[np.ndarray],
    cfg: PipelineConfig,
) -> Image.Image:
    covered = np.zeros(rgb.shape[:2], dtype=bool)
    for alpha in alphas:
        covered |= alpha > 0
    # 外擴後再補，避免人物邊緣色殘留在背景，或被 inpaint 當成取樣來源。
    size = cfg.inpaint_radius * 2 + 1
    covered = cv2.dilate(
        covered.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)),
    ) > 0
    if np.all(covered):
        # 全張都被遮住，沒有任何可供補背景的原始像素。
        return Image.new("RGBA", (rgb.shape[1], rgb.shape[0]))
    plate = rgb
    if np.any(covered):
        mask = covered.astype(np.uint8)
        filled = cv2.inpaint(rgb, mask, cfg.inpaint_radius, cv2.INPAINT_TELEA)
        plate = np.where(covered[..., None], filled, rgb)
    alpha = np.full(rgb.shape[:2], 255, dtype=np.uint8)
    return Image.fromarray(np.dstack([plate, alpha]), mode="RGBA")


def _preserve_layers(
    source: Image.Image,
    characters: list[CharacterMask],
) -> tuple[Image.Image, list[Image.Image]]:
    """用互斥歸屬拆原圖 RGBA；分割機率不充當輸出 alpha。"""
    rgba = np.asarray(source)
    owners = np.zeros(rgba.shape[:2], dtype=np.int32)
    # 輸入由下到上；萬一後處理留下重疊，保留最上層，避免重複套用 alpha。
    for index, character in enumerate(characters, start=1):
        owners[character.prob > 0] = index

    def layer(index: int) -> Image.Image:
        pixels = np.where((owners == index)[..., None], rgba, np.uint8(0))
        return Image.fromarray(pixels)

    return layer(0), [layer(index) for index in range(1, len(characters) + 1)]


def _log_composite(
    source: Image.Image,
    layers: list[tuple[str, Image.Image]],
    *,
    preserve_original: bool,
) -> None:
    composite = Image.new("RGBA", source.size)
    for _, layer in layers:
        composite.alpha_composite(layer)
    original = np.asarray(source)
    result = np.asarray(composite)
    alpha_diff = original[..., 3] != result[..., 3]
    rgb_diff = np.any(original[..., :3] != result[..., :3], axis=2)
    different = np.count_nonzero(alpha_diff | (rgb_diff & (original[..., 3] > 0)))
    label = "保真圖層" if preserve_original else "圖層"
    print(f"{label}疊回原圖：差異 {different} / {alpha_diff.size} 像素（不比較全透明 RGB）")


def _save_psd(
    path: Path,
    layers: list[tuple[str, Image.Image]],
    *,
    original: Image.Image | None = None,
) -> None:
    from psd_tools import PSDImage

    preview = original
    if preview is not None and preview.getchannel("A").getextrema()[0] == 255:
        preview = None
    if preview is None:
        psd = PSDImage.new(mode="RGBA", size=layers[0][1].size)
    else:
        psd = PSDImage.frompil(preview)
    for name, image in layers:
        layer = psd.create_pixel_layer(image.convert("RGBA"), name="layer")
        layer.name = name
    if preview is not None:
        # PSD 規格：負的圖層數表示第一個合成 alpha 通道為畫布透明度。
        info = psd._record.layer_and_mask_information.layer_info
        info.layer_count = -len(layers)
    path.parent.mkdir(parents=True, exist_ok=True)
    psd.save(path)


def _save_clip(psd_path: Path, clip_path: Path) -> list[str]:
    import clipparse
    from clipparse_tools.psd_to_clip import convert

    convert(str(psd_path), str(clip_path), paper=False, verbose=False)
    problems = clipparse.validate(str(clip_path))
    if problems:
        return [str(item) for item in problems]
    document = clipparse.ClipFile()
    document.load(str(clip_path))
    names = [layer.name for layer in document.layers if not layer.is_group]
    print("CLIP 由下到上：" + "、".join(names), flush=True)
    return []


def _default_psd(
    src: Path,
    mode: str = "a",
    *,
    preserve_original: bool = False,
) -> Path:
    suffix = "" if mode == "a" else "_b_ownership"
    if preserve_original:
        suffix += "_preserve"
    return ROOT / "output" / f"{src.stem}{suffix}.psd"


def _fill_holes(mask: np.ndarray, max_area: int) -> np.ndarray:
    """補上不接觸畫布邊緣且小於 max_area 的破洞。"""
    inverse = np.where(mask, np.uint8(0), np.uint8(1))
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(inverse, connectivity=8)
    filled = mask.copy()
    height, width = mask.shape
    for label in range(1, count):
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        box_w = int(stats[label, cv2.CC_STAT_WIDTH])
        box_h = int(stats[label, cv2.CC_STAT_HEIGHT])
        touches_border = x == 0 or y == 0 or x + box_w >= width or y + box_h >= height
        if not touches_border and int(stats[label, cv2.CC_STAT_AREA]) <= max_area:
            filled[labels == label] = True
    return filled


def _geodesic(foreground: np.ndarray, seed: np.ndarray) -> np.ndarray:
    """前景遮罩裡，每個像素走到種子的步數。到不了的位置是 -1。"""
    height, width = foreground.shape
    dist = np.full((height, width), -1, np.int32)
    queue: deque[tuple[int, int]] = deque()
    ys, xs = np.nonzero(seed)
    for y, x in zip(ys.tolist(), xs.tolist(), strict=True):
        dist[y, x] = 0
        queue.append((y, x))
    while queue:
        y, x = queue.popleft()
        step = int(dist[y, x]) + 1
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < height and 0 <= nx < width and foreground[ny, nx] and dist[ny, nx] < 0:
                dist[ny, nx] = step
                queue.append((ny, nx))
    return dist


def _color_components(foreground: np.ndarray, rgb: np.ndarray, color_link: int) -> np.ndarray:
    """前景裡顏色相近的相鄰像素結成一塊。建議傳入縮小後的工作影像以確保效能。"""
    height, width = foreground.shape
    labels = np.zeros((height, width), np.int32)
    visited = ~foreground
    current = 0
    ys, xs = np.nonzero(foreground)
    for y0, x0 in zip(ys.tolist(), xs.tolist(), strict=True):
        if visited[y0, x0]:
            continue
        current += 1
        queue: deque[tuple[int, int]] = deque([(y0, x0)])
        visited[y0, x0] = True
        labels[y0, x0] = current
        while queue:
            y, x = queue.popleft()
            red, green, blue = (int(rgb[y, x, 0]), int(rgb[y, x, 1]), int(rgb[y, x, 2]))
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if ny < 0 or nx < 0 or ny >= height or nx >= width or visited[ny, nx]:
                    continue
                gap = (
                    abs(int(rgb[ny, nx, 0]) - red)
                    + abs(int(rgb[ny, nx, 1]) - green)
                    + abs(int(rgb[ny, nx, 2]) - blue)
                )
                if gap > color_link:
                    continue
                visited[ny, nx] = True
                labels[ny, nx] = current
                queue.append((ny, nx))
    return labels


def _drop_corner_marks_legacy(region: np.ndarray, rgb: np.ndarray, seed_xy: tuple[float, float]) -> np.ndarray:
    """（舊版補丁，預設關閉）拿掉離人物種子很遠、貼在畫面上緣的粉紅對話框。"""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue = hsv[..., 0]
    pink = ((hue >= 145) | (hue <= 8)) & (hsv[..., 1] > 70) & (hsv[..., 2] > 150) & region
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(pink.astype(np.uint8), connectivity=8)
    drop = np.zeros(region.shape, dtype=bool)
    height, width = region.shape
    min_dist = math.hypot(width, height) * 0.08
    min_area = int(height * width * 0.0001)
    seed_x, seed_y = seed_xy
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        center_x = float(centroids[label, 0])
        center_y = float(centroids[label, 1])
        if area < min_area or center_y > height * 0.22:
            continue
        if (center_x - seed_x) ** 2 + (center_y - seed_y) ** 2 < min_dist**2:
            continue
        drop[labels == label] = True
    if not np.any(drop):
        return region
    drop = cv2.dilate(drop.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    drop &= np.arange(height)[:, None] < int(height * 0.30)
    return region & ~drop


def _split_thick_pieces(labels: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    """一塊顏色同時包住兩個人時，從較厚的兩個核心沿細頸切開。"""
    height, width = labels.shape
    area_total = height * width
    diag = math.hypot(width, height)
    core_radius = max(2.5, diag * 0.004)
    core_min_area = max(80, int(area_total * cfg.core_min_area_ratio))

    pieces = labels.copy()
    next_id = int(pieces.max()) + 1
    areas = np.bincount(labels.ravel())
    for label in range(1, areas.size):
        area = int(areas[label])
        if area < core_min_area * 2:
            continue
        component = labels == label
        distance = cv2.distanceTransform(component.astype(np.uint8), cv2.DIST_L2, 3)
        count, cores, stats, centroids = cv2.connectedComponentsWithStats((distance >= core_radius).astype(np.uint8), 8)
        minimum = max(core_min_area, int(area * cfg.core_min_fraction))
        big = [index for index in range(1, count) if int(stats[index, cv2.CC_STAT_AREA]) >= minimum]
        if len(big) < 2:
            continue
        big.sort(key=lambda index: int(stats[index, cv2.CC_STAT_AREA]), reverse=True)
        gap = float(np.hypot(*(centroids[big[0]] - centroids[big[1]])))
        if gap < width * 0.12:
            continue
        seeds = [(cores == big[0]), (cores == big[1])]
        distances = [_geodesic(component, seed) for seed in seeds]
        for index, dist in enumerate(distances):
            other = distances[1 - index]
            closer = dist <= other if index == 0 else dist < other
            part = component & (dist >= 0) & ((other < 0) | closer)
            pieces[part] = label if index == 0 else next_id
        next_id += 1
    return pieces


def _piece_borders(compact: np.ndarray, count: int) -> dict[tuple[int, int], int]:
    borders: dict[tuple[int, int], int] = {}

    def _accumulate(left: np.ndarray, right: np.ndarray) -> None:
        differ = (left != right) & (left > 0) & (right > 0)
        if not np.any(differ):
            return
        first = left[differ].astype(np.int64)
        second = right[differ].astype(np.int64)
        low = np.minimum(first, second)
        high = np.maximum(first, second)
        pairs = low * (count + 1) + high
        unique, times = np.unique(pairs, return_counts=True)
        for pair, times_i in zip(unique.tolist(), times.tolist(), strict=True):
            key = (int(pair // (count + 1)), int(pair % (count + 1)))
            borders[key] = borders.get(key, 0) + int(times_i)

    _accumulate(compact[:, :-1], compact[:, 1:])
    _accumulate(compact[:-1, :], compact[1:, :])
    return borders


def _piece_owner(pieces: np.ndarray, anchors: np.ndarray) -> np.ndarray | None:
    """泛用化 N 人版本：先鎖定高信心區塊，其餘依邊界連通度做多源最短路徑歸屬。"""
    import heapq

    height, width = pieces.shape
    num_people = anchors.shape[0]
    if num_people < 2:
        return None
    present = np.unique(pieces)
    present = present[present > 0]
    if present.size < num_people:
        return None
    remap = np.zeros(int(present.max()) + 1, np.int32)
    remap[present] = np.arange(1, present.size + 1)
    compact = remap[pieces]
    flat = compact.ravel()
    count = np.bincount(flat).astype(np.float64)
    min_confident_area = max(60.0, height * width * 0.0004)

    xs = np.arange(width, dtype=np.float64)[None, :]
    ys = np.arange(height, dtype=np.float64)[:, None]
    dists = np.stack(
        [(xs - float(anchors[p, 0])) ** 2 + (ys - float(anchors[p, 1])) ** 2 for p in range(num_people)],
        axis=0,
    )
    nearest_person = np.argmin(dists, axis=0)
    votes = np.stack(
        [np.bincount(flat, weights=(nearest_person == p).astype(np.float64).ravel(), minlength=count.size) for p in range(num_people)],
        axis=0,
    )
    denom = np.maximum(count, 1.0)
    shares = votes / denom[None, :]
    best_person = np.argmax(shares, axis=0)
    best_share = shares.max(axis=0)

    owner = np.full(count.shape, -1, np.int8)
    confident = (count >= min_confident_area) & (best_share >= 0.65)
    owner[confident] = best_person[confident].astype(np.int8)
    owner[0] = -1

    # 若有人沒有任何鎖定區塊，退回最近種子距離歸屬
    if any(not np.any(owner == p) for p in range(num_people)):
        owner[count > 0] = best_person[count > 0].astype(np.int8)
        owner[0] = -1

    borders = _piece_borders(compact, int(present.size))
    adjacent: list[list[tuple[int, float]]] = [[] for _ in range(int(present.size) + 1)]
    for (left, right), shared in borders.items():
        weight = 1.0 / shared
        adjacent[left].append((right, weight))
        adjacent[right].append((left, weight))

    distance = np.full((num_people, int(present.size) + 1), np.inf, np.float64)
    for person in range(num_people):
        queue: list[tuple[float, int]] = []
        for label in np.nonzero(owner == person)[0].tolist():
            distance[person, label] = 0.0
            queue.append((0.0, int(label)))
        while queue:
            current, node = heapq.heappop(queue)
            if current > distance[person, node]:
                continue
            for other, weight in adjacent[node]:
                if owner[other] >= 0:
                    continue
                nxt = current + weight
                if nxt < distance[person, other]:
                    distance[person, other] = nxt
                    heapq.heappush(queue, (nxt, other))

    for label in np.nonzero(owner < 0)[0].tolist():
        if label == 0:
            continue
        col = distance[:, label]
        if np.any(np.isfinite(col)):
            owner[label] = int(np.argmin(col))
        else:
            owner[label] = int(best_person[label])

    mask = owner[compact]
    return np.stack([(mask == person) & (compact > 0) for person in range(num_people)], axis=0)


def _split_overlapping(
    prob: np.ndarray,
    rgb: np.ndarray,
    cfg: PipelineConfig,
    metrics: ScaleMetrics,
) -> list[np.ndarray]:
    """一個實例包住重疊人物時，在工作解析度上依色塊連通度與多源最短路徑拆開。"""
    height, width = prob.shape
    foreground = prob >= 0.55
    single = [prob >= 0.5]
    if not cfg.enable_overlap_split or float(foreground.mean()) < 0.2:
        return single

    # 縮小至 work_max_side 進行 K-Means 與純 Python BFS，兼顧速度與比例一致
    fg_small, _ = _resize_longest(foreground, cfg.work_max_side)
    rgb_small, _ = _resize_longest(rgb, cfg.work_max_side)
    sh, sw = fg_small.shape

    rows = np.arange(sh)[:, None]
    upper = fg_small & (rows < int(sh * 0.55))
    ys, xs = np.nonzero(upper)
    if xs.size < 32:
        return single
    points = np.stack([xs, ys], axis=1).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _compactness, _point_labels, centers = cv2.kmeans(points, 2, None, criteria, 8, cv2.KMEANS_PP_CENTERS)
    centers = centers[np.argsort(centers[:, 0])]
    seed_distance = float(np.hypot(*(centers[0] - centers[1])))
    if seed_distance < sw * cfg.min_seed_distance_width_ratio:
        return single

    pieces = _split_thick_pieces(_color_components(fg_small, rgb_small, cfg.color_link_delta), cfg)
    owned_small = _piece_owner(pieces, centers)
    if owned_small is None:
        return single

    regions: list[np.ndarray] = []
    scale_x = width / float(sw)
    scale_y = height / float(sh)
    for index in range(owned_small.shape[0]):
        full_mask = cv2.resize(owned_small[index].astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
        region = _fill_holes(full_mask, metrics.hole_fill_max_area)
        if float(region.mean()) < max(0.05, cfg.min_instance_area_ratio * 2):
            return single
        if cfg.enable_legacy_patches:
            seed = (float(centers[index, 0]) * scale_x, float(centers[index, 1]) * scale_y)
            region = _drop_corner_marks_legacy(region, rgb, seed)
        regions.append(region)
    print(f"重疊人物拆成 {len(regions)} 人，種子距 {seed_distance * scale_x:.0f}px", flush=True)
    return regions


def _qwen_dir() -> Path:
    override = os.environ.get("QWEN_VL_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return (MODEL_DIR / QWEN_DIR_NAME).resolve()


def _qwen_download_hint() -> str:
    return f"huggingface-cli download {QWEN_HF_ID} --local-dir models\\{QWEN_DIR_NAME}"


def _require_qwen_weights() -> Path:
    path = _qwen_dir()
    config_path = path / "config.json"
    if not config_path.is_file():
        raise SystemExit(
            f"找不到 uncensored Qwen 權重：{path}\n"
            "Mode B 不會自動下載。請之後執行：\n"
            f"{_qwen_download_hint()}"
        )
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"無法讀取 {config_path}：{exc}") from exc
    marker = " ".join(
        [
            str(config.get("_name_or_path", "")),
            str(config.get("name_or_path", "")),
            path.name,
        ]
    ).casefold()
    if "abliterat" not in marker and "uncensor" not in marker and "huihui" not in marker:
        raise SystemExit(
            "Mode B 只接受 uncensored／abliterated 的 Qwen3-VL-8B，"
            f"目前目錄不像該版本：{path}"
        )
    weights = list(path.glob("*.safetensors")) + list(path.glob("*.bin"))
    if not weights:
        raise SystemExit(f"Qwen 目錄缺少權重檔：{path}\n請之後執行：\n{_qwen_download_hint()}")
    return path


def _extract_json_payload(text: str) -> Any:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?", "", stripped, flags=re.IGNORECASE).strip()
        stripped = re.sub(r"```$", "", stripped).strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        match = re.search(r"(\[.*\]|\{.*\})", stripped, flags=re.DOTALL)
        if match is None:
            raise
        return json.loads(match.group(1))


def _parse_boxes(
    items: list[dict[str, Any]],
    width: int,
    height: int,
    min_area_ratio: float,
) -> list[tuple[float, float, float, float]]:
    boxes: list[tuple[float, float, float, float]] = []
    image_area = float(width * height)
    for item in items:
        if not isinstance(item, dict):
            continue
        raw = item.get("bbox_2d", item.get("bbox"))
        if not isinstance(raw, list) or len(raw) != 4:
            continue
        try:
            coords = [float(value) for value in raw]
        except (TypeError, ValueError):
            continue
        x1, y1, x2, y2 = coords
        scale = 1000.0 if max(abs(x1), abs(y1), abs(x2), abs(y2)) > 1.5 else 1.0
        px1 = max(0.0, min(width - 1.0, x1 / scale * width))
        py1 = max(0.0, min(height - 1.0, y1 / scale * height))
        px2 = max(0.0, min(float(width), x2 / scale * width))
        py2 = max(0.0, min(float(height), y2 / scale * height))
        if px2 <= px1 or py2 <= py1:
            continue
        if (px2 - px1) * (py2 - py1) < min_area_ratio * image_area:
            continue
        boxes.append((px1, py1, px2, py2))
    boxes.sort(key=lambda box: (box[0], box[1]))
    return boxes


def _rel_scale(values: list[float]) -> float:
    return 1000.0 if max(abs(value) for value in values) > 1.5 else 1.0


def _parse_point(raw: Any, width: int, height: int) -> tuple[float, float] | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        return None
    try:
        x, y = float(raw[0]), float(raw[1])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    scale = _rel_scale([x, y])
    px = x / scale * width
    py = y / scale * height
    if px < 0.0 or py < 0.0 or px >= width or py >= height:
        return None
    return px, py


def _point_list(raw: Any) -> list[Any]:
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)) and len(raw) == 2 and not isinstance(raw[0], (list, tuple)):
        return [raw]
    if isinstance(raw, list):
        return raw
    return []


def _points_inside_box(
    points: list[tuple[float, float]],
    box: tuple[float, float, float, float],
    pad_ratio: float,
) -> list[tuple[float, float]]:
    x1, y1, x2, y2 = box
    pad_x = (x2 - x1) * pad_ratio
    pad_y = (y2 - y1) * pad_ratio
    kept: list[tuple[float, float]] = []
    for px, py in points:
        if (x1 - pad_x) <= px <= (x2 + pad_x) and (y1 - pad_y) <= py <= (y2 + pad_y):
            kept.append((px, py))
    return kept


_PART_ALIASES = {
    "head": "head",
    "face": "head",
    "頭": "head",
    "臉": "head",
    "hair": "hair",
    "髮": "hair",
    "頭髮": "hair",
    "torso": "torso",
    "chest": "torso",
    "body": "torso",
    "軀幹": "torso",
    "胸": "torso",
    "身體": "torso",
    "arm": "arm",
    "手": "arm",
    "臂": "arm",
    "手臂": "arm",
    "hand": "hand",
    "手掌": "hand",
    "leg": "leg",
    "腿": "leg",
    "foot": "foot",
    "腳": "foot",
}
_PART_ORDER = {
    "head": 0,
    "hair": 1,
    "torso": 2,
    "arm": 3,
    "hand": 4,
    "leg": 5,
    "foot": 6,
}
_OCCLUDE_FRONT = {"occludes", "in_front_of", "covers", "front", "遮擋", "在前"}
_OCCLUDE_BACK = {"occluded_by", "behind", "covered_by", "occluded", "被遮擋", "在後"}


def _normalize_part_name(raw: Any) -> str:
    text = str(raw or "part").strip().casefold()
    return _PART_ALIASES.get(text, text or "part")


def _normalize_relation(raw: Any) -> str:
    text = str(raw or "").strip().casefold().replace(" ", "_")
    if text in _OCCLUDE_FRONT:
        return "occludes"
    if text in _OCCLUDE_BACK:
        return "occluded_by"
    if text in {"overlaps", "overlap", "overlapping", "重疊"}:
        return "overlaps"
    return text


def _unique_points(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    kept: list[tuple[float, float]] = []
    seen: set[tuple[int, int]] = set()
    for px, py in points:
        key = (int(round(px)), int(round(py)))
        if key in seen:
            continue
        seen.add(key)
        kept.append((px, py))
    return kept


def _parse_visible_parts(
    item: dict[str, Any],
    width: int,
    height: int,
    box: tuple[float, float, float, float],
    cfg: PipelineConfig,
) -> list[VisiblePart]:
    raw_parts = item.get("visible_parts", item.get("parts", item.get("body_parts")))
    if not isinstance(raw_parts, list):
        return []
    parsed: list[VisiblePart] = []
    for raw in raw_parts:
        name = "part"
        point_raw: Any = raw
        if isinstance(raw, dict):
            name = _normalize_part_name(raw.get("part", raw.get("name", raw.get("label"))))
            point_raw = raw.get("point", raw.get("xy", raw.get("coord")))
        point = _parse_point(point_raw, width, height)
        if point is None:
            continue
        if not _points_inside_box([point], box, cfg.crop_pad_ratio):
            continue
        parsed.append(VisiblePart(name=name, point=point))
    parsed.sort(key=lambda part: (_PART_ORDER.get(part.name, 9), part.point[1], part.point[0]))
    unique: list[VisiblePart] = []
    seen: set[tuple[int, int]] = set()
    for part in parsed:
        key = (int(round(part.point[0])), int(round(part.point[1])))
        if key in seen:
            continue
        seen.add(key)
        unique.append(part)
        if len(unique) >= cfg.qwen_max_visible_parts:
            break
    return unique


def _parse_occlusion_item(raw: Any) -> OcclusionRelation | None:
    if not isinstance(raw, dict):
        return None
    other = raw.get(
        "other_id",
        raw.get("other", raw.get("target_id", raw.get("target", raw.get("character")))),
    )
    if other is None and raw.get("other_index") is not None:
        other = raw.get("other_index")
    if other is None:
        return None
    relation = _normalize_relation(raw.get("relation", raw.get("type", raw.get("rel"))))
    if relation not in {"occludes", "occluded_by", "overlaps"}:
        return None
    part = _normalize_part_name(raw.get("part", "")) if raw.get("part") else ""
    return OcclusionRelation(other_id=str(other).strip(), relation=relation, part=part)


def _character_key_map(characters: list[QwenCharacter]) -> dict[str, QwenCharacter]:
    mapping: dict[str, QwenCharacter] = {}
    for index, character in enumerate(characters, start=1):
        keys = {
            character.character_id,
            character.character_id.casefold(),
            str(index),
            f"character_{index}",
            character.label.casefold(),
        }
        for key in keys:
            if key:
                mapping[key] = character
    return mapping


def _lookup_character(
    token: str,
    characters: list[QwenCharacter],
    mapping: dict[str, QwenCharacter],
) -> QwenCharacter | None:
    text = token.strip()
    if not text:
        return None
    found = mapping.get(text) or mapping.get(text.casefold())
    if found is not None:
        return found
    digits = re.sub(r"[^0-9]", "", text)
    if digits:
        return mapping.get(digits) or mapping.get(f"character_{int(digits)}")
    lowered = text.casefold()
    matches = [item for item in characters if item.label and lowered in item.label.casefold()]
    if len(matches) == 1:
        return matches[0]
    return None


def _add_occlusion(front: QwenCharacter, back: QwenCharacter) -> None:
    if front is back or not back.character_id:
        return
    ids = list(front.occludes_ids)
    if back.character_id not in ids:
        ids.append(back.character_id)
        front.occludes_ids = tuple(ids)


def _resolve_occlusions(characters: list[QwenCharacter], payload: Any) -> None:
    mapping = _character_key_map(characters)
    for character in characters:
        for relation in character.occlusions:
            other = _lookup_character(relation.other_id, characters, mapping)
            if other is None:
                continue
            if relation.relation == "occludes":
                _add_occlusion(character, other)
            elif relation.relation == "occluded_by":
                _add_occlusion(other, character)
    if not isinstance(payload, dict):
        return
    raw_global = payload.get("occlusion_relations", payload.get("occlusions"))
    if not isinstance(raw_global, list):
        return
    for raw in raw_global:
        if not isinstance(raw, dict):
            continue
        front_token = raw.get("front", raw.get("occluder", raw.get("a")))
        back_token = raw.get("back", raw.get("occluded", raw.get("b")))
        if front_token is not None and back_token is not None:
            front = _lookup_character(str(front_token), characters, mapping)
            back = _lookup_character(str(back_token), characters, mapping)
            if front is not None and back is not None:
                _add_occlusion(front, back)
            continue
        parsed = _parse_occlusion_item(raw)
        owner_token = raw.get("id", raw.get("character_id", raw.get("from")))
        if parsed is None or owner_token is None:
            continue
        owner = _lookup_character(str(owner_token), characters, mapping)
        other = _lookup_character(parsed.other_id, characters, mapping)
        if owner is None or other is None:
            continue
        if parsed.relation == "occludes":
            _add_occlusion(owner, other)
        elif parsed.relation == "occluded_by":
            _add_occlusion(other, owner)


def _parse_character_item(
    item: dict[str, Any],
    width: int,
    height: int,
    cfg: PipelineConfig,
) -> QwenCharacter | None:
    boxes = _parse_boxes([item], width, height, cfg.qwen_min_box_area_ratio)
    if not boxes:
        return None
    box = boxes[0]
    points_obj = item.get("points") if isinstance(item.get("points"), dict) else {}
    positive_raw = _point_list(
        points_obj.get("positive", item.get("positive", item.get("pos_points")))
    )
    negative_raw = _point_list(
        points_obj.get(
            "negative",
            item.get("negative", item.get("neg_points", item.get("negative_points"))),
        )
    )
    positive: list[tuple[float, float]] = []
    for raw in positive_raw:
        point = _parse_point(raw, width, height)
        if point is not None:
            positive.append(point)
    negative: list[tuple[float, float]] = []
    for raw in negative_raw:
        point = _parse_point(raw, width, height)
        if point is not None:
            negative.append(point)
    parts = _parse_visible_parts(item, width, height, box, cfg)
    positive = _unique_points(
        [part.point for part in parts]
        + _points_inside_box(positive, box, cfg.crop_pad_ratio)
    )[: cfg.qwen_max_prompt_points]
    negative = negative[: cfg.qwen_max_prompt_points]
    occlusions: list[OcclusionRelation] = []
    raw_rel = item.get("occlusion_relations", item.get("occlusions"))
    if isinstance(raw_rel, list):
        for raw in raw_rel:
            parsed = _parse_occlusion_item(raw)
            if parsed is not None:
                occlusions.append(parsed)
    character_id = str(item.get("id", item.get("character_id", ""))).strip()
    label = str(item.get("label", item.get("description", ""))).strip()
    return QwenCharacter(
        box=box,
        positive=positive,
        negative=negative,
        character_id=character_id,
        label=label,
        parts=parts,
        occlusions=occlusions,
    )


def _characters_from_qwen(
    payload: Any,
    width: int,
    height: int,
    cfg: PipelineConfig,
) -> tuple[list[QwenCharacter], list[tuple[float, float, float, float]]]:
    """解析 characters（框、可見部位、遮擋、正負點）與 exclude 排除框。"""
    char_items: list[dict[str, Any]] = []
    exclude_items: list[dict[str, Any]] = []

    if isinstance(payload, list):
        char_items = [item for item in payload if isinstance(item, dict)]
    elif isinstance(payload, dict):
        for key in ("characters", "people", "persons", "items", "detections"):
            value = payload.get(key)
            if isinstance(value, list):
                char_items = [item for item in value if isinstance(item, dict)]
                break
        if not char_items and "bbox_2d" in payload:
            char_items = [payload]
        for key in ("exclude", "excluded", "distractions", "bubbles", "ignore"):
            value = payload.get(key)
            if isinstance(value, list):
                exclude_items = [item for item in value if isinstance(item, dict)]
                break

    characters: list[QwenCharacter] = []
    for item in char_items:
        parsed = _parse_character_item(item, width, height, cfg)
        if parsed is not None:
            characters.append(parsed)
    characters.sort(key=lambda item: (item.box[0], item.box[1]))
    used_ids: set[str] = set()
    for index, character in enumerate(characters, start=1):
        if not character.character_id or character.character_id in used_ids:
            character.character_id = f"character_{index}"
        used_ids.add(character.character_id)
    _resolve_occlusions(characters, payload)
    excludes = _parse_boxes(exclude_items, width, height, 0.001)
    return characters, excludes


def _boxes_from_qwen(
    payload: Any,
    width: int,
    height: int,
    cfg: PipelineConfig,
) -> tuple[list[tuple[float, float, float, float]], list[tuple[float, float, float, float]]]:
    """相容舊呼叫：只回人物框與排除框。"""
    characters, excludes = _characters_from_qwen(payload, width, height, cfg)
    return [item.box for item in characters], excludes


def _expand_box(
    box: tuple[float, float, float, float],
    width: int,
    height: int,
    ratio: float,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    pad_x = (x2 - x1) * ratio
    pad_y = (y2 - y1) * ratio
    return (
        max(0, int(np.floor(x1 - pad_x))),
        max(0, int(np.floor(y1 - pad_y))),
        min(width, int(np.ceil(x2 + pad_x))),
        min(height, int(np.ceil(y2 + pad_y))),
    )


def _mask_box(mask: np.ndarray, pad_ratio: float) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    height, width = mask.shape
    return _expand_box(
        (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)),
        width,
        height,
        pad_ratio,
    )


class _QwenLocator:
    """本機 uncensored Qwen3-VL-8B。輸出人物框、正負點與排除框。"""

    def __init__(self, cfg: PipelineConfig) -> None:
        self.cfg = cfg
        self.model_dir = _require_qwen_weights()
        try:
            import torch
            from transformers import AutoProcessor, BitsAndBytesConfig
        except ImportError as exc:
            raise SystemExit("Mode B 需要 torch／transformers／bitsandbytes。請在專案目錄執行：uv sync") from exc
        try:
            from transformers import Qwen3VLForConditionalGeneration as ModelCls
        except ImportError:
            from transformers import AutoModelForImageTextToText as ModelCls

        print(f"載入 Qwen：{self.model_dir}", flush=True)
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
        )
        self._torch = torch
        self.model = ModelCls.from_pretrained(
            str(self.model_dir),
            quantization_config=quant,
            device_map="auto",
            trust_remote_code=True,
            local_files_only=True,
            use_kernels=False,
        )
        self.processor = AutoProcessor.from_pretrained(
            str(self.model_dir),
            trust_remote_code=True,
            local_files_only=True,
        )
        self.model.eval()

    def locate(
        self,
        image: Image.Image,
    ) -> tuple[str, list[QwenCharacter], list[tuple[float, float, float, float]]]:
        rgb = image.convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": rgb,
                        "min_pixels": self.cfg.qwen_min_pixels,
                        "max_pixels": self.cfg.qwen_max_pixels,
                    },
                    {"type": "text", "text": QWEN_PROMPT},
                ],
            }
        ]
        prompt = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        images = None
        videos = None
        resized = False
        try:
            from qwen_vl_utils import process_vision_info

            vision = process_vision_info(messages, image_patch_size=16)
            images, videos = vision[0], vision[1]
            resized = True
        except Exception:
            images = [rgb]
        processor_kwargs: dict[str, Any] = {
            "text": [prompt],
            "images": images,
            "videos": videos,
            "padding": True,
            "return_tensors": "pt",
        }
        if resized:
            processor_kwargs["do_resize"] = False
        inputs = self.processor(**processor_kwargs)
        device = next(self.model.parameters()).device
        inputs = inputs.to(device)
        with self._torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=self.cfg.qwen_max_new_tokens)
        trimmed = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(inputs.input_ids, generated, strict=True)
        ]
        raw = self.processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        try:
            payload = _extract_json_payload(raw)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"Qwen 沒有回傳可解析的 JSON：\n{raw}") from exc
        characters, excludes = _characters_from_qwen(payload, rgb.width, rgb.height, self.cfg)
        return raw, characters, excludes

    def unload(self) -> None:
        self.model = None
        self.processor = None
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()


class _Sam2:
    """SAM 2 tiny。全流程重用單一實例。"""

    def __init__(self) -> None:
        _download(f"{SAM_URL}/{SAM_ENCODER_NAME}", MODEL_DIR / SAM_ENCODER_NAME)
        _download(f"{SAM_URL}/{SAM_DECODER_NAME}", MODEL_DIR / SAM_DECODER_NAME)
        options = SessionOptions()
        options.log_severity_level = 3
        self.encoder = InferenceSession(
            str(MODEL_DIR / SAM_ENCODER_NAME),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.decoder = InferenceSession(
            str(MODEL_DIR / SAM_DECODER_NAME),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        input_names = [item.name for item in self.decoder.get_inputs()]
        self.supports_box_prompt = any("box" in name.casefold() for name in input_names)
        if self.supports_box_prompt:
            print("SAM decoder 具名 box 輸入，後續可接框提示", flush=True)
        else:
            print(
                "SAM decoder 僅見 point_coords／point_labels；"
                "未驗證 label 2/3 是否等於 box prompt，本輪維持點提示",
                flush=True,
            )

    def encode(self, rgb: np.ndarray) -> dict[str, np.ndarray]:
        resized = cv2.resize(rgb, (SAM_SIZE, SAM_SIZE), interpolation=cv2.INTER_LINEAR)
        blob = (resized.astype(np.float32) / 255.0 - SAM_MEAN) / SAM_STD
        tensor = np.ascontiguousarray(blob.transpose(2, 0, 1)[None])
        names = [item.name for item in self.encoder.get_outputs()]
        values = self.encoder.run(names, {self.encoder.get_inputs()[0].name: tensor})
        return dict(zip(names, values, strict=True))

    def masks(
        self,
        embedding: dict[str, np.ndarray],
        points: list[tuple[int, int]],
        labels: list[int],
        width: int,
        height: int,
    ) -> tuple[list[np.ndarray], np.ndarray]:
        coords = np.array(points, np.float32)
        coords[:, 0] *= SAM_SIZE / width
        coords[:, 1] *= SAM_SIZE / height
        feeds = {
            "image_embed": embedding["image_embed"],
            "high_res_feats_0": embedding["high_res_feats_0"],
            "high_res_feats_1": embedding["high_res_feats_1"],
            "point_coords": coords[None],
            "point_labels": np.array(labels, np.float32)[None],
            "mask_input": np.zeros((1, 1, 256, 256), np.float32),
            "has_mask_input": np.zeros((1,), np.float32),
        }
        names = [item.name for item in self.decoder.get_outputs()]
        values = dict(zip(names, self.decoder.run(names, feeds), strict=True))
        masks = values["masks"]
        scores = np.asarray(values["iou_predictions"], dtype=np.float32).ravel()
        logits = [
            cv2.resize(masks[0, index], (width, height), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            for index in range(masks.shape[1])
        ]
        return logits, scores


def _sam_binary_masks(
    sam: "_Sam2",
    embedding: dict[str, np.ndarray],
    points: list[tuple[int, int]],
    labels: list[int],
    width: int,
    height: int,
) -> tuple[list[np.ndarray], np.ndarray]:
    logits, scores = sam.masks(embedding, points, labels, width, height)
    return [logit > 0 for logit in logits], scores


def _box_region(
    shape: tuple[int, int],
    box: tuple[float, float, float, float],
) -> np.ndarray:
    height, width = shape
    region = np.zeros((height, width), dtype=bool)
    x1 = max(0, int(np.floor(box[0])))
    y1 = max(0, int(np.floor(box[1])))
    x2 = min(width, int(np.ceil(box[2])))
    y2 = min(height, int(np.ceil(box[3])))
    if x2 > x1 and y2 > y1:
        region[y1:y2, x1:x2] = True
    return region


def _point_in_box(point: tuple[float, float], box: tuple[float, float, float, float]) -> bool:
    px, py = point
    return box[0] <= px <= box[2] and box[1] <= py <= box[3]


def _solid_foreground(foreground: np.ndarray | None, kernel: int) -> np.ndarray | None:
    if foreground is None:
        return None
    solid = (foreground > 128).astype(np.uint8)
    if kernel > 1:
        element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
        solid = cv2.dilate(solid, element)
    return solid > 0


def _punch_disk(region: np.ndarray, point: tuple[float, float], radius: int) -> None:
    canvas = region.astype(np.uint8)
    cv2.circle(
        canvas,
        (int(round(point[0])), int(round(point[1]))),
        max(1, radius),
        0,
        thickness=-1,
    )
    region &= canvas > 0


def _sample_region_points(
    region: np.ndarray,
    blocked: list[tuple[float, float]],
    count: int,
    min_gap: float,
) -> list[tuple[float, float]]:
    """在可用區域內反覆取最深點，避開已占用位置。"""
    work = region.astype(bool).copy()
    radius = max(1, int(round(min_gap)))
    for point in blocked:
        _punch_disk(work, point, radius)
    chosen: list[tuple[float, float]] = []
    for _ in range(max(0, count)):
        if not np.any(work):
            break
        distance = cv2.distanceTransform(work.astype(np.uint8), cv2.DIST_L2, 5)
        flat = int(distance.argmax())
        y, x = np.unravel_index(flat, distance.shape)
        if float(distance[y, x]) < 1.0:
            break
        point = (float(x), float(y))
        chosen.append(point)
        _punch_disk(work, point, radius)
    return chosen


def _fallback_box_points(
    box: tuple[float, float, float, float],
    other_boxes: list[tuple[float, float, float, float]],
    count: int,
) -> list[tuple[float, float]]:
    bx1, by1, bx2, by2 = box
    cx, cy = (bx1 + bx2) * 0.5, (by1 + by2) * 0.5
    candidates = [
        (cx, cy),
        (cx, by1 + (by2 - by1) * 0.30),
        (cx, by1 + (by2 - by1) * 0.65),
        (bx1 + (bx2 - bx1) * 0.35, cy),
        (bx1 + (bx2 - bx1) * 0.65, cy),
    ]

    def inside_other(px: float, py: float) -> bool:
        return any(ox1 <= px <= ox2 and oy1 <= py <= oy2 for ox1, oy1, ox2, oy2 in other_boxes)

    clean = [point for point in candidates if not inside_other(point[0], point[1])]
    return (clean or candidates[:1])[:count]


def _sample_positive_points(
    box: tuple[float, float, float, float],
    other_boxes: list[tuple[float, float, float, float]],
    crop_box: tuple[int, int, int, int],
    scale: float,
    crop_w: int,
    crop_h: int,
    count: int,
    shape: tuple[int, int] | None = None,
    solid_fg: np.ndarray | None = None,
) -> list[tuple[int, int]]:
    """在角色框內採樣正點，優先落在前景引導上，並避開其他角色框。"""
    chosen: list[tuple[float, float]] = []
    if shape is not None:
        region = _box_region(shape, box)
        for other in other_boxes:
            region &= ~_box_region(shape, other)
        if solid_fg is not None:
            guided = region & solid_fg
            if np.any(guided):
                region = guided
        min_gap = 0.08 * float(np.hypot(box[2] - box[0], box[3] - box[1]))
        chosen = _sample_region_points(region, [], count, min_gap)
    if not chosen:
        chosen = _fallback_box_points(box, other_boxes, count)
    x1, y1, _x2, _y2 = crop_box
    result: list[tuple[int, int]] = []
    for px, py in chosen:
        sx = min(max(int(round((px - x1) * scale)), 0), crop_w - 1)
        sy = min(max(int(round((py - y1) * scale)), 0), crop_h - 1)
        result.append((sx, sy))
    return result


def _crop_points_to_image(
    points: list[tuple[int, int]],
    crop_box: tuple[int, int, int, int],
    scale: float,
) -> list[tuple[float, float]]:
    x1, y1, _x2, _y2 = crop_box
    safe_scale = scale if scale else 1.0
    return [((px / safe_scale) + x1, (py / safe_scale) + y1) for px, py in points]


def _to_crop_point(
    px: float,
    py: float,
    crop_box: tuple[int, int, int, int],
    scale: float,
    crop_w: int,
    crop_h: int,
) -> tuple[int, int] | None:
    x1, y1, x2, y2 = crop_box
    if not (x1 <= px < x2 and y1 <= py < y2):
        return None
    return (
        min(max(int(round((px - x1) * scale)), 0), crop_w - 1),
        min(max(int(round((py - y1) * scale)), 0), crop_h - 1),
    )


def _point_distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def _nearest_distance(point: tuple[float, float], anchors: list[tuple[float, float]]) -> float:
    if not anchors:
        return float("inf")
    return min(_point_distance(point, anchor) for anchor in anchors)


def _supplement_positive_points(
    character: QwenCharacter,
    others: list[QwenCharacter],
    cfg: PipelineConfig,
    shape: tuple[int, int] | None = None,
    solid_fg: np.ndarray | None = None,
) -> list[tuple[float, float]]:
    """Qwen 正點常只落在頭臉。在框內可用區域補離既有正點夠遠的身體點。"""
    positives = list(character.positive)
    if not positives or shape is None:
        return positives
    other_points = [point for other in others for point in other.positive]
    region = _box_region(shape, character.box)
    unique = region.copy()
    for other in others:
        unique &= ~_box_region(shape, other.box)
    if others and not np.any(unique):
        return positives
    if np.any(unique):
        region = unique
    if solid_fg is not None:
        guided = region & solid_fg
        if np.any(guided):
            region = guided
    bx1, by1, bx2, by2 = character.box
    min_gap = 0.08 * float(np.hypot(bx2 - bx1, by2 - by1))
    extra = _sample_region_points(
        region,
        positives + other_points,
        cfg.qwen_sample_points,
        min_gap,
    )
    positives.extend(extra)
    return positives[: cfg.qwen_max_prompt_points]


def _mask_point_hits(mask: np.ndarray, points: list[tuple[float, float]]) -> int:
    height, width = mask.shape
    hits = 0
    for px, py in points:
        x = int(round(px))
        y = int(round(py))
        if 0 <= x < width and 0 <= y < height and bool(mask[y, x]):
            hits += 1
    return hits


def _box_cover_ratio(mask: np.ndarray, box: tuple[float, float, float, float]) -> float:
    height, width = mask.shape
    x1 = max(0, int(round(box[0])))
    y1 = max(0, int(round(box[1])))
    x2 = min(width, int(round(box[2])))
    y2 = min(height, int(round(box[3])))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    region = mask[y1:y2, x1:x2]
    return float(region.mean()) if region.size else 0.0


def _full_mask_from_crop(
    mask_small: np.ndarray,
    crop_box: tuple[int, int, int, int],
    height: int,
    width: int,
) -> np.ndarray:
    x1, y1, x2, y2 = crop_box
    source = mask_small > 0 if np.issubdtype(mask_small.dtype, np.floating) else mask_small.astype(np.uint8)
    mask_crop = cv2.resize(
        source.astype(np.uint8),
        (x2 - x1, y2 - y1),
        interpolation=cv2.INTER_NEAREST,
    ) > 0
    full = np.zeros((height, width), dtype=bool)
    full[y1:y2, x1:x2] = mask_crop
    return full


def _full_logit_from_crop(
    logit_small: np.ndarray,
    crop_box: tuple[int, int, int, int],
    height: int,
    width: int,
) -> np.ndarray:
    x1, y1, x2, y2 = crop_box
    logit_crop = cv2.resize(
        logit_small.astype(np.float32),
        (x2 - x1, y2 - y1),
        interpolation=cv2.INTER_LINEAR,
    )
    full = np.full((height, width), -32.0, dtype=np.float32)
    full[y1:y2, x1:x2] = logit_crop
    return full


def _logit_to_prob(logit: np.ndarray) -> np.ndarray:
    return _sigmoid(logit.astype(np.float32))


def _assignment_confidence(char: CharacterMask, cfg: PipelineConfig) -> np.ndarray:
    if char.logit is not None:
        conf = _logit_to_prob(char.logit)
    else:
        conf = np.clip(char.prob.astype(np.float32), 0.0, 1.0)
    return np.clip(conf, 0.0, 1.0).astype(np.float32)


def _seed_component(mask: np.ndarray, seeds: list[tuple[float, float]]) -> np.ndarray:
    binary = mask.astype(bool)
    if not np.any(binary):
        return binary
    count, labels = cv2.connectedComponents(binary.astype(np.uint8), connectivity=8)
    if count <= 1:
        return binary
    height, width = binary.shape
    keep = np.zeros(count, dtype=bool)
    for px, py in seeds:
        x = min(max(int(round(px)), 0), width - 1)
        y = min(max(int(round(py)), 0), height - 1)
        label = int(labels[y, x])
        if label > 0:
            keep[label] = True
    if not np.any(keep):
        return binary
    return keep[labels]


def _exclude_union(
    shape: tuple[int, int],
    excludes: list[tuple[float, float, float, float]],
    protect_points: list[tuple[float, float]],
) -> np.ndarray:
    union = np.zeros(shape, dtype=bool)
    for box in excludes:
        if any(_point_in_box(point, box) for point in protect_points):
            continue
        union |= _box_region(shape, box)
    return union


def _punch_excludes_from_mask(
    mask: np.ndarray,
    excludes: list[tuple[float, float, float, float]],
    protect_points: list[tuple[float, float]],
) -> np.ndarray:
    """從人物遮罩扣除排除框。框內若有自己的正點，代表語意衝突，保留該框。"""
    cleaned = mask.astype(bool).copy()
    if not excludes:
        return cleaned
    cleaned &= ~_exclude_union(cleaned.shape, excludes, protect_points)
    return cleaned


def _conflict_ratio(mask: np.ndarray, other_masks: list[np.ndarray]) -> float:
    area = int(np.count_nonzero(mask))
    if area <= 0 or not other_masks:
        return 0.0
    worst = 0.0
    for other in other_masks:
        overlap = int(np.count_nonzero(mask & other.astype(bool)))
        worst = max(worst, overlap / float(area))
    return worst


def _evaluate_mask_quality(
    mask: np.ndarray,
    positives: list[tuple[float, float]],
    foreign: list[tuple[float, float]],
    box: tuple[float, float, float, float],
    cfg: PipelineConfig,
    solid_fg: np.ndarray | None = None,
    excludes: list[tuple[float, float, float, float]] | None = None,
    other_masks: list[np.ndarray] | None = None,
) -> MaskQuality:
    binary = mask.astype(bool)
    own_total = len(positives)
    own_hits = _mask_point_hits(binary, positives)
    foreign_hits = _mask_point_hits(binary, foreign)
    box_cover = _box_cover_ratio(binary, box)
    area = int(np.count_nonzero(binary))
    area_ratio = float(binary.mean()) if binary.size else 0.0
    if solid_fg is None or area <= 0:
        fg_cover = 1.0 if solid_fg is None else 0.0
    else:
        fg_cover = float(np.count_nonzero(binary & solid_fg)) / float(area)
    exclude_leak = 0.0
    if excludes and area > 0:
        safe_excludes = [b for b in excludes if _iou(b, box) == 0]
        leaked = binary & _exclude_union(binary.shape, safe_excludes, positives)
        exclude_leak = float(np.count_nonzero(leaked)) / float(area)
    conflict = _conflict_ratio(binary, other_masks or [])
    reasons: list[str] = []
    if area_ratio < cfg.min_instance_area_ratio * 0.25:
        reasons.append("面積過小")
    if own_total and (own_hits / float(own_total)) < cfg.mask_min_own_cover:
        reasons.append("未蓋住自己的正點")
    if foreign_hits > cfg.mask_max_foreign_hits:
        reasons.append("吃到別人的正點")
    if box_cover < cfg.qwen_min_box_cover:
        reasons.append("框內覆蓋不足")
    if solid_fg is not None and fg_cover < cfg.mask_min_fg_cover:
        reasons.append("偏離前景引導")
    if exclude_leak > cfg.mask_max_exclude_leak:
        reasons.append("吃進排除區")
    if conflict > cfg.mask_max_conflict_ratio:
        reasons.append("與其他人重疊過多")
    return MaskQuality(
        own_hits=own_hits,
        own_total=own_total,
        foreign_hits=foreign_hits,
        box_cover=box_cover,
        fg_cover=fg_cover,
        exclude_leak=exclude_leak,
        conflict_ratio=conflict,
        area_ratio=area_ratio,
        reasons=tuple(reasons),
    )


def _select_sam_mask(
    masks: list[np.ndarray],
    scores: np.ndarray,
    crop_box: tuple[int, int, int, int],
    height: int,
    width: int,
    positives: list[tuple[float, float]],
    foreign: list[tuple[float, float]],
    box: tuple[float, float, float, float],
    cfg: PipelineConfig,
    solid_fg: np.ndarray | None = None,
    excludes: list[tuple[float, float, float, float]] | None = None,
    other_masks: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, float, MaskQuality, np.ndarray]:
    """在 SAM 的多張候選裡，依品質分數挑選，而不是只看 IoU。"""
    best_mask: np.ndarray | None = None
    best_logit: np.ndarray | None = None
    best_score = -1.0
    best_quality: MaskQuality | None = None
    best_key: tuple[float, ...] | None = None
    for mask, score in zip(masks, scores, strict=True):
        full_logit = _full_logit_from_crop(mask.astype(np.float32), crop_box, height, width)
        full = full_logit > 0
        quality = _evaluate_mask_quality(
            full,
            positives,
            foreign,
            box,
            cfg,
            solid_fg,
            excludes,
            other_masks,
        )
        key = quality.rank() + (float(score),)
        if best_key is None or key > best_key:
            best_key = key
            # Exclusion boxes are not segmentation masks. Never cut a rectangle
            # through a character box; retain it for diagnostics instead.
            safe_excludes = [b for b in (excludes or []) if _iou(b, box) == 0]
            punched = _punch_excludes_from_mask(full, safe_excludes, positives)
            punched_logit = np.where(punched, full_logit, -32.0).astype(np.float32)
            best_mask = punched
            best_logit = punched_logit
            best_score = float(score)
            best_quality = quality
    if best_mask is None or best_quality is None or best_logit is None:
        empty = np.zeros((height, width), dtype=bool)
        quality = _evaluate_mask_quality(
            empty, positives, foreign, box, cfg, solid_fg, excludes, other_masks
        )
        return empty, 0.0, quality, np.full((height, width), -32.0, dtype=np.float32)
    return best_mask, best_score, best_quality, best_logit


def _character_negatives(
    character: QwenCharacter,
    others: list[QwenCharacter],
    excludes: list[tuple[float, float, float, float]],
    extra_negatives: list[tuple[float, float]] | None = None,
) -> list[tuple[float, float]]:
    own_anchors = list(character.positive) or [
        ((character.box[0] + character.box[2]) * 0.5, (character.box[1] + character.box[3]) * 0.5)
    ]
    negatives: list[tuple[float, float]] = list(extra_negatives or []) + list(character.negative)
    for other in others:
        other_anchors = list(other.positive) or [
            ((other.box[0] + other.box[2]) * 0.5, (other.box[1] + other.box[3]) * 0.5)
        ]
        candidates = list(other.positive)  # a bbox center is not a verified foreign point
        for point in candidates:
            if _nearest_distance(point, other_anchors) <= _nearest_distance(point, own_anchors):
                negatives.append(point)
    for box in excludes:
        # A distraction rectangle may also cover a real person.
        if _iou(box, character.box) == 0:
            negatives.extend(_exclude_prompt_points(box))
    return _unique_points(negatives)


def _exclude_prompt_points(
    box: tuple[float, float, float, float],
) -> list[tuple[float, float]]:
    x1, y1, x2, y2 = box
    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)
    return [
        ((x1 + x2) * 0.5, (y1 + y2) * 0.5),
        (x1 + width * 0.25, y1 + height * 0.25),
        (x1 + width * 0.75, y1 + height * 0.25),
        (x1 + width * 0.25, y1 + height * 0.75),
        (x1 + width * 0.75, y1 + height * 0.75),
    ]


def _map_prompt_points(
    positives: list[tuple[float, float]],
    negatives: list[tuple[float, float]],
    crop_box: tuple[int, int, int, int],
    scale: float,
    crop_w: int,
    crop_h: int,
    cfg: PipelineConfig,
) -> tuple[list[tuple[int, int]], list[int]]:
    points: list[tuple[int, int]] = []
    labels: list[int] = []
    seen: set[tuple[int, int]] = set()
    for px, py in positives[: cfg.qwen_max_prompt_points]:
        mapped = _to_crop_point(px, py, crop_box, scale, crop_w, crop_h)
        if mapped is None or mapped in seen:
            continue
        points.append(mapped)
        labels.append(1)
        seen.add(mapped)
    for px, py in negatives:
        mapped = _to_crop_point(px, py, crop_box, scale, crop_w, crop_h)
        if mapped is None or mapped in seen:
            continue
        points.append(mapped)
        labels.append(0)
        seen.add(mapped)
        if len(points) >= cfg.qwen_max_prompt_points * 2:
            break
    return points, labels


def _prompt_points_for_character(
    character: QwenCharacter,
    others: list[QwenCharacter],
    excludes: list[tuple[float, float, float, float]],
    crop_box: tuple[int, int, int, int],
    scale: float,
    crop_w: int,
    crop_h: int,
    cfg: PipelineConfig,
    shape: tuple[int, int] | None = None,
    solid_fg: np.ndarray | None = None,
    extra_negatives: list[tuple[float, float]] | None = None,
    extra_positives: list[tuple[float, float]] | None = None,
    positive_only: bool = False,
) -> tuple[list[tuple[int, int]], list[int], str, list[tuple[float, float]]]:
    """組 SAM 正負點。有語意正點就用；否則退回框內幾何採樣。"""
    other_boxes = [item.box for item in others]
    source = "qwen"
    positives = _unique_points(
        list(extra_positives or []) + list(character.positive)
    )[: cfg.qwen_max_prompt_points]
    points: list[tuple[int, int]] = []
    labels: list[int] = []
    if not positives:
        source = "geometry"
        points = _sample_positive_points(
            character.box,
            other_boxes,
            crop_box,
            scale,
            crop_w,
            crop_h,
            cfg.qwen_sample_points,
            shape,
            solid_fg,
        )
        labels = [1] * len(points)
        positives = _crop_points_to_image(points, crop_box, scale)
    else:
        points, labels = _map_prompt_points(
            positives, [], crop_box, scale, crop_w, crop_h, cfg
        )
        if not points:
            source = "geometry"
            points = _sample_positive_points(
                character.box,
                other_boxes,
                crop_box,
                scale,
                crop_w,
                crop_h,
                cfg.qwen_sample_points,
                shape,
                solid_fg,
            )
            labels = [1] * len(points)
            positives = _crop_points_to_image(points, crop_box, scale)
    if not positive_only:
        negatives = _character_negatives(character, others, excludes, extra_negatives)
        points, labels = _map_prompt_points(
            positives if positives else [],
            negatives,
            crop_box,
            scale,
            crop_w,
            crop_h,
            cfg,
        )
        if source == "geometry":
            sampled = _sample_positive_points(
                character.box,
                other_boxes,
                crop_box,
                scale,
                crop_w,
                crop_h,
                cfg.qwen_sample_points,
                shape,
                solid_fg,
            )
            positives = _crop_points_to_image(sampled, crop_box, scale)
            rebuilt_points = list(sampled)
            rebuilt_labels = [1] * len(sampled)
            seen = set(rebuilt_points)
            for point, label in zip(points, labels, strict=True):
                if label == 1 or point in seen:
                    continue
                rebuilt_points.append(point)
                rebuilt_labels.append(0)
                seen.add(point)
                if len(rebuilt_points) >= cfg.qwen_max_prompt_points * 2:
                    break
            points, labels = rebuilt_points, rebuilt_labels
    return points, labels, source, positives


def _mask_clipped_by_crop(
    mask: np.ndarray,
    crop_box: tuple[int, int, int, int],
) -> bool:
    height, width = mask.shape
    x1, y1, x2, y2 = crop_box
    if x2 <= x1 or y2 <= y1:
        return False
    if x1 > 0 and np.any(mask[y1:y2, x1]):
        return True
    if x2 < width and np.any(mask[y1:y2, x2 - 1]):
        return True
    if y1 > 0 and np.any(mask[y1:y2, x1:x2][0]):
        return True
    if y2 < height and np.any(mask[y2 - 1, x1:x2]):
        return True
    return False


def _mask_anchor_points(mask: np.ndarray, count: int) -> list[tuple[float, float]]:
    region = mask.astype(bool).copy()
    if not np.any(region):
        return []
    diag = float(np.hypot(*mask.shape))
    return _sample_region_points(region, [], count, max(2.0, diag * 0.02))


def _encode_character_crop(
    rgb: np.ndarray,
    sam: _Sam2,
    box: tuple[float, float, float, float],
    pad_ratio: float,
    crop_max_side: int,
) -> tuple[tuple[int, int, int, int], float, int, int, dict[str, np.ndarray]] | None:
    height, width = rgb.shape[:2]
    crop_box = _expand_box(box, width, height, pad_ratio)
    x1, y1, x2, y2 = crop_box
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    crop = rgb[y1:y2, x1:x2]
    crop_small, scale = _resize_longest(crop, crop_max_side)
    embedding = sam.encode(crop_small)
    crop_h, crop_w = crop_small.shape[:2]
    return crop_box, scale, crop_w, crop_h, embedding


@dataclass
class _CharacterSeg:
    index: int
    character: QwenCharacter
    others: list[QwenCharacter]
    crop_box: tuple[int, int, int, int]
    scale: float
    crop_w: int
    crop_h: int
    embedding: dict[str, np.ndarray]
    source: str
    mask: np.ndarray
    logit: np.ndarray
    score: float
    quality: MaskQuality
    positives: list[tuple[float, float]]
    initial_mask: np.ndarray | None = None
    retry_count: int = 0


def _run_character_sam(
    sam: _Sam2,
    embedding: dict[str, np.ndarray],
    points: list[tuple[int, int]],
    labels: list[int],
    crop_box: tuple[int, int, int, int],
    crop_w: int,
    crop_h: int,
    height: int,
    width: int,
    positives: list[tuple[float, float]],
    foreign: list[tuple[float, float]],
    box: tuple[float, float, float, float],
    cfg: PipelineConfig,
    solid_fg: np.ndarray | None,
    excludes: list[tuple[float, float, float, float]],
    other_masks: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, float, MaskQuality, np.ndarray]:
    masks, scores = sam.masks(embedding, points, labels, crop_w, crop_h)
    return _select_sam_mask(
        masks,
        scores,
        crop_box,
        height,
        width,
        positives,
        foreign,
        box,
        cfg,
        solid_fg,
        excludes,
        other_masks,
    )


def _better_quality(candidate: MaskQuality, current: MaskQuality) -> bool:
    return candidate.rank() > current.rank()


def _segment_character(
    rgb: np.ndarray,
    sam: _Sam2,
    character: QwenCharacter,
    others: list[QwenCharacter],
    excludes: list[tuple[float, float, float, float]],
    cfg: PipelineConfig,
    solid_fg: np.ndarray | None,
    index: int,
    other_masks: list[np.ndarray] | None = None,
    extra_negatives: list[tuple[float, float]] | None = None,
    extra_positives: list[tuple[float, float]] | None = None,
    pad_ratio: float | None = None,
) -> _CharacterSeg | None:
    height, width = rgb.shape[:2]
    encoded = _encode_character_crop(
        rgb,
        sam,
        character.box,
        cfg.crop_pad_ratio if pad_ratio is None else pad_ratio,
        cfg.crop_max_side,
    )
    if encoded is None:
        return None
    crop_box, scale, crop_w, crop_h, embedding = encoded
    points, labels, source, positives = _prompt_points_for_character(
        character,
        others,
        excludes,
        crop_box,
        scale,
        crop_w,
        crop_h,
        cfg,
        (height, width),
        solid_fg,
        extra_negatives,
        extra_positives,
    )
    if not points or 1 not in labels:
        print(f"略過沒有正點的 Qwen 框 {index + 1}", flush=True)
        return None
    print(
        f"人物 {index + 1} SAM 提示：正點 {labels.count(1)}、負點 {labels.count(0)}（{source}）",
        flush=True,
    )
    foreign = [point for other in others for point in other.positive]
    own_points = character.positive or positives
    chosen, chosen_score, quality, chosen_logit = _run_character_sam(
        sam,
        embedding,
        points,
        labels,
        crop_box,
        crop_w,
        crop_h,
        height,
        width,
        own_points,
        foreign,
        character.box,
        cfg,
        solid_fg,
        excludes,
        other_masks,
    )
    work = _CharacterSeg(
        index=index,
        character=character,
        others=others,
        crop_box=crop_box,
        scale=scale,
        crop_w=crop_w,
        crop_h=crop_h,
        embedding=embedding,
        source=source,
        mask=chosen,
        logit=chosen_logit,
        score=chosen_score,
        quality=quality,
        positives=own_points,
        initial_mask=chosen.copy(),
    )
    clipped = _mask_clipped_by_crop(chosen, crop_box)
    missing_parts = [
        part.point
        for part in character.parts
        if _mask_point_hits(chosen, [part.point]) == 0
    ]
    if not cfg.enable_mask_retry or (quality.passed and not clipped and not missing_parts):
        return work

    retries: list[tuple[str, dict[str, Any]]] = []
    overlap_fail = ("吃到別人的正點" in quality.reasons) or ("與其他人重疊過多" in quality.reasons)
    if missing_parts:
        retries.append(
            (
                "補上可見部位正點",
                {"extra_positives": list(extra_positives or []) + missing_parts},
            )
        )
    if overlap_fail:
        conflict_points = list(extra_negatives or [])
            # Shared pixels are not evidence of foreign ownership. Only use
            # independently supported foreign points (provided by caller).
        retries.append(("衝突區負點重切", {"extra_negatives": conflict_points}))
    elif not quality.passed and not missing_parts:
        retries.append(("正點重試", {"positive_only": True}))
    if "吃進排除區" in quality.reasons:
        safe_excludes = [b for b in excludes if _iou(b, character.box) == 0]
        # The selected mask has already been punched. Avoid inventing
        # negative points from the removed rectangle; existing prompts suffice.
        leak = chosen & _exclude_union(chosen.shape, safe_excludes, own_points)
        leak_points = _mask_anchor_points(leak, 3)
        retries.append(
            (
                "加強排除負點",
                {"extra_negatives": list(extra_negatives or []) + leak_points},
            )
        )
    if clipped:
        retries.append(("擴大裁切重切", {"pad_ratio": cfg.crop_retry_pad_ratio}))
    if extra_negatives and not overlap_fail:
        retries.append(("加入衝突負點", {"extra_negatives": extra_negatives}))

    for reason, options in retries:
        retry_pad = float(options.get("pad_ratio", cfg.crop_pad_ratio if pad_ratio is None else pad_ratio))
        retry_encoded = encoded
        if retry_pad != (cfg.crop_pad_ratio if pad_ratio is None else pad_ratio):
            expanded = _encode_character_crop(rgb, sam, character.box, retry_pad, cfg.crop_max_side)
            if expanded is None:
                continue
            retry_encoded = expanded
        retry_crop, retry_scale, retry_w, retry_h, retry_embedding = retry_encoded
        retry_extra = options.get("extra_negatives", extra_negatives)
        retry_parts = options.get("extra_positives", extra_positives)
        retry_points, retry_labels, _retry_source, retry_positives = _prompt_points_for_character(
            character,
            others,
            excludes,
            retry_crop,
            retry_scale,
            retry_w,
            retry_h,
            cfg,
            (height, width),
            solid_fg,
            retry_extra if isinstance(retry_extra, list) else extra_negatives,
            retry_parts if isinstance(retry_parts, list) else extra_positives,
            positive_only=bool(options.get("positive_only")),
        )
        if not retry_points or 1 not in retry_labels:
            continue
        work.retry_count += 1
        retry_mask, retry_score, retry_quality, retry_logit = _run_character_sam(
            sam,
            retry_embedding,
            retry_points,
            retry_labels,
            retry_crop,
            retry_w,
            retry_h,
            height,
            width,
            character.positive or retry_positives,
            foreign,
            character.box,
            cfg,
            solid_fg,
            excludes,
            other_masks,
        )
        if _better_quality(retry_quality, work.quality):
            work.crop_box = retry_crop
            work.scale = retry_scale
            work.crop_w = retry_w
            work.crop_h = retry_h
            work.embedding = retry_embedding
            work.mask = retry_mask
            work.logit = retry_logit
            work.score = retry_score
            work.quality = retry_quality
            work.positives = character.positive or retry_positives
            print(f"人物 {index + 1} {reason}後品質較佳", flush=True)
        missing_parts = [
            part.point
            for part in character.parts
            if _mask_point_hits(work.mask, [part.point]) == 0
        ]
        if work.quality.passed and not missing_parts:
            break
    if not work.quality.passed:
        print(
            f"人物 {index + 1} 遮罩未通過：{'、'.join(work.quality.reasons)}",
            flush=True,
        )
    return work


def _detect_with_qwen(
    image: Image.Image,
    rgb: np.ndarray,
    locator: _QwenLocator,
    sam: _Sam2,
    cfg: PipelineConfig,
    foreground: np.ndarray | None = None,
    metrics: ScaleMetrics | None = None,
    debug_root: Path | None = None,
) -> tuple[list[CharacterMask], list[tuple[float, float, float, float]]]:
    raw, characters, excludes = locator.locate(image)
    locator.unload()
    if not characters:
        raise SystemExit(f"Qwen 沒有找到人物。原始回覆：\n{raw}")
    part_count = sum(len(character.parts) for character in characters)
    occlusion_count = sum(len(character.occludes_ids) for character in characters)
    print(
        f"Qwen 找到 {len(characters)} 人，排除區 {len(excludes)} 處，"
        f"可見部位 {part_count}，遮擋關係 {occlusion_count}",
        flush=True,
    )
    if debug_root is not None:
        _write_qwen_points(debug_root, image, characters, excludes)
    kernel = 3 if metrics is None else metrics.small_kernel
    solid_fg = _solid_foreground(foreground, kernel)
    works: list[_CharacterSeg] = []
    for index, character in enumerate(characters):
        others = [item for i, item in enumerate(characters) if i != index]
        work = _segment_character(
            rgb, sam, character, others, excludes, cfg, solid_fg, index
        )
        if work is None:
            continue
        if not np.any(work.mask):
            print(f"略過空的 Qwen 遮罩 {index + 1}", flush=True)
            continue
        if (float(work.mask.mean()) < cfg.min_instance_area_ratio * 0.25
                and not _mask_point_hits(work.mask, character.positive)):
            print(f"略過沒有語意佐證的過小 Qwen 遮罩 {index + 1}", flush=True)
            continue
        works.append(work)

    if debug_root is not None:
        _write_debug_masks(
            debug_root,
            "02_sam_raw_masks",
            [
                CharacterMask(
                    score=work.score,
                    prob=(work.initial_mask if work.initial_mask is not None else work.mask).astype(np.float32),
                    box=work.character.box,
                    seeds=list(work.positives),
                )
                for work in works
            ],
        )

    if cfg.enable_mask_retry and len(works) >= 2:
        for _round in range(2):
            changed = False
            for current in works:
                other_masks = [item.mask for item in works if item.index != current.index]
                quality = _evaluate_mask_quality(
                    current.mask,
                    current.positives,
                    [point for other in current.others for point in other.positive],
                    current.character.box,
                    cfg,
                    solid_fg,
                    excludes,
                    other_masks,
                )
                current.quality = quality
                if quality.conflict_ratio <= cfg.mask_max_conflict_ratio and not quality.foreign_hits:
                    continue
                extra: list[tuple[float, float]] = []
                for other in works:
                    if other.index == current.index:
                        continue
                    # Sample the other person's exclusive, seed-supported core,
                    # never the disputed intersection itself.
                    exclusive = other.mask & ~current.mask
                    for third in works:
                        if third.index not in (current.index, other.index):
                            exclusive &= ~third.mask
                    exclusive = _anchored_region(exclusive, other.character.positive)
                    extra.extend(_mask_anchor_points(exclusive, 3))
                retry = _segment_character(
                    rgb,
                    sam,
                    current.character,
                    current.others,
                    excludes,
                    cfg,
                    solid_fg,
                    current.index,
                    other_masks,
                    extra,
                )
                if retry is None:
                    continue
                retry_quality = _evaluate_mask_quality(
                    retry.mask,
                    retry.positives,
                    [point for other in retry.others for point in other.positive],
                    retry.character.box,
                    cfg,
                    solid_fg,
                    excludes,
                    other_masks,
                )
                retry.quality = retry_quality
                current.retry_count += retry.retry_count + 1
                if _better_quality(retry.quality, current.quality):
                    current.mask = retry.mask
                    current.logit = retry.logit
                    current.score = retry.score
                    current.quality = retry.quality
                    current.crop_box = retry.crop_box
                    current.embedding = retry.embedding
                    changed = True
                    print(f"人物 {current.index + 1} 因重疊重新分割", flush=True)
            if not changed:
                break

    detected = [
        CharacterMask(
            score=work.score,
            prob=_logit_to_prob(work.logit),
            box=work.character.box,
            seeds=list(work.character.positive),  # do not promote geometry fallback to semantic evidence
            logit=work.logit,
            retry_count=work.retry_count,
            quality_reasons=work.quality.reasons,
            character_id=work.character.character_id,
            occludes_ids=work.character.occludes_ids,
        )
        for work in works
    ]
    if debug_root is not None:
        _write_debug_masks(debug_root, "04_retry_masks", detected)
    if not detected:
        raise SystemExit(f"SAM 沒有從 Qwen 框切出人物。原始回覆：\n{raw}")
    return detected, excludes


def _refine_on_crop(
    segmenter: AnimeSegmenter,
    image: Image.Image,
    filled: np.ndarray,
    cfg: PipelineConfig,
) -> np.ndarray:
    box = _mask_box(filled, cfg.crop_pad_ratio)
    if box is None:
        return np.zeros(filled.shape, dtype=np.float32)
    x1, y1, x2, y2 = box
    crop_image = image.crop((x1, y1, x2, y2))
    crop_mask = Image.fromarray(filled[y1:y2, x1:x2].astype(np.uint8) * 255)
    crop_prob = segmenter.refine(crop_image, crop_mask)
    full = np.zeros(filled.shape, dtype=np.float32)
    full[y1:y2, x1:x2] = crop_prob
    return full


def _prepare_characters(
    image: Image.Image,
    rgb: np.ndarray,
    detected: list[CharacterMask],
    segmenter: AnimeSegmenter,
    cfg: PipelineConfig,
    metrics: ScaleMetrics,
    crop_refine: bool = False,
    allow_overlap_split: bool = True,
    apply_refine: bool = True,
) -> list[CharacterMask]:
    if not allow_overlap_split:
        # Mode B 的人數以 Qwen 為準。遮擋人物的可見面積可能低於整圖門檻，不能在這裡丟掉。
        sources = [
            (char.score, char.prob >= 0.5, char.prob, char.seeds, char.box, char.logit, char.retry_count, char.quality_reasons)
            for char in detected
            if np.any(char.prob >= 0.5)
        ]
    else:
        substantial = [char for char in detected if float((char.prob >= 0.5).mean()) >= cfg.min_instance_area_ratio]
        if len(substantial) >= 2:
            sources = [
                (char.score, char.prob >= 0.5, char.prob, char.seeds, char.box, char.logit, char.retry_count, char.quality_reasons) for char in substantial
            ]
        elif substantial and cfg.enable_overlap_split:
            regions = _split_overlapping(substantial[0].prob, rgb, cfg, metrics)
            sources = [
                (substantial[0].score, region, substantial[0].prob, substantial[0].seeds, substantial[0].box, None, substantial[0].retry_count, substantial[0].quality_reasons)
                for region in regions
            ]
        elif substantial:
            sources = [
                (char.score, char.prob >= 0.5, char.prob, char.seeds, char.box, char.logit, char.retry_count, char.quality_reasons) for char in substantial
            ]
        else:
            return []
    if not sources:
        return []

    filled_masks = [
        _fill_holes(region.astype(bool), metrics.hole_fill_max_area) for _score, region, _guide, _seeds, _box, _logit, _retries, _reasons in sources
    ]
    if not apply_refine:
        prepared: list[CharacterMask] = []
        for (score, _region, guide, seeds, box, logit, retries, reasons), filled in zip(sources, filled_masks, strict=True):
            prob = guide.astype(np.float32)
            if logit is not None:
                prob = np.where(filled, np.maximum(prob, _logit_to_prob(logit)), 0.0)
            else:
                prob = np.where(filled, np.maximum(prob, filled.astype(np.float32)), 0.0)
            prepared.append(
                CharacterMask(
                    score=score,
                    prob=prob.astype(np.float32),
                    box=box,
                    seeds=list(seeds),
                    logit=None if logit is None else np.where(filled, logit, -32.0).astype(np.float32),
                    retry_count=retries,
                    quality_reasons=reasons,
                )
            )
        return prepared

    band = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (metrics.uncertain_kernel, metrics.uncertain_kernel),
    )
    refined: list[CharacterMask] = []
    for index, ((score, _region, guide, seeds, box, logit, retries, reasons), filled) in enumerate(
        zip(sources, filled_masks, strict=True),
        start=1,
    ):
        print(f"精修 {index}/{len(sources)}", flush=True)
        if crop_refine:
            prob = _refine_on_crop(segmenter, image, filled, cfg)
        else:
            coarse = Image.fromarray(filled.astype(np.uint8) * 255)
            prob = segmenter.refine(image, coarse)
        own_conf = guide.astype(np.float32)
        if logit is not None:
            own_conf = np.maximum(own_conf, _logit_to_prob(logit))
        core = filled & (own_conf >= cfg.refine_core_threshold) & _seed_component(filled, list(seeds))
        uncertain = cv2.dilate(filled.astype(np.uint8), band) > 0
        exclude = np.zeros(filled.shape, dtype=bool)
        for other_index, other_filled in enumerate(filled_masks):
            if other_index == index - 1:
                continue
            other_core = other_filled & ~filled
            core &= ~other_filled
            exclude |= other_core
        uncertain &= ~core
        allow = (core | uncertain) & ~exclude
        merged = np.where(core, np.maximum(prob, own_conf), prob)
        merged = np.where(allow, merged, 0.0)
        front = int(guide[filled].mean() * 1000) if int(filled.sum()) else 0
        refined.append(
            CharacterMask(
                score=score,
                prob=merged.astype(np.float32),
                box=box,
                front_score=front,
                seeds=list(seeds),
                logit=None if logit is None else np.where(merged > 0, logit, -32.0).astype(np.float32),
                retry_count=retries,
                quality_reasons=reasons,
            )
        )
    return refined


def _keep_verified(
    detected: list[CharacterMask],
    foreground: np.ndarray,
    cfg: PipelineConfig,
) -> list[CharacterMask]:
    """高分候選直接收；低分候選要夠大，而且幾乎整塊落在去背前景裡。"""
    solid = foreground > 128
    kept: list[CharacterMask] = []
    for char in detected:
        if char.score >= cfg.score_threshold:
            kept.append(char)
            continue
        mask = char.prob >= cfg.score_threshold
        area = float(mask.mean())
        if area < cfg.low_score_min_area_ratio:
            continue
        inside = float((mask & solid).sum()) / max(int(mask.sum()), 1)
        if inside < cfg.low_score_min_inside:
            continue
        print(f"收下低分人物：分數 {char.score:.2f}，面積 {area:.1%}，在前景內 {inside:.0%}", flush=True)
        kept.append(char)
    return kept


def _deepest_point(mask: np.ndarray) -> tuple[int, int] | None:
    if int(mask.sum()) < 20:
        return None
    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(int(distance.argmax()), distance.shape)
    return int(x), int(y)


def _garment_anchor(
    mask: np.ndarray,
    labels: np.ndarray,
    cfg: PipelineConfig,
    metrics: ScaleMetrics,
) -> tuple[int, int] | None:
    present = np.unique(labels[mask])
    present = present[present > 0]
    best_area = 0
    best_label = 0
    min_area = max(100, metrics.core_min_area // 2)
    for label in present.tolist():
        component = labels == label
        area = int(component.sum())
        if area < min_area:
            continue
        inside = int((component & mask).sum())
        if inside / area < cfg.limb_anchor_share or inside <= best_area:
            continue
        best_area = inside
        best_label = int(label)
    if best_label == 0:
        return _deepest_point(mask)
    return _deepest_point((labels == best_label) & mask)


def _refresh_boxes(chars: list[CharacterMask], refine_threshold: float) -> None:
    named = []
    for char in chars:
        owned = char.prob >= refine_threshold
        ys, xs = np.nonzero(owned)
        if xs.size == 0:
            continue
        char.box = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
        named.append(char)
    named.sort(key=lambda char: (char.box[0], char.box[1]))
    for index, char in enumerate(named, start=1):
        char.name = f"人物{index}"


def _solid_claim(
    part: np.ndarray,
    matched: np.ndarray,
    solid: np.ndarray,
    lightness: np.ndarray,
    cfg: PipelineConfig,
    metrics: ScaleMetrics,
) -> np.ndarray:
    claim = part & matched & solid
    k = metrics.med_kernel
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    claim = (cv2.morphologyEx(claim.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0) & part & solid
    gaps = (part & solid & ~claim).astype(np.uint8)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(gaps, connectivity=8)
    small = np.zeros(count, dtype=bool)
    small[1:] = stats[1:, cv2.CC_STAT_AREA] < metrics.hand_gap_area
    claim |= small[labels]
    if not np.any(claim):
        return claim
    dark = (lightness <= cfg.outline_lightness).astype(np.uint8)
    sk = metrics.small_kernel
    blob = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (sk, sk))
    thin = (dark > 0) & ~(cv2.morphologyEx(dark, cv2.MORPH_OPEN, blob) > 0)
    reach = metrics.outline_reach * 2 + 1
    near = cv2.dilate(claim.astype(np.uint8), np.ones((reach, reach), np.uint8)) > 0
    inside = part & solid & (dark > 0) & near
    return claim | inside | (near & thin & solid)


def _transfer(
    chars: list[CharacterMask],
    owned: list[np.ndarray],
    piece: np.ndarray,
    index: int,
    other: int,
) -> int:
    if not np.any(piece):
        return 0
    chars[index].prob = np.maximum(chars[index].prob, np.where(piece, chars[other].prob, 0.0)).astype(np.float32)
    chars[other].prob = np.where(piece, 0.0, chars[other].prob).astype(np.float32)
    owned[index] |= piece
    owned[other] &= ~piece
    return int(piece.sum())


def _hand_wrist_votes(
    hand: np.ndarray,
    lab: np.ndarray,
    garments: list[np.ndarray],
    cfg: PipelineConfig,
) -> list[int] | None:
    area = int(hand.sum())
    radius = max(3, int(np.sqrt(area) * cfg.hand_palm_ratio))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    palm = cv2.morphologyEx(hand.astype(np.uint8), cv2.MORPH_OPEN, kernel) > 0
    fingers = cv2.morphologyEx((hand & ~palm).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    if int(palm.sum()) == 0 or int(fingers.sum()) < cfg.hand_finger_share * area:
        return None
    palm_y, palm_x = np.argwhere(palm).mean(axis=0)
    finger_y, finger_x = np.argwhere(fingers).mean(axis=0)
    axis = np.array([finger_x - palm_x, finger_y - palm_y], dtype=np.float64)
    length = float(np.linalg.norm(axis))
    if length < 1.0:
        return None
    axis /= length
    ring = (cv2.dilate(hand.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & ~hand
    ys, xs = np.nonzero(ring)
    offsets = np.stack([xs - palm_x, ys - palm_y], axis=1)
    cosine = (offsets @ axis) / (np.linalg.norm(offsets, axis=1) + 1e-6)
    behind = cosine <= -cfg.hand_wrist_cos
    samples = lab[ys[behind], xs[behind]]
    if samples.shape[0] == 0:
        return None
    distances = np.stack([np.sqrt(((samples - color) ** 2).sum(axis=1)) for color in garments], axis=0)
    nearest = distances.argmin(axis=0)
    close = distances.min(axis=0) <= cfg.hand_wrist_match
    return [int(((nearest == person) & close).sum()) for person in range(len(garments))]


def _reassign_hands(
    chars: list[CharacterMask],
    owned: list[np.ndarray],
    labels: np.ndarray,
    anchors: list[tuple[int, int]],
    lab: np.ndarray,
    foreground: np.ndarray,
    sam: _Sam2,
    embedding: dict[str, np.ndarray],
    cfg: PipelineConfig,
    metrics: ScaleMetrics,
) -> list[int]:
    height, width = labels.shape
    image_area = height * width
    garments = [lab[y, x] for x, y in anchors]
    solid = foreground > 128
    union = np.zeros((height, width), dtype=bool)
    for mask in owned:
        union |= mask
    areas = np.bincount(labels.ravel())
    lightness = np.bincount(labels.ravel(), weights=lab[..., 0].ravel()) / np.maximum(areas, 1)
    candidates = [
        label
        for label in range(1, areas.size)
        if cfg.hand_min_area_ratio * image_area <= areas[label] <= cfg.hand_max_area_ratio * image_area
        and lightness[label] >= cfg.hand_min_lightness
    ]
    moved = [0 for _ in chars]
    done = np.zeros((height, width), dtype=bool)
    for label in candidates:
        component = (labels == label) & ~done
        point = _deepest_point(component)
        if point is None:
            continue
        masks, scores = _sam_binary_masks(sam, embedding, [point], [1], width, height)
        best = int(np.argmax(scores))
        hand = masks[best] & union & solid
        area = int(hand.sum())
        if float(scores[best]) < cfg.hand_score_min or not cfg.hand_min_area_ratio * image_area <= area <= cfg.hand_max_area_ratio * image_area:
            continue
        done |= hand
        votes = _hand_wrist_votes(hand, lab, garments, cfg)
        if votes is None or sum(votes) < metrics.hand_min_votes:
            continue
        owner = int(np.argmax(votes))
        if votes[owner] < cfg.hand_vote_share * sum(votes):
            continue
        pair_scores = []
        for person, anchor in enumerate(anchors):
            negatives = [anchors[other] for other in range(len(anchors)) if other != person]
            _pair_masks, pair = _sam_binary_masks(
                sam,
                embedding,
                [point, anchor, *negatives],
                [1, 1, *([0] * len(negatives))],
                width,
                height,
            )
            pair_scores.append(float(pair.max()))
        if int(np.argmax(pair_scores)) != owner:
            continue
        hand = _solid_claim(hand, hand, solid, lab[..., 0], cfg, metrics)
        for other in range(len(chars)):
            if other != owner:
                moved[owner] += _transfer(chars, owned, hand & owned[other], owner, other)
    return moved


def _reassign_limbs(
    chars: list[CharacterMask],
    rgb: np.ndarray,
    foreground: np.ndarray,
    cfg: PipelineConfig,
    metrics: ScaleMetrics,
    sam: _Sam2 | None,
) -> list[CharacterMask]:
    if len(chars) < 2 or (not cfg.enable_limb_fix and not cfg.enable_hand_fix):
        return chars
    owned = [char.prob >= cfg.refine_threshold for char in chars]
    union = np.zeros(owned[0].shape, dtype=bool)
    for mask in owned:
        union |= mask
    if int(union.sum()) < max(100, int(metrics.area * 0.001)):
        return chars

    # 在工作解析度上計算色塊再放大回原圖，避免高解析度 BFS 過慢
    union_small, _ = _resize_longest(union, cfg.work_max_side)
    rgb_small, _ = _resize_longest(rgb, cfg.work_max_side)
    labels_small = _color_components(union_small, rgb_small, cfg.color_link_delta)
    labels = cv2.resize(labels_small.astype(np.int32), (metrics.width, metrics.height), interpolation=cv2.INTER_NEAREST)

    points = [_garment_anchor(mask, labels, cfg, metrics) for mask in owned]
    if any(point is None for point in points):
        return chars
    anchors = [point for point in points if point is not None]
    try:
        sam = sam if sam is not None else _Sam2()
        embedding = sam.encode(rgb)
    except Exception as exc:
        print(f"肢體補正略過：{exc}", file=sys.stderr)
        return chars

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    cores: list[np.ndarray] = []
    for mask, point in zip(owned, anchors, strict=True):
        zone = np.zeros(mask.shape, np.uint8)
        cv2.circle(zone, point, metrics.core_radius, 1, -1)
        cores.append((zone > 0) & mask)

    if cfg.enable_limb_fix:
        claims: list[np.ndarray] = []
        for index, point in enumerate(anchors):
            others = [anchors[other] for other in range(len(anchors)) if other != index]
            masks, scores = _sam_binary_masks(sam, embedding, [point, *others], [1, *([0] * len(others))], metrics.width, metrics.height)
            prompt = lab[point[1], point[0]]
            distance = np.sqrt(((lab - prompt) ** 2).sum(axis=2))
            best_gain = -1.0
            chosen: np.ndarray | None = None
            for mask, score in zip(masks, scores.tolist(), strict=True):
                if score < cfg.limb_score_min:
                    continue
                cover_own = float((mask & cores[index]).sum()) / max(int(cores[index].sum()), 1)
                cover_other = max(
                    float((mask & cores[other]).sum()) / max(int(cores[other].sum()), 1)
                    for other in range(len(cores))
                    if other != index
                )
                if cover_own < cfg.limb_own_cover or cover_other > cfg.limb_other_cover:
                    continue
                extra = np.zeros(mask.shape, dtype=bool)
                for other, region in enumerate(owned):
                    if other != index:
                        extra |= region
                extra = mask & extra & ~owned[index] & (foreground > 128)
                same = int((extra & (distance <= cfg.limb_lab_match)).sum())
                foreign = int((extra & (distance > cfg.limb_lab_match)).sum())
                gain = float(same - foreign)
                if gain > best_gain:
                    best_gain = gain
                    chosen = mask
            if chosen is None or best_gain < metrics.limb_min_gain:
                claims.append(np.zeros(union.shape, dtype=bool))
                continue
            claims.append(_solid_claim(chosen, distance <= cfg.limb_lab_match, foreground > 128, lab[..., 0], cfg, metrics))

        moved = [0 for _ in chars]
        for index, claim in enumerate(claims):
            if not np.any(claim):
                continue
            for other in range(len(chars)):
                if other == index:
                    continue
                piece = claim & owned[other] & ~cores[other] & ~claims[other]
                moved[index] += _transfer(chars, owned, piece, index, other)
        for char, count in zip(chars, moved, strict=True):
            if count:
                print(f"SAM 移回 {char.name}：{count} 像素", flush=True)

    if cfg.enable_hand_fix:
        hands = _reassign_hands(chars, owned, labels, anchors, lab, foreground, sam, embedding, cfg, metrics)
        for char, count in zip(chars, hands, strict=True):
            if count:
                print(f"手部移回 {char.name}：{count} 像素", flush=True)

    _refresh_boxes(chars, cfg.refine_threshold)
    return chars


def _apply_exclude_boxes(
    foreground: np.ndarray,
    excludes: list[tuple[float, float, float, float]],
    protect_points: list[tuple[float, float]] | None = None,
    protect_radius: int = 0,
) -> np.ndarray:
    """將 Qwen 標記的排除框（對話框／音效字等）從前景遮罩扣除。"""
    if not excludes:
        return foreground
    cleaned = foreground.copy()
    height, width = cleaned.shape
    protect = np.zeros((height, width), dtype=np.uint8)
    if protect_points and protect_radius > 0:
        for px, py in protect_points:
            cv2.circle(
                protect,
                (int(round(px)), int(round(py))),
                protect_radius,
                1,
                thickness=-1,
            )
    for x1, y1, x2, y2 in excludes:
        ix1, iy1 = max(0, int(round(x1))), max(0, int(round(y1)))
        ix2, iy2 = min(width, int(round(x2))), min(height, int(round(y2)))
        region = cleaned[iy1:iy2, ix1:ix2]
        keep = protect[iy1:iy2, ix1:ix2] > 0
        region[~keep] = 0
        cleaned[iy1:iy2, ix1:ix2] = region
    return cleaned


def split_image(job: SplitJob) -> tuple[Path, Path | None, list[CharacterMask]]:
    cfg = job.config
    with Image.open(job.input_path) as source:
        image = source.convert("RGB")
        original = source.convert("RGBA") if cfg.preserve_original else None
    rgb = np.asarray(image)
    metrics = ScaleMetrics.from_shape(image.height, image.width, cfg)

    if job.mode == "b":
        _require_qwen_weights()
    segmenter = AnimeSegmenter()
    sam: _Sam2 | None = None
    excludes: list[tuple[float, float, float, float]] = []

    print(f"模式 {job.mode.upper()}，原圖 {image.width}x{image.height}", flush=True)
    foreground = _foreground_alpha(image)

    if job.mode == "b":
        print("Qwen 定位人物與排除物", flush=True)
        locator = _QwenLocator(cfg)
        sam = _Sam2()
        try:
            debug_root = None
            if cfg.debug_dir is not None:
                debug_root = Path(cfg.debug_dir) / job.input_path.stem
                debug_root.mkdir(parents=True, exist_ok=True)
            detected, excludes = _detect_with_qwen(
                image, rgb, locator, sam, cfg, foreground, metrics, debug_root
            )
        finally:
            locator.unload()
        # Rectangular exclusion hints cannot erase genuine overlapping limbs.
        safe_excludes = [b for b in excludes if all(_iou(b, c.box) == 0 for c in detected)]
        foreground = _apply_exclude_boxes(foreground, safe_excludes)
        print(f"粗分割 {len(detected)} 人", flush=True)
        if cfg.debug_dir is not None:
            _write_conflict_map(debug_root, detected)  # before mutating masks
        if cfg.limit_to_foreground:
            _limit_to_foreground(detected, foreground, metrics.med_kernel)
        refined, unresolved = _assign_visible_ownership(detected, cfg)
        contested = unresolved.copy()
        unresolved |= _remove_islands(
            refined, max(16, int(metrics.area * cfg.island_min_area_ratio)), foreground.shape
        )
        # Do not assign missing foreground to a person based on proximity alone.
        assigned = np.zeros(foreground.shape, dtype=bool)
        for char in refined:
            assigned |= char.prob > 0
        unresolved |= (foreground > 128) & ~assigned
        # 緊貼人物外緣的前景細環交給邊緣處理，不丟到待確認層。
        matte_radius = max(2, int(round(metrics.diag * cfg.matte_radius_diag_ratio)))
        fringe = np.zeros(foreground.shape, dtype=bool)
        if not cfg.preserve_original:
            size = matte_radius * 2 + 1
            near = cv2.dilate(
                assigned.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)),
            ) > 0
            fringe = unresolved & ~contested & near & (foreground > 128)
            unresolved &= ~fringe
        if cfg.debug_dir is not None:
            _write_debug_masks(debug_root, "05_refined_masks", refined)
            _mask_preview(unresolved.astype(np.float32)).save(debug_root / "07_unresolved.png")
        print(f"待確認前景 {int(unresolved.sum())} 像素", flush=True)
    else:
        print("偵測人物", flush=True)
        floor = min(cfg.score_threshold, cfg.low_score_floor)
        detected = _keep_verified(segmenter.detect(image, floor, cfg), foreground, cfg)
        print(f"粗分割 {len(detected)} 人", flush=True)
        refined = _prepare_characters(image, rgb, detected, segmenter, cfg, metrics)

    if job.mode == "b":
        ordered = refined
    else:
        print("對齊前景殘差", flush=True)
        refined = _absorb_residual(refined, foreground, image, segmenter, cfg, metrics)
        ordered = _assign_exclusive(refined, cfg)

    if job.mode != "b" and (cfg.enable_limb_fix or cfg.enable_hand_fix):
        print("補正遮擋的肢體／手部", flush=True)
        ordered = _reassign_limbs(ordered, rgb, foreground, cfg, metrics, sam)

    if not ordered and job.mode != "b":
        raise SystemExit("沒有分離出人物")

    if job.mode != "b":
        recovered = _recover_unassigned_foreground(ordered, foreground, cfg)
        if recovered:
            _refresh_boxes(ordered, cfg.refine_threshold)
        print(f"補回未分配前景 {recovered} 像素", flush=True)
    if cfg.debug_dir is not None:
        debug_root = Path(cfg.debug_dir) / job.input_path.stem
        debug_root.mkdir(parents=True, exist_ok=True)
        _write_debug_masks(debug_root, "06_final_masks", ordered)
        _write_debug_report(debug_root, ordered, foreground)
        if job.mode == "b":
            report_path = debug_root / "quality_report.json"
            report = json.loads(report_path.read_text(encoding="utf-8"))
            report["unresolved_pixels"] = int(unresolved.sum())
            report["detected_people"] = len(detected)
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    pending = None
    if job.mode == "b" and np.any(unresolved):
        rgba = np.asarray(original if original is not None else image.convert("RGBA"))
        pending = Image.fromarray(np.where(unresolved[..., None], rgba, 0).astype(np.uint8))
    if original is not None:
        background, characters = _preserve_layers(original, ordered)
        if pending is not None:
            background = Image.fromarray(np.where(unresolved[..., None], 0, np.asarray(background)).astype(np.uint8))
    else:
        if job.mode == "b":
            characters = _matte_layers(rgb, ordered, unresolved, fringe, matte_radius)
        else:
            characters = [_cutout(rgb, char.prob, cfg) for char in ordered]
        alphas = [np.asarray(cut.getchannel("A")) for cut in characters]
        if pending is not None:
            alphas.append(np.asarray(pending.getchannel("A")))
        background = _inpaint_background(rgb, alphas, cfg)
    layers = [("背景", background)]
    if pending is not None:
        layers.append(("待確認前景", pending))
    for char, cut in zip(ordered, characters, strict=True):
        char.image = cut
        layers.append((char.name, cut))
    _save_psd(job.output_psd, layers, original=original)

    folder = job.output_psd.parent / job.output_psd.stem
    folder.mkdir(parents=True, exist_ok=True)
    for name, layer in layers:
        layer.save(folder / f"{name}.png")

    source_rgba = original if original is not None else image.convert("RGBA")
    _log_composite(source_rgba, layers, preserve_original=original is not None)
    _log_layer_quality(rgb, foreground, background, characters)
    for char in ordered:
        print(f"{char.name} 分數 {char.score:.2f} 框 {tuple(int(v) for v in char.box)} 前層像素 {char.front_score}")

    clip_path = job.output_psd.with_suffix(".clip")
    try:
        problems = _save_clip(job.output_psd, clip_path)
    except Exception as exc:
        print(f"PSD 已寫出，.clip 轉換失敗：{exc}", file=sys.stderr)
        return job.output_psd, None, ordered
    if problems:
        print("PSD 已寫出，.clip 驗證失敗：", file=sys.stderr)
        for problem in problems:
            print(problem, file=sys.stderr)
        return job.output_psd, None, ordered
    print(f"輸出 {job.output_psd}")
    print(f"輸出 {clip_path}")
    return job.output_psd, clip_path, ordered


def _log_layer_quality(
    rgb: np.ndarray,
    foreground: np.ndarray,
    background: Image.Image,
    characters: list[Image.Image],
) -> None:
    outside = np.ones(rgb.shape[:2], dtype=bool)
    opaque_error = []
    alphas = [np.asarray(cut.getchannel("A")) for cut in characters]
    for cut, alpha in zip(characters, alphas, strict=True):
        outside &= alpha == 0
        opaque = alpha == 255
        if int(opaque.sum()) == 0:
            continue
        color = np.asarray(cut)[..., :3]
        errors = color[opaque].astype(np.int16) - rgb[opaque].astype(np.int16)
        opaque_error.append(float(np.abs(errors).mean()))
    bg_rgb = np.asarray(background)[..., :3]
    outside_error = (
        float(np.abs(bg_rgb[outside].astype(np.int16) - rgb[outside].astype(np.int16)).mean())
        if int(outside.sum())
        else 0.0
    )
    visible_fg = foreground > 128
    print(f"前景占比 {visible_fg.mean():.1%}，人物圖層占比 {(~outside).mean():.1%}")
    print(f"前景未分配像素 {np.count_nonzero(visible_fg & outside)} / {np.count_nonzero(visible_fg)}")
    if opaque_error:
        print(f"人物不透明區與原圖平均差 {sum(opaque_error) / len(opaque_error):.2f}")
    print(f"背景未遮區與原圖平均差 {outside_error:.2f}")


def _mask_preview(mask: np.ndarray) -> Image.Image:
    array = mask.astype(np.float32)
    if array.max() <= 1.0:
        array = array * 255.0
    return Image.fromarray(np.clip(array, 0, 255).astype(np.uint8))


def _write_qwen_points(
    debug_root: Path,
    image: Image.Image,
    characters: list[QwenCharacter],
    excludes: list[tuple[float, float, float, float]],
) -> None:
    canvas = np.asarray(image.convert("RGB")).copy()
    for character in characters:
        x1, y1, x2, y2 = (int(round(value)) for value in character.box)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 180, 255), 2)
        for part in character.parts:
            px, py = part.point
            cv2.circle(canvas, (int(round(px)), int(round(py))), 5, (0, 255, 180), 1)
        for px, py in character.positive:
            cv2.circle(canvas, (int(round(px)), int(round(py))), 4, (0, 220, 0), -1)
        for px, py in character.negative:
            cv2.circle(canvas, (int(round(px)), int(round(py))), 4, (220, 0, 0), -1)
    for x1, y1, x2, y2 in excludes:
        cv2.rectangle(
            canvas,
            (int(round(x1)), int(round(y1))),
            (int(round(x2)), int(round(y2))),
            (255, 210, 0),
            2,
        )
    debug_root.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(debug_root / "01_qwen_points.png")


def _write_conflict_map(debug_root: Path, chars: list[CharacterMask]) -> None:
    if not chars:
        return
    claimed = np.zeros(chars[0].prob.shape, dtype=np.int32)
    for char in chars:
        claimed += (char.prob >= 0.5).astype(np.int32)
    preview = np.zeros((*claimed.shape, 3), dtype=np.uint8)
    preview[claimed == 1] = (180, 180, 180)
    preview[claimed >= 2] = (220, 40, 40)
    debug_root.mkdir(parents=True, exist_ok=True)
    Image.fromarray(preview).save(debug_root / "03_conflict_map.png")


def _write_debug_masks(
    debug_root: Path,
    stage: str,
    chars: list[CharacterMask],
) -> None:
    folder = debug_root / stage
    folder.mkdir(parents=True, exist_ok=True)
    for index, char in enumerate(chars, start=1):
        name = char.name or f"人物{index}"
        _mask_preview(char.prob).save(folder / f"{name}.png")
        if char.logit is not None:
            logit = char.logit
            scaled = (logit - float(logit.min())) / max(float(logit.max() - logit.min()), 1e-6)
            _mask_preview(scaled).save(folder / f"{name}_logit.png")


def _write_debug_report(
    debug_root: Path,
    chars: list[CharacterMask],
    foreground: np.ndarray,
) -> None:
    claimed = np.zeros(foreground.shape, dtype=np.int32)
    overlap = np.zeros(foreground.shape, dtype=np.int32)
    for char in chars:
        owned = char.prob > 0
        overlap += owned.astype(np.int32)
        claimed[owned] += 1
    visible = foreground > 128
    visible_count = int(np.count_nonzero(visible))
    overlap_pixels = int(np.count_nonzero(overlap >= 2))
    report = {
        "people": len(chars),
        "unassigned_foreground": int(np.count_nonzero(visible & (claimed == 0))),
        "overlap_pixels": overlap_pixels,
        "overlap_ratio": (overlap_pixels / visible_count) if visible_count else 0.0,
        "retry_count": int(sum(char.retry_count for char in chars)),
        "names": [char.name for char in chars],
        "quality_reasons": [list(char.quality_reasons) for char in chars],
        "occludes": [list(char.occludes_ids) for char in chars],
    }
    (debug_root / "quality_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    ownership = np.zeros((*foreground.shape, 3), dtype=np.uint8)
    palette = [(220, 60, 60), (60, 120, 220), (60, 180, 90), (220, 180, 40), (180, 80, 200)]
    for index, char in enumerate(chars):
        ownership[char.prob > 0] = palette[index % len(palette)]
    Image.fromarray(ownership).save(debug_root / "06_final_ownership.png")


def _load_config(args: argparse.Namespace) -> PipelineConfig:
    data: dict[str, Any] = {}
    if args.profile is not None:
        profile_path = args.profile.expanduser().resolve()
        if not profile_path.is_file():
            raise SystemExit(f"找不到設定檔：{profile_path}")
        data = json.loads(profile_path.read_text(encoding="utf-8"))
    if args.score is not None:
        data["score_threshold"] = args.score
    if args.refine_score is not None:
        data["refine_threshold"] = args.refine_score
    if args.no_overlap_split:
        data["enable_overlap_split"] = False
    if args.enable_limb_fix:
        data["enable_limb_fix"] = True
    if args.enable_hand_fix:
        data["enable_hand_fix"] = True
    if args.enable_legacy_patches:
        data["enable_legacy_patches"] = True
    if args.preserve_original:
        data["preserve_original"] = True
    if args.no_mask_retry:
        data["enable_mask_retry"] = False
    if getattr(args, "debug_dir", None) is not None:
        data["debug_dir"] = args.debug_dir
    return PipelineConfig(**data)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="泛用化 A/B：把圖中每個人與背景拆成 PSD / CLIP 圖層。")
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=ROOT / "data",
        help="輸入圖片或資料夾，預設 data 內全部圖檔（含子資料夾）",
    )
    parser.add_argument("-o", "--output", type=Path, default=None, help="輸出 PSD 路徑")
    parser.add_argument("--profile", type=Path, default=None, help="JSON 設定檔路徑（覆寫預設 PipelineConfig）")
    parser.add_argument("--score", type=float, default=None, help="覆寫實例分數閾值")
    parser.add_argument("--refine-score", type=float, default=None, help="覆寫精修遮罩閾值")
    parser.add_argument("--no-overlap-split", action="store_true", help="停用重疊人物色塊拆解")
    parser.add_argument("--enable-limb-fix", action="store_true", help="啟用 SAM 2 肢體越界色彩補正")
    parser.add_argument("--enable-hand-fix", action="store_true", help="啟用 SAM 2 手部袖口投票補正")
    parser.add_argument("--enable-legacy-patches", action="store_true", help="啟用舊版特定圖補丁（如粉紅角落框移除）")
    parser.add_argument(
        "--preserve-original",
        action="store_true",
        help="保留原圖 RGBA，只分配像素；不重畫邊緣，背景遮擋處留透明",
    )
    parser.add_argument(
        "--no-mask-retry",
        action="store_true",
        help="停用 Mode B 遮罩品質驗證後的重新分割",
    )
    parser.add_argument(
        "--debug-dir",
        type=Path,
        default=None,
        help="寫出各階段遮罩與 quality_report.json；預設關閉",
    )
    parser.add_argument(
        "--mode",
        choices=("a", "b", "ai"),
        default="a",
        help="a=既有分割（預設）；b/ai=Qwen 語意定位（框／點／排除）後再 SAM／精修",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    sources = iter_inputs(args.input)
    if len(sources) > 1 and args.output is not None:
        raise SystemExit("批次模式不要指定 -o，結果會寫到 output\\")

    cfg = _load_config(args)
    mode = "b" if args.mode in {"b", "ai"} else "a"
    print(f"共 {len(sources)} 張，模式 {mode.upper()}", flush=True)
    failed = False
    for src in sources:
        print(f"處理 {src.name}", flush=True)
        output = args.output if args.output is not None else _default_psd(
            src, mode, preserve_original=cfg.preserve_original,
        )
        try:
            job = SplitJob(
                input_path=src,
                output_psd=output,
                mode=mode,
                config=cfg,
            )
        except ValueError as exc:
            print(exc, file=sys.stderr)
            return 1
        _psd_path, clip_path, _chars = split_image(job)
        failed = failed or clip_path is None
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())