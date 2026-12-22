"""split_layers 的 A/B 實驗版：模式 A 走既有分割，模式 B 用本機 uncensored Qwen3-VL 定位人物。

原檔 split_layers.py 不改。Mode B 只從本機載入權重，不會自動下載 Qwen。用法（PowerShell）::

    python split_layers_ab.py
    python split_layers_ab.py data\\images.jpg --mode a -o output\\ab_a.psd
    python split_layers_ab.py data\\images.jpg --mode b -o output\\ab_b.psd
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import subprocess
import sys
import urllib.request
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
from remove_bg import defringe, harden_alpha, iter_inputs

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
SCORE_THRESHOLD = 0.3
REFINE_THRESHOLD = 0.3
BOX_NMS_IOU = 0.8
MASK_NMS_IOU = 0.5
MAX_CANDIDATES = 20
MIN_INSTANCE_AREA = 0.015
# 非典型畫風（手繪、厚塗）的分數常落在 0.1 上下；低分候選要再經前景驗證才收。
LOW_SCORE_FLOOR = 0.08
LOW_SCORE_MIN_AREA = 0.05
LOW_SCORE_MIN_INSIDE = 0.85
LARGE_RESIDUAL_AREA = 0.08
SAM_ENCODER_NAME = "sam2_hiera_tiny.encoder.onnx"
SAM_DECODER_NAME = "sam2_hiera_tiny.decoder.onnx"
SAM_URL = "https://huggingface.co/vietanhdev/segment-anything-2-onnx-models/resolve/main"
SAM_SIZE = 1024
SAM_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
SAM_STD = np.array([0.229, 0.224, 0.225], np.float32)
# 點提示遮罩要蓋住自己的衣服核心、避開對方核心，再只搬顏色相近的越界像素。
LIMB_LAB_MATCH = 22.0
LIMB_MIN_GAIN = 800
LIMB_SCORE_MIN = 0.35
LIMB_OWN_COVER = 0.40
LIMB_OTHER_COVER = 0.15
LIMB_CORE_RADIUS = 24
LIMB_ANCHOR_SHARE = 0.55
HAND_GAP_AREA = 300
OUTLINE_LIGHTNESS = 100.0
OUTLINE_REACH = 3
HAND_MIN_AREA = 0.002
HAND_MAX_AREA = 0.03
HAND_MIN_LIGHTNESS = 185.0
HAND_SCORE_MIN = 0.85
HAND_PALM_RATIO = 0.16
HAND_FINGER_SHARE = 0.10
HAND_WRIST_COS = 0.7
HAND_WRIST_MATCH = 30.0
HAND_MIN_VOTES = 60
HAND_VOTE_SHARE = 0.55
ALPHA_LOW = 16
ALPHA_HIGH = 230
QWEN_HF_ID = "huihui-ai/Huihui-Qwen3-VL-8B-Instruct-abliterated"
QWEN_DIR_NAME = "qwen3-vl-8b-uncensored"
QWEN_MIN_PIXELS = 256 * 32 * 32
QWEN_MAX_PIXELS = 1280 * 32 * 32
QWEN_MAX_NEW_TOKENS = 1024
CROP_PAD_RATIO = 0.10
CROP_MAX_SIDE = 1024
QWEN_MIN_BOX_AREA = 0.008
QWEN_PROMPT = (
    "Locate every anime or illustration character in this image. "
    "Return only a JSON array. Each item must be "
    '{"bbox_2d": [x1, y1, x2, y2], "label": "short description"}. '
    "bbox_2d uses relative coordinates in [0, 1000], "
    "x1 y1 is top-left and x2 y2 is bottom-right. "
    "Do not include speech bubbles, weapons alone, or background buildings. "
    "No markdown, no explanation."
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
    """用 1×1 dynamic conv 把原型特徵組成單人機率圖。proto 為 (C, H, W)。

    相對座標跟 RTMDet-Ins 一樣：錨點與原型格點都在輸入圖的像素座標，再除以 stride*8。
    """
    channels, height, width = proto.shape
    in_channels = channels + 2
    hidden = 8
    sizes = [
        hidden * in_channels,
        hidden * hidden,
        hidden,
        hidden,
        hidden,
        1,
    ]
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


def _resize_pad(image: Image.Image, size: int, pad_value: int | tuple[int, int, int]) -> tuple[Image.Image, tuple[int, int, int, int]]:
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


@dataclass
class CharacterMask:
    score: float
    prob: np.ndarray
    box: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    name: str = ""
    front_score: int = 0
    image: Image.Image | None = field(default=None, repr=False)


class SplitJob(BaseModel):
    """單張圖的分層參數。"""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    input_path: Path
    output_psd: Path
    score_threshold: float = Field(default=SCORE_THRESHOLD, ge=0.0, le=1.0)
    refine_threshold: float = Field(default=REFINE_THRESHOLD, ge=0.0, le=1.0)
    mode: Literal["a", "b"] = "a"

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
    """RTMDet 實例分割加上 ISNet 邊緣精修。保留所有過閾值的人，不只最高分。"""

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
        mask_threshold: float = SCORE_THRESHOLD,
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
            peaks = _local_peaks(_sigmoid(_spatial_map(outputs[score_key])), score_threshold, MAX_CANDIDATES)
            for score, row, col in peaks:
                anchor_x = col * stride
                anchor_y = row * stride
                box = _distance_to_box(anchor_x, anchor_y, _vector_at(outputs[box_key], row, col))
                kernel = _vector_at(outputs[coeff_key], row, col)
                candidates.append((score, stride, row, col, box, kernel))
        if not candidates:
            return []

        candidates.sort(key=lambda item: item[0], reverse=True)
        candidates = candidates[:MAX_CANDIDATES]
        keep = _nms_boxes([item[4] for item in candidates], [item[0] for item in candidates], BOX_NMS_IOU)
        chosen = [candidates[index] for index in keep]

        detected: list[CharacterMask] = []
        binaries: list[np.ndarray] = []
        for score, stride, row, col, box, kernel in chosen:
            coarse = _dynamic_mask(proto, kernel, col * stride, row * stride, stride)
            prob = _prob_to_image(coarse, rgb.size, pad_w, pad_h, content_w, content_h, self.seg_w, self.seg_h)
            binary = prob >= mask_threshold
            if binaries and any(_mask_iou(binary, previous) >= MASK_NMS_IOU for previous in binaries):
                continue
            if int(binary.sum()) < MIN_INSTANCE_AREA * prob.size:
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
    refine_threshold: float,
) -> list[CharacterMask]:
    height, width = foreground.shape
    image_area = height * width
    covered = np.zeros((height, width), dtype=bool)
    for char in chars:
        covered |= char.prob >= refine_threshold
    residual = ((foreground > 128) & ~covered).astype(np.uint8)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(residual, connectivity=8)
    # 只橋接抗鋸齒缺口。對話框離身體約十像素，不能用大核整塊吸進來。
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dilated = [cv2.dilate((char.prob >= refine_threshold).astype(np.uint8), kernel) > 0 for char in chars]
    large_area = int(LARGE_RESIDUAL_AREA * image_area)
    grown: list[CharacterMask] = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        component = labels == label
        if not dilated:
            continue
        overlaps = [int(np.count_nonzero(component & zone)) for zone in dilated]
        best = int(np.argmax(overlaps))
        if overlaps[best] <= 0 or overlaps[best] * 2 < area:
            # 大部分像素沒貼著人物，例如右上角對話框，留在背景。
            continue
        if area >= large_area:
            print(f"殘差補上人物，面積 {area}", flush=True)
            coarse = Image.fromarray(component.astype(np.uint8) * 255)
            prob = segmenter.refine(image, coarse)
            keep = cv2.dilate(component.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
            grown.append(CharacterMask(score=0.0, prob=np.where(keep, prob, 0.0)))
            continue
        adjacent = component & dilated[best]
        extra = np.where(adjacent, foreground.astype(np.float32) / 255.0, 0.0)
        chars[best].prob = np.maximum(chars[best].prob, extra)
    chars.extend(grown)
    return chars


def _assign_exclusive(chars: list[CharacterMask], refine_threshold: float) -> list[CharacterMask]:
    if not chars:
        return []
    stack = np.stack([char.prob for char in chars], axis=0)
    winner = np.argmax(stack, axis=0)
    peak = stack.max(axis=0)
    valid = peak >= refine_threshold
    contested = (stack >= refine_threshold).sum(axis=0) >= 2
    kept: list[CharacterMask] = []
    for index, char in enumerate(chars):
        owned = (winner == index) & valid
        if int(owned.sum()) < MIN_INSTANCE_AREA * peak.size:
            continue
        char.prob = np.where(owned, peak, 0.0).astype(np.float32)
        char.front_score += int(np.count_nonzero(owned & contested))
        ys, xs = np.nonzero(owned)
        char.box = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
        kept.append(char)
    named = sorted(kept, key=lambda char: (char.box[0], char.box[1]))
    for index, char in enumerate(named, start=1):
        char.name = f"人物{index}"
    return sorted(kept, key=lambda char: (char.front_score, -int((char.prob > 0).sum())))


def _cutout(rgb: np.ndarray, prob: np.ndarray) -> Image.Image:
    alpha = np.clip(prob * 255.0, 0, 255).astype(np.uint8)
    alpha = harden_alpha(alpha, ALPHA_LOW, ALPHA_HIGH)
    color = defringe(rgb, alpha)
    return Image.fromarray(np.dstack([color, alpha]), mode="RGBA")


def _inpaint_background(rgb: np.ndarray, alphas: list[np.ndarray]) -> Image.Image:
    if not alphas:
        plate = rgb
    else:
        union = np.zeros(rgb.shape[:2], dtype=np.uint8)
        for alpha in alphas:
            union = np.maximum(union, (alpha > ALPHA_LOW).astype(np.uint8))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        union = cv2.dilate(union, kernel, iterations=2)
        plate = cv2.inpaint(rgb, union * 255, 3, cv2.INPAINT_TELEA)
    alpha = np.full(rgb.shape[:2], 255, dtype=np.uint8)
    return Image.fromarray(np.dstack([plate, alpha]), mode="RGBA")


def _save_psd(path: Path, layers: list[tuple[str, Image.Image]]) -> None:
    from psd_tools import PSDImage

    width, height = layers[0][1].size
    psd = PSDImage.new(mode="RGBA", size=(width, height))
    for name, image in layers:
        # 舊版圖層名只能存 Mac Roman。先建圖層再改名，中文會寫進 Unicode 名稱。
        layer = psd.create_pixel_layer(image.convert("RGBA"), name="layer")
        layer.name = name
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


def _default_psd(src: Path, mode: str = "a") -> Path:
    suffix = "" if mode == "a" else "_b"
    return ROOT / "output" / f"{src.stem}{suffix}.psd"


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """補上不接觸畫布邊緣的洞，例如白襯衫被閾值挖空的部分。"""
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
        # 大衣的對話框也像洞，但不能補。只補襯衫上的小破洞。
        if not touches_border and int(stats[label, cv2.CC_STAT_AREA]) <= 600:
            filled[labels == label] = True
    return filled


def _geodesic(foreground: np.ndarray, seed: np.ndarray) -> np.ndarray:
    """前景遮罩裡，每個像素走到種子的步數。到不了的位置是 -1。"""
    from collections import deque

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


def _drop_corner_marks(region: np.ndarray, rgb: np.ndarray, seed_xy: tuple[float, float]) -> np.ndarray:
    """拿掉離人物種子很遠、貼在畫面上緣的粉紅對話框。"""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue = hsv[..., 0]
    pink = ((hue >= 145) | (hue <= 8)) & (hsv[..., 1] > 70) & (hsv[..., 2] > 150) & region
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(pink.astype(np.uint8), connectivity=8)
    drop = np.zeros(region.shape, dtype=bool)
    height = region.shape[0]
    seed_x, seed_y = seed_xy
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        center_x = float(centroids[label, 0])
        center_y = float(centroids[label, 1])
        if area < 80 or center_y > height * 0.22:
            continue
        if (center_x - seed_x) ** 2 + (center_y - seed_y) ** 2 < 80.0**2:
            continue
        drop[labels == label] = True
    if not np.any(drop):
        return region
    drop = cv2.dilate(drop.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    drop &= np.arange(height)[:, None] < int(height * 0.30)
    return region & ~drop


_COLOR_LINK = 36
_CORE_RADIUS = 4.0
_CORE_MIN_AREA = 800
_CORE_MIN_FRACTION = 0.12


def _color_components(foreground: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """前景裡顏色相近的相鄰像素結成一塊，避免之後從頭髮中間切開。"""
    from collections import deque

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
                if gap > _COLOR_LINK:
                    continue
                visited[ny, nx] = True
                labels[ny, nx] = current
                queue.append((ny, nx))
    return labels


def _split_thick_pieces(labels: np.ndarray) -> np.ndarray:
    """一塊顏色同時包住兩個人時，從較厚的兩個核心沿細頸切開。"""
    height, width = labels.shape
    pieces = labels.copy()
    next_id = int(pieces.max()) + 1
    areas = np.bincount(labels.ravel())
    for label in range(1, areas.size):
        area = int(areas[label])
        if area < _CORE_MIN_AREA * 2:
            continue
        component = labels == label
        distance = cv2.distanceTransform(component.astype(np.uint8), cv2.DIST_L2, 3)
        count, cores, stats, centroids = cv2.connectedComponentsWithStats((distance >= _CORE_RADIUS).astype(np.uint8), 8)
        minimum = max(_CORE_MIN_AREA, int(area * _CORE_MIN_FRACTION))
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


def _split_bright_mass(pieces: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """白襯衫和皮膚被連成一塊時，把最大片亮區拆開，避免整件襯衫跟腿分到同一人。"""
    lightness = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0]
    result = pieces.copy()
    next_id = int(result.max()) + 1
    areas = np.bincount(pieces.ravel())
    for label in range(1, areas.size):
        area = int(areas[label])
        if area < 25_000:
            continue
        component = pieces == label
        bright = (component & (lightness >= 228)).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, kernel)
        bright = (bright > 0) & component
        bright = bright.astype(np.uint8)
        count, cores, stats, _centroids = cv2.connectedComponentsWithStats(bright, connectivity=8)
        if count < 2:
            continue
        biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        bright_area = int(stats[biggest, cv2.CC_STAT_AREA])
        if bright_area < area * 0.2 or area - bright_area < area * 0.2:
            continue
        result[component & (cores != biggest)] = next_id
        next_id += 1
    return result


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


def _piece_owner(pieces: np.ndarray, anchors: np.ndarray, rgb: np.ndarray) -> np.ndarray | None:
    """先鎖定明顯屬於某人的色塊（整顆頭），其餘色塊跟著相鄰的已鎖定區塊。"""
    import heapq

    height, width = pieces.shape
    present = np.unique(pieces)
    present = present[present > 0]
    if present.size < 2:
        return None
    remap = np.zeros(int(present.max()) + 1, np.int32)
    remap[present] = np.arange(1, present.size + 1)
    compact = remap[pieces]
    flat = compact.ravel()
    count = np.bincount(flat).astype(np.float64)
    xs = np.arange(width, dtype=np.float64)[None, :]
    ys = np.arange(height, dtype=np.float64)[:, None]
    nearer_girl = (
        (xs - float(anchors[1, 0])) ** 2 + (ys - float(anchors[1, 1])) ** 2
        < (xs - float(anchors[0, 0])) ** 2 + (ys - float(anchors[0, 1])) ** 2
    ).astype(np.float64)
    girl_votes = np.bincount(flat, weights=nearer_girl.ravel())
    share = np.zeros_like(count)
    valid = count > 0
    share[valid] = girl_votes[valid] / count[valid]
    owner = np.full(count.shape, -1, np.int8)
    confident = count >= 400
    owner[confident & (share >= 0.60)] = 1
    owner[confident & (share <= 0.25)] = 0
    owner[0] = -1
    locked = owner >= 0
    if not np.any(owner == 0) or not np.any(owner == 1):
        owner[valid] = (share[valid] >= 0.5).astype(np.int8)
        owner[0] = -1

    borders = _piece_borders(compact, int(present.size))
    adjacent: list[list[tuple[int, float]]] = [[] for _ in range(int(present.size) + 1)]
    for (left, right), shared in borders.items():
        weight = 1.0 / shared
        adjacent[left].append((right, weight))
        adjacent[right].append((left, weight))
    distance = np.full((2, int(present.size) + 1), np.inf, np.float64)
    for person in (0, 1):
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
        reachable = np.isfinite(distance[:, label])
        if not np.any(reachable):
            owner[label] = 1 if share[label] >= 0.5 else 0
        elif reachable[0] and (not reachable[1] or distance[0, label] <= distance[1, label]):
            owner[label] = 0
        else:
            owner[label] = 1
    lightness = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0].ravel().astype(np.float64)
    mean_light = np.bincount(flat, weights=lightness) / np.maximum(count, 1)
    grid_x = np.broadcast_to(np.arange(width, dtype=np.float64), (height, width)).ravel()
    grid_y = np.broadcast_to(np.arange(height, dtype=np.float64)[:, None], (height, width)).ravel()
    center_x = np.bincount(flat, weights=grid_x) / np.maximum(count, 1)
    center_y = np.bincount(flat, weights=grid_y) / np.maximum(count, 1)
    for label in range(1, owner.shape[0]):
        if locked[label] or count[label] <= 0 or count[label] >= 2500 or mean_light[label] < 220:
            continue
        dist_man = (center_x[label] - float(anchors[0, 0])) ** 2 + (center_y[label] - float(anchors[0, 1])) ** 2
        dist_girl = (center_x[label] - float(anchors[1, 0])) ** 2 + (center_y[label] - float(anchors[1, 1])) ** 2
        owner[label] = 0 if dist_man <= dist_girl else 1
    mask = owner[compact]
    return np.stack([(mask == person) & (compact > 0) for person in (0, 1)], axis=0)


def _return_bright_scraps(owned: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """女生圖層上、不接頭髮的白襯衫碎片還給左側的人。"""
    if owned.shape[0] != 2:
        return owned
    lightness = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0]
    girl = owned[1]
    bright = (girl & (lightness >= 225)).astype(np.uint8)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(bright, connectivity=8)
    height, width = girl.shape
    scraps = np.zeros(girl.shape, dtype=bool)
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        top = int(stats[label, cv2.CC_STAT_TOP])
        center_x = float(centroids[label, 0])
        if area > 4000 or center_x > width * 0.55:
            continue
        if top < int(height * 0.12) and center_x > width * 0.35:
            continue
        scraps[labels == label] = True
    if not np.any(scraps):
        return owned
    result = owned.copy()
    result[0] = owned[0] | scraps
    result[1] = girl & ~scraps
    return result


def _split_overlapping(prob: np.ndarray, rgb: np.ndarray) -> list[np.ndarray]:
    """一個實例包住疊在一起的兩個人時，依色塊完整歸屬，而不是直線對切。"""
    height, width = prob.shape
    foreground = prob >= 0.55
    single = [prob >= 0.5]
    if float(foreground.mean()) < 0.2:
        return single
    rows = np.arange(height)[:, None]
    upper = foreground & (rows < int(height * 0.55))
    ys, xs = np.nonzero(upper)
    if xs.size < 32:
        return single
    points = np.stack([xs, ys], axis=1).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _compactness, _point_labels, centers = cv2.kmeans(points, 2, None, criteria, 8, cv2.KMEANS_PP_CENTERS)
    centers = centers[np.argsort(centers[:, 0])]
    seed_distance = float(np.hypot(*(centers[0] - centers[1])))
    if seed_distance < width * 0.18:
        return single

    pieces = _split_bright_mass(_split_thick_pieces(_color_components(foreground, rgb)), rgb)
    owned = _piece_owner(pieces, centers, rgb)
    if owned is not None:
        owned = _return_bright_scraps(owned, rgb)
    if owned is None:
        return single
    regions: list[np.ndarray] = []
    for index in range(owned.shape[0]):
        region = _fill_holes(owned[index])
        if float(region.mean()) < 0.08:
            return single
        seed = (float(centers[index, 0]), float(centers[index, 1]))
        regions.append(_drop_corner_marks(region, rgb, seed))
    print(f"重疊人物拆成 {len(regions)} 人，種子距 {seed_distance:.0f}", flush=True)
    return regions


def _qwen_dir() -> Path:
    override = os.environ.get("QWEN_VL_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return (MODEL_DIR / QWEN_DIR_NAME).resolve()


def _qwen_download_hint() -> str:
    return (
        "huggingface-cli download "
        f"{QWEN_HF_ID} --local-dir models\\{QWEN_DIR_NAME}"
    )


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
        raise SystemExit(
            f"Qwen 目錄缺少權重檔：{path}\n請之後執行：\n{_qwen_download_hint()}"
        )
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


def _iter_qwen_items(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        for key in ("characters", "people", "persons", "items", "detections"):
            value = payload.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
        if "bbox_2d" in payload:
            return [payload]
    return []


def _boxes_from_qwen(payload: Any, width: int, height: int) -> list[tuple[float, float, float, float]]:
    boxes: list[tuple[float, float, float, float]] = []
    image_area = float(width * height)
    for item in _iter_qwen_items(payload):
        raw = item.get("bbox_2d", item.get("bbox"))
        if not isinstance(raw, list) or len(raw) != 4:
            continue
        try:
            coords = [float(value) for value in raw]
        except (TypeError, ValueError):
            continue
        x1, y1, x2, y2 = coords
        # 官方 0–1000；若模型誤回 0–1，一併接住。
        scale = 1000.0 if max(abs(x1), abs(y1), abs(x2), abs(y2)) > 1.5 else 1.0
        px1 = max(0.0, min(width - 1.0, x1 / scale * width))
        py1 = max(0.0, min(height - 1.0, y1 / scale * height))
        px2 = max(0.0, min(float(width), x2 / scale * width))
        py2 = max(0.0, min(float(height), y2 / scale * height))
        if px2 <= px1 or py2 <= py1:
            continue
        if (px2 - px1) * (py2 - py1) < QWEN_MIN_BOX_AREA * image_area:
            continue
        boxes.append((px1, py1, px2, py2))
    boxes.sort(key=lambda box: (box[0], box[1]))
    return boxes


def _expand_box(
    box: tuple[float, float, float, float],
    width: int,
    height: int,
    ratio: float = CROP_PAD_RATIO,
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


def _mask_box(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    height, width = mask.shape
    return _expand_box(
        (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)),
        width,
        height,
    )


def _resize_longest(rgb: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    height, width = rgb.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return rgb, 1.0
    scale = max_side / float(longest)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


class _QwenLocator:
    """本機 uncensored Qwen3-VL-8B。只做人物框，不產 mask。"""

    def __init__(self) -> None:
        self.model_dir = _require_qwen_weights()
        try:
            import torch
            from transformers import AutoProcessor, BitsAndBytesConfig
        except ImportError as exc:
            raise SystemExit(
                "Mode B 需要 torch／transformers／bitsandbytes。請在專案目錄執行：uv sync"
            ) from exc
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
        )
        self.processor = AutoProcessor.from_pretrained(
            str(self.model_dir),
            trust_remote_code=True,
            local_files_only=True,
        )
        self.model.eval()

    def locate(self, image: Image.Image) -> tuple[str, list[tuple[float, float, float, float]]]:
        rgb = image.convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": rgb,
                        "min_pixels": QWEN_MIN_PIXELS,
                        "max_pixels": QWEN_MAX_PIXELS,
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
            generated = self.model.generate(**inputs, max_new_tokens=QWEN_MAX_NEW_TOKENS)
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
        boxes = _boxes_from_qwen(payload, rgb.width, rgb.height)
        return raw, boxes

    def unload(self) -> None:
        self.model = None
        self.processor = None
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()


def _detect_with_qwen(
    image: Image.Image,
    rgb: np.ndarray,
    locator: _QwenLocator,
) -> list[CharacterMask]:
    raw, boxes = locator.locate(image)
    locator.unload()
    if not boxes:
        raise SystemExit(f"Qwen 沒有找到人物。原始回覆：\n{raw}")
    print(f"Qwen 找到 {len(boxes)} 人", flush=True)
    height, width = rgb.shape[:2]
    centers = [((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5) for box in boxes]
    sam = _Sam2()
    detected: list[CharacterMask] = []
    for index, box in enumerate(boxes):
        crop_box = _expand_box(box, width, height)
        x1, y1, x2, y2 = crop_box
        if x2 - x1 < 8 or y2 - y1 < 8:
            continue
        crop = rgb[y1:y2, x1:x2]
        crop_small, scale = _resize_longest(crop, CROP_MAX_SIDE)
        embedding = sam.encode(crop_small)
        crop_h, crop_w = crop_small.shape[:2]
        points: list[tuple[int, int]] = []
        labels: list[int] = []
        own_x = int(round((centers[index][0] - x1) * scale))
        own_y = int(round((centers[index][1] - y1) * scale))
        points.append((min(max(own_x, 0), crop_w - 1), min(max(own_y, 0), crop_h - 1)))
        labels.append(1)
        for other, (ox, oy) in enumerate(centers):
            if other == index:
                continue
            if not (x1 <= ox < x2 and y1 <= oy < y2):
                continue
            points.append(
                (
                    min(max(int(round((ox - x1) * scale)), 0), crop_w - 1),
                    min(max(int(round((oy - y1) * scale)), 0), crop_h - 1),
                )
            )
            labels.append(0)
        masks, scores = sam.masks(embedding, points, labels, crop_w, crop_h)
        best = int(np.argmax(scores))
        mask_small = masks[best].astype(np.uint8)
        mask_crop = cv2.resize(mask_small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST) > 0
        full = np.zeros((height, width), dtype=np.float32)
        full[y1:y2, x1:x2] = mask_crop.astype(np.float32)
        if float(full.mean()) < MIN_INSTANCE_AREA * 0.25:
            print(f"略過過小的 Qwen 框 {index + 1}", flush=True)
            continue
        detected.append(CharacterMask(score=float(scores[best]), prob=full, box=box))
    if not detected:
        raise SystemExit(f"SAM 沒有從 Qwen 框切出人物。原始回覆：\n{raw}")
    return detected


def _refine_on_crop(
    segmenter: AnimeSegmenter,
    image: Image.Image,
    filled: np.ndarray,
) -> np.ndarray:
    box = _mask_box(filled)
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
    crop_refine: bool = False,
) -> list[CharacterMask]:
    """人數夠就各自精修；只有一大塊時沿兩個人的種子切開。"""
    substantial = [char for char in detected if float((char.prob >= 0.5).mean()) >= MIN_INSTANCE_AREA]
    separate = len(substantial) >= 2 and all(
        _mask_iou(substantial[0].prob >= 0.5, other.prob >= 0.5) < MASK_NMS_IOU
        for other in substantial[1:]
    )
    if crop_refine and separate:
        sources = [(char.score, char.prob >= 0.5, char.prob) for char in substantial]
    elif crop_refine and len(substantial) == 1:
        regions = _split_overlapping(substantial[0].prob, rgb)
        sources = [(substantial[0].score, region, substantial[0].prob) for region in regions]
    elif crop_refine and substantial:
        sources = [(char.score, char.prob >= 0.5, char.prob) for char in substantial]
    elif separate:
        sources = [(char.score, char.prob >= 0.5, char.prob) for char in substantial]
    elif substantial:
        regions = _split_overlapping(substantial[0].prob, rgb)
        sources = [(substantial[0].score, region, substantial[0].prob) for region in regions]
    else:
        return []

    refined: list[CharacterMask] = []
    for index, (score, region, guide) in enumerate(sources, start=1):
        print(f"精修 {index}/{len(sources)}", flush=True)
        filled = _fill_holes(region.astype(bool))
        if crop_refine:
            prob = _refine_on_crop(segmenter, image, filled)
        else:
            coarse = Image.fromarray(filled.astype(np.uint8) * 255)
            prob = segmenter.refine(image, coarse)
        allow = cv2.dilate(filled.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        prob = np.where(allow, np.maximum(prob, filled.astype(np.float32)), 0.0)
        # 疊在前面的人，粗遮罩機率通常更高。
        front = int(guide[filled].mean() * 1000) if int(filled.sum()) else 0
        refined.append(CharacterMask(score=score, prob=prob.astype(np.float32), front_score=front))
    return refined


def _keep_verified(
    detected: list[CharacterMask],
    foreground: np.ndarray,
    score_threshold: float,
) -> list[CharacterMask]:
    """高分候選直接收；低分候選要夠大，而且幾乎整塊落在去背前景裡。"""
    solid = foreground > 128
    kept: list[CharacterMask] = []
    for char in detected:
        if char.score >= score_threshold:
            kept.append(char)
            continue
        mask = char.prob >= SCORE_THRESHOLD
        area = float(mask.mean())
        if area < LOW_SCORE_MIN_AREA:
            continue
        inside = float((mask & solid).sum()) / max(int(mask.sum()), 1)
        if inside < LOW_SCORE_MIN_INSIDE:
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


def _garment_anchor(mask: np.ndarray, labels: np.ndarray) -> tuple[int, int] | None:
    """這個人最大、而且大部分落在自己身上的色塊。環抱的手會是另一塊顏色。"""
    present = np.unique(labels[mask])
    present = present[present > 0]
    best_area = 0
    best_label = 0
    for label in present.tolist():
        component = labels == label
        area = int(component.sum())
        if area < 400:
            continue
        inside = int((component & mask).sum())
        if inside / area < LIMB_ANCHOR_SHARE or inside <= best_area:
            continue
        best_area = inside
        best_label = int(label)
    if best_label == 0:
        return _deepest_point(mask)
    return _deepest_point((labels == best_label) & mask)


class _Sam2:
    """SAM 2 tiny。影像先拉到 1024，點座標依寬高各自縮放，不留黑邊。"""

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
        binary = [cv2.resize(masks[0, index], (width, height)) > 0 for index in range(masks.shape[1])]
        return binary, scores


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


def _reassign_limbs(
    chars: list[CharacterMask],
    rgb: np.ndarray,
    foreground: np.ndarray,
    refine_threshold: float,
) -> list[CharacterMask]:
    """對方身上、顏色卻屬於這個人衣服的區域，用點提示遮罩搬回來。"""
    if len(chars) < 2:
        return chars
    owned = [char.prob >= refine_threshold for char in chars]
    union = np.zeros(owned[0].shape, dtype=bool)
    for mask in owned:
        union |= mask
    if int(union.sum()) < 100:
        return chars
    labels = _color_components(union, rgb)
    points = [_garment_anchor(mask, labels) for mask in owned]
    if any(point is None for point in points):
        return chars
    anchors = [point for point in points if point is not None]
    try:
        sam = _Sam2()
        embedding = sam.encode(rgb)
    except Exception as exc:
        print(f"肢體補正略過：{exc}", file=sys.stderr)
        return chars

    height, width = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    cores: list[np.ndarray] = []
    for mask, point in zip(owned, anchors, strict=True):
        zone = np.zeros(mask.shape, np.uint8)
        cv2.circle(zone, point, LIMB_CORE_RADIUS, 1, -1)
        cores.append((zone > 0) & mask)

    claims: list[np.ndarray] = []
    for index, point in enumerate(anchors):
        others = [anchors[other] for other in range(len(anchors)) if other != index]
        masks, scores = sam.masks(embedding, [point, *others], [1, *([0] * len(others))], width, height)
        prompt = lab[point[1], point[0]]
        distance = np.sqrt(((lab - prompt) ** 2).sum(axis=2))
        best_gain = -1.0
        chosen: np.ndarray | None = None
        for mask, score in zip(masks, scores.tolist(), strict=True):
            if score < LIMB_SCORE_MIN:
                continue
            cover_own = float((mask & cores[index]).sum()) / max(int(cores[index].sum()), 1)
            cover_other = max(
                float((mask & cores[other]).sum()) / max(int(cores[other].sum()), 1)
                for other in range(len(cores))
                if other != index
            )
            if cover_own < LIMB_OWN_COVER or cover_other > LIMB_OTHER_COVER:
                continue
            extra = np.zeros(mask.shape, dtype=bool)
            for other, region in enumerate(owned):
                if other != index:
                    extra |= region
            extra = mask & extra & ~owned[index] & (foreground > 128)
            same = int((extra & (distance <= LIMB_LAB_MATCH)).sum())
            foreign = int((extra & (distance > LIMB_LAB_MATCH)).sum())
            gain = float(same - foreign)
            if gain > best_gain:
                best_gain = gain
                chosen = mask
        if chosen is None or best_gain < LIMB_MIN_GAIN:
            claims.append(np.zeros(union.shape, dtype=bool))
            continue
        claims.append(_solid_claim(chosen, distance <= LIMB_LAB_MATCH, foreground > 128, lab[..., 0]))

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

    hands = _reassign_hands(chars, owned, labels, anchors, lab, foreground, sam, embedding)
    for char, count in zip(chars, hands, strict=True):
        if count:
            print(f"手部移回 {char.name}：{count} 像素", flush=True)
    _refresh_boxes(chars, refine_threshold)
    return chars


def _solid_claim(part: np.ndarray, matched: np.ndarray, solid: np.ndarray, lightness: np.ndarray) -> np.ndarray:
    """顏色門檻會漏掉毛衣紋路、陰影與描線，補平 SAM 遮罩內的斑點並帶上邊緣的細線。"""
    claim = part & matched & solid
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    claim = (cv2.morphologyEx(claim.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0) & part & solid
    gaps = (part & solid & ~claim).astype(np.uint8)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(gaps, connectivity=8)
    small = np.zeros(count, dtype=bool)
    small[1:] = stats[1:, cv2.CC_STAT_AREA] < HAND_GAP_AREA
    claim |= small[labels]
    if not np.any(claim):
        return claim
    # 描線只有兩三像素寬，開運算會把它整條拿掉；整片深色頭髮則留得住，不會被帶走。
    dark = (lightness <= OUTLINE_LIGHTNESS).astype(np.uint8)
    blob = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    thin = (dark > 0) & ~(cv2.morphologyEx(dark, cv2.MORPH_OPEN, blob) > 0)
    near = cv2.dilate(claim.astype(np.uint8), np.ones((OUTLINE_REACH * 2 + 1,) * 2, np.uint8)) > 0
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
) -> list[int] | None:
    """開運算拿掉手指留下手掌，手掌背向手指那一側接著的袖口顏色就是主人的衣服。"""
    area = int(hand.sum())
    radius = max(3, int(np.sqrt(area) * HAND_PALM_RATIO))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    palm = cv2.morphologyEx(hand.astype(np.uint8), cv2.MORPH_OPEN, kernel) > 0
    fingers = cv2.morphologyEx((hand & ~palm).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    if int(palm.sum()) == 0 or int(fingers.sum()) < HAND_FINGER_SHARE * area:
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
    behind = cosine <= -HAND_WRIST_COS
    samples = lab[ys[behind], xs[behind]]
    if samples.shape[0] == 0:
        return None
    distances = np.stack([np.sqrt(((samples - color) ** 2).sum(axis=1)) for color in garments], axis=0)
    nearest = distances.argmin(axis=0)
    close = distances.min(axis=0) <= HAND_WRIST_MATCH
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
) -> list[int]:
    """手和臉、毛衣常是同一種米色，不能靠顏色分。用 SAM 切出手形，再看手腕接哪個人的袖口。"""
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
        if HAND_MIN_AREA * image_area <= areas[label] <= HAND_MAX_AREA * image_area and lightness[label] >= HAND_MIN_LIGHTNESS
    ]
    moved = [0 for _ in chars]
    done = np.zeros((height, width), dtype=bool)
    for label in candidates:
        component = (labels == label) & ~done
        point = _deepest_point(component)
        if point is None:
            continue
        masks, scores = sam.masks(embedding, [point], [1], width, height)
        best = int(np.argmax(scores))
        hand = masks[best] & union & solid
        area = int(hand.sum())
        if float(scores[best]) < HAND_SCORE_MIN or not HAND_MIN_AREA * image_area <= area <= HAND_MAX_AREA * image_area:
            continue
        done |= hand
        votes = _hand_wrist_votes(hand, lab, garments)
        if votes is None or sum(votes) < HAND_MIN_VOTES:
            continue
        owner = int(np.argmax(votes))
        if votes[owner] < HAND_VOTE_SHARE * sum(votes):
            continue
        pair_scores = []
        for person, anchor in enumerate(anchors):
            negatives = [anchors[other] for other in range(len(anchors)) if other != person]
            _pair_masks, pair = sam.masks(
                embedding,
                [point, anchor, *negatives],
                [1, 1, *([0] * len(negatives))],
                width,
                height,
            )
            pair_scores.append(float(pair.max()))
        if int(np.argmax(pair_scores)) != owner:
            continue
        hand = _solid_claim(hand, hand, solid, lab[..., 0])
        for other in range(len(chars)):
            if other != owner:
                moved[owner] += _transfer(chars, owned, hand & owned[other], owner, other)
    return moved


def split_image(job: SplitJob) -> tuple[Path, Path | None, list[CharacterMask]]:
    image = Image.open(job.input_path).convert("RGB")
    rgb = np.asarray(image)
    if job.mode == "b":
        _require_qwen_weights()
    segmenter = AnimeSegmenter()
    print(f"模式 {job.mode.upper()}，原圖 {image.width}x{image.height}", flush=True)
    foreground = _foreground_alpha(image)
    if job.mode == "b":
        print("Qwen 定位人物", flush=True)
        locator = _QwenLocator()
        try:
            detected = _detect_with_qwen(image, rgb, locator)
        finally:
            locator.unload()
        print(f"粗分割 {len(detected)} 人", flush=True)
        refined = _prepare_characters(image, rgb, detected, segmenter, crop_refine=True)
    else:
        print("偵測人物", flush=True)
        floor = min(job.score_threshold, LOW_SCORE_FLOOR)
        detected = _keep_verified(segmenter.detect(image, floor), foreground, job.score_threshold)
        print(f"粗分割 {len(detected)} 人", flush=True)
        refined = _prepare_characters(image, rgb, detected, segmenter)
    print("對齊前景殘差", flush=True)
    refined = _absorb_residual(refined, foreground, image, segmenter, job.refine_threshold)
    ordered = _assign_exclusive(refined, job.refine_threshold)
    print("補正遮擋的肢體", flush=True)
    ordered = _reassign_limbs(ordered, rgb, foreground, job.refine_threshold)
    if not ordered:
        raise SystemExit("沒有分離出人物")
    characters = [_cutout(rgb, char.prob) for char in ordered]
    for char, cut in zip(ordered, characters, strict=True):
        char.image = cut
    background = _inpaint_background(rgb, [np.asarray(cut.getchannel("A")) for cut in characters])
    layers: list[tuple[str, Image.Image]] = [("背景", background), *[(char.name, char.image) for char in ordered if char.image is not None]]
    _save_psd(job.output_psd, layers)

    folder = job.output_psd.parent / job.output_psd.stem
    folder.mkdir(parents=True, exist_ok=True)
    for name, layer in layers:
        layer.save(folder / f"{name}.png")

    outside = np.ones(rgb.shape[:2], dtype=bool)
    opaque_error = []
    for cut in characters:
        alpha = np.asarray(cut.getchannel("A"))
        opaque = alpha >= ALPHA_HIGH
        if int(opaque.sum()) == 0:
            continue
        color = np.asarray(cut)[..., :3]
        opaque_error.append(float(np.abs(color[opaque].astype(np.int16) - rgb[opaque].astype(np.int16)).mean()))
        outside &= alpha <= ALPHA_LOW
    bg_rgb = np.asarray(background)[..., :3]
    outside_error = float(np.abs(bg_rgb[outside].astype(np.int16) - rgb[outside].astype(np.int16)).mean()) if int(outside.sum()) else 0.0
    covered = float((foreground > 128).mean())
    owned = float((np.maximum.reduce([np.asarray(cut.getchannel("A")) for cut in characters]) > ALPHA_LOW).mean())
    print(f"前景占比 {covered:.1%}，人物圖層占比 {owned:.1%}")
    if opaque_error:
        print(f"人物不透明區與原圖平均差 {sum(opaque_error) / len(opaque_error):.2f}")
    print(f"背景未遮區與原圖平均差 {outside_error:.2f}")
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


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="A/B：把圖中每個人與背景拆成 PSD / CLIP 圖層。")
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=ROOT / "data",
        help="輸入圖片或資料夾，預設 data 內全部圖檔（含子資料夾）",
    )
    parser.add_argument("-o", "--output", type=Path, default=None, help="輸出 PSD 路徑")
    parser.add_argument("--score", type=float, default=SCORE_THRESHOLD, help="實例分數閾值")
    parser.add_argument("--refine-score", type=float, default=REFINE_THRESHOLD, help="精修遮罩閾值")
    parser.add_argument(
        "--mode",
        choices=("a", "b", "ai"),
        default="a",
        help="a=既有分割（預設）；b/ai=本機 uncensored Qwen 定位後再 SAM／精修",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    sources = iter_inputs(args.input)
    if len(sources) > 1 and args.output is not None:
        raise SystemExit("批次模式不要指定 -o，結果會寫到 output\\")

    mode = "b" if args.mode in {"b", "ai"} else "a"
    print(f"共 {len(sources)} 張，模式 {mode.upper()}", flush=True)
    failed = False
    for src in sources:
        print(f"處理 {src.name}", flush=True)
        output = args.output if args.output is not None else _default_psd(src, mode)
        try:
            job = SplitJob(
                input_path=src,
                output_psd=output,
                score_threshold=args.score,
                refine_threshold=args.refine_score,
                mode=mode,
            )
        except ValueError as exc:
            print(exc, file=sys.stderr)
            return 1
        _psd_path, clip_path, _chars = split_image(job)
        failed = failed or clip_path is None
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
