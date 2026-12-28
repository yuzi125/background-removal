"""Mode C 共用核心：設定、Qwen 解析、精修、幾何工具與圖層輸出。"""

from __future__ import annotations

import gc
import json
import math
import os
import re
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image
from pydantic import BaseModel, Field
from remove_bg import iter_inputs

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
REFINE_NAME = "mask_refiner_isnetdis_refine_last_simplified.onnx"
REFINE_URL = (
    "https://huggingface.co/Faor-Mati/anime-character-segmentation"
    f"/resolve/main/{REFINE_NAME}"
)
QWEN_HF_ID = "huihui-ai/Huihui-Qwen3-VL-8B-Instruct-abliterated"
QWEN_DIR_NAME = "qwen3-vl-8b-uncensored"
QWEN_PROMPT = (
    "Locate every anime or illustration character in this image, "
    "and also locate non-character foreground distractions to exclude. "
    "Return ONLY JSON with characters and exclude."
)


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
    adaptive_tiles: bool = False
    onnx_device: Literal["auto", "cpu"] = "auto"
    foreground_encoder_width: int = Field(default=684, ge=32)
    foreground_encoder_height: int = Field(default=1024, ge=32)
    tile_min_utilization: float = Field(default=0.75, gt=0, le=1)
    tile_overlap: float = Field(default=0.25, gt=0, lt=0.5)
    tile_max_count: int = Field(default=6, ge=2, le=32)
    tile_global_weight: float = Field(default=0.2, ge=0, le=1)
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
    size: int | tuple[int, int],
    pad_value: int | tuple[int, int, int],
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    width, height = (size, size) if isinstance(size, int) else size
    scale = min(width / image.width, height / image.height)
    new_w = min(width, max(1, round(image.width * scale)))
    new_h = min(height, max(1, round(image.height * scale)))
    resized = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
    left, top = (width - new_w) // 2, (height - new_h) // 2
    canvas = Image.new(image.mode, (width, height), pad_value)
    canvas.paste(resized, (left, top))
    return canvas, (top, height - new_h - top, left, width - new_w - left)



def _fixed_side(shape: tuple[object, ...], index: int, default: int) -> int:
    value = shape[index]
    if isinstance(value, int) and value > 0:
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return default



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
    face_box: tuple[float, float, float, float] | None = None




def _tile_windows(
    size: tuple[int, int], encoder_size: tuple[int, int], cfg: PipelineConfig,
) -> list[tuple[int, int, int, int]]:
    """沿相對較長的軸切片；保留短軸上下文，限制推論次數。"""
    width, height = size
    ew, eh = encoder_size
    ratio = width * eh / (height * ew)
    utilization = min(ratio, 1 / ratio)
    if not cfg.adaptive_tiles or utilization >= cfg.tile_min_utilization:
        return []
    horizontal = ratio > 1
    length = width if horizontal else height
    target = height * ew / eh if horizontal else width * eh / ew
    # 圖片非常寬／高時，增加單塊跨度，避免超過推論預算或留下缺口。
    min_span = length / (1 + (cfg.tile_max_count - 1) * (1 - cfg.tile_overlap))
    span = min(length, max(1, int(np.ceil(max(target, min_span)))))
    if span == length:
        return []
    count = min(cfg.tile_max_count, 1 + int(np.ceil((length - span) / (span * (1 - cfg.tile_overlap)))))
    starts = np.rint(np.linspace(0, length - span, count)).astype(int)
    return [
        (int(start), 0, int(start) + span, height) if horizontal
        else (0, int(start), width, int(start) + span)
        for start in starts
    ]


def _blend_tiles(
    global_map: np.ndarray,
    windows: list[tuple[int, int, int, int]],
    predict: Any,
    cfg: PipelineConfig,
) -> np.ndarray:
    """在重疊區線性羽化機率，再融合全圖結果；不混合離散人物 ID。"""
    if not windows or cfg.tile_global_weight == 1:
        return global_map
    height, width = global_map.shape
    total = np.zeros((height, width), dtype=np.float32)
    weights = np.zeros_like(total)
    horizontal = windows[0][2] - windows[0][0] < width
    for i, box in enumerate(windows):
        l, t, r, b = box
        local = predict(box)
        if local is None:
            continue
        local = np.asarray(local, dtype=np.float32)
        if local.shape != (b - t, r - l):
            raise ValueError(f"分塊遮罩尺寸錯誤：{local.shape}，預期 {(b - t, r - l)}")
        start, end = (l, r) if horizontal else (t, b)
        w = np.ones(end - start, dtype=np.float32)
        if i:
            prev_end = windows[i - 1][2 if horizontal else 3]
            overlap = min(len(w), max(0, prev_end - start))
            if overlap:
                w[:overlap] *= (np.arange(overlap, dtype=np.float32) + 0.5) / overlap
        if i + 1 < len(windows):
            next_start = windows[i + 1][0 if horizontal else 1]
            overlap = min(len(w), max(0, end - next_start))
            if overlap:
                w[-overlap:] *= (np.arange(overlap, 0, -1, dtype=np.float32) - 0.5) / overlap
        w = w[None, :] if horizontal else w[:, None]
        total[t:b, l:r] += local * w
        weights[t:b, l:r] += w
    fused = global_map.astype(np.float32, copy=True)
    covered = weights > 0
    local_map = np.divide(total, weights, out=total, where=covered)
    g = cfg.tile_global_weight
    fused[covered] = g * fused[covered] + (1 - g) * local_map[covered]
    if np.issubdtype(global_map.dtype, np.integer):
        fused = np.rint(fused)
    return fused.astype(global_map.dtype)


def _encoder_size(session: Any, fallback: tuple[int, int]) -> tuple[int, int]:
    """NCHW 實際模型尺寸優先；未知／動態維度沿用保守的預設尺寸。"""
    if session is None or not hasattr(session, "get_inputs"):
        return fallback
    shape = tuple(session.get_inputs()[0].shape)
    if len(shape) != 4:
        return fallback
    return _fixed_side(shape, 3, fallback[0]), _fixed_side(shape, 2, fallback[1])


# 單程序、循序推論：模型 Session 依階段重用，保留原生模型精度。
_ONNX_DEVICE = "auto"
_ONNX_CACHE: dict[Path, Any] = {}
_FOREGROUND_SESSION: Any = None
_ONNX_STATS: dict[str, list[float]] = {}
_GPU = "CUDAExecutionProvider"
_CPU = "CPUExecutionProvider"


def configure_onnx(device: Literal["auto", "cpu"] = "auto") -> None:
    global _ONNX_DEVICE, _FOREGROUND_SESSION
    _ONNX_DEVICE = device
    _ONNX_CACHE.clear()
    _FOREGROUND_SESSION = None
    _ONNX_STATS.clear()
    # PyTorch 已由主程式載入；新版 ORT 可額外預載 CUDA/cuDNN DLL。
    if device == "auto" and _GPU in ort.get_available_providers():
        preload = getattr(ort, "preload_dlls", None)
        if preload is not None:
            try:
                preload()
            except Exception as exc:
                print(f"ONNX DLL 預載警告：{exc}", flush=True)
    print(f"ONNX 可用 providers：{ort.get_available_providers()}", flush=True)


def _onnx_providers() -> list[str]:
    if _ONNX_DEVICE == "auto" and _GPU in ort.get_available_providers():
        return [_GPU, _CPU]
    return [_CPU]


def _report_provider(label: str, session: Any) -> None:
    print(f"ONNX {label}：{session.get_providers()}", flush=True)


def create_onnx_session(model_path: Path) -> Any:
    path = Path(model_path).resolve()
    if path not in _ONNX_CACHE:
        providers = _onnx_providers()
        try:
            session = ort.InferenceSession(str(path), providers=providers)
        except Exception as exc:
            if _GPU not in providers:
                raise
            print(f"ONNX {path.parent.name}/{path.name} GPU 初始化失敗，改用 CPU：{exc}", flush=True)
            session = ort.InferenceSession(str(path), providers=[_CPU])
        _report_provider(f"{path.parent.name}/{path.name}", session)
        _ONNX_CACHE[path] = session
    return _ONNX_CACHE[path]


def release_onnx_sessions(*model_paths: Path) -> None:
    global _FOREGROUND_SESSION
    if model_paths:
        for path in model_paths:
            _ONNX_CACHE.pop(Path(path).resolve(), None)
    else:
        _ONNX_CACHE.clear()
        _FOREGROUND_SESSION = None
    gc.collect()


def _run_with_cpu_fallback(label: str, session: Any, run: Any) -> Any:
    start = time.perf_counter()
    before = session.get_providers()
    try:
        try:
            return run()
        except Exception as exc:
            # 不吞掉輸入形狀、模型資料等與裝置無關的錯誤。
            message = str(exc).lower()
            gpu_error = any(word in message for word in (
                "cuda", "cudnn", "cublas", "cufft", "out of memory", "outofmemory",
                "failed to allocate", "failed to find memory", "bfc arena",
                "execution provider", "ep failure", "epfail",
            ))
            if _GPU not in session.get_providers() or not gpu_error:
                raise
            print(f"ONNX {label} GPU 推論失敗，改用 CPU：{exc}", flush=True)
            session.set_providers([_CPU])
            return run()
    finally:
        if session.get_providers() != before:
            _report_provider(label, session)
        stats = _ONNX_STATS.setdefault(label, [0, 0.0])
        stats[0] += 1
        stats[1] += time.perf_counter() - start


def run_onnx(session: Any, outputs: Any, inputs: dict, label: str) -> Any:
    return _run_with_cpu_fallback(label, session, lambda: session.run(outputs, inputs))


def print_onnx_stats() -> None:
    for label, (count, elapsed) in _ONNX_STATS.items():
        print(f"ONNX {label}：{int(count)} 次，合計 {elapsed:.2f} 秒", flush=True)


def _get_foreground_session() -> Any:
    # 沿用專案的 rembg session 工廠，避免改變既有權重與預處理。
    global _FOREGROUND_SESSION
    if _FOREGROUND_SESSION is None:
        from remove_bg import get_session

        session = get_session("isnet-anime")
        inner = getattr(session, "inner_session", session)
        providers = _onnx_providers()
        if inner.get_providers() != providers:
            try:
                inner.set_providers(providers)
            except Exception as exc:
                if _GPU not in providers:
                    raise
                print(f"ISNet-Anime GPU 初始化失敗，改用 CPU：{exc}", flush=True)
                inner.set_providers([_CPU])
        _report_provider("ISNet-Anime", inner)
        _FOREGROUND_SESSION = session
    return _FOREGROUND_SESSION


class AnimeSegmenter:
    """ISNet 邊緣精修。Mode C 只使用 refine。"""

    def __init__(self) -> None:
        _download(REFINE_URL, MODEL_DIR / REFINE_NAME)
        self.refine_session = create_onnx_session(MODEL_DIR / REFINE_NAME)
        refine_input = self.refine_session.get_inputs()[0]
        self.refine_input = refine_input.name
        self.refine_size = _fixed_side(tuple(refine_input.shape), 2, 1024)
        self.encoder_size = _encoder_size(self.refine_session, (1024, 1024))

    def refine(self, image: Image.Image, coarse: Image.Image) -> np.ndarray:
        rgb = image.convert("RGB")
        if coarse.size != rgb.size:
            raise ValueError("精修影像與遮罩尺寸不一致")
        width, height = self.encoder_size
        img_pad, (top, bottom, left, right) = _resize_pad(rgb, self.encoder_size, (0, 0, 0))
        mask_pad, _ = _resize_pad(coarse.convert("L"), self.encoder_size, 0)
        img_np = np.asarray(img_pad, dtype=np.float32) / 255.0
        seg_np = np.asarray(mask_pad, dtype=np.float32) / 255.0
        blob = np.concatenate([img_np.transpose(2, 0, 1), seg_np[None]], axis=0)[None]
        logits = run_onnx(self.refine_session, None, {self.refine_input: blob}, "ISNet-DIS Refiner")[0][0, 0]
        prob = _sigmoid(logits)
        if prob.shape != (height, width):
            prob = cv2.resize(prob, (width, height), interpolation=cv2.INTER_LINEAR)
        cropped = prob[top:height-bottom, left:width-right]
        return cv2.resize(cropped, rgb.size, interpolation=cv2.INTER_LINEAR).astype(np.float32)


def _foreground_alpha(image: Image.Image, cfg: PipelineConfig | None = None) -> np.ndarray:
    from rembg import remove
    session = _get_foreground_session()
    inner = getattr(session, "inner_session", session)
    rgb = image.convert("RGB")

    def predict(crop: Image.Image) -> np.ndarray:
        cut = _run_with_cpu_fallback("ISNet-Anime", inner, lambda: remove(crop, session=session))
        if not isinstance(cut, Image.Image):
            cut = Image.fromarray(np.asarray(cut))
        return np.asarray(cut.convert("RGBA").resize(crop.size))[..., 3]

    alpha = predict(rgb)
    if cfg is None or not cfg.adaptive_tiles or cfg.tile_global_weight == 1:
        return alpha
    encoder_size = _encoder_size(inner, (cfg.foreground_encoder_width, cfg.foreground_encoder_height))
    windows = _tile_windows(rgb.size, encoder_size, cfg)
    if windows:
        print(f"前景精修：{len(windows)} 塊；模型輸入 {encoder_size[0]}×{encoder_size[1]}", flush=True)
    return _blend_tiles(alpha, windows, lambda box: predict(rgb.crop(box)), cfg)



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
            "不會自動下載。請之後執行：\n"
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
            "只接受 uncensored／abliterated 的 Qwen3-VL-8B，"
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
            raise SystemExit("需要 torch／transformers／bitsandbytes。請在專案目錄執行：uv sync") from exc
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
        prompt: str | None = None,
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
                    {"type": "text", "text": prompt or QWEN_PROMPT},
                ],
            }
        ]
        chat = self.processor.apply_chat_template(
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
            "text": [chat],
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



def _point_in_box(point: tuple[float, float], box: tuple[float, float, float, float]) -> bool:
    px, py = point
    return box[0] <= px <= box[2] and box[1] <= py <= box[3]



def _point_distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))



def _mask_point_hits(mask: np.ndarray, points: list[tuple[float, float]]) -> int:
    height, width = mask.shape
    hits = 0
    for px, py in points:
        x = int(round(px))
        y = int(round(py))
        if 0 <= x < width and 0 <= y < height and bool(mask[y, x]):
            hits += 1
    return hits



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
    if cfg.adaptive_tiles and cfg.tile_global_weight < 1:
        windows = _tile_windows(crop_image.size, segmenter.encoder_size, cfg)

        def predict(window: tuple[int, int, int, int]) -> np.ndarray | None:
            local_mask = crop_mask.crop(window)
            if not local_mask.getbbox():
                return None
            return segmenter.refine(crop_image.crop(window), local_mask)

        crop_prob = _blend_tiles(crop_prob, windows, predict, cfg)
    full = np.zeros(filled.shape, dtype=np.float32)
    full[y1:y2, x1:x2] = crop_prob
    return full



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

