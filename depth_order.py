"""偽深度估計、深度仲裁、人物前後排序與局部遮擋補畫。

深度值一律正規化到 [0, 1]，**越大越靠近鏡頭**。
深度模型是用真實照片等資料訓練的，不是動漫專用；
所以這裡只在深度差距明確時才覆寫原本的判斷，否則沿用 Qwen 的 layer。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import cv2
import numpy as np
from PIL import Image

import base

DEPTH_URL = (
    "https://huggingface.co/onnx-community/depth-anything-v2-small"
    "/resolve/main/onnx/model.onnx"
)
DEPTH_PATH = base.MODEL_DIR / "depth_anything_v2_small" / "model.onnx"
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


def estimate_depth(image: Image.Image, short_side: int = 518) -> np.ndarray:
    """Depth Anything V2 Small，回傳與 image 同尺寸的 float32 深度圖。"""
    base._download(DEPTH_URL, DEPTH_PATH)
    session = base.create_onnx_session(DEPTH_PATH)
    rgb = image.convert("RGB")
    # 短邊對齊 short_side，長邊設上限以免超寬圖耗盡顯存；邊長須為 14 的倍數。
    scale = min(short_side / min(rgb.size), 2 * short_side / max(rgb.size))
    width, height = (max(14, round(side * scale / 14) * 14) for side in rgb.size)
    resized = rgb.resize((width, height), Image.Resampling.BICUBIC)
    array = (np.asarray(resized, np.float32) / 255 - _MEAN) / _STD
    blob = array.transpose(2, 0, 1)[None].astype(np.float32)
    name = session.get_inputs()[0].name
    out = base.run_onnx(session, None, {name: blob}, "DepthAnythingV2")[0]
    depth = cv2.resize(
        np.squeeze(out).astype(np.float32), rgb.size, interpolation=cv2.INTER_LINEAR,
    )
    return normalize(depth)


def normalize(depth: np.ndarray) -> np.ndarray:
    """以 1%–99% 百分位正規化，避免少數極端值壓扁動態範圍。"""
    low, high = np.percentile(depth, (1, 99))
    if high - low < 1e-6:
        return np.zeros(depth.shape, np.float32)
    return np.clip((depth - low) / (high - low), 0, 1).astype(np.float32)


def _odd(value: float, minimum: int = 3) -> int:
    return max(minimum, int(round(value))) | 1


def _kernel(size: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def depth_edges(depth: np.ndarray, step: float) -> np.ndarray:
    """深度跳階強度 [0, 1]；局部落差達到 step 即視為完整邊界。"""
    # 深度圖由低解析度放大，邊緣會糊開，核要跟著影像尺寸放大。
    size = _odd(max(depth.shape) / 518 * 2)
    spread = cv2.morphologyEx(depth, cv2.MORPH_GRADIENT, _kernel(size))
    return np.clip(spread / step, 0, 1)


def arbitrate_parts(
    owners: np.ndarray,
    foreground: np.ndarray,
    parts: list[Any],
    depth: np.ndarray,
    margin: float,
) -> None:
    """不同人物的部件遮罩重疊時，用局部深度決定可見像素屬於誰（原地修改）。

    比較「重疊區」與兩件各自「緊鄰重疊區的獨占區」的深度，較接近者勝。
    刻意不用整件或整個人的中位數：伸長的手臂與軀幹深度本來就不同。
    """
    radius = _odd(max(owners.shape) * 0.02)
    known = [p for p in parts if p.owner and p.mask is not None and p.mask.any()]
    for index, a in enumerate(known):
        for b in known[index + 1:]:
            if a.owner == b.owner:
                continue
            overlap = a.mask & b.mask & foreground
            if not overlap.any():
                continue
            count, labels = cv2.connectedComponents(overlap.astype(np.uint8))
            for label in range(1, count):
                piece = labels == label
                near = cv2.dilate(piece.astype(np.uint8), _kernel(radius)) > 0
                only_a = near & a.mask & ~b.mask & foreground
                only_b = near & b.mask & ~a.mask & foreground
                if min(only_a.sum(), only_b.sum()) < 16:
                    continue
                da, db = np.median(depth[only_a]), np.median(depth[only_b])
                middle = np.median(depth[piece])
                error_a, error_b = abs(middle - da), abs(middle - db)
                if abs(da - db) < margin or abs(error_a - error_b) < margin / 2:
                    continue  # 深度分不出來：保留 layer 排序的結果
                winner = a.owner if error_a < error_b else b.owner
                owners[piece & ((owners == a.owner) | (owners == b.owner))] = winner


def order_people(
    owners: np.ndarray,
    count: int,
    parts: list[Any],
    depth: np.ndarray | None,
    margin: float,
) -> list[int]:
    """回傳由後到前的人物序號。

    證據來自兩人的接觸邊界：深度差距明確時用深度，否則用部件的 layer。
    互相交錯（循環遮擋）時，單一圖層無法完全表達，取矛盾最小的順序。
    """
    reach = _odd(max(owners.shape) * 0.008)
    levels = np.full(owners.shape, -1, np.int32)
    for part in sorted(parts, key=lambda p: p.layer):
        if part.mask is not None and part.owner:
            levels[part.mask & (owners == part.owner)] = part.layer
    grown = [
        cv2.dilate((owners == i).astype(np.uint8), _kernel(reach)) > 0
        for i in range(1, count + 1)
    ]
    # front[i, j] > 0 表示 i 在 j 前面，數值是支持的接觸像素量。
    front = np.zeros((count + 1, count + 1))
    for i in range(1, count + 1):
        for j in range(i + 1, count + 1):
            contact = grown[i - 1] & grown[j - 1]
            if not contact.any():
                continue
            total, labels = cv2.connectedComponents(contact.astype(np.uint8))
            for label in range(1, total):
                piece = labels == label
                side_i, side_j = piece & (owners == i), piece & (owners == j)
                if not side_i.any() or not side_j.any():
                    continue
                difference = 0.0
                if depth is not None:
                    difference = np.median(depth[side_i]) - np.median(depth[side_j])
                if abs(difference) < margin:
                    li, lj = levels[side_i], levels[side_j]
                    li, lj = li[li >= 0], lj[lj >= 0]
                    if not li.size or not lj.size:
                        continue
                    difference = np.median(li) - np.median(lj)
                if difference:
                    a, b = (i, j) if difference > 0 else (j, i)
                    front[a, b] += piece.sum()
    net = np.maximum(front - front.T, 0)
    remaining = list(range(1, count + 1))
    order: list[int] = []
    while remaining:
        # 「壓在別人上面」的證據最少者排最後面；同分時維持原本序號。
        back = min(remaining, key=lambda i: (sum(net[i, j] for j in remaining), i))
        order.append(back)
        remaining.remove(back)
    return order


def bleed_under(
    rgba: np.ndarray,
    owners: np.ndarray,
    foreground: np.ndarray,
    order: list[int],
    radius: int,
    fill: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """替後排人物在前排遮擋下補一圈像素，回傳 {人物: (補畫遮罩, RGB)}。

    只寫在「排序較前的人物」且完全不透明的像素下方，
    所以圖層疊回去仍與原圖一致。這是局部出血，不是完整重建被擋住的身體。
    """
    result: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    opaque = foreground & (rgba[..., 3] == 255)
    height, width = owners.shape
    for position, person in enumerate(order[:-1]):
        own = foreground & (owners == person)
        above = opaque & np.isin(owners, order[position + 1:])
        if not own.any() or not above.any():
            continue
        band = above & (cv2.dilate(own.astype(np.uint8), _kernel(2 * radius + 1)) > 0)
        ys, xs = np.nonzero(band)
        if not ys.size:
            continue
        # 取方形裁切：保留周圍同一人的紋理，也避免 LaMa 縮成 512 時變形。
        side = max(int(np.ptp(ys)), int(np.ptp(xs))) + 1 + 8 * radius
        cy, cx = (int(ys.min()) + int(ys.max())) // 2, (int(xs.min()) + int(xs.max())) // 2
        top, left = max(0, cy - side // 2), max(0, cx - side // 2)
        window = (slice(top, min(height, top + side)), slice(left, min(width, left + side)))
        # 除了本人以外全部遮掉，避免把前排人物或背景的顏色補進來。
        painted = fill(rgba[window][..., :3].copy(), ~own[window])
        rgb = np.zeros((*owners.shape, 3), np.uint8)
        rgb[window] = painted
        result[person] = (band, rgb)
    return result
