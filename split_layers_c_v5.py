"""Mode C v5：Qwen 列出部件與前後層級，SAM 逐件切割，Qwen 複查後依層級疊合。"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pydantic import Field
from scipy.optimize import linear_sum_assignment
from skimage.graph import MCP_Geometric

import base
import depth_order

SAM_DIR = base.MODEL_DIR / "sam2.1-hiera-large"
LAMA_PATH = base.MODEL_DIR / "lama" / "lama_fp32.onnx"
FACE_PATH = base.MODEL_DIR / "face_detect_v1.4_s" / "model.onnx"
HAND_PATH = base.MODEL_DIR / "hand_detect_v1.0_s" / "model.onnx"
Point = tuple[float, float]
Box = tuple[float, float, float, float]


@dataclass
class Part:
    box: Box
    points: list[Point]
    owner: int  # 人物序號（從 1 起）；0 表示無法判定
    name: str
    layer: int  # 越大越靠前
    mask: np.ndarray | None = None


Scene = tuple[list[base.QwenCharacter], list[Box], list[Part], dict]


@dataclass
class Draft:
    """第一次切割的中間結果，供複查與重切使用。"""

    path: Path
    image: Image.Image
    people: list[base.QwenCharacter]
    parts: list[Part]
    payload: dict
    foreground: np.ndarray
    evidence: list
    depth: np.ndarray | None = None  # [0, 1]，越大越靠前


PART_PROMPT = """
Locate each distinct visible anime or illustrated person, including partial people.
Before answering, trace every arm from its shoulder to its fingers, and decide
who is in front of whom.
Return only JSON: {"characters":[{"id":"p1","label":"short visual description",
"bbox_2d":[x1,y1,x2,y2],"visible_parts":[{"part":"head","point":[x,y]},
{"part":"hair","point":[x,y]},{"part":"torso","point":[x,y]}]}],
"parts":[{"owner":"p1","part":"left_forearm","bbox_2d":[x1,y1,x2,y2],
"points":[[x,y],[x,y]],"layer":3}],"exclude":[]}.
Coordinates are relative to the whole image in [0,1000].

"characters": one tight box per person including hair, accessories and limbs.
Put the head point in the center of the face and another inside the hair. At
most eight visible_parts per person, only on pixels belonging to that person.

"parts": list every visible body part of every person, with its clothing:
head (face with all of the hair), torso, left and right upper_arm, forearm and
hand, and hips_legs. Do not list hidden parts.
- Also list, as separate entries, every one of these that is visible: tail,
  wings, animal_ears, long_hair that hangs away from the head, hanging_sleeve
  (wide cloth below the arm), skirt, cape or coat_tail, ribbon, and held_item.
  Follow each tail back to the body it grows from to find its owner.
- An arm entry includes its whole sleeve, up to the outer edge of the cloth.
- Find the owner by following sleeves and limbs back to a shoulder. Never
  assume a part belongs to the person it touches or whose box contains it.
- If something in front splits one part into separate visible pieces, list
  each piece as its own entry with the same owner and name.
- bbox_2d is tight around the visible pixels of that piece only.
- Give 1 to 3 points well inside the visible area. Spread them along a long or
  diagonal sleeve.
- "layer" is the stacking order, 1 is farthest back. A part that covers
  another part must have a larger number.
- Use "owner":"unknown" when you cannot tell.

Exclude only non-character overlays using {"bbox_2d":[x1,y1,x2,y2]}.
"""

REVIEW_PROMPT = """
The left panel is an original illustration. The right panel shows how it was
split into people. Colours: {legend}; magenta means undecided. Numbered
outlines are body parts. Check every number against the left panel by following
sleeves and limbs back to their shoulders.
Return only JSON: {{"corrections":[
{{"number":3,"owner":"p2"}},
{{"number":5,"bbox_2d":[x1,y1,x2,y2],"points":[[x,y]]}},
{{"number":0,"owner":"p1","part":"hand","bbox_2d":[x1,y1,x2,y2],"points":[[x,y]],"layer":5}}
]}}
Give "owner" only when the owner is wrong. Give "bbox_2d" and "points" only
when the outlined area is wrong or misses some of the part. Use number 0 for a
visible part that has no number; look especially for sleeves, tails, wings,
long hair and skirts that are not outlined. Coordinates are relative to the whole picture you see, in [0,1000].
Return {{"corrections":[]}} if nothing is wrong. Do not list correct parts.
"""


class ModeCConfig(base.PipelineConfig):
    qwen_max_visible_parts: int = Field(default=8, ge=1, le=12)
    qwen_max_new_tokens: int = Field(default=6144, ge=128)
    work_max_side: int = Field(default=2048, ge=256)
    adaptive_tiles: bool = True
    min_part_iou: float = Field(default=0.45, ge=0, le=1)
    boundary_weight: float = Field(default=4.0, ge=0)
    inpaint_pad_ratio: float = Field(default=0.012, ge=0, le=0.1)
    face_threshold: float = Field(default=0.307, ge=0, le=1)
    head_pad_ratio: float = Field(default=0.5, ge=0, le=1)
    qwen_seed: int = Field(default=0, ge=0, le=2**32 - 1)
    retry_overlap: bool = False
    identity_weight: float = Field(default=0, ge=0, le=1)
    hand_threshold: float = Field(default=0.35, ge=0, le=1)
    part_window_pad: float = Field(default=0.25, ge=0, le=0.5)
    part_min_inside: float = Field(default=0.8, ge=0, le=1)
    qwen_review: bool = True
    # 前景模型漏掉的部件（常見：尾巴、寬袖）可由高分的 SAM 部件遮罩補回。
    rescue_parts: bool = True
    sam_device: str = "cuda"  # "cpu" 僅供驗證切割，速度慢
    rescue_min_score: float = Field(default=0.7, ge=0, le=1)
    rescue_min_fg_cover: float = Field(default=0.15, ge=0, le=1)
    # 偽深度與遮擋補畫：預設關閉，關閉時行為與原版相同。門檻為起始值，需用實圖調整。
    use_depth: bool = False
    depth_short_side: int = Field(default=518, ge=140)
    depth_weight: float = Field(default=4.0, ge=0)
    depth_edge_step: float = Field(default=0.08, gt=0, le=1)
    depth_margin: float = Field(default=0.04, ge=0, le=1)
    enable_bleed: bool = False
    bleed_diag_ratio: float = Field(default=0.012, gt=0, le=0.05)


@dataclass
class Evidence:
    head: np.ndarray
    person: np.ndarray
    parts: np.ndarray
    refined: np.ndarray


def _detect_yolo(model_path: Path, image: Image.Image, threshold: float) -> list[Box]:
    """解碼 deepghs 單類別 YOLO 的中心座標，移除 letterbox 邊界。"""
    detector = base.create_onnx_session(model_path)
    canvas, dx, dy, w, h = base._letterbox(image, 640, 640, (114, 114, 114))
    blob = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255
    rows = base.run_onnx(detector, ["output0"], {"images": blob}, model_path.parent.name)[0][0].T
    rows = rows[rows[:, 4] >= threshold]
    if not len(rows):
        return []
    boxes = rows[:, :4].copy()
    boxes[:, :2] -= boxes[:, 2:] / 2
    keep = cv2.dnn.NMSBoxes(boxes.tolist(), rows[:, 4].tolist(), threshold, 0.5)
    found: list[Box] = []
    for index in np.asarray(keep).ravel():
        x, y, fw, fh = boxes[index].tolist()
        found.append((
            (x - dx) * image.width / w, (y - dy) * image.height / h,
            (x + fw - dx) * image.width / w, (y + fh - dy) * image.height / h,
        ))
    return found


def detect_faces(image: Image.Image, cfg: ModeCConfig) -> list[Box]:
    return _detect_yolo(FACE_PATH, image, cfg.face_threshold)


def _is_limb(name: str) -> bool:
    pattern = r"(?<![a-z])(hand|wrist|finger|forearm|arm)s?(?![a-z])"
    return re.search(pattern, str(name).lower()) is not None


def _scale_box(values: list[float], width: int, height: int) -> Box:
    l, t, r, b = (min(max(float(v), 0), 1000) / 1000 for v in values)
    return l * width, t * height, r * width, b * height


def _is_hand(name: str) -> bool:
    return re.search(r"(?<![a-z])(hand|finger|wrist)s?(?![a-z])", str(name).lower()) is not None


def _parse_part(
    entry: dict, size: tuple[int, int], name: str = "part", layer: int = 1,
) -> Part:
    """把 [0,1000] 的部件資料轉成像素座標；沒有有效框時丟出例外。"""
    width, height = size
    box = _scale_box(entry["bbox_2d"], width, height)
    if box[2] - box[0] < 2 or box[3] - box[1] < 2:
        raise ValueError("框太小")
    raw = entry.get("points") or ([entry["point"]] if entry.get("point") else [])
    points = [
        (min(max(float(x) / 1000 * width, 0), width - 1),
         min(max(float(y) / 1000 * height, 0), height - 1))
        for x, y in raw
    ] or [((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)]
    return Part(
        box, points, 0, str(entry.get("part", name)), int(entry.get("layer", layer)),
    )


def read_parts(
    payload: dict, people: list[base.QwenCharacter], detected: list[Box],
    size: tuple[int, int],
) -> list[Part]:
    """JSON 的部件優先（相容舊版 hands）；手部偵測器只補漏。"""
    width, height = size
    ids: dict[str, int] = {f"p{i}": i for i in range(1, len(people) + 1)}
    for entry in payload.get("characters", []):
        if "bbox_2d" not in entry:
            continue
        box = _scale_box(entry["bbox_2d"], width, height)
        overlaps = [base._iou(box, p.box) for p in people]
        if max(overlaps) > 0:
            ids[str(entry.get("id"))] = int(np.argmax(overlaps)) + 1

    parts: list[Part] = []
    listed = [(e, "part", 1) for e in payload.get("parts", [])]
    listed += [(e, "hand", 99) for e in payload.get("hands", [])]
    for entry, name, layer in listed:
        try:
            part = _parse_part(entry, size, name, layer)
        except (KeyError, TypeError, ValueError) as error:
            print(f"警告：略過無效的部件資料 {entry}（{error}）")
            continue
        if any(
            base._iou(part.box, p.box) > 0.8 and _is_hand(part.name) and _is_hand(p.name)
            for p in parts
        ):
            continue
        part.owner = ids.get(str(entry.get("owner")), 0)
        parts.append(part)

    top = max((p.layer for p in parts), default=0) + 1
    for box in detected:
        if any(_is_hand(p.name) and base._iou(box, p.box) > 0.3 for p in parts):
            continue
        inside = [
            (i, part.point) for i, p in enumerate(people, 1) for part in p.parts
            if _is_limb(part.name) and base._point_in_box(part.point, box)
        ]
        owners = {i for i, _ in inside}
        center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        owner = owners.pop() if len(owners) == 1 else 0
        parts.append(Part(box, [inside[0][1] if owner else center], owner, "hand", top))
    return parts


def align_faces(people: list[base.QwenCharacter], faces: list[Box]) -> None:
    """人臉與語意人物一對一匹配；背對鏡頭或未匹配時保留原提示。"""
    if not faces or not people:
        return
    centers = [((l + r) / 2, (t + b) / 2) for l, t, r, b in faces]
    cost = np.full((len(people), len(faces)), np.inf)
    for i, p in enumerate(people):
        l, t, r, b = p.box
        anchor = next((part.point for part in p.parts if part.name == "head"), None)
        if anchor is None:
            continue
        for j, center in enumerate(centers):
            if base._point_in_box(center, p.box):
                cost[i, j] = base._point_distance(center, anchor) / np.hypot(r - l, b - t)
    rows, cols = linear_sum_assignment(np.where(np.isfinite(cost), cost, len(people) + 1))
    matches = {i: j for i, j in zip(rows, cols, strict=True) if np.isfinite(cost[i, j])}
    for i, j in matches.items():
        p = people[i]
        foreign = [faces[k] for k in matches.values() if k != j]
        head = next(part for part in p.parts if part.name == "head")
        limbs = [part.point for part in p.parts if _is_limb(part.name)]
        remaining = [
            point for point in p.positive if point != head.point
            and (point in limbs or not any(base._point_in_box(point, box) for box in foreign))
        ]
        head.point = centers[j]
        p.face_box = faces[j]
        p.positive = base._unique_points([head.point, *remaining])
        p.parts = [part for part in p.parts if part.point in p.positive]
    print(f"臉部校正 {len(matches)} / {len(people)} 人", flush=True)


class SamLarge:
    """一張圖只編碼一次，所有人物與部位共用同一座標系。"""

    def __init__(self, device: str = "cuda") -> None:
        import torch
        from transformers import Sam2Model, Sam2Processor

        self.processor = Sam2Processor.from_pretrained(SAM_DIR, local_files_only=True)
        self.model = Sam2Model.from_pretrained(
            SAM_DIR, local_files_only=True, use_safetensors=True,
        ).eval().to(device)
        self.device = device
        self.dtype = (
            torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported()
            else torch.float16
        )

    def encode(self, image: Image.Image) -> None:
        import torch

        inputs = self.processor(images=image, return_tensors="pt")
        self.size = image.size
        with torch.inference_mode(), self._autocast():
            self.features = self.model.get_image_embeddings(inputs.pixel_values.to(self.device))

    def _autocast(self):
        import torch

        # CPU 直接用 float32，不做混合精度。
        if self.device != "cuda":
            return contextlib.nullcontext()
        return torch.autocast("cuda", dtype=self.dtype)

    def predict(
        self, positives: list[Point], negatives: list[Point], box: Box | None = None,
    ) -> list[tuple[np.ndarray, float]]:
        import torch

        width, height = self.size
        inputs = self.processor(
            original_sizes=[[height, width]],
            input_points=[[[list(p) for p in positives + negatives]]],
            input_labels=[[[1] * len(positives) + [0] * len(negatives)]],
            input_boxes=[[list(box)]] if box is not None else None,
            return_tensors="pt",
        )
        inputs.pop("original_sizes", None)
        with torch.inference_mode(), self._autocast():
            out = self.model(image_embeddings=self.features, **inputs.to(self.device))
            scores = out.iou_scores[0, 0].float().cpu().tolist()
            logits = out.pred_masks[0, 0].float().cpu().numpy()
        return [
            (cv2.resize(mask, self.size, interpolation=cv2.INTER_LINEAR) > 0, score)
            for mask, score in zip(logits, scores, strict=True)
        ]


def locate_batch(
    paths: list[Path], cfg: ModeCConfig, hints_dir: Path | None = None,
) -> dict[Path, Scene]:
    """只載入一次 Qwen，僅保留定位結果；可從人工校正的 JSON 重跑。"""
    scenes: dict[Path, Scene] = {}
    pending = {}
    locator = base._QwenLocator(cfg) if hints_dir is None else None
    try:
        for path in paths:
            with Image.open(path) as source:
                image = work_image(source, cfg)
            if locator is not None:
                import torch

                torch.manual_seed(cfg.qwen_seed)
                raw, people, excludes = locator.locate(image, PART_PROMPT)
                payload = base._extract_json_payload(raw)
            else:
                hint = hints_dir / path.stem / "points.json"
                payload = json.loads(hint.read_text(encoding="utf-8"))
                people, excludes = base._characters_from_qwen(
                    payload, *image.size, cfg,
                )
            if not people:
                raise ValueError(f"{path.name} 沒有有效人物框，請檢查定位結果")
            pending[path] = (payload, people, excludes)
    finally:
        if locator is not None:
            locator.unload()
    # Qwen 已釋放，才載入 YOLO；定位模型只需各載入一次。
    try:
        for path, (payload, people, excludes) in pending.items():
            with Image.open(path) as source:
                image = work_image(source, cfg)
            align_faces(people, detect_faces(image, cfg))
            detected = (
                _detect_yolo(HAND_PATH, image, cfg.hand_threshold)
                if HAND_PATH.is_file() else []
            )
            parts = read_parts(payload, people, detected, image.size)
            if cfg.debug_dir is not None:
                root = cfg.debug_dir / path.stem
                base._write_qwen_points(root, image, people, excludes)
                (root / "points_raw.json").write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8",
                )
            scenes[path] = people, excludes, parts, payload
            unknown = sum(part.owner == 0 for part in parts)
            print(
                f"{path.name}：定位 {len(people)} 人，部件 {len(parts)} 件（未定 {unknown}）",
                flush=True,
            )
    finally:
        base.release_onnx_sessions(FACE_PATH, HAND_PATH)
    return scenes


def work_image(source: Image.Image, cfg: ModeCConfig) -> Image.Image:
    image = source.convert("RGB")
    image.thumbnail((cfg.work_max_side, cfg.work_max_side), Image.Resampling.LANCZOS)
    return image



def _pick(
    candidates: list[tuple[np.ndarray, float]],
    seeds: list[Point],
    foreign: list[Point],
    foreground: np.ndarray,
    cfg: ModeCConfig,
    avoid: list[Point] | None = None,
) -> np.ndarray:
    """篩掉吃到他人頭部、未命中本人或大幅偏離前景的候選。"""
    best_mask = None
    best_rank = -float("inf")
    for mask, score in sorted(candidates, key=lambda pair: -pair[1]):
        if score < cfg.min_part_iou:
            break
        if not base._mask_point_hits(mask, seeds[:1]) or base._mask_point_hits(mask, foreign):
            continue
        cover = foreground[mask].mean()
        if cover < cfg.mask_min_fg_cover:
            continue
        if not cfg.identity_weight or avoid is None:
            return mask
        own = base._mask_point_hits(mask, seeds[1:]) / max(1, len(seeds) - 1)
        spill = base._mask_point_hits(mask, avoid) / max(1, len(avoid))
        rank = score + cfg.identity_weight * (own - spill + cover)
        if rank > best_rank:
            best_mask, best_rank = mask, rank
    if best_mask is not None:
        return best_mask
    return np.zeros_like(foreground, dtype=bool)


def _retry_overlap(
    people: list[base.QwenCharacter],
    evidence: list[Evidence],
    foreground: np.ndarray,
    sam: SamLarge,
    cfg: ModeCConfig,
) -> None:
    """當大框包住另一人的臉時，以對方遮罩內部負點重問，只撤回重疊區的誤判。"""
    metrics = base.ScaleMetrics.from_shape(*foreground.shape, cfg)
    changes: list[tuple[Evidence, np.ndarray]] = []
    for p, e in zip(people, evidence, strict=True):
        overlap = np.zeros_like(foreground)
        for q, other in zip(people, evidence, strict=True):
            if q is p or not q.face_box or not p.face_box:
                continue
            if not base._point_in_box(q.positive[0], p.box):
                continue
            if base._point_in_box(p.positive[0], q.box):
                continue
            conflict = e.person & other.person & foreground
            if conflict.sum() > cfg.mask_max_conflict_ratio * other.person.sum():
                overlap |= conflict
        if not overlap.any():
            continue
        distance = cv2.distanceTransform(overlap.astype(np.uint8), cv2.DIST_L2, 5)
        extra: list[Point] = []
        for _ in range(cfg.qwen_sample_points):
            _, radius, _, center = cv2.minMaxLoc(distance)
            if radius < metrics.core_radius:
                break
            extra.append(center)
            cv2.circle(distance, center, round(2 * radius), 0, -1)
        if not extra:
            continue
        foreign = [q.positive[0] for q in people if q is not p]
        negative = base._unique_points(foreign + p.negative + extra)
        retry = _pick(
            sam.predict(p.positive[:1], negative, p.box),
            p.positive[:1], foreign + extra, foreground, cfg,
        )
        if retry.any():
            changes.append((e, overlap & ~retry))
    for e, rejected in changes:
        e.person[rejected] = False
        e.parts[rejected] = False
        e.head[rejected] = False
        e.refined[rejected] = 0


def collect_evidence(
    image: Image.Image,
    people: list[base.QwenCharacter],
    foreground: np.ndarray,
    sam: SamLarge,
    segmenter: base.AnimeSegmenter,
    cfg: ModeCConfig,
) -> list[Evidence]:
    sam.encode(image)
    evidence = []
    for i, person in enumerate(people):
        if not person.positive:
            raise ValueError(f"人物 {i + 1} 缺少定位點，請修正 points.json")
        foreign = [p.positive[0] for p in people if p is not person and p.positive]
        negatives = base._unique_points(foreign + person.negative)
        avoid = None
        if cfg.identity_weight and len(people) > 1:
            others = [pt for q in people if q is not person for pt in q.positive[1:]]
            # 共用點無法辨識身分，其他人的頭部已有硬性排除。
            avoid = base._unique_points([
                pt for pt in others + person.negative
                if pt not in person.positive and pt not in foreign
            ])
        anchor = person.positive[:1]
        hair = [p.point for p in person.parts if p.name == "hair"]
        groups = [anchor, base._unique_points(anchor + hair), person.positive]
        votes = np.zeros_like(foreground, dtype=np.uint8)
        prompts = list(dict.fromkeys(tuple(g) for g in groups))
        for group in prompts:
            masks = sam.predict(list(group), negatives, person.box)
            votes += _pick(masks, person.positive, foreign, foreground, cfg, avoid)
        person_mask = votes > len(prompts) // 2
        if not person_mask.any():
            person_mask = votes > 0
        head = _pick(sam.predict(anchor, negatives), anchor, foreign, foreground, cfg)
        head = base._anchored_region(head & person_mask, anchor)
        if person.face_box:
            # 單點往往只得到臉部皮膚；局部框再詢問一次包含瀏海與耳朵的頭部。
            box = base._expand_box(person.face_box, *image.size, cfg.head_pad_ratio)
            local = _pick(sam.predict(anchor, negatives, box), anchor, foreign, foreground, cfg)
            head |= base._anchored_region(local & person_mask, anchor)
        parts = np.zeros_like(foreground, dtype=bool)
        for point in person.positive[1:]:
            # 單點提示可能切出鄰人整件衣服；只保留命中提示的連通部分。
            part = _pick(sam.predict([point], negatives), [point], foreign, foreground, cfg)
            part = base._anchored_region(part, [point])
            if np.any(part & person_mask):
                parts |= part
        refined = base._refine_on_crop(segmenter, image, person_mask, cfg)
        evidence.append(Evidence(head, person_mask, parts, refined))
        print(f"人物 {i + 1}：整體 {person_mask.sum()}，部位 {parts.sum()}", flush=True)
    if cfg.retry_overlap:
        _retry_overlap(people, evidence, foreground, sam, cfg)
    # 頭髮延伸有自己的連續遮罩；不能因為跨過另一個人的框而切斷。
    # 同一部位同時被不同人的點命中時，部位點本身不提供歸屬證據。
    shared = np.sum([e.parts for e in evidence], axis=0) > 1
    heads = np.logical_or.reduce([e.head for e in evidence])
    for e, person in zip(evidence, people, strict=True):
        e.parts &= ~shared & (~heads | e.head)
        e.head |= base._anchored_region(e.parts, person.positive[:1])
    return evidence


def cut_part(
    part: Part, parts: list[Part], people: list[base.QwenCharacter],
    sam: SamLarge, foreground: np.ndarray, cfg: ModeCConfig,
) -> np.ndarray:
    """框加點切一件；他人的點作負點，超出框太多的候選不用。

    回傳的遮罩可能含有原本前景以外的像素（rescue_parts），呼叫端要併回前景。
    """
    height, width = foreground.shape
    l, t, r, b = part.box
    dx, dy = (r - l) * cfg.part_window_pad, (b - t) * cfg.part_window_pad
    wl, wt = max(0, int(l - dx)), max(0, int(t - dy))
    wr, wb = min(width, int(np.ceil(r + dx))), min(height, int(np.ceil(b + dy)))
    window = np.zeros_like(foreground)
    window[wt:wb, wl:wr] = True
    others = [
        point for other in parts
        # 主人未定的部件可能就是本人的袖子，不能當負點。
        if other is not part and other.owner and other.owner != part.owner
        for point in other.points[:1]
    ]
    others += [p.positive[0] for i, p in enumerate(people, 1) if i != part.owner and p.positive]
    negatives = [p for p in others if base._point_in_box(p, (wl, wt, wr, wb))]
    center = ((l + r) / 2, (t + b) / 2)
    negatives = sorted(negatives, key=lambda p: base._point_distance(p, center))[:6]

    best, best_key = np.zeros_like(foreground), None
    box_area = max((r - l) * (b - t), 1)
    for mask, score in sam.predict(part.points, negatives, part.box):
        if (
            score < cfg.min_part_iou or not mask.any()
            or window[mask].mean() < cfg.part_min_inside
        ):
            continue
        hits = sum(base._mask_point_hits(mask, [p]) for p in part.points)
        wrong = sum(base._mask_point_hits(mask, [p]) for p in negatives)
        cover = foreground[mask].mean()
        rescue = (
            cfg.rescue_parts and part.owner != 0 and score >= cfg.rescue_min_score
            and hits == len(part.points) and not wrong
            and cover >= cfg.rescue_min_fg_cover
        )
        if cover < cfg.mask_min_fg_cover and not rescue:
            continue
        kept = mask & window & foreground
        if rescue:
            kept |= _missed_pieces(mask & window, foreground)
        # 只看分數容易選到袖口之類的小塊；同時考慮遮罩填滿定位框的程度。
        x, y, w, h = cv2.boundingRect(kept.astype(np.uint8))
        filled = max(0, min(r, x + w) - max(l, x)) * max(0, min(b, y + h) - max(t, y))
        key = (hits - wrong, score + filled / box_area)
        if best_key is None or key > best_key:
            best, best_key = kept, key
    return _clean_mask(best, part.points)


def _missed_pieces(mask: np.ndarray, foreground: np.ndarray) -> np.ndarray:
    """遮罩超出前景的成片區域；開運算去掉沿輪廓的細邊，避免帶入背景光暈。"""
    size = max(3, round(max(foreground.shape) * 0.004)) | 1
    outside = (mask & ~foreground).astype(np.uint8)
    outside = cv2.morphologyEx(outside, cv2.MORPH_OPEN, np.ones((size, size), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(outside)
    keep = stats[:, cv2.CC_STAT_AREA] >= 0.05 * mask.sum()
    keep[0] = False
    # 開運算在接縫留下的細縫補回來，否則尾巴會和身體斷開。
    grown = cv2.dilate(keep[labels].astype(np.uint8), np.ones((size, size), np.uint8)) > 0
    return grown & mask


def _warn_owner(number: int, part: Part, evidence: list[Evidence]) -> None:
    """Qwen 指定的主人與人物遮罩明顯矛盾時提醒人工檢查（不自動改）。"""
    if not part.owner or not part.mask.any():
        return
    share = [float(e.person[part.mask].mean()) for e in evidence]
    other = int(np.argmax(share))
    if other != part.owner - 1 and share[other] > 0.7 and share[part.owner - 1] < 0.2:
        print(f"請檢查：部件 {number}（{part.name}）標為 p{part.owner}，遮罩較像 p{other + 1}")


def _clean_mask(mask: np.ndarray, points: list[Point]) -> np.ndarray:
    """去掉未命中定位點的小碎屑，補上遮罩內的小破洞。"""
    if not mask.any():
        return mask
    small = 0.02 * mask.sum()
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    keep = stats[:, cv2.CC_STAT_AREA] >= small
    keep[[labels[int(y), int(x)] for x, y in points]] = True
    keep[0] = False
    cleaned = keep[labels]
    _, labels, stats, _ = cv2.connectedComponentsWithStats((~cleaned).astype(np.uint8), connectivity=4)
    holes = stats[:, cv2.CC_STAT_AREA] < small
    holes[0] = False
    return cleaned | holes[labels]


def _color(owner: int) -> tuple[int, int, int]:
    colors = [(30, 110, 255), (20, 190, 80), (255, 150, 0), (0, 190, 200), (220, 40, 40), (240, 220, 0)]
    return (230, 0, 230) if owner == 0 else colors[(owner - 1) % len(colors)]


def _preview(
    rgb: np.ndarray, owners: np.ndarray, foreground: np.ndarray, parts: list[Part],
) -> np.ndarray:
    """歸屬上色，並畫出部件輪廓與編號。"""
    canvas = rgb.astype(np.float32).copy()
    for owner in np.unique(owners[foreground]):
        region = foreground & (owners == owner)
        canvas[region] = 0.5 * canvas[region] + 0.5 * np.array(_color(int(owner)))
    canvas = canvas.astype(np.uint8)
    scale = max(0.5, max(rgb.shape[:2]) / 1800)
    thick = max(1, round(scale * 2))
    for number, part in enumerate(parts, 1):
        if part.mask is None or not part.mask.any():
            continue
        contours, _ = cv2.findContours(
            part.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(canvas, contours, -1, (255, 255, 255), thick)
        distance = cv2.distanceTransform(np.pad(part.mask.astype(np.uint8), 1), cv2.DIST_L2, 3)
        _, _, _, (x, y) = cv2.minMaxLoc(distance)
        for color, width in (((0, 0, 0), thick * 3), ((255, 255, 255), thick)):
            cv2.putText(canvas, str(number), (x - 6, y + 4), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, color, width, cv2.LINE_AA)
    return canvas


def assign_regions(
    rgb: np.ndarray,
    foreground: np.ndarray,
    evidence: list[Evidence],
    cfg: ModeCConfig,
    parts: list[Part] | None = None,
    depth: np.ndarray | None = None,
) -> np.ndarray:
    """以多組遮罩共識為核心；只沿連續前景補入缺口，不跨空白找最近人物。"""
    # 只有一人提出的遮罩仍須獲得精修模型佐證；重疊區不放寬門檻。
    single = np.sum([e.person for e in evidence], axis=0) == 1
    top = np.maximum.reduce([e.refined for e in evidence])
    scores = np.empty((len(evidence), *foreground.shape), dtype=np.uint8)
    for score, e in zip(scores, evidence, strict=True):
        supported = single & e.person & (e.refined == top) & (top >= cfg.refine_threshold)
        score[:] = e.person
        score += e.parts
        score += supported | (e.refined >= cfg.refine_core_threshold)
        score += 2 * e.head.astype(np.uint8)
    best = scores.max(axis=0)
    unique = (scores == best).sum(axis=0) == 1
    owners = np.where(foreground & unique & (best >= 2), scores.argmax(axis=0) + 1, 0)
    # 僅留下與身分核心連通或具有獨立部位支持的重疊區，避免孤立臉部碎塊。
    claimed = (scores > 0).sum(axis=0)
    for i, e in enumerate(evidence, 1):
        owned = owners == i
        if not owned.any():
            continue
        _, labels, stats, _ = cv2.connectedComponentsWithStats(owned.astype(np.uint8))
        keep = stats[:, cv2.CC_STAT_AREA] >= cfg.island_min_area_ratio * owned.size
        supported = np.zeros(len(stats), dtype=bool)
        supported[labels[(claimed == 1) | e.head | e.parts]] = True
        keep &= supported
        keep[1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])] = True
        owners[owned & ~keep[labels]] = 0

    # 部件在評分與碎塊過濾之後覆寫：未定先畫，再由後到前，同層小件在上。
    locked = np.zeros_like(foreground)
    no_seed = np.zeros_like(foreground)
    ordered = sorted(
        (p for p in parts or [] if p.mask is not None and p.mask.any()),
        key=lambda p: (p.owner != 0, p.layer, -int(p.mask.sum())),
    )
    size = max(3, round(max(foreground.shape) * 0.003)) | 1
    for part in ordered:  # 先納入描線外緣
        ring = cv2.dilate(part.mask.astype(np.uint8), np.ones((size, size), np.uint8)) > 0
        ring &= foreground
        owners[ring] = part.owner
        locked |= ring
        if _is_hand(part.name):
            no_seed |= ring
    for part in ordered:  # 再寫入本體
        owners[part.mask & foreground] = part.owner
    if depth is not None:
        depth_order.arbitrate_parts(owners, foreground, ordered, depth, cfg.depth_margin)
    # 未定的部件保留為待確認前景，不可由補洞送給相鄰人物。
    missing = foreground & (owners == 0) & ~locked
    if not missing.any():
        return owners

    # 跨過高對比描線的成本較高。不同人物不得借道對方已確認的區域。
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    gradient = cv2.magnitude(
        cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1),
    )
    cost = 1.0 + cfg.boundary_weight * gradient
    if depth is not None:  # 同色衣物交疊時，亮度沒有邊緣，但深度可能有跳階
        cost += cfg.depth_weight * depth_order.depth_edges(depth, cfg.depth_edge_step)
    nearest = np.full(owners.shape, np.inf)
    winner = np.zeros_like(owners)
    reach = cfg.residual_reach_ratio * np.hypot(*owners.shape)
    kernel = np.ones((3, 3), np.uint8)
    border = cv2.dilate(missing.astype(np.uint8), kernel) > 0
    for i, score in enumerate(scores, 1):
        starts = np.argwhere((owners == i) & border & ~no_seed)
        if not starts.size:
            continue
        weights = np.where(missing, cost * (1 + best - score), -1.0)
        weights[tuple(starts.T)] = 0
        distance, _ = MCP_Geometric(weights).find_costs(starts)
        valid = missing & (distance <= reach)
        winner[valid & (distance == nearest)] = 0
        take = valid & (distance < nearest)
        winner[take] = i
        nearest[take] = distance[take]
    owners[missing] = winner[missing]
    return owners


def lama_fill(rgb: np.ndarray, covered: np.ndarray, pad_ratio: float) -> np.ndarray:
    """LaMa FP32 固定 512×512，輸入 0..1、輸出 0..255。"""
    model = base.create_onnx_session(LAMA_PATH)
    image = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(covered.astype(np.float32), (512, 512), interpolation=cv2.INTER_AREA)
    # 排除模型在輪廓外殘留的混色，只擴大補圖取樣區，不擴大寫回區。
    pad = round(np.hypot(*mask.shape) * pad_ratio)
    if pad:
        size = pad * 2 + 1
        padded = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
        if not np.all(padded):
            mask = padded
    inputs = {
        "image": image.transpose(2, 0, 1)[None].astype(np.float32) / 255.0,
        "mask": (mask > 0).astype(np.float32)[None, None],
    }
    out = base.run_onnx(model, ["output"], inputs, "LaMa")[0][0].transpose(1, 2, 0)
    return cv2.resize(np.clip(out, 0, 255).astype(np.uint8), rgb.shape[1::-1])


def build_layers(
    source: Image.Image,
    owners: np.ndarray,
    foreground: np.ndarray,
    count: int,
    cfg: ModeCConfig,
    order: list[int] | None = None,
) -> list[tuple[str, Image.Image]]:
    """歸屬只決定複製位置。補圖永遠不能覆寫可見背景或透過半透明像素漏出。"""
    rgba = np.asarray(source.convert("RGBA"))
    bg = rgba.copy()
    bg[foreground] = 0
    if not cfg.preserve_original and foreground.any() and not foreground.all():
        opaque = foreground & (rgba[..., 3] == 255)
        if opaque.any():
            plate = lama_fill(rgba[..., :3], foreground, cfg.inpaint_pad_ratio)
            bg[opaque, :3] = plate[opaque]
            bg[opaque, 3] = 255
    layers = [("背景", Image.fromarray(bg))]
    order = order or list(range(1, count + 1))
    bleeds = {}
    if cfg.enable_bleed and not cfg.preserve_original:
        radius = max(2, round(np.hypot(*owners.shape) * cfg.bleed_diag_ratio))
        bleeds = depth_order.bleed_under(
            rgba, owners, foreground, order, radius,
            lambda crop, hole: lama_fill(crop, hole, cfg.inpaint_pad_ratio / 3),
        )
    for i in [0, *order]:  # 由下到上
        region = foreground & (owners == i)
        if region.any():
            name = f"人物{i}" if i else "待確認前景"
            pixels = np.where(region[..., None], rgba, np.uint8(0))
            if i in bleeds:
                band, painted = bleeds[i]
                pixels[band, :3] = painted[band]
                pixels[band, 3] = 255
            layers.append((name, Image.fromarray(pixels)))
        elif i:
            print(f"警告：人物 {i} 沒有可靠像素，請檢查定位點")
    return layers


def _release() -> None:
    import torch

    gc.collect()
    base.release_onnx_sessions()
    torch.cuda.empty_cache()


def segment_batch(scenes: dict[Path, Scene], cfg: ModeCConfig) -> list[Draft]:
    sam = SamLarge(cfg.sam_device)
    segmenter = base.AnimeSegmenter()
    drafts = []
    for path, (people, excludes, parts, payload) in scenes.items():
        with Image.open(path) as src:
            image = work_image(src.convert("RGBA"), cfg)
        alpha = base._foreground_alpha(image, cfg)
        safe = [box for box in excludes if all(base._iou(box, p.box) == 0 for p in people)]
        alpha = base._apply_exclude_boxes(alpha, safe)
        foreground = alpha > 128
        if not foreground.any():
            raise ValueError(f"{path.name} 前景模型未偵測到人物")
        evidence = collect_evidence(image, people, foreground, sam, segmenter, cfg)
        # 保留與實體前景相鄰的抗鋸齒邊緣，避免外緣殘留在背景。
        metrics = base.ScaleMetrics.from_shape(image.height, image.width, cfg)
        size = metrics.small_kernel
        edge = cv2.dilate(foreground.astype(np.uint8), np.ones((size, size), np.uint8))
        foreground |= (edge > 0) & (alpha > cfg.alpha_low)
        rescued = np.zeros_like(foreground)
        for number, part in enumerate(parts, 1):
            part.mask = cut_part(part, parts, people, sam, foreground, cfg)
            # 排除框（對話框等）內的像素不可藉由補回重新進入前景。
            part.mask = base._apply_exclude_boxes(part.mask, safe)
            if not part.mask.any():
                print(f"警告：部件 {number}（{part.name}）切不出可靠遮罩")
            rescued |= part.mask & ~foreground
            _warn_owner(number, part, evidence)
        if rescued.any():
            foreground |= rescued
            print(f"補回前景模型漏掉的像素：{int(rescued.sum())}", flush=True)
        depth = (
            depth_order.estimate_depth(image, cfg.depth_short_side)
            if cfg.use_depth else None
        )
        drafts.append(Draft(path, image, people, parts, payload, foreground, evidence, depth))
    return drafts


def _apply_corrections(draft: Draft, corrections: list, gap: int) -> list[Part]:
    """套用 Qwen 的修正，回傳需要重切的部件。座標以左右併排圖換回原圖。"""
    width, height = draft.image.size
    total = width * 2 + gap

    def to_left(x: float) -> float:
        pixel = x / 1000 * total
        if pixel > width + gap / 2:
            pixel -= width + gap
        return min(max(pixel, 0), width) / width * 1000

    owners = {f"p{i}": i for i in range(1, len(draft.people) + 1)}
    count = len(draft.parts)
    recut = []
    for item in corrections:
        try:
            number = int(item.get("number", -1))
            entry = dict(item)
            if "bbox_2d" in entry:
                l, t, r, b = map(float, entry["bbox_2d"])
                entry["bbox_2d"] = [to_left(l), t, to_left(r), b]
                entry["points"] = [[to_left(float(x)), y] for x, y in entry.get("points") or []]
            owner = owners.get(str(entry.get("owner")))
            if 1 <= number <= count:
                part = draft.parts[number - 1]
                if owner:
                    print(f"複查：部件 {number} 主人 p{part.owner} → p{owner}")
                    part.owner = owner
                if "bbox_2d" in entry:
                    new = _parse_part(entry, draft.image.size, part.name, part.layer)
                    part.box, part.points = new.box, new.points
                    recut.append(part)
                    print(f"複查：重切部件 {number}")
            elif number == 0 and owner and "bbox_2d" in entry:
                part = _parse_part(entry, draft.image.size)
                part.owner = owner
                draft.parts.append(part)
                recut.append(part)
                print(f"複查：新增部件 {len(draft.parts)}（p{owner} {part.name}）")
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            print(f"警告：略過無法解析的修正 {item}（{error}）")
    return recut


def review_batch(drafts: list[Draft], cfg: ModeCConfig) -> list[list[Part]]:
    """Qwen 看原圖與上色圖併排，指出錯的部件。"""
    import torch

    locator = base._QwenLocator(cfg)
    result = []
    gap = 16
    try:
        for draft in drafts:
            rgb = np.asarray(draft.image.convert("RGB"))
            owners = assign_regions(
                rgb, draft.foreground, draft.evidence, cfg, draft.parts, draft.depth,
            )
            colored = _preview(rgb, owners, draft.foreground, draft.parts)
            panel = np.full((rgb.shape[0], gap, 3), 255, np.uint8)
            both = Image.fromarray(np.hstack([rgb, panel, colored]))
            if cfg.debug_dir is not None:
                root = cfg.debug_dir / draft.path.stem
                root.mkdir(parents=True, exist_ok=True)
                both.save(root / "review_input.png")
            names = ["blue", "green", "orange", "cyan", "red", "yellow"]
            legend = ", ".join(
                f"{names[i % len(names)]} = p{i + 1}" for i in range(len(draft.people))
            )
            corrections = []
            try:
                torch.manual_seed(cfg.qwen_seed)
                raw, _, _ = locator.locate(both, REVIEW_PROMPT.format(legend=legend))
                payload = base._extract_json_payload(raw)
                if isinstance(payload, dict):
                    corrections = payload.get("corrections") or []
                if cfg.debug_dir is not None:
                    (root / "review.txt").write_text(raw, encoding="utf-8")
            except (SystemExit, ValueError) as error:  # locate 解析失敗時丟 SystemExit
                print(f"警告：{draft.path.name} 複查回覆無法解析，沿用第一次結果（{error}）")
            result.append(_apply_corrections(draft, corrections, gap))
    finally:
        locator.unload()
    return result


def recut_batch(drafts: list[Draft], recuts: list[list[Part]], cfg: ModeCConfig) -> None:
    sam = SamLarge(cfg.sam_device)
    for draft, parts in zip(drafts, recuts, strict=True):
        if not parts:
            continue
        sam.encode(draft.image)
        for part in parts:
            mask = cut_part(part, draft.parts, draft.people, sam, draft.foreground, cfg)
            if mask.any():
                part.mask = mask
                draft.foreground |= mask
            else:
                print(f"警告：{draft.path.name} 的 {part.name} 重切失敗，保留原遮罩")


def _relative_json(draft: Draft) -> dict:
    """最終部件寫回 [0,1000]，可直接修改後用 --hints-dir 重跑。"""
    width, height = draft.image.size

    def x(v):
        return round(v / width * 1000, 1)

    def y(v):
        return round(v / height * 1000, 1)

    payload = {k: v for k, v in draft.payload.items() if k not in ("parts", "hands")}
    ids = {}
    for entry in draft.payload.get("characters", []):
        if "bbox_2d" in entry:
            box = _scale_box(entry["bbox_2d"], width, height)
            overlaps = [base._iou(box, p.box) for p in draft.people]
            ids[int(np.argmax(overlaps)) + 1] = entry.get("id")
    payload["parts"] = [
        {
            "owner": ids.get(p.owner, f"p{p.owner}") if p.owner else "unknown",
            "part": p.name,
            "bbox_2d": [x(p.box[0]), y(p.box[1]), x(p.box[2]), y(p.box[3])],
            "points": [[x(a), y(b)] for a, b in p.points],
            "layer": p.layer,
        }
        for p in draft.parts
    ]
    return payload


def export_masks(draft: Draft, cfg: ModeCConfig, root: Path) -> None:
    """測試模式：只輸出預計切分的區塊，不做 LaMa、PSD、CLIP。"""
    rgb = np.asarray(draft.image.convert("RGB"))
    foreground = draft.foreground
    owners = assign_regions(rgb, foreground, draft.evidence, cfg, draft.parts, draft.depth)
    root = root / draft.path.stem
    (root / "parts").mkdir(parents=True, exist_ok=True)
    (root / "points.json").write_text(
        json.dumps(_relative_json(draft), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for old in [*root.glob("person_*.png"), *(root / "parts").glob("*.png")]:
        old.unlink()  # 避免上一次多出來的人物或部件混進這次結果

    def save(name: str, region: np.ndarray, color: tuple[int, int, int]) -> None:
        # 區塊外淡化、區塊內上色，缺哪一塊一眼可見。
        canvas = (rgb * 0.25 + 255 * 0.75).astype(np.uint8)
        canvas[region] = (rgb[region] * 0.65 + np.array(color) * 0.35).astype(np.uint8)
        Image.fromarray(canvas).save(root / name)

    Image.fromarray(_preview(rgb, owners, foreground, draft.parts)).save(root / "overview.png")
    save("foreground.png", foreground, (90, 90, 90))
    for i in range(1, len(draft.people) + 1):
        region = foreground & (owners == i)
        save(f"person_{i}.png", region, _color(i))
        if not region.any():
            print(f"警告：人物 {i} 沒有分到任何像素")
    save("unassigned.png", foreground & (owners == 0), _color(0))
    lines = ["編號\t主人\t部件\t像素"]
    for number, part in enumerate(draft.parts, 1):
        owner = f"p{part.owner}" if part.owner else "unknown"
        area = int(part.mask.sum()) if part.mask is not None else 0
        lines.append(f"{number}\t{owner}\t{part.name}\t{area}")
        if area:
            name = re.sub(r"[^0-9A-Za-z_-]", "_", part.name)[:40]
            save(f"parts/{number:02d}_{owner}_{name}.png", part.mask, _color(part.owner))
    (root / "parts.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"遮罩預覽：{root}", flush=True)


def export(draft: Draft, cfg: ModeCConfig) -> None:
    path, image, people, foreground = draft.path, draft.image, draft.people, draft.foreground
    rgb = np.asarray(image.convert("RGB"))
    owners = assign_regions(rgb, foreground, draft.evidence, cfg, draft.parts, draft.depth)
    order = None
    if cfg.use_depth or cfg.enable_bleed:
        order = depth_order.order_people(
            owners, len(people), draft.parts, draft.depth, cfg.depth_margin,
        )
        print("人物由後到前：" + "、".join(f"人物{i}" for i in order), flush=True)
    with Image.open(path) as src:
        source = src.convert("RGBA")
    if cfg.debug_dir is not None:
        root = cfg.debug_dir / path.stem
        chars = [
            base.CharacterMask(
                score=1.0, prob=(owners == i).astype(np.float32), name=f"人物{i}",
                character_id=person.character_id, seeds=person.positive,
            )
            for i, person in enumerate(people, 1)
        ]
        base._write_debug_report(root, chars, foreground.astype(np.uint8) * 255)
        root.mkdir(parents=True, exist_ok=True)
        Image.fromarray(_preview(rgb, owners, foreground, draft.parts)).save(root / "parts.png")
        (root / "points.json").write_text(
            json.dumps(_relative_json(draft), ensure_ascii=False, indent=2), encoding="utf-8",
        )
        if draft.depth is not None:
            base._mask_preview(draft.depth).save(root / "depth.png")
        for i, e in enumerate(draft.evidence, 1):
            for name, mask in vars(e).items():
                base._mask_preview(mask).save(root / f"{i}_{name}.png")
    owners = cv2.resize(owners.astype(np.int32), source.size, interpolation=cv2.INTER_NEAREST)
    foreground = cv2.resize(
        foreground.astype(np.uint8), source.size, interpolation=cv2.INTER_NEAREST,
    ).astype(bool)
    foreground &= np.asarray(source.getchannel("A")) > 0
    pending = int((foreground & (owners == 0)).sum())
    print(f"待確認前景 {pending} / {foreground.sum()} 像素", flush=True)
    missing = [i for i in range(1, len(people) + 1) if not np.any((owners == i) & foreground)]
    if missing:
        raise ValueError(f"{path.name} 人物 {missing} 無可靠遮罩，未覆寫成品。請檢查 points.json")
    layers = build_layers(source, owners, foreground, len(people), cfg, order)
    base._log_composite(source, layers, preserve_original=True)
    suffix = "_c_v5_preserve" if cfg.preserve_original else "_c_v5"
    psd = base.ROOT / "output" / f"{path.stem}{suffix}.psd"
    base._save_psd(psd, layers, original=source)
    folder = psd.with_suffix("")
    folder.mkdir(parents=True, exist_ok=True)
    for name, layer in layers:
        layer.save(folder / f"{name}.png")
    print(f"輸出 {psd}", flush=True)
    problems = base._save_clip(psd, psd.with_suffix(".clip"))
    if problems:
        raise RuntimeError(f"CLIP 驗證失敗：{problems}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?", default=base.ROOT / "data")
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--identity-weight", type=float, help="多人整體遮罩的身分與前景權重（0–1，預設 0）")
    parser.add_argument("--onnx-device", choices=("auto", "cpu"), help="ONNX 裝置：auto（GPU 優先）或 cpu")
    parser.add_argument("--work-max-side", type=int, help="工作解析度長邊上限（預設 2048）")
    parser.add_argument("--no-adaptive-tiles", action="store_true", help="停用分塊，僅使用原本全圖推論")
    parser.add_argument("--debug-dir", type=Path, help="輸出定位 JSON 與各階段遮罩")
    parser.add_argument("--hints-dir", type=Path, help="讀取定位 JSON，跳過 Qwen")
    parser.add_argument("--retry-overlap", action="store_true", help="以遮罩衝突負點重切重疊人物")
    parser.add_argument("--preserve-original", action="store_true", help="遮擋處留透明，停用 LaMa")
    parser.add_argument("--no-review", action="store_true", help="不讓 Qwen 複查切割結果")
    parser.add_argument("--depth", action="store_true", help="啟用偽深度：區域生長邊界、部件仲裁、圖層排序")
    parser.add_argument("--bleed", action="store_true", help="後排人物在遮擋下局部補畫（LaMa）")
    parser.add_argument("--cpu", action="store_true", help="無顯卡驗證：需搭配 --hints-dir，全部用 CPU")
    parser.add_argument("--masks-only", action="store_true", help="測試模式：只輸出切分遮罩預覽，不產生圖層檔")
    args = parser.parse_args(argv)
    if args.cpu and not args.hints_dir:
        parser.error("--cpu 需要 --hints-dir（Qwen 無法在此模式執行）")
    if args.bleed and args.preserve_original:
        parser.error("--bleed 與 --preserve-original 不能同時使用")
    data = json.loads(args.profile.read_text(encoding="utf-8")) if args.profile else {}
    if args.onnx_device is not None:
        data["onnx_device"] = args.onnx_device
    if args.work_max_side is not None:
        data["work_max_side"] = args.work_max_side
    if args.no_adaptive_tiles:
        data["adaptive_tiles"] = False
    if args.debug_dir:
        data["debug_dir"] = args.debug_dir
    if args.retry_overlap:
        data["retry_overlap"] = True
    if args.identity_weight is not None:
        data["identity_weight"] = args.identity_weight
    if args.preserve_original:
        data["preserve_original"] = True
    if args.no_review:
        data["qwen_review"] = False
    if args.depth:
        data["use_depth"] = True
    if args.bleed:
        data["enable_bleed"] = True
    if args.cpu:
        data["sam_device"] = "cpu"
        data["onnx_device"] = "cpu"
    cfg = ModeCConfig(**data)
    paths = base.iter_inputs(args.input)
    if not paths:
        parser.error("找不到輸入圖片")
    if len({p.stem.casefold() for p in paths}) != len(paths):
        parser.error("輸入圖片有同名主檔名，請分開處理以免覆寫")
    required = [SAM_DIR / "model.safetensors", FACE_PATH]
    if not cfg.preserve_original and not args.masks_only:
        required.append(LAMA_PATH)
    for model in required:
        if not model.is_file():
            parser.error(f"找不到 {model}，請參考使用指令.txt")
    import torch

    if not args.cpu and not torch.cuda.is_available():
        parser.error("Mode C 需要 CUDA 版 PyTorch（沒有顯卡可用 --cpu 搭配 --hints-dir）")
    if not HAND_PATH.is_file():
        print(f"提醒：找不到 {HAND_PATH}，只使用定位 JSON 內的手部資料")
    base.configure_onnx(cfg.onnx_device)
    if not args.cpu:
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    try:
        scenes = locate_batch(paths, cfg, args.hints_dir)
        print(f"定位階段耗時 {time.perf_counter() - started:.2f} 秒", flush=True)
        if not args.cpu:
            print(f"定位階段 PyTorch 峰值 {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
        torch.cuda.empty_cache()
        if not args.cpu:
            torch.cuda.reset_peak_memory_stats()
        drafts = segment_batch(scenes, cfg)
        _release()
        # 用 --hints-dir 代表人工校正過，不讓模型改掉。
        if cfg.qwen_review and args.hints_dir is None and not args.masks_only:
            recuts = review_batch(drafts, cfg)
            _release()
            if any(recuts):
                recut_batch(drafts, recuts, cfg)
                _release()
        for draft in drafts:
            if args.masks_only:
                export_masks(draft, cfg, cfg.debug_dir or base.ROOT / "output" / "masks")
            else:
                export(draft, cfg)
        if not args.cpu:
            print(f"分割階段 PyTorch 峰值 {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB（不含 ONNX）")
    finally:
        base.print_onnx_stats()
        base.release_onnx_sessions()
    print(f"總耗時 {time.perf_counter() - started:.2f} 秒", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
