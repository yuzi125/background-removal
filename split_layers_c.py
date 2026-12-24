"""Mode C：以身分與部位提示拆分可見人物，背景重建不改動原圖。"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pydantic import Field
from scipy.optimize import linear_sum_assignment
from skimage.graph import MCP_Geometric

import split_layers_ab_v2_ownership as base

SAM_DIR = base.MODEL_DIR / "sam2.1-hiera-large"
LAMA_PATH = base.MODEL_DIR / "lama" / "lama_fp32.onnx"
FACE_PATH = base.MODEL_DIR / "face_detect_v1.4_s" / "model.onnx"
Point = tuple[float, float]
Box = tuple[float, float, float, float]
Scene = tuple[list[base.QwenCharacter], list[Box]]

PART_PROMPT = """
Locate each distinct visible anime or illustrated person, including partial people.
Return only JSON: {"characters":[{"id":"p1","label":"short visual description",
"bbox_2d":[x1,y1,x2,y2],"visible_parts":[{"part":"head","point":[x,y]},
{"part":"hair","point":[x,y]},{"part":"torso","point":[x,y]}]}],"exclude":[]}.
Coordinates are relative to the whole image in [0,1000]. One tight box per
person including their visible hair, accessories, and limbs. For each person
place the head point in the center of the face, then a separate point inside
their hair. Add points for visible detached hair, ears, clothing and each
visible arm, hand or leg, up to eight points total per person. Only mark
pixels that belong to this person. Do not infer hidden parts. Exclude only
non-character overlays using {"bbox_2d":[x1,y1,x2,y2]}.
"""


class ModeCConfig(base.PipelineConfig):
    qwen_max_visible_parts: int = Field(default=8, ge=1, le=12)
    qwen_max_new_tokens: int = Field(default=4096, ge=128)
    work_max_side: int = Field(default=1536, ge=256)
    min_part_iou: float = Field(default=0.45, ge=0, le=1)
    boundary_weight: float = Field(default=4.0, ge=0)
    inpaint_pad_ratio: float = Field(default=0.012, ge=0, le=0.1)
    face_threshold: float = Field(default=0.307, ge=0, le=1)
    head_pad_ratio: float = Field(default=0.5, ge=0, le=1)
    qwen_seed: int = Field(default=0, ge=0, le=2**32 - 1)
    retry_overlap: bool = False


@dataclass
class Evidence:
    head: np.ndarray
    person: np.ndarray
    parts: np.ndarray
    refined: np.ndarray


def detect_faces(image: Image.Image, cfg: ModeCConfig) -> list[Box]:
    """解碼 face_detect_v1.4_s 的 YOLO 中心座標，移除 letterbox 邊界。"""
    from onnxruntime import InferenceSession

    detector = InferenceSession(str(FACE_PATH), providers=["CPUExecutionProvider"])
    canvas, dx, dy, w, h = base._letterbox(image, 640, 640, (114, 114, 114))
    blob = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255
    rows = detector.run(["output0"], {"images": blob})[0][0].T
    rows = rows[rows[:, 4] >= cfg.face_threshold]
    if not len(rows):
        return []
    boxes = rows[:, :4].copy()
    boxes[:, :2] -= boxes[:, 2:] / 2
    keep = cv2.dnn.NMSBoxes(boxes.tolist(), rows[:, 4].tolist(), cfg.face_threshold, 0.5)
    faces: list[Box] = []
    for index in np.asarray(keep).ravel():
        x, y, fw, fh = boxes[index].tolist()
        faces.append((
            (x - dx) * image.width / w, (y - dy) * image.height / h,
            (x + fw - dx) * image.width / w, (y + fh - dy) * image.height / h,
        ))
    return faces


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
        remaining = [
            point for point in p.positive if point != head.point
            and not any(base._point_in_box(point, box) for box in foreign)
        ]
        head.point = centers[j]
        p.face_box = faces[j]
        p.positive = base._unique_points([head.point, *remaining])
        p.parts = [part for part in p.parts if part.point in p.positive]
    print(f"臉部校正 {len(matches)} / {len(people)} 人", flush=True)


class SamLarge:
    """一張圖只編碼一次，所有人物與部位共用同一座標系。"""

    def __init__(self) -> None:
        import torch
        from transformers import Sam2Model, Sam2Processor

        self.processor = Sam2Processor.from_pretrained(SAM_DIR, local_files_only=True)
        self.model = Sam2Model.from_pretrained(
            SAM_DIR, local_files_only=True, use_safetensors=True,
        ).eval().to("cuda")
        self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    def encode(self, image: Image.Image) -> None:
        import torch

        inputs = self.processor(images=image, return_tensors="pt")
        self.size = image.size
        with torch.inference_mode(), torch.autocast("cuda", dtype=self.dtype):
            self.features = self.model.get_image_embeddings(inputs.pixel_values.to("cuda"))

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
        with torch.inference_mode(), torch.autocast("cuda", dtype=self.dtype):
            out = self.model(image_embeddings=self.features, **inputs.to("cuda"))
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
            align_faces(people, detect_faces(image, cfg))
            if cfg.debug_dir is not None:
                root = cfg.debug_dir / path.stem
                base._write_qwen_points(root, image, people, excludes)
                (root / "points.json").write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8",
                )
            scenes[path] = people, excludes
            print(f"{path.name}：定位 {len(people)} 人", flush=True)
    finally:
        if locator is not None:
            locator.unload()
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
) -> np.ndarray:
    """篩掉吃到他人頭部、未命中本人或大幅偏離前景的候選。"""
    for mask, score in sorted(candidates, key=lambda pair: -pair[1]):
        if score < cfg.min_part_iou:
            break
        if not base._mask_point_hits(mask, seeds[:1]) or base._mask_point_hits(mask, foreign):
            continue
        if foreground[mask].mean() >= cfg.mask_min_fg_cover:
            return mask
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
        anchor = person.positive[:1]
        hair = [p.point for p in person.parts if p.name == "hair"]
        groups = [anchor, base._unique_points(anchor + hair), person.positive]
        votes = np.zeros_like(foreground, dtype=np.uint8)
        prompts = list(dict.fromkeys(tuple(g) for g in groups))
        for group in prompts:
            masks = sam.predict(list(group), negatives, person.box)
            votes += _pick(masks, anchor, foreign, foreground, cfg)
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


def assign_regions(
    rgb: np.ndarray,
    foreground: np.ndarray,
    evidence: list[Evidence],
    cfg: ModeCConfig,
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
    missing = foreground & (owners == 0)
    if not missing.any():
        return owners

    # 跨過高對比描線的成本較高。不同人物不得借道對方已確認的區域。
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    gradient = cv2.magnitude(
        cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1),
    )
    cost = 1.0 + cfg.boundary_weight * gradient
    nearest = np.full(owners.shape, np.inf)
    winner = np.zeros_like(owners)
    reach = cfg.residual_reach_ratio * np.hypot(*owners.shape)
    kernel = np.ones((3, 3), np.uint8)
    border = cv2.dilate(missing.astype(np.uint8), kernel) > 0
    for i, score in enumerate(scores, 1):
        starts = np.argwhere((owners == i) & border)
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
    from onnxruntime import InferenceSession

    model = InferenceSession(str(LAMA_PATH), providers=["CPUExecutionProvider"])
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
    out = model.run(["output"], inputs)[0][0].transpose(1, 2, 0)
    return cv2.resize(np.clip(out, 0, 255).astype(np.uint8), rgb.shape[1::-1])


def build_layers(
    source: Image.Image,
    owners: np.ndarray,
    foreground: np.ndarray,
    count: int,
    cfg: ModeCConfig,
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
    for i in range(count + 1):
        region = foreground & (owners == i)
        if region.any():
            name = f"人物{i}" if i else "待確認前景"
            pixels = np.where(region[..., None], rgba, np.uint8(0))
            layers.append((name, Image.fromarray(pixels)))
        elif i:
            print(f"警告：人物 {i} 沒有可靠像素，請檢查定位點")
    return layers


def split_scene(
    path: Path,
    scene: Scene,
    sam: SamLarge,
    segmenter: base.AnimeSegmenter,
    cfg: ModeCConfig,
) -> None:
    with Image.open(path) as src:
        source = src.convert("RGBA")
    image = work_image(source, cfg)
    people, excludes = scene
    alpha = base._foreground_alpha(image)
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
    owners = assign_regions(np.asarray(image), foreground, evidence, cfg)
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
        for i, e in enumerate(evidence, 1):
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
    layers = build_layers(source, owners, foreground, len(people), cfg)
    base._log_composite(source, layers, preserve_original=True)
    suffix = "_c_preserve" if cfg.preserve_original else "_c"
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
    parser.add_argument("--debug-dir", type=Path, help="輸出定位 JSON 與各階段遮罩")
    parser.add_argument("--hints-dir", type=Path, help="讀取定位 JSON，跳過 Qwen")
    parser.add_argument("--retry-overlap", action="store_true", help="以遮罩衝突負點重切重疊人物")
    parser.add_argument("--preserve-original", action="store_true", help="遮擋處留透明，停用 LaMa")
    args = parser.parse_args(argv)
    data = json.loads(args.profile.read_text(encoding="utf-8")) if args.profile else {}
    if args.debug_dir:
        data["debug_dir"] = args.debug_dir
    if args.retry_overlap:
        data["retry_overlap"] = True
    if args.preserve_original:
        data["preserve_original"] = True
    cfg = ModeCConfig(**data)
    paths = base.iter_inputs(args.input)
    if not paths:
        parser.error("找不到輸入圖片")
    if len({p.stem.casefold() for p in paths}) != len(paths):
        parser.error("輸入圖片有同名主檔名，請分開處理以免覆寫")
    required = [SAM_DIR / "model.safetensors", FACE_PATH]
    if not cfg.preserve_original:
        required.append(LAMA_PATH)
    for model in required:
        if not model.is_file():
            parser.error(f"找不到 {model}，請參考使用指令.txt")
    import torch

    if not torch.cuda.is_available():
        parser.error("Mode C 需要 CUDA 版 PyTorch")
    scenes = locate_batch(paths, cfg, args.hints_dir)
    if not args.hints_dir:
        print(f"Qwen 峰值 {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    torch.cuda.reset_peak_memory_stats()
    sam = SamLarge()
    segmenter = base.AnimeSegmenter()
    for path, scene in scenes.items():
        split_scene(path, scene, sam, segmenter, cfg)
    print(f"SAM 峰值 {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
