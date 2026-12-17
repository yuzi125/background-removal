"""2D 人像去背。

預設使用 isnet-anime，適合平塗動漫人像。首次執行會下載模型到使用者目錄 .u2net。

依賴裝在專案的 uv 環境。用法（PowerShell）::

    uv sync
    uv run python remove_bg.py
    uv run python remove_bg.py data\\images.jpg -o output\\images.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, field_validator

ROOT = Path(__file__).resolve().parent
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEFAULT_MODEL = "isnet-anime"

_sessions: dict[str, object] = {}


class RemoveBgJob(BaseModel):
    """單張去背工作的參數。"""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    input_path: Path
    output_path: Path
    model: str = DEFAULT_MODEL
    preview: bool = True
    crop: bool = False
    matting: bool = False
    clean: bool = False
    alpha_low: int = Field(default=16, ge=0, le=255)
    alpha_high: int = Field(default=230, ge=0, le=255)

    @field_validator("input_path")
    @classmethod
    def input_must_be_image(cls, path: Path) -> Path:
        resolved = path.expanduser().resolve()
        if not resolved.is_file():
            raise ValueError(f"找不到圖片：{resolved}")
        if resolved.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"不支援的格式：{resolved.suffix}")
        return resolved

    @field_validator("output_path")
    @classmethod
    def normalize_output(cls, path: Path) -> Path:
        return path.expanduser().resolve()

    @field_validator("alpha_high")
    @classmethod
    def high_above_low(cls, high: int, info: object) -> int:
        low = info.data.get("alpha_low", 0)  # type: ignore[attr-defined]
        if high <= low:
            raise ValueError("alpha_high 必須大於 alpha_low")
        return high


def _load_rembg():
    try:
        from rembg import new_session, remove
    except ImportError as exc:
        raise SystemExit(
            "缺少 rembg。請在專案目錄執行：uv sync"
        ) from exc
    return new_session, remove


def get_session(model: str):
    new_session, _remove = _load_rembg()
    session = _sessions.get(model)
    if session is None:
        session = new_session(model)
        _sessions[model] = session
    return session


def defringe(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """用低 alpha 像素估計背景色，把半透明邊緣的背景色抽掉。"""
    rgb_f = rgb.astype(np.float32)
    background = alpha <= 8
    if int(background.sum()) < 32:
        return rgb
    bg = np.median(rgb_f[background], axis=0)
    partial = (alpha >= 8) & (alpha <= 250)
    if not np.any(partial):
        return rgb
    coverage = np.clip(alpha.astype(np.float32) / 255.0, 1.0 / 255.0, 1.0)
    foreground = (rgb_f - bg * (1.0 - coverage[..., None])) / coverage[..., None]
    out = rgb_f.copy()
    out[partial] = np.clip(foreground[partial], 0, 255)
    return out.astype(np.uint8)


def harden_alpha(alpha: np.ndarray, low: int, high: int) -> np.ndarray:
    """壓掉天空殘邊，保留中間灰階做抗鋸齒。"""
    out = alpha.copy()
    out[alpha <= low] = 0
    out[alpha >= high] = 255
    return out


def composite_checker(image: Image.Image, cell: int = 16) -> Image.Image:
    rgba = image.convert("RGBA")
    width, height = rgba.size
    yy, xx = np.indices((height, width))
    dark = ((xx // cell + yy // cell) % 2).astype(bool)
    board = np.empty((height, width, 3), dtype=np.uint8)
    board[:] = (236, 236, 236)
    board[dark] = (196, 196, 196)
    src = np.asarray(rgba).astype(np.float32)
    coverage = src[..., 3:4] / 255.0
    merged = src[..., :3] * coverage + board.astype(np.float32) * (1.0 - coverage)
    return Image.fromarray(merged.astype(np.uint8), mode="RGB")


def crop_to_subject(image: Image.Image) -> Image.Image:
    box = image.getchannel("A").point(lambda v: 255 if v > 8 else 0).getbbox()
    if box is None:
        return image
    return image.crop(box)


def remove_background(image: Image.Image, job: RemoveBgJob) -> Image.Image:
    _new_session, remove = _load_rembg()
    source = image.convert("RGB")
    cut = remove(
        source,
        session=get_session(job.model),
        alpha_matting=job.matting,
        post_process_mask=job.clean,
        bgcolor=None,
    )
    if not isinstance(cut, Image.Image):
        cut = Image.fromarray(np.asarray(cut))
    rgba = np.asarray(cut.convert("RGBA")).copy()
    rgba[..., :3] = defringe(rgba[..., :3], rgba[..., 3])
    rgba[..., 3] = harden_alpha(rgba[..., 3], job.alpha_low, job.alpha_high)
    result = Image.fromarray(rgba, mode="RGBA")
    if job.crop:
        result = crop_to_subject(result)
    return result


def save_preview(original: Image.Image, cutout: Image.Image, path: Path) -> None:
    left = original.convert("RGB")
    right = composite_checker(cutout)
    if left.size != right.size:
        right.save(path)
        return
    gap = 8
    canvas = Image.new("RGB", (left.width * 2 + gap, left.height), (24, 24, 24))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (left.width + gap, 0))
    canvas.save(path)


def default_output(src: Path) -> Path:
    return ROOT / "output" / f"{src.stem}.png"


def run_job(job: RemoveBgJob) -> tuple[Path, Path | None, float]:
    image = Image.open(job.input_path)
    result = remove_background(image, job)
    job.output_path.parent.mkdir(parents=True, exist_ok=True)
    result.save(job.output_path)
    alpha = np.asarray(result.getchannel("A"))
    coverage = float((alpha > 8).mean())
    preview_path = None
    if job.preview:
        preview_path = job.output_path.with_name(f"{job.output_path.stem}_preview.png")
        save_preview(image, result, preview_path)
    return job.output_path, preview_path, coverage


def iter_inputs(path: Path) -> list[Path]:
    resolved = path.expanduser().resolve()
    if not resolved.exists():
        raise SystemExit(f"找不到路徑：{resolved}")
    if resolved.is_dir():
        files = sorted(
            item
            for item in resolved.rglob("*")
            if item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES
        )
        if not files:
            raise SystemExit(f"資料夾裡沒有圖片：{resolved}")
        return files
    return [resolved]


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="2D 人像去背，輸出帶透明通道的 PNG。")
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=ROOT / "data",
        help="輸入圖片或資料夾，預設 data 內全部圖檔（含子資料夾）",
    )
    parser.add_argument("-o", "--output", type=Path, default=None, help="輸出 PNG 路徑")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="rembg 模型。2D 人像預設 isnet-anime，寫實人像可改 u2net_human_seg",
    )
    parser.add_argument("--crop", action="store_true", help="裁到主體外框")
    parser.add_argument("--matting", action="store_true", help="啟用 alpha matting（較慢）")
    parser.add_argument("--clean", action="store_true", help="形態學清理遮罩碎點")
    parser.add_argument("--no-preview", action="store_true", help="不輸出左右對照圖")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    sources = iter_inputs(args.input)
    multiple = len(sources) > 1
    if multiple and args.output is not None:
        raise SystemExit("批次模式不要指定 -o，結果會寫到 output\\")

    print(f"模型 {args.model}，共 {len(sources)} 張", flush=True)
    for src in sources:
        print(f"處理 {src.name}", flush=True)
        output = args.output if args.output is not None else default_output(src)
        try:
            job = RemoveBgJob(
                input_path=src,
                output_path=output,
                model=args.model,
                preview=not args.no_preview,
                crop=args.crop,
                matting=args.matting,
                clean=args.clean,
            )
        except ValueError as exc:
            print(exc, file=sys.stderr)
            return 1
        saved, preview, coverage = run_job(job)
        print(f"前景占比 {coverage:.1%}")
        print(f"輸出 {saved}")
        if preview is not None:
            print(f"對照 {preview}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
