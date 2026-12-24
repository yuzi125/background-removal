import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import clipparse
import numpy as np
from PIL import Image
from psd_tools import PSDImage

import split_layers_ab_v2_ownership as split


def _source() -> np.ndarray:
    y, x = np.indices((48, 64))
    return np.stack((x * 4, y * 5, (x + y) % 2 * 255, (x * 17) % 256), axis=-1).astype(
        np.uint8
    )


def _characters() -> list[split.CharacterMask]:
    probs = np.zeros((2, 48, 64), dtype=np.float32)
    probs[0, 5:32, 5:35] = 0.4
    probs[1, 15:43, 26:59] = 0.7
    return [split.CharacterMask(score=0.9, prob=prob) for prob in probs]


class PreserveOriginalTests(unittest.TestCase):
    def assert_visible_pixels_equal(
        self, actual: Image.Image, expected: np.ndarray
    ) -> None:
        array = np.asarray(actual.convert("RGBA"))
        np.testing.assert_array_equal(array[..., 3], expected[..., 3])
        visible = expected[..., 3] > 0
        np.testing.assert_array_equal(array[visible], expected[visible])

    def test_partition_copies_alpha_and_resolves_overlap(self) -> None:
        source = _source()
        background, (lower, upper) = split._preserve_layers(
            Image.fromarray(source), _characters()
        )
        self.assertEqual(lower.getpixel((8, 8)), tuple(source[8, 8]))
        self.assertEqual(lower.getpixel((30, 25))[3], 0)
        self.assertEqual(upper.getpixel((30, 25)), tuple(source[25, 30]))
        self.assertEqual(background.getpixel((4, 8)), tuple(source[8, 4]))
        self.assertEqual(background.getpixel((5, 8))[3], 0)
        self.assert_composite([background, lower, upper], source)

    def assert_composite(
        self, layers: list[Image.Image], source: np.ndarray
    ) -> None:
        alpha = np.stack([np.asarray(layer.getchannel("A")) for layer in layers])
        self.assertLessEqual(int(np.max(np.count_nonzero(alpha, axis=0))), 1)
        composite = Image.new("RGBA", layers[0].size)
        for layer in layers:
            composite.alpha_composite(layer)
        self.assert_visible_pixels_equal(composite, source)

    def test_flag_is_opt_in_and_profile_can_enable_it(self) -> None:
        self.assertFalse(split._load_config(split.parse_args([])).preserve_original)
        args = split.parse_args(["--preserve-original"])
        self.assertTrue(split._load_config(args).preserve_original)
        with tempfile.TemporaryDirectory() as temporary:
            profile = Path(temporary) / "profile.json"
            profile.write_text('{"preserve_original": true}', encoding="utf-8")
            args = split.parse_args(["--profile", str(profile)])
            self.assertTrue(split._load_config(args).preserve_original)

    def test_exports_in_both_modes_without_loading_models(self) -> None:
        for mode, suffix in (("a", "_preserve"), ("b", "_b_ownership_preserve")):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                source_path = root / "data" / "nested" / "synthetic.png"
                source_path.parent.mkdir(parents=True)
                source = _source()
                if mode == "a":
                    source[..., 3] = 255
                    Image.fromarray(source[..., :3]).save(source_path)
                else:
                    Image.fromarray(source).save(source_path)

                chars = _characters()
                if mode == "b":
                    # 模擬兩個通過 SAM 0.5 門檻的候選；重疊區有明確勝者。
                    chars[0].prob[chars[0].prob > 0] = 0.6
                foreground = (np.maximum.reduce([char.prob for char in chars]) > 0)
                log = io.StringIO()
                with (
                    contextlib.redirect_stdout(log),
                    patch.object(split, "ROOT", root),
                    patch.object(split, "AnimeSegmenter") as segmenter,
                    patch.object(split, "_Sam2"),
                    patch.object(split, "_QwenLocator"),
                    patch.object(split, "_require_qwen_weights"),
                    patch.object(split, "_detect_with_qwen", return_value=(chars, [])),
                    patch.object(
                        split, "_foreground_alpha",
                        return_value=foreground.astype(np.uint8) * 255,
                    ),
                    patch.object(split, "_prepare_characters", return_value=chars),
                    patch.object(split, "_cutout") as cutout,
                    patch.object(split, "_inpaint_background") as inpaint,
                ):
                    segmenter.return_value.detect.return_value = chars
                    result = split.main(["--mode", mode, "--preserve-original"])
                    cutout.assert_not_called()
                    inpaint.assert_not_called()

                self.assertEqual(result, 0)
                self.assertIn("差異 0 / 3072 像素", log.getvalue())
                output = root / "output" / f"synthetic{suffix}"
                png_layers = []
                for name in ("背景", "人物1", "人物2"):
                    with Image.open(output / f"{name}.png") as layer:
                        png_layers.append(layer.copy())
                self.assert_composite(png_layers, source)

                psd = PSDImage.open(output.with_suffix(".psd"))
                self.assertEqual(psd[0].name, "背景")
                self.assertCountEqual(
                    [layer.name for layer in psd], ["背景", "人物1", "人物2"]
                )
                self.assert_composite([layer.topil() for layer in psd], source)
                preview = psd.topil()
                self.assertIsNotNone(preview)
                preview_alpha = np.asarray(preview.convert("RGBA"))[..., 3]
                np.testing.assert_array_equal(preview_alpha, source[..., 3])
                self.assert_clip_layers(
                    output.with_suffix(".clip"), [layer.name for layer in psd], source
                )

    def assert_clip_layers(
        self, path: Path, expected: list[str], source: np.ndarray
    ) -> None:
        self.assertEqual(clipparse.validate(str(path)), [])
        clip = clipparse.ClipFile()
        try:
            clip.load(str(path))
            names = [layer.name for layer in clip.layers if not layer.is_group]
            merged = Image.frombytes(
                "RGBA", (clip.width, clip.height), clip.merged_image(), "raw", "BGRA"
            )
        finally:
            del clip  # The reader holds the file open on Windows.
        self.assertEqual(names, expected)
        self.assert_visible_pixels_equal(merged, source)


if __name__ == "__main__":
    unittest.main()
