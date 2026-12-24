import unittest

import numpy as np
from PIL import Image

import split_layers_ab_v2 as split


def _cfg(**overrides: object) -> split.PipelineConfig:
    data = split.PipelineConfig().model_dump()
    data.update(overrides)
    return split.PipelineConfig(**data)


class MaskQualityTests(unittest.TestCase):
    def test_rejects_foreign_point_and_exclude_leak(self) -> None:
        mask = np.zeros((40, 40), dtype=bool)
        mask[8:32, 8:32] = True
        cfg = _cfg()
        quality = split._evaluate_mask_quality(
            mask,
            positives=[(16.0, 16.0)],
            foreign=[(20.0, 20.0)],
            box=(8.0, 8.0, 32.0, 32.0),
            cfg=cfg,
            excludes=[(24.0, 8.0, 36.0, 20.0)],
        )
        self.assertFalse(quality.passed)
        self.assertIn("吃到別人的正點", quality.reasons)
        self.assertIn("吃進排除區", quality.reasons)

    def test_punch_exclude_unless_own_point_inside(self) -> None:
        mask = np.zeros((32, 32), dtype=bool)
        mask[4:28, 4:28] = True
        punched = split._punch_excludes_from_mask(
            mask,
            excludes=[(20.0, 4.0, 30.0, 16.0)],
            protect_points=[(10.0, 10.0)],
        )
        self.assertFalse(bool(punched[8, 24]))
        kept = split._punch_excludes_from_mask(
            mask,
            excludes=[(8.0, 8.0, 18.0, 18.0)],
            protect_points=[(12.0, 12.0)],
        )
        self.assertTrue(bool(kept[12, 12]))

    def test_supplement_follows_foreground_not_fixed_grid(self) -> None:
        character = split.QwenCharacter(box=(4.0, 4.0, 28.0, 44.0), positive=[(16.0, 10.0)])
        foreground = np.zeros((48, 32), dtype=np.uint8)
        foreground[8:42, 10:22] = 255
        extra = split._supplement_positive_points(
            character,
            others=[],
            cfg=_cfg(qwen_sample_points=2),
            shape=foreground.shape,
            solid_fg=foreground > 128,
        )
        self.assertGreaterEqual(len(extra), 2)
        for px, py in extra[1:]:
            self.assertTrue(foreground[int(py), int(px)] > 0)
            self.assertGreater(py, 14.0)

    def test_cli_can_disable_mask_retry(self) -> None:
        args = split.parse_args(["--mode", "b", "--no-mask-retry"])
        self.assertFalse(split._load_config(args).enable_mask_retry)


class ResidualPolicyTests(unittest.TestCase):
    def test_mode_b_residual_does_not_spawn_person(self) -> None:
        canvas = np.zeros((40, 40), dtype=np.float32)
        canvas[4:20, 4:20] = 1.0
        chars = [split.CharacterMask(score=0.9, prob=canvas.copy())]
        foreground = np.zeros((40, 40), dtype=np.uint8)
        foreground[4:20, 4:20] = 255
        foreground[19:38, 8:32] = 255
        image = Image.fromarray(np.zeros((40, 40, 3), dtype=np.uint8))
        metrics = split.ScaleMetrics.from_shape(40, 40, split.PipelineConfig())

        class _Refine:
            def refine(self, _image: Image.Image, coarse: Image.Image) -> np.ndarray:
                return np.asarray(coarse, dtype=np.float32) / 255.0

        kept = split._absorb_residual(
            chars,
            foreground,
            image,
            _Refine(),  # type: ignore[arg-type]
            split.PipelineConfig(),
            metrics,
            allow_new_instances=False,
        )
        self.assertEqual(len(kept), 1)
        self.assertGreater(float(kept[0].prob[30, 16]), 0.5)


if __name__ == "__main__":
    unittest.main()
