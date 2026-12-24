import unittest

import numpy as np
from PIL import Image

from split_layers_ab_v2_ownership import (
    CharacterMask,
    PipelineConfig,
    _assign_exclusive,
    _cutout,
    _inpaint_background,
    _preserve_layers,
    _recover_unassigned_foreground,
    _select_sam_mask,
)


def character(
    shape: tuple[int, int],
    box: tuple[int, int, int, int],
    seeds: list[tuple[float, float]] | None = None,
    value: float = 1.0,
) -> CharacterMask:
    x1, y1, x2, y2 = box
    prob = np.zeros(shape, dtype=np.float32)
    prob[y1:y2 + 1, x1:x2 + 1] = value
    return CharacterMask(score=1.0, prob=prob, box=box, seeds=seeds or [])


class ForegroundRecoveryTests(unittest.TestCase):
    def test_recovers_large_hole_and_attached_extension(self) -> None:
        char = character((48, 64), (8, 8, 33, 39))
        fg = np.zeros(char.prob.shape, dtype=np.uint8)
        fg[8:40, 8:34] = 255
        char.prob[15:30, 15:26] = 0
        fg[20:24, 34:50] = 255
        fg[34, 20] = 0
        char.prob[34, 20] = 0
        fg[8:13, 35:39] = 255

        recovered = _recover_unassigned_foreground([char], fg, PipelineConfig())

        self.assertGreaterEqual(recovered, 15 * 11)
        self.assertTrue(np.all(char.prob[15:30, 15:26] == 1))
        self.assertEqual(char.prob[22, 38], 1)
        self.assertEqual(char.prob[22, 49], 0)
        self.assertEqual(char.prob[34, 20], 0)
        self.assertEqual(char.prob[10, 36], 0)

    def test_shared_missing_strip_stays_unassigned_for_two_people(self) -> None:
        left = character((40, 52), (5, 5, 20, 35))
        right = character((40, 52), (25, 5, 45, 35))
        fg = np.zeros(left.prob.shape, dtype=np.uint8)
        fg[10:30, 21:25] = 255
        recovered = _recover_unassigned_foreground(
            [left, right], fg, PipelineConfig(),
        )
        self.assertEqual(recovered, 0)
        self.assertFalse(np.any(left.prob[10:30, 21:25] > 0))
        self.assertFalse(np.any(right.prob[10:30, 21:25] > 0))

    def test_disconnected_part_requires_a_semantic_seed(self) -> None:
        char = character((48, 64), (5, 5, 33, 39), [(44, 13)])
        fg = np.zeros(char.prob.shape, dtype=np.uint8)
        fg[12:15, 43:46] = 255
        fg[21:24, 43:46] = 255
        recovered = _recover_unassigned_foreground([char], fg, PipelineConfig())
        self.assertEqual(recovered, 9)
        self.assertTrue(np.all(char.prob[12:15, 43:46] == 1))
        self.assertFalse(np.any(char.prob[21:24, 43:46]))


class CompositeTests(unittest.TestCase):
    def test_inpainting_cannot_change_composited_rgb(self) -> None:
        rgb = np.random.default_rng(42).integers(
            0, 256, (16, 20, 3), dtype=np.uint8,
        )
        cfg = PipelineConfig()
        chars = [
            character(rgb.shape[:2], (1 + 4 * i, 4, 2 + 4 * i, 10))
            for i in range(5)
        ]
        for i, char in enumerate(chars):
            char.prob[3, 1 + 4 * i] = 0.5
        cuts = [_cutout(rgb, char.prob, cfg) for char in chars]
        alphas = [np.asarray(cut.getchannel("A")) for cut in cuts]
        background = _inpaint_background(rgb, alphas, cfg)
        visible = np.maximum.reduce(alphas) != 255
        np.testing.assert_array_equal(np.asarray(background)[visible, :3], rgb[visible])
        self.assertTrue(np.any(np.asarray(background)[~visible, :3] != rgb[~visible]))

        for cut in cuts:
            background.alpha_composite(cut)
        np.testing.assert_array_equal(np.asarray(background)[..., :3], rgb)

    def test_no_visible_background_when_entire_image_is_covered(self) -> None:
        rgb = np.zeros((8, 10, 3), dtype=np.uint8)
        opaque = np.full(rgb.shape[:2], 255, dtype=np.uint8)
        background = _inpaint_background(rgb, [opaque], PipelineConfig())
        self.assertEqual(background.getchannel("A").getextrema(), (0, 0))

    def test_preserve_mode_keeps_source_transparency(self) -> None:
        pixels = np.random.default_rng(7).integers(
            1, 256, (10, 12, 4), dtype=np.uint8,
        )
        source = Image.fromarray(pixels)
        char = character(pixels.shape[:2], (2, 1, 9, 8))
        background, cuts = _preserve_layers(source, [char])
        background.alpha_composite(cuts[0])
        np.testing.assert_array_equal(np.asarray(background), pixels)


class OwnershipTests(unittest.TestCase):
    def test_higher_confidence_keeps_pixel_and_own_score(self) -> None:
        shape = (16, 16)
        left = character(shape, (1, 1, 10, 14), seeds=[(3.0, 8.0)], value=0.95)
        right = character(shape, (6, 1, 14, 14), seeds=[(12.0, 8.0)], value=0.31)
        left.prob[8, 9] = 0.95
        right.prob[8, 9] = 0.31
        kept = _assign_exclusive([left, right], PipelineConfig())
        owners = [char for char in kept if char.prob[8, 9] > 0]
        self.assertEqual(len(owners), 1)
        self.assertAlmostEqual(float(owners[0].prob[8, 9]), 0.95, places=5)

    def test_passed_mask_beats_failed_larger_mask(self) -> None:
        clean = np.zeros((20, 20), dtype=np.float32)
        clean[:, :8] = 4.0
        merged = np.full((20, 20), 4.0, dtype=np.float32)
        box = (0.0, 0.0, 20.0, 20.0)
        chosen, _score, quality, _logit = _select_sam_mask(
            [merged, clean],
            np.array([0.9, 0.6], dtype=np.float32),
            (0, 0, 20, 20),
            20,
            20,
            [(5.0, 5.0), (6.0, 12.0)],
            [(14.0, 8.0)],
            box,
            PipelineConfig(),
        )
        self.assertTrue(quality.passed)
        self.assertFalse(bool(chosen[8, 14]))
        self.assertTrue(bool(chosen[5, 5]))

    def test_close_confidence_prefers_occluder(self) -> None:
        shape = (16, 16)
        left = character(shape, (1, 1, 10, 14), seeds=[(3.0, 8.0)], value=0.52)
        right = character(shape, (6, 1, 14, 14), seeds=[(9.0, 8.0)], value=0.50)
        left.character_id = "character_1"
        right.character_id = "character_2"
        left.occludes_ids = ("character_2",)
        left.prob[8, 9] = 0.52
        right.prob[8, 9] = 0.50
        kept = _assign_exclusive([left, right], PipelineConfig())
        owners = [char for char in kept if char.prob[8, 9] > 0]
        self.assertEqual(len(owners), 1)
        self.assertEqual(owners[0].character_id, "character_1")
        self.assertAlmostEqual(float(owners[0].prob[8, 9]), 0.52, places=5)

    def test_high_confidence_beats_occlusion(self) -> None:
        shape = (16, 16)
        left = character(shape, (1, 1, 10, 14), seeds=[(3.0, 8.0)], value=0.31)
        right = character(shape, (6, 1, 14, 14), seeds=[(12.0, 8.0)], value=0.95)
        left.character_id = "character_1"
        right.character_id = "character_2"
        left.occludes_ids = ("character_2",)
        left.prob[8, 9] = 0.31
        right.prob[8, 9] = 0.95
        kept = _assign_exclusive([left, right], PipelineConfig())
        owners = [char for char in kept if char.prob[8, 9] > 0]
        self.assertEqual(len(owners), 1)
        self.assertEqual(owners[0].character_id, "character_2")
        self.assertAlmostEqual(float(owners[0].prob[8, 9]), 0.95, places=5)


if __name__ == "__main__":
    unittest.main()
