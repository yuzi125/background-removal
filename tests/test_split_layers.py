import unittest

import numpy as np
from PIL import Image

from split_layers_ab_v2 import (
    CharacterMask,
    PipelineConfig,
    QwenCharacter,
    _cutout,
    _identity_support_points,
    _inpaint_background,
    _preserve_layers,
    _recover_unassigned_foreground,
    _select_sam_mask,
)


def character(
    shape: tuple[int, int],
    box: tuple[int, int, int, int],
    seeds: list[tuple[float, float]] | None = None,
) -> CharacterMask:
    x1, y1, x2, y2 = box
    prob = np.zeros(shape, dtype=np.float32)
    prob[y1:y2 + 1, x1:x2 + 1] = 1.0
    return CharacterMask(score=1.0, prob=prob, box=box, seeds=seeds or [])


class ForegroundRecoveryTests(unittest.TestCase):
    def test_recovers_large_hole_and_attached_extension(self) -> None:
        char = character((48, 64), (8, 8, 33, 39))
        fg = np.zeros(char.prob.shape, dtype=np.uint8)
        fg[8:40, 8:34] = 255
        char.prob[15:30, 15:26] = 0
        fg[20:24, 34:50] = 255
        # A true background opening and isolated foreground false positive.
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

    def test_shared_missing_strip_is_assigned_by_nearest_body(self) -> None:
        left = character((40, 52), (5, 5, 20, 35))
        right = character((40, 52), (25, 5, 45, 35))
        fg = np.zeros(left.prob.shape, dtype=np.uint8)
        fg[10:30, 21:25] = 255
        recovered = _recover_unassigned_foreground(
            [left, right], fg, PipelineConfig(),
        )
        self.assertEqual(recovered, 80)
        self.assertTrue(np.all(left.prob[10:30, 21:23] == 1))
        self.assertTrue(np.all(right.prob[10:30, 23:25] == 1))
        self.assertFalse(np.any((left.prob > 0) & (right.prob > 0)))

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


class CrowdedPromptTests(unittest.TestCase):
    def test_discards_body_points_near_other_identity_in_overlap(self) -> None:
        target = QwenCharacter(
            (0, 0, 30, 30), positive=[(5, 5), (20, 15), (10, 25)],
        )
        neighbor = QwenCharacter((15, 0, 35, 30), positive=[(21, 12)])
        self.assertEqual(
            _identity_support_points(target, [neighbor]), [(5, 5), (10, 25)],
        )
        self.assertEqual(_identity_support_points(target, []), target.positive)

    def test_clean_mask_beats_merged_mask_with_more_body_points(self) -> None:
        clean = np.zeros((20, 20), dtype=bool)
        clean[:, :8] = True
        merged = np.ones_like(clean)
        box = (0, 0, 20, 20)
        candidates = [merged, clean]
        scores = np.array([0.9, 0.6])
        own, foreign = [(5, 5), (15, 12)], [(14, 8)]

        chosen, _ = _select_sam_mask(
            candidates, scores, box, 20, 20, own, foreign, box,
            foreign_identities=foreign, min_box_cover=0.25,
        )
        np.testing.assert_array_equal(chosen, clean)

        chosen, _ = _select_sam_mask(
            candidates, scores, box, 20, 20, own, [], box,
        )
        np.testing.assert_array_equal(chosen, merged)


if __name__ == "__main__":
    unittest.main()
