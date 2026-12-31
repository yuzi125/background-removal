import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import split_layers_c_v5 as mode


def evidence(mask: np.ndarray) -> mode.Evidence:
    empty = np.zeros_like(mask)
    return mode.Evidence(empty, mask, empty, mask.astype(np.float32))


class IdentityTests(unittest.TestCase):
    def test_rank(self):
        fg = np.array([[True, True, True, False]])
        clean = np.array([[True, True, False, False]])
        for bad in ([1, 0, 0, 0], [1, 1, 1, 0], [1, 1, 0, 1]):
            masks = [(np.array([bad], dtype=bool), .91), (clean, .90)]
            args = (masks, [(0, 0), (1, 0)], [], fg)
            self.assertIs(mode._pick(*args, mode.ModeCConfig(mask_min_fg_cover=.6), [(2, 0)]), masks[0][0])
            cfg = mode.ModeCConfig(identity_weight=.15, mask_min_fg_cover=.6)
            self.assertIs(mode._pick(*args, cfg, [(2, 0)]), clean)
            self.assertIs(mode._pick(*args, cfg), masks[0][0])


class FaceTests(unittest.TestCase):
    def test_one_to_one_matching_and_foreign_points(self) -> None:
        people = [
            mode.base.QwenCharacter(
                box=(0, 0, 100, 100),
                positive=[(x, 12), (80, 20)],
                parts=[mode.base.VisiblePart("head", (x, 12))],
            )
            for x in (35, 65)
        ]
        back = mode.base.QwenCharacter(box=(0, 0, 90, 90), positive=[(10, 30)])
        mode.align_faces([*people, back], [(70, 10, 90, 30), (10, 10, 30, 30)])
        self.assertEqual(people[0].positive, [(20, 20)])
        self.assertEqual(people[1].positive, [(80, 20)])
        self.assertEqual(people[1].face_box, (70, 10, 90, 30))
        self.assertEqual(back.positive, [(10, 30)])
        self.assertIsNone(back.face_box)


class RegionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rgb = np.zeros((40, 72, 3), dtype=np.uint8)
        self.fg = np.zeros(self.rgb.shape[:2], dtype=bool)
        self.cfg = mode.ModeCConfig()

    def test_no_unbounded_growth_or_jump_to_disconnected_part(self) -> None:
        self.fg[4:28, 4:64] = True
        self.fg[30:32, 8:11] = True
        body = self.fg.copy()
        body[30:] = False
        body[:, 28:] = False
        owners = mode.assign_regions(self.rgb, self.fg, [evidence(body)], self.cfg)
        self.assertEqual(owners[10, 30], 1)
        self.assertEqual(owners[10, 60], 0)
        self.assertEqual(owners[30, 9], 0)
        self.assertFalse(owners[~self.fg].any())

    def test_three_people_and_uncertain_tie(self) -> None:
        self.fg[4:32, 2:62] = True
        x = np.indices(self.fg.shape)[1]
        people = [evidence(self.fg & region) for region in (
            x <= 20, (x >= 20) & (x < 40), x >= 40,
        )]
        owners = mode.assign_regions(self.rgb, self.fg, people, self.cfg)
        self.assertEqual(list(owners[10, [8, 20, 26, 50]]), [1, 0, 2, 3])

    def test_head_consensus_beats_overlapping_person(self) -> None:
        self.fg[4:32, 2:62] = True
        first = evidence(self.fg)
        second = evidence(self.fg)
        second.head = self.fg.copy()
        owners = mode.assign_regions(self.rgb, self.fg, [first, second], self.cfg)
        self.assertTrue(np.all(owners[self.fg] == 2))

    def test_retry_only_withdraws_disputed_pixels_and_requires_valid_mask(self) -> None:
        self.fg[4:36, 2:68] = True
        first = evidence(self.fg.copy())
        second = evidence(self.fg.copy())
        second.person[:, :38] = False
        people = [
            mode.base.QwenCharacter(
                box=(0, 0, 70, 40), positive=[(10, 20)], face_box=(6, 16, 14, 24),
            ),
            mode.base.QwenCharacter(
                box=(38, 0, 70, 40), positive=[(60, 20)], face_box=(56, 16, 64, 24),
            ),
        ]
        sam = Mock()
        sam.predict.return_value = [(self.fg, 0.99)]
        mode._retry_overlap(people, [first, second], self.fg, sam, self.cfg)
        np.testing.assert_array_equal(first.person, self.fg)
        small = self.fg.copy()
        small[:, 20:] = False
        sam.predict.return_value = [(small, 0.85)]
        mode._retry_overlap(people, [first, second], self.fg, sam, self.cfg)
        np.testing.assert_array_equal(first.person, self.fg & ~second.person)
        self.assertTrue(first.person[20, 32])
        self.assertTrue(second.person[20, 60])
        self.assertEqual(sam.predict.call_count, 2)

    def test_weak_refinement_requires_unique_sam_support(self) -> None:
        self.fg[4:32, 2:62] = True
        person = evidence(self.fg)
        person.refined[:] = 0.4
        alone = mode.assign_regions(self.rgb, self.fg, [person], self.cfg)
        self.assertTrue(np.all(alone[self.fg] == 1))
        tied = mode.assign_regions(self.rgb, self.fg, [person, person], self.cfg)
        self.assertFalse(tied.any())

    def test_foreign_head_rejects_higher_scoring_mask(self) -> None:
        self.fg[4:32, 2:62] = True
        clean = self.fg.copy()
        clean[:, 28:] = False
        selected = mode._pick(
            [(self.fg, 0.98), (clean, 0.8)], [(8, 15)], [(52, 15)], self.fg, self.cfg,
        )
        np.testing.assert_array_equal(selected, clean)


class LayerTests(unittest.TestCase):
    def test_replay_normalized_hints_at_work_size_and_export_full_size(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "example.png"
            source = Image.new("RGBA", (1024, 512), (47, 82, 113, 255))
            source.save(path)
            hint = root / path.stem / "points.json"
            hint.parent.mkdir()
            hint.write_text(json.dumps({"characters": [{
                "bbox_2d": [0, 0, 1000, 1000],
                "visible_parts": [{"part": "head", "point": [250, 500]}],
            }]}), encoding="utf-8")
            cfg = mode.ModeCConfig(work_max_side=256, preserve_original=True)
            fg = np.zeros((128, 256), dtype=bool)
            fg[:, :128] = True
            with (
                patch.object(mode.base, "ROOT", root),
                patch.object(mode.base, "_QwenLocator") as locator,
                patch.object(mode, "detect_faces", return_value=[]),
                patch.object(mode.base, "_foreground_alpha", return_value=fg * np.uint8(255)),
                patch.object(mode, "SamLarge"), patch.object(mode.base, "AnimeSegmenter"),
                patch.object(mode, "collect_evidence", return_value=[evidence(fg)]),
                patch.object(mode.base, "_save_clip", return_value=[]),
                patch.object(mode.base, "_save_psd"),
            ):
                scene = mode.locate_batch([path], cfg, root)[path]
                locator.assert_not_called()
                self.assertEqual(scene[0][0].positive, [(64, 64)])
                draft = mode.segment_batch({path: scene}, cfg)[0]
                mode.export_masks(draft, cfg, root / "control")
                replay = mode.locate_batch([path], cfg, root / "control")[path]
                self.assertEqual(replay[0][0].positive, [(64, 64)])
                mode.export(draft, cfg)
            folder = root / "output" / "example_c_v5_preserve"
            with Image.open(folder / "人物1.png") as layer:
                self.assertEqual(layer.size, source.size)
                self.assertEqual(layer.getbbox(), (0, 0, 512, 512))

    def test_empty_person_does_not_overwrite_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.png"
            Image.new("RGB", (32, 32)).save(path)
            scene = ([mode.base.QwenCharacter(box=(0, 0, 32, 32))], [], [], {})
            with (
                patch.object(mode.base, "_foreground_alpha", return_value=np.full(
                    (32, 32), 255, dtype=np.uint8,
                )),
                patch.object(mode, "SamLarge"), patch.object(mode.base, "AnimeSegmenter"),
                patch.object(mode, "collect_evidence", return_value=[
                    evidence(np.zeros((32, 32), dtype=bool)),
                ]),
                patch.object(mode.base, "_save_psd") as save,
            ):
                with self.assertRaisesRegex(ValueError, "無可靠遮罩"):
                    cfg = mode.ModeCConfig()
                    mode.export(mode.segment_batch({path: scene}, cfg)[0], cfg)
                save.assert_not_called()

    def test_fill_only_under_opaque_pixels_including_pending(self) -> None:
        rgba = np.random.default_rng(1).integers(0, 256, (12, 24, 4), dtype=np.uint8)
        rgba[..., 3] = 255
        rgba[4, 6, 3] = 100
        rgba[3, 0, 3] = 0
        fg = np.indices(rgba.shape[:2])[1] >= 4
        owners = np.zeros(fg.shape, np.int32)
        owners[:, 4:16] = 1
        with patch.object(mode, "lama_fill", return_value=np.zeros_like(rgba[..., :3])):
            layers = mode.build_layers(Image.fromarray(rgba), owners, fg, 1, mode.ModeCConfig())
        self.assertEqual([name for name, _ in layers], ["背景", "待確認前景", "人物1"])
        background = np.asarray(layers[0][1])
        self.assertEqual(background[4, 6, 3], 0)
        self.assertFalse(background[5, 20, :3].any())
        np.testing.assert_array_equal(background[~fg], rgba[~fg])
        merged = layers[0][1].copy()
        for _, layer in layers[1:]:
            merged.alpha_composite(layer)
        np.testing.assert_array_equal(np.asarray(merged), rgba)

    def test_preserve_or_no_background_does_not_inpaint(self) -> None:
        source = Image.new("RGBA", (24, 16), "red")
        with patch.object(mode, "lama_fill") as fill:
            for preserve in (True, False):
                fg = np.ones((16, 24), dtype=bool)
                if preserve:
                    fg[0] = False
                cfg = mode.ModeCConfig(preserve_original=preserve)
                layers = mode.build_layers(source, fg.astype(np.int32), fg, 1, cfg)
                self.assertEqual(layers[0][1].getpixel((2, 2))[3], 0)
            fill.assert_not_called()
