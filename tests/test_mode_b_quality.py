import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

import split_layers_ab_v2_ownership as split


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
            # 遮罩越出人物框、吃到框外的排除物；框內重疊不可直接挖除。
            box=(8.0, 8.0, 23.0, 32.0),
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

    def test_passed_rank_beats_failed_rank(self) -> None:
        passed = split.MaskQuality(2, 2, 0, 0.30, 1.0, 0.0, 0.10, 0.2)
        failed = split.MaskQuality(2, 2, 0, 0.80, 1.0, 0.0, 0.0, 0.4, reasons=("框內覆蓋不足",))
        self.assertTrue(passed.passed)
        self.assertFalse(failed.passed)
        self.assertGreater(passed.rank(), failed.rank())

    def test_no_unique_region_skips_geometric_supplement(self) -> None:
        target = split.QwenCharacter(box=(0.0, 0.0, 20.0, 20.0), positive=[(4.0, 4.0)])
        neighbor = split.QwenCharacter(box=(0.0, 0.0, 20.0, 20.0), positive=[(16.0, 16.0)])
        points = split._supplement_positive_points(
            target,
            [neighbor],
            _cfg(),
            shape=(20, 20),
        )
        self.assertEqual(points, [(4.0, 4.0)])

    def test_refine_can_remove_foreign_region_and_fill_uncertain_band(self) -> None:
        shape = (32, 32)
        left = split.CharacterMask(
            score=0.9,
            prob=np.zeros(shape, dtype=np.float32),
            box=(2.0, 2.0, 18.0, 28.0),
            seeds=[(8.0, 16.0)],
        )
        right = split.CharacterMask(
            score=0.9,
            prob=np.zeros(shape, dtype=np.float32),
            box=(16.0, 2.0, 30.0, 28.0),
            seeds=[(24.0, 16.0)],
        )
        left.prob[4:28, 4:20] = 0.95
        right.prob[4:28, 18:28] = 0.95
        image = Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8))
        metrics = split.ScaleMetrics.from_shape(32, 32, split.PipelineConfig())

        class _Refine:
            def refine(self, _image: Image.Image, coarse: Image.Image) -> np.ndarray:
                mask = np.asarray(coarse, dtype=np.float32) / 255.0
                out = mask.copy()
                out[4:28, 18:20] = 0.0
                out[15:17, 3] = 0.8
                return out

        refined = split._prepare_characters(
            image,
            np.zeros((32, 32, 3), dtype=np.uint8),
            [left, right],
            _Refine(),  # type: ignore[arg-type]
            split.PipelineConfig(),
            metrics,
            allow_overlap_split=False,
        )
        self.assertEqual(float(refined[0].prob[16, 19]), 0.0)
        self.assertGreater(float(refined[0].prob[16, 3]), 0.5)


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


class QwenSchemaTests(unittest.TestCase):
    def test_parses_visible_parts_and_occlusion(self) -> None:
        payload = {
            "characters": [
                {
                    "id": "character_1",
                    "bbox_2d": [50, 50, 450, 900],
                    "label": "left",
                    "visible_parts": [
                        {"part": "torso", "point": [220, 480]},
                        {"part": "head", "point": [200, 160]},
                    ],
                    "points": {"positive": [[210, 300]], "negative": [[700, 200]]},
                    "occlusion_relations": [
                        {"other_id": "character_2", "relation": "occludes"},
                    ],
                },
                {
                    "id": "character_2",
                    "bbox_2d": [500, 80, 920, 880],
                    "label": "right",
                    "visible_parts": [{"part": "head", "point": [700, 180]}],
                    "points": {"positive": [[710, 320]], "negative": []},
                },
            ],
            "exclude": [],
        }
        characters, _excludes = split._characters_from_qwen(payload, 100, 100, _cfg())
        self.assertEqual(len(characters), 2)
        self.assertEqual(characters[0].character_id, "character_1")
        self.assertEqual([part.name for part in characters[0].parts], ["head", "torso"])
        self.assertEqual(characters[0].positive[0], characters[0].parts[0].point)
        self.assertEqual(characters[0].occludes_ids, ("character_2",))

    def test_legacy_points_json_still_parses(self) -> None:
        payload = {
            "characters": [
                {
                    "bbox_2d": [100, 100, 800, 900],
                    "points": {"positive": [[400, 200]], "negative": [[700, 200]]},
                }
            ]
        }
        characters, _excludes = split._characters_from_qwen(payload, 100, 100, _cfg())
        self.assertEqual(len(characters), 1)
        self.assertEqual(characters[0].character_id, "character_1")
        self.assertEqual(len(characters[0].positive), 1)
        self.assertEqual(characters[0].parts, [])
        self.assertEqual(characters[0].occludes_ids, ())

    def test_visible_part_outside_box_is_dropped(self) -> None:
        payload = {
            "characters": [
                {
                    "bbox_2d": [100, 100, 400, 400],
                    "visible_parts": [
                        {"part": "head", "point": [200, 200]},
                        {"part": "hand", "point": [900, 900]},
                    ],
                }
            ]
        }
        characters, _excludes = split._characters_from_qwen(payload, 100, 100, _cfg())
        self.assertEqual([part.name for part in characters[0].parts], ["head"])
        self.assertEqual(len(characters[0].positive), 1)


class DebugOutputTests(unittest.TestCase):
    def test_debug_writers_emit_stages_when_enabled(self) -> None:
        image = Image.fromarray(np.zeros((24, 24, 3), dtype=np.uint8))
        left = split.CharacterMask(
            score=0.9,
            prob=np.zeros((24, 24), dtype=np.float32),
            box=(2.0, 2.0, 12.0, 20.0),
            seeds=[(6.0, 10.0)],
            retry_count=1,
        )
        right = split.CharacterMask(
            score=0.8,
            prob=np.zeros((24, 24), dtype=np.float32),
            box=(10.0, 2.0, 22.0, 20.0),
            seeds=[(16.0, 10.0)],
        )
        left.prob[4:20, 4:14] = 0.9
        right.prob[4:20, 10:20] = 0.8
        foreground = np.zeros((24, 24), dtype=np.uint8)
        foreground[4:20, 4:20] = 255
        qwen_chars = [
            split.QwenCharacter(box=left.box, positive=left.seeds, negative=[(16.0, 10.0)]),
            split.QwenCharacter(box=right.box, positive=right.seeds, negative=[(6.0, 10.0)]),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            split._write_qwen_points(root, image, qwen_chars, [(1.0, 1.0, 5.0, 5.0)])
            split._write_debug_masks(root, "02_sam_raw_masks", [left, right])
            split._write_conflict_map(root, [left, right])
            split._write_debug_masks(root, "04_retry_masks", [left, right])
            split._write_debug_masks(root, "05_refined_masks", [left, right])
            split._write_debug_masks(root, "06_final_masks", [left, right])
            split._write_debug_report(root, [left, right], foreground)
            self.assertTrue((root / "01_qwen_points.png").is_file())
            self.assertTrue((root / "03_conflict_map.png").is_file())
            self.assertTrue((root / "06_final_ownership.png").is_file())
            report = json.loads((root / "quality_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["people"], 2)
            self.assertEqual(report["retry_count"], 1)
            self.assertGreater(report["overlap_pixels"], 0)


if __name__ == "__main__":
    unittest.main()
