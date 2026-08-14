from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from training.text_effect_segmentation import combine_datasets


def _write_source(root: Path, rows: list[dict], values: list[int]) -> None:
    (root / "images").mkdir(parents=True)
    (root / "masks").mkdir()
    for row, value in zip(rows, values):
        sample_id = row["id"]
        cv2.imwrite(str(root / "images" / f"{sample_id}.png"), np.full((8, 8, 3), value, np.uint8))
        cv2.imwrite(str(root / "masks" / f"{sample_id}.png"), np.ones((8, 8), np.uint8))
    (root / "manifest.json").write_text(json.dumps(rows), encoding="utf-8")


def test_combiner_excludes_holdout_pages_and_duplicate_image_renders(tmp_path: Path) -> None:
    first, second, output = tmp_path / "first", tmp_path / "second", tmp_path / "output"
    _write_source(first, [{"id": "a", "psd": "train.psd", "layer_id": 1}], [40])
    _write_source(second, [
        {"id": "duplicate", "psd": "other.psd", "layer_id": 2},
        {"id": "leak", "psd": "holdout.psd", "layer_id": 3},
    ], [40, 90])

    summary = combine_datasets.combine_sources(
        [first, second], output,
        excluded_pages={"holdout.psd"},
        deduplicate_images=True,
    )

    rows = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert summary == {"samples": 1, "duplicates_skipped": 1, "excluded_skipped": 1}
    assert rows == [{"id": "psd_000000", "psd": "train.psd", "layer_id": 1}]
    assert (output / "images" / "psd_000000.png").exists()
    assert (output / "masks" / "psd_000000.png").exists()


def test_combiner_keeps_canonical_holdout_only_from_first_source(tmp_path: Path) -> None:
    first, second, output = tmp_path / "first", tmp_path / "second", tmp_path / "output"
    _write_source(first, [
        {"id": "train", "psd": "train.psd", "layer_id": 1},
        {"id": "canonical", "psd": "holdout.psd", "layer_id": 2},
    ], [40, 60])
    _write_source(second, [
        {"id": "leaking-variant", "psd": "holdout.psd", "layer_id": 2},
    ], [90])

    summary = combine_datasets.combine_sources(
        [first, second], output,
        excluded_pages={"holdout.psd"},
        keep_excluded_pages_in_first_source=True,
        deduplicate_images=True,
    )

    rows = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert summary == {"samples": 2, "duplicates_skipped": 0, "excluded_skipped": 1}
    assert [row["psd"] for row in rows] == ["train.psd", "holdout.psd"]


def test_combiner_keeps_identical_images_with_different_supervision_masks(tmp_path: Path) -> None:
    first, second, output = tmp_path / "first", tmp_path / "second", tmp_path / "output"
    _write_source(first, [{"id": "a", "psd": "one.psd"}], [40])
    _write_source(second, [{"id": "b", "psd": "two.psd"}], [40])
    second_mask = np.zeros((8, 8), np.uint8)
    second_mask[:, 4:] = 255
    cv2.imwrite(str(second / "masks" / "b.png"), second_mask)

    summary = combine_datasets.combine_sources(
        [first, second], output,
        deduplicate_images=True,
    )

    assert summary["samples"] == 2
    assert summary["duplicates_skipped"] == 0


def test_combiner_preserves_all_primary_samples_but_deduplicates_added_sources(tmp_path: Path) -> None:
    first, second, output = tmp_path / "first", tmp_path / "second", tmp_path / "output"
    _write_source(first, [
        {"id": "primary-a", "psd": "one.psd"},
        {"id": "primary-b", "psd": "two.psd"},
    ], [40, 40])
    _write_source(second, [{"id": "added-duplicate", "psd": "three.psd"}], [40])

    summary = combine_datasets.combine_sources(
        [first, second], output,
        deduplicate_images=True,
        preserve_first_source=True,
    )

    assert summary == {"samples": 2, "duplicates_skipped": 1, "excluded_skipped": 0}
    rows = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert [row["psd"] for row in rows] == ["one.psd", "two.psd"]
