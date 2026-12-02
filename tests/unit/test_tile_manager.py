from pathlib import Path

import numpy as np
from PIL import Image

from application.services.tile_manager import TileManager
from utils.dataset_utils import DatasetSaver
from utils.types_struct import BubbleData


def _gradient_image(path: Path, width: int = 12, height: int = 30) -> None:
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        for x in range(width):
            arr[y, x] = (x, y, (x + y) % 255)
    Image.fromarray(arr, "RGB").save(path)


def test_builds_vertical_lod_tiles_and_manifest(tmp_path):
    source = tmp_path / "source.png"
    _gradient_image(source)

    manager = TileManager.build_from_image(source, tmp_path / ".manhwahelper", tile_height=10)

    assert manager.width == 12
    assert manager.height == 30
    assert manager.tile_height == 10
    assert (tmp_path / ".manhwahelper" / "cache" / "tiles" / "manifest.json").exists()
    assert len(manager.manifest["lods"]) == 4
    assert len(manager.manifest["lods"]["0"]["tiles"]) == 3


def test_reuses_cache_for_stable_source_fingerprint(tmp_path):
    source_a = tmp_path / "source_a.png"
    source_b = tmp_path / "source_b.png"
    _gradient_image(source_a)
    _gradient_image(source_b)
    workspace = tmp_path / ".manhwahelper"
    fingerprint = {"sources": [{"name": "001.psd", "size": 123, "mtime_ns": 456}]}

    first = TileManager.build_from_image(
        source_a,
        workspace,
        tile_height=10,
        source_fingerprint=fingerprint,
    )
    tile_path = Path(first.manifest["lods"]["0"]["tiles"][0]["path"])
    first_mtime = tile_path.stat().st_mtime_ns
    second = TileManager.build_from_image(
        source_b,
        workspace,
        tile_height=10,
        source_fingerprint=fingerprint,
    )

    assert second.manifest_path == first.manifest_path
    assert tile_path.stat().st_mtime_ns == first_mtime


def test_rebuilds_cache_when_tile_dimensions_do_not_match_manifest(tmp_path):
    source = tmp_path / "source.png"
    _gradient_image(source, width=12, height=30)
    workspace = tmp_path / ".manhwahelper"
    first = TileManager.build_from_image(source, workspace, tile_height=10)
    tile_path = Path(first.manifest["lods"]["0"]["tiles"][0]["path"])
    Image.new("RGB", (1, 1), (0, 0, 0)).save(tile_path)

    rebuilt = TileManager.build_from_image(source, workspace, tile_height=10)

    with Image.open(tile_path) as tile:
        assert tile.size == (
            rebuilt.manifest["lods"]["0"]["tiles"][0]["width"],
            rebuilt.manifest["lods"]["0"]["tiles"][0]["height"],
        )
        assert tile.size != (1, 1)


def test_tiles_for_view_covers_visible_area_with_lod_choice(tmp_path):
    source = tmp_path / "source.png"
    _gradient_image(source, height=80)
    manager = TileManager.build_from_image(source, tmp_path / ".manhwahelper", tile_height=10)

    near_tiles = manager.tiles_for_view((0, 15, 12, 20), view_scale=1.0, preload_ratio=0.0)
    far_tiles = manager.tiles_for_view((0, 0, 12, 80), view_scale=0.1, preload_ratio=0.0)

    assert [tile.index for tile in near_tiles] == [1, 2, 3]
    assert all(tile.lod == 0 for tile in near_tiles)
    assert far_tiles
    assert all(tile.lod == 3 for tile in far_tiles)
    assert far_tiles[0].global_y_start == 0
    assert far_tiles[-1].global_y_end >= 80


def test_read_crop_stitches_across_tile_boundaries(tmp_path):
    source = tmp_path / "source.png"
    _gradient_image(source, width=8, height=30)
    manager = TileManager.build_from_image(source, tmp_path / ".manhwahelper", tile_height=10)

    crop = manager.read_crop((2, 8, 4, 8))

    assert crop.shape == (8, 4, 3)
    assert crop[0, 0].tolist() == [2, 8, 10]
    assert crop[-1, -1].tolist() == [5, 15, 20]


def test_dataset_saver_uses_tile_manager_without_full_image_load(tmp_path):
    source = tmp_path / "source.png"
    _gradient_image(source, width=20, height=30)
    manager = TileManager.build_from_image(source, tmp_path / ".manhwahelper", tile_height=10)
    saver = DatasetSaver(base_path=str(tmp_path / "dataset_updates"))
    bubble = BubbleData(id=1, class_id=0, class_name="speech", x=5, y=12, w=4, h=4)

    assert saver.save_detection_from_tile_manager(manager, bubble, "source", reason="deleted") is True

    saved = list((tmp_path / "dataset_updates").glob("*_train/*.txt"))
    assert len(saved) == 1
    assert saved[0].read_text(encoding="utf-8").startswith("0 ")
