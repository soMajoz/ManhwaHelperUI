# -*- coding: utf-8 -*-
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from PIL import Image


DEFAULT_TILE_HEIGHT = 4096
LOD_SCALES = (1.0, 0.5, 0.25, 0.125)
TILE_CACHE_VERSION = 2


@dataclass(frozen=True)
class TileInfo:
    lod: int
    index: int
    path: str
    global_y_start: int
    global_y_end: int
    width: int
    height: int
    scale: float


class TileManager:
    """Builds and reads vertical full-width tiles for very tall chapter images."""

    def __init__(self, manifest_path: Path):
        self.manifest_path = Path(manifest_path)
        self.root_dir = self.manifest_path.parent
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.width = int(self.manifest["width"])
        self.height = int(self.manifest["height"])
        self.tile_height = int(self.manifest["tile_height"])

    @classmethod
    def build_from_image(
        cls,
        image_path: str | Path,
        workspace_dir: str | Path,
        tile_height: int = DEFAULT_TILE_HEIGHT,
        source_fingerprint: Optional[Dict] = None,
    ) -> "TileManager":
        image_path = Path(image_path)
        workspace_dir = Path(workspace_dir)
        tiles_root = workspace_dir / "cache" / "tiles"
        tiles_root.mkdir(parents=True, exist_ok=True)
        manifest_path = tiles_root / "manifest.json"
        source_stat = image_path.stat()

        if cls._manifest_matches_source(
            manifest_path,
            image_path,
            source_stat,
            tile_height,
            source_fingerprint=source_fingerprint,
        ):
            return cls(manifest_path)

        with Image.open(image_path) as source:
            width, height = source.size
            manifest = {
                "version": 1,
                "tile_cache_version": TILE_CACHE_VERSION,
                "source_image": str(image_path),
                "source_fingerprint": source_fingerprint,
                "source_size": int(source_stat.st_size),
                "source_mtime_ns": int(source_stat.st_mtime_ns),
                "width": width,
                "height": height,
                "tile_height": int(tile_height),
                "lods": {},
            }

            for lod, scale in enumerate(LOD_SCALES):
                lod_dir = tiles_root / f"lod{lod}"
                lod_dir.mkdir(parents=True, exist_ok=True)
                tiles = []
                for index, y_start in enumerate(range(0, height, tile_height)):
                    y_end = min(height, y_start + tile_height)
                    tile = source.crop((0, y_start, width, y_end)).convert("RGB")
                    if scale != 1.0:
                        scaled_size = (
                            max(1, int(math.ceil(width * scale))),
                            max(1, int(math.ceil((y_end - y_start) * scale))),
                        )
                        tile = tile.resize(scaled_size, Image.Resampling.BOX)

                    tile_path = lod_dir / f"tile_{index:06d}.png"
                    tmp_tile_path = tile_path.with_suffix(tile_path.suffix + ".tmp")
                    tile.save(tmp_tile_path, format="PNG", compress_level=1)
                    tmp_tile_path.replace(tile_path)
                    tiles.append(
                        {
                            "index": index,
                            "path": str(tile_path),
                            "global_y_start": y_start,
                            "global_y_end": y_end,
                            "width": tile.width,
                            "height": tile.height,
                            "scale": scale,
                        }
                    )
                manifest["lods"][str(lod)] = {"scale": scale, "tiles": tiles}

        cls._atomic_write_json(manifest_path, manifest)
        return cls(manifest_path)

    @classmethod
    def load(cls, manifest_path: str | Path) -> "TileManager":
        return cls(Path(manifest_path))

    def choose_lod(self, view_scale: float) -> int:
        if view_scale >= 0.5:
            return 0
        if view_scale >= 0.25:
            return 1
        if view_scale >= 0.125:
            return 2
        return 3

    def tiles_for_view(
        self,
        view_rect: Tuple[float, float, float, float],
        view_scale: float,
        preload_ratio: float = 1.0,
    ) -> List[TileInfo]:
        _, y, _, h = view_rect
        margin = max(0.0, float(h) * float(preload_ratio))
        y_start = max(0.0, float(y) - margin)
        y_end = min(float(self.height), float(y) + float(h) + margin)
        lod = self.choose_lod(view_scale)
        return [
            tile
            for tile in self._iter_lod_tiles(lod)
            if tile.global_y_end > y_start and tile.global_y_start < y_end
        ]

    def read_crop(self, rect: Tuple[float, float, float, float]) -> np.ndarray:
        x, y, w, h = [int(round(v)) for v in rect]
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(self.width, x + max(0, w))
        y2 = min(self.height, y + max(0, h))
        if x2 <= x1 or y2 <= y1:
            return np.zeros((0, 0, 3), dtype=np.uint8)

        out = Image.new("RGB", (x2 - x1, y2 - y1), (255, 255, 255))
        for tile in self._iter_lod_tiles(0):
            if tile.global_y_end <= y1 or tile.global_y_start >= y2:
                continue
            src_y1 = max(y1, tile.global_y_start)
            src_y2 = min(y2, tile.global_y_end)
            with Image.open(tile.path) as tile_img:
                part = tile_img.crop((x1, src_y1 - tile.global_y_start, x2, src_y2 - tile.global_y_start))
            out.paste(part, (0, src_y1 - y1))
        return np.asarray(out, dtype=np.uint8)

    def _iter_lod_tiles(self, lod: int) -> Iterable[TileInfo]:
        lod_data: Dict = self.manifest["lods"][str(lod)]
        scale = float(lod_data["scale"])
        for item in lod_data["tiles"]:
            yield TileInfo(
                lod=lod,
                index=int(item["index"]),
                path=str(item["path"]),
                global_y_start=int(item["global_y_start"]),
                global_y_end=int(item["global_y_end"]),
                width=int(item["width"]),
                height=int(item["height"]),
                scale=scale,
            )

    @staticmethod
    def _manifest_matches_source(
        path: Path,
        image_path: Path,
        source_stat,
        tile_height: int,
        source_fingerprint: Optional[Dict] = None,
    ) -> bool:
        if not path.exists():
            return False
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
            lods = manifest.get("lods", {})
            if (
                int(manifest.get("version", 0)) != 1
                or int(manifest.get("tile_cache_version", 0)) != TILE_CACHE_VERSION
                or int(manifest.get("tile_height", 0)) != int(tile_height)
                or not all(str(lod) in lods for lod in range(len(LOD_SCALES)))
            ):
                return False
            if source_fingerprint is not None:
                if manifest.get("source_fingerprint") != source_fingerprint:
                    return False
            elif (
                Path(str(manifest.get("source_image", ""))) != image_path
                or int(manifest.get("source_size", -1)) != int(source_stat.st_size)
                or int(manifest.get("source_mtime_ns", -1)) != int(source_stat.st_mtime_ns)
            ):
                return False
            return TileManager._tile_files_match_manifest(lods)
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return False

    @staticmethod
    def _tile_files_match_manifest(lods: Dict) -> bool:
        for lod_data in lods.values():
            for tile in lod_data.get("tiles", []):
                path = Path(str(tile.get("path", "")))
                if not path.exists():
                    return False
                try:
                    with Image.open(path) as img:
                        if img.size != (int(tile.get("width", 0)), int(tile.get("height", 0))):
                            return False
                except (OSError, ValueError, TypeError):
                    return False
        return True

    @staticmethod
    def _atomic_write_json(path: Path, payload: Dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)
