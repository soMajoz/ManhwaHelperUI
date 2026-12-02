# -*- coding: utf-8 -*-
"""
PSD Folder Service — автономный режим загрузки папки PSD-файлов.

Поток:
  1. Сортировка PSD-файлов по имени (Windows-like natural sort, поддержка CJK)
  2. Извлечение базового слоя из каждого PSD (нижний видимый пиксельный слой)
  3. Ресайз до целевой ширины (если ширина > TARGET_WIDTH)
  4. Вертикальное склеивание в один комбинированный PNG
  5. Хранение смещений (y_start, y_end, scale) для обратного маппинга координат
"""

import os
import math
import tempfile

from dataclasses import dataclass, field
from typing import List, Optional, Callable

from PIL import Image
from .tile_manager import TileManager, DEFAULT_TILE_HEIGHT

# Манхва-главы могут быть >89M пикселей (10 страниц × 20000×720 ≈ 144M).
# Мы сами создаём это изображение, поэтому DecompressionBomb-проверка не нужна.
Image.MAX_IMAGE_PIXELS = None


TARGET_WIDTH = 720  # совпадает с логикой детектора (detector.py, TARGET_WIDTH = 720)


@dataclass
class PSDPageInfo:
    """Информация об одном PSD-файле после обработки."""
    psd_path: str
    y_start: int          # начало в объединённом изображении (пиксели)
    y_end: int            # конец в объединённом изображении (пиксели)
    original_width: int   # ширина оригинального PSD
    original_height: int  # высота оригинального PSD
    scale: float          # scale = TARGET_WIDTH / original_width (1.0 если resize не нужен)
    png_path: str         # путь к временному PNG для данной страницы


class PSDFolderService:
    """
    Сервис загрузки и обработки папки PSD-файлов главы.

    После вызова load_folder():
      - self.pages        — список PSDPageInfo
      - self.combined_png — путь к объединённому PNG
    """

    def __init__(self):
        self.pages: List[PSDPageInfo] = []
        self.combined_png: Optional[str] = None
        self._temp_dir: Optional[str] = None
        self.folder_path: Optional[str] = None
        self.tile_manifest_path: Optional[str] = None
        self.tile_manager: Optional[TileManager] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_folder(
        self,
        folder_path: str,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> str:
        """
        Загрузить папку с PSD-файлами и создать объединённый PNG.

        Args:
            folder_path:       Путь к папке с PSD-файлами.
            progress_callback: Вызывается с текстом прогресса (опционально).

        Returns:
            Путь к объединённому PNG-файлу.

        Raises:
            ValueError: Если в папке нет PSD-файлов.
            RuntimeError: Если psd_tools не установлен.
        """
        def _progress(msg: str):
            if progress_callback:
                progress_callback(msg)
            print(f"[PSDFolderService] {msg}")

        _progress("Scanning folder for PSD files...")
        self.folder_path = folder_path
        psd_paths = self._collect_psd_files(folder_path)
        if not psd_paths:
            raise ValueError(f"No PSD files found in: {folder_path}")

        _progress(f"Found {len(psd_paths)} PSD files, sorting...")
        psd_paths = self._natural_sort(psd_paths)
        source_fingerprint = self._build_source_fingerprint(folder_path, psd_paths)

        # Создаём временную папку для промежуточных PNG
        self._temp_dir = tempfile.mkdtemp(prefix="manhwa_psd_")
        self.pages = []

        page_images: List[Image.Image] = []

        for idx, psd_path in enumerate(psd_paths):
            fname = os.path.basename(psd_path)
            _progress(f"Processing {idx + 1}/{len(psd_paths)}: {fname}")

            try:
                img, orig_w, orig_h = self._extract_base_image(psd_path)
            except Exception as e:
                _progress(f"  WARNING: Failed to extract {fname}: {e}. Skipping.")
                continue

            # Ресайз отключен, чтобы UI и детекция работали в оригинальном масштабе
            scale = 1.0
            _progress(f"  Kept original size: {orig_w}x{orig_h}")

            # Сохраняем промежуточный PNG
            page_png = os.path.join(self._temp_dir, f"page_{idx:04d}.png")
            img.save(page_png, format="PNG", compress_level=1)

            y_start = sum(p.height for p in page_images)
            y_end = y_start + img.height

            self.pages.append(PSDPageInfo(
                psd_path=psd_path,
                y_start=y_start,
                y_end=y_end,
                original_width=orig_w,
                original_height=orig_h,
                scale=scale,
                png_path=page_png,
            ))
            page_images.append(img)

        if not page_images:
            raise RuntimeError("No pages could be extracted from PSD files.")

        _progress("Stitching pages into combined image...")
        combined = self._stitch_images(page_images)

        combined_path = os.path.join(self._temp_dir, "combined.png")
        combined.save(combined_path, format="PNG", compress_level=1)
        self.combined_png = combined_path

        _progress("Building lazy viewport tiles...")
        tile_workspace = os.path.join(folder_path, ".manhwahelper")
        self.tile_manager = TileManager.build_from_image(
            combined_path,
            tile_workspace,
            tile_height=DEFAULT_TILE_HEIGHT,
            source_fingerprint=source_fingerprint,
        )
        self.tile_manifest_path = str(self.tile_manager.manifest_path)

        _progress(
            f"Done. Combined size: {combined.width}x{combined.height} px, "
            f"{len(self.pages)} pages."
        )
        return combined_path

    def get_page_for_y(self, y: int) -> Optional[PSDPageInfo]:
        """Вернуть PSDPageInfo для глобальной координаты Y в объединённом изображении."""
        for page in self.pages:
            if page.y_start <= y < page.y_end:
                return page
        return None

    def global_to_local(self, x: int, y: int, page: PSDPageInfo):
        """
        Преобразовать координаты из объединённого изображения в локальные координаты PSD.

        Returns:
            (local_x, local_y) в пикселях оригинального PSD.
        """
        local_x = x / page.scale
        local_y = (y - page.y_start) / page.scale
        return int(local_x), int(local_y)

    def cleanup(self):
        """Удалить временные файлы."""
        import shutil
        if self._temp_dir and os.path.isdir(self._temp_dir):
            try:
                shutil.rmtree(self._temp_dir, ignore_errors=True)
            except Exception:
                pass
        self._temp_dir = None
        self.pages = []
        self.combined_png = None
        self.folder_path = None
        self.tile_manifest_path = None
        self.tile_manager = None

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _collect_psd_files(folder_path: str) -> List[str]:
        """Собрать все PSD-файлы в папке (не рекурсивно — один уровень)."""
        result = []
        try:
            for entry in os.scandir(folder_path):
                if entry.is_file() and entry.name.lower().endswith((".psd", ".psb")):
                    result.append(entry.path)
        except OSError as e:
            raise ValueError(f"Cannot read folder: {e}")
        return result

    @staticmethod
    def _build_source_fingerprint(folder_path: str, psd_paths: List[str]) -> dict:
        sources = []
        for path in psd_paths:
            stat = os.stat(path)
            sources.append(
                {
                    "name": os.path.basename(path),
                    "size": int(stat.st_size),
                    "mtime_ns": int(stat.st_mtime_ns),
                }
            )
        return {
            "folder": os.path.abspath(folder_path),
            "target_width": TARGET_WIDTH,
            "sources": sources,
        }

    @staticmethod
    def _natural_sort(paths: List[str]) -> List[str]:
        """
        Сортировка файлов как в Проводнике Windows:
        натуральный порядок с учётом чисел, поддержка CJK и Unicode.
        Использует natsort.os_sorted() если доступен, иначе fallback.
        """
        try:
            import natsort
            return list(natsort.os_sorted(paths))
        except ImportError:
            # Fallback: простая сортировка по имени файла
            import re

            def _key(p: str):
                name = os.path.basename(p)
                parts = re.split(r'(\d+)', name)
                return [int(t) if t.isdigit() else t.lower() for t in parts]

            return sorted(paths, key=_key)

    @staticmethod
    def _extract_base_image(psd_path: str):
        """
        Извлечь базовый скан из PSD-файла.

        Два сценария:
          1. Пиратский скан — нижний видимый пиксельный слой покрывает весь документ
             (≥ 90 % по ширине и высоте). Извлекаем только его, без оверлеев.
          2. Лицензионный скан — сложная структура, нижний слой не является полным
             сканом. Делаем полный composite всего документа.

        Returns:
            (PIL.Image, original_width, original_height)
        """
        try:
            from psd_tools import PSDImage
        except ImportError:
            raise RuntimeError(
                "psd_tools is not installed. Run: pip install psd-tools"
            )

        psd = PSDImage.open(psd_path)
        orig_w = psd.width
        orig_h = psd.height

        # Собрать все потомки, отфильтровать видимые пиксельные слои
        pixel_layers = [
            layer for layer in psd.descendants()
            if getattr(layer, "kind", None) == "pixel" and layer.is_visible()
        ]

        # Определяем сценарий: нижний слой покрывает весь документ → пиратский скан
        base_layer = None
        if pixel_layers:
            candidate = pixel_layers[-1]
            covers_doc = (
                getattr(candidate, "width", 0)  == orig_w and
                getattr(candidate, "height", 0) == orig_h
            )
            if covers_doc:
                base_layer = candidate
                print(
                    f"[PSDFolderService] Pirate scan detected: "
                    f"bottom layer {candidate.width}x{candidate.height} "
                    f"covers {orig_w}x{orig_h} doc"
                )
            else:
                print(
                    f"[PSDFolderService] Licensed scan detected: "
                    f"bottom layer {getattr(candidate, 'width', '?')}x"
                    f"{getattr(candidate, 'height', '?')} does not cover "
                    f"{orig_w}x{orig_h} doc → full composite"
                )

        if base_layer is not None:
            # Пиратский скан: извлекаем только нижний слой (без оверлеев клина/вотермарок)
            try:
                img = base_layer.composite()
                if img is None:
                    raise ValueError("composite() returned None")
                img = _to_rgb(img)
                if img.size != (orig_w, orig_h):
                    canvas = Image.new("RGB", (orig_w, orig_h), (255, 255, 255))
                    try:
                        left = base_layer.left
                        top = base_layer.top
                    except AttributeError:
                        left, top = 0, 0
                    canvas.paste(img, (left, top))
                    img = canvas
                return img, orig_w, orig_h
            except Exception as e:
                print(f"[PSDFolderService] Layer composite failed ({e}), falling back to full composite")

        # Лицензионный скан (или fallback): полный composite всего документа
        img = psd.composite()
        if img is None:
            raise RuntimeError(f"Could not composite PSD: {psd_path}")

        # [CRITICAL FIX] Offset compensation: psd.composite() returns a cropped image
        # matching psd.viewbox. We must paste it onto a full-sized canvas.
        img = _to_rgb(img)
        if img.size != (orig_w, orig_h):
            try:
                # viewbox: Box(x1, y1, x2, y2)
                vb = psd.viewbox
                # Guards against negative offsets and infinite values
                off_x = max(0, int(vb.x1)) if math.isfinite(vb.x1) else 0
                off_y = max(0, int(vb.y1)) if math.isfinite(vb.y1) else 0
                
                canvas = Image.new("RGB", (orig_w, orig_h), (255, 255, 255))
                canvas.paste(img, (off_x, off_y))
                img = canvas
                print(f"[PSDFolderService] Offset compensated in fallback: {img.size} at ({off_x}, {off_y})")
            except Exception as e:
                print(f"[PSDFolderService] Offset compensation failed: {e}")
                
        return img, orig_w, orig_h


    @staticmethod
    def _stitch_images(images: List[Image.Image]) -> Image.Image:
        """Склеить список изображений вертикально в один холст."""
        if not images:
            raise ValueError("No images to stitch")
        total_width = max(img.width for img in images)
        total_height = sum(img.height for img in images)
        combined = Image.new("RGB", (total_width, total_height), (255, 255, 255))
        y_offset = 0
        for img in images:
            combined.paste(img, (0, y_offset))
            y_offset += img.height
        return combined


# ------------------------------------------------------------------
# Module-level helper
# ------------------------------------------------------------------

def _to_rgb(img: Image.Image) -> Image.Image:
    """Конвертировать PIL Image в RGB (убрать альфа-канал, если есть)."""
    if img.mode == "RGB":
        return img
    if img.mode in ("RGBA", "LA", "PA"):
        background = Image.new("RGB", img.size, (255, 255, 255))
        if img.mode == "LA":
            img = img.convert("RGBA")
        background.paste(img, mask=img.split()[-1])
        return background
    return img.convert("RGB")
