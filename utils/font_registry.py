# -*- coding: utf-8 -*-
"""
FontRegistry — кеш шрифтов с поиском по PostScript-именам.

Сканирует шрифты один раз при старте приложения и кеширует:
- PostScript name
- Family name  
- Путь к файлу

При поиске шрифта — ищет в кеше, если не найден — пересканирует.
"""

import os
import sys
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import threading


@dataclass
class FontInfo:
    """Информация о шрифте."""
    path: str
    postscript_name: str = ""
    family_name: str = ""
    style_name: str = ""


class FontRegistry:
    """
    Реестр шрифтов с ленивой загрузкой и кешированием.
    
    Usage:
        registry = FontRegistry.instance()
        registry.scan()  # вызвать при старте приложения
        
        path = registry.find("ZudJuice")  # найдёт по PostScript name
    """
    
    _instance: Optional["FontRegistry"] = None
    _lock = threading.Lock()
    
    def __init__(self):
        # PostScript name (lower) -> FontInfo
        self._by_postscript: Dict[str, FontInfo] = {}
        # Family name (lower) -> FontInfo  
        self._by_family: Dict[str, FontInfo] = {}
        # Filename stem (lower) -> FontInfo
        self._by_filename: Dict[str, FontInfo] = {}
        # Все шрифты
        self._all_fonts: List[FontInfo] = []
        self._scanned = False
    
    @classmethod
    def instance(cls) -> "FontRegistry":
        """Получить singleton-экземпляр."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance
    
    def scan(self, force: bool = False) -> int:
        """
        Сканировать директории шрифтов и заполнить кеш.
        
        Args:
            force: Если True, пересканировать даже если уже сканировали
            
        Returns:
            Количество найденных шрифтов
        """
        if self._scanned and not force:
            return len(self._all_fonts)
        
        self._by_postscript.clear()
        self._by_family.clear()
        self._by_filename.clear()
        self._all_fonts.clear()
        
        search_dirs = self._get_search_dirs()
        
        for d in search_dirs:
            if not os.path.isdir(d):
                continue
            try:
                for entry in os.listdir(d):
                    lower = entry.lower()
                    if not (lower.endswith(".ttf") or lower.endswith(".otf")):
                        continue
                    
                    font_path = os.path.join(d, entry)
                    font_info = self._read_font_info(font_path)
                    if font_info:
                        self._all_fonts.append(font_info)
                        
                        # Индексируем по разным ключам
                        if font_info.postscript_name:
                            self._by_postscript[font_info.postscript_name.lower()] = font_info
                        if font_info.family_name:
                            self._by_family[font_info.family_name.lower()] = font_info
                        
                        stem = os.path.splitext(entry)[0].lower()
                        self._by_filename[stem] = font_info
                        
            except OSError:
                continue
        
        self._scanned = True
        print(f"[FontRegistry] Scanned {len(self._all_fonts)} fonts from {len(search_dirs)} directories", flush=True)
        return len(self._all_fonts)
    
    def find(self, name: str, rescan_on_miss: bool = True) -> str:
        """
        Найти путь к шрифту по имени (PostScript, family или filename).
        
        Args:
            name: Имя шрифта для поиска
            rescan_on_miss: Пересканировать если не найден
            
        Returns:
            Путь к файлу шрифта или пустая строка
        """
        if not name or not name.strip():
            return ""
        
        # Убедимся что кеш инициализирован
        if not self._scanned:
            self.scan()
        
        result = self._search_in_cache(name)
        
        # Если не нашли и разрешено пересканирование
        if not result and rescan_on_miss:
            print(f"[FontRegistry] Font '{name}' not found, rescanning...", flush=True)
            self.scan(force=True)
            result = self._search_in_cache(name)
        
        return result
    
    def _search_in_cache(self, name: str) -> str:
        """Поиск в кеше."""
        name_lower = name.lower().strip()
        
        # Подготовка вариантов
        base = name.replace("-MT", "").replace("MT", "").split("-")[0].split(" ")[0]
        variants = [
            name_lower,
            base.lower(),
            name_lower.replace(" ", ""),
            name_lower.replace("-", ""),
        ]
        
        # 1) Точное совпадение по PostScript
        for v in variants:
            if v in self._by_postscript:
                return self._by_postscript[v].path
        
        # 2) Точное совпадение по family
        for v in variants:
            if v in self._by_family:
                return self._by_family[v].path
        
        # 3) Точное совпадение по filename
        for v in variants:
            if v in self._by_filename:
                return self._by_filename[v].path
        
        # 4) Частичное совпадение
        for font in self._all_fonts:
            ps_lower = font.postscript_name.lower() if font.postscript_name else ""
            fam_lower = font.family_name.lower() if font.family_name else ""
            
            for v in variants:
                if v and (
                    (ps_lower and (v in ps_lower or ps_lower in v)) or
                    (fam_lower and (v in fam_lower or fam_lower in v))
                ):
                    return font.path
        
        return ""
    
    def _get_search_dirs(self) -> List[str]:
        """Получает список директорий для поиска шрифтов."""
        dirs: List[str] = []
        
        # Папка fonts в проекте (относительно этого модуля)
        module_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(os.path.dirname(module_dir))
        fonts_dir = os.path.join(project_root, "fonts")
        if os.path.isdir(fonts_dir):
            dirs.append(fonts_dir)
        
        # Windows Fonts
        if sys.platform == "win32":
            windir = os.environ.get("WINDIR", "C:\\Windows")
            system_fonts = os.path.join(windir, "Fonts")
            if os.path.isdir(system_fonts):
                dirs.append(system_fonts)
            
            # User fonts
            user_fonts = os.path.expanduser("~\\AppData\\Local\\Microsoft\\Windows\\Fonts")
            if os.path.isdir(user_fonts):
                dirs.append(user_fonts)
        
        return dirs
    
    def _read_font_info(self, font_path: str) -> Optional[FontInfo]:
        """Читает метаданные шрифта."""
        try:
            import freetype
            face = freetype.Face(font_path)
            
            ps_name = face.postscript_name or ""
            family_name = face.family_name or ""
            style_name = face.style_name or ""
            
            # Декодируем bytes если нужно
            if isinstance(family_name, bytes):
                family_name = family_name.decode("utf-8", errors="ignore")
            if isinstance(style_name, bytes):
                style_name = style_name.decode("utf-8", errors="ignore")
            if isinstance(ps_name, bytes):
                ps_name = ps_name.decode("utf-8", errors="ignore")
            
            return FontInfo(
                path=font_path,
                postscript_name=ps_name,
                family_name=family_name,
                style_name=style_name,
            )
        except Exception as e:
            # Fallback: только filename
            return FontInfo(path=font_path)
    
    def get_stats(self) -> dict:
        """Статистика кеша."""
        return {
            "scanned": self._scanned,
            "total_fonts": len(self._all_fonts),
            "by_postscript": len(self._by_postscript),
            "by_family": len(self._by_family),
            "by_filename": len(self._by_filename),
        }


# Удобная функция для использования
def get_font_path(name: str) -> str:
    """Найти путь к шрифту по имени."""
    return FontRegistry.instance().find(name)


def init_font_registry() -> int:
    """Инициализировать кеш шрифтов (вызвать при старте приложения)."""
    return FontRegistry.instance().scan()
