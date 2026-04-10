# -*- coding: utf-8 -*-
"""
Export Service (Application Layer)
Координирует экспорт bubbles в Photoshop
Принцип: Single Responsibility - координация экспорта
"""

from typing import List, Optional
import datetime

from core.interfaces import IPhotoshopBridge, IBubbleRepository, PhotoshopException
from utils.types_struct import BubbleData
from utils.text_presets import PresetManager, TitlePreset


class ExportService:
    """
    Сервис для экспорта text bubbles в Photoshop.
    Инкапсулирует бизнес-логику экспорта.
    """
    
    def __init__(
        self,
        photoshop_bridge: IPhotoshopBridge,
        repository: IBubbleRepository,
        preset_manager: Optional[PresetManager] = None
    ):
        """
        Args:
            photoshop_bridge: Мост к Photoshop
            repository: Репозиторий с bubbles
            preset_manager: Менеджер пресетов (опционально)
        """
        self._ps_bridge = photoshop_bridge
        self._repository = repository
        self._preset_manager = preset_manager or PresetManager()
        self.log_file = "C:\\Users\\1\\PycharmProjects\\ManhwaHelperUI\\export_debug.log"

    def _log(self, msg):
        try:
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(f"[{datetime.datetime.now()}] {msg}\n")
        except:
            pass

    def export_all(self, preset_name: Optional[str] = None, bubble_ids: Optional[List[int]] = None) -> int:
        """
        Экспортировать bubbles из репозитория в Photoshop
        
        Args:
            preset_name: Имя пресета для применения стилей (опционально)
            bubble_ids: Список ID для экспорта (если None, то все из репозитория)
        
        Returns:
            Количество успешно экспортированных bubbles
            
        Raises:
            PhotoshopException: При ошибке подключения к Photoshop
        """
        self._log(f"=== STARTED EXPORT ALL (IDs: {bubble_ids}) ===")
        
        # Проверка подключения
        if not self._ps_bridge.is_connected():
            self._log("Connecting to Photoshop...")
            if not self._ps_bridge.connect():
                self._log("ERROR: Cannot connect to Photoshop")
                raise PhotoshopException("Cannot connect to Photoshop")

        # Получаем bubbles
        if bubble_ids:
             # Fetch fresh objects by IDs to ensure latest data
             bubbles = [self._repository.get_by_id(bid) for bid in bubble_ids if self._repository.get_by_id(bid)]
             self._log(f"Fetched {len(bubbles)} bubbles by ID list.")
        else:
             bubbles = self._repository.get_all()

        if not bubbles:
            self._log("No bubbles to export")
            print("[ExportService] No bubbles to export")
            return 0
        
        self._log(f"Found {len(bubbles)} bubbles to export.")
        
        # Получаем пресет
        preset = None
        if preset_name:
            preset = self._preset_manager.get_preset(preset_name)
            if preset:
                self._log(f"Using preset: {preset_name}")
                print(f"[ExportService] Using preset: {preset_name}")
            else:
                self._log(f"WARNING: Preset '{preset_name}' not found, using default")
                print(f"[ExportService] ⚠️ Preset '{preset_name}' not found, using default")
        
        print(f"[ExportService] Exporting {len(bubbles)} bubbles to Photoshop...")
        count = 0
        for i, bubble in enumerate(bubbles):
            try:
                computed_fs = getattr(bubble, 'computed_font_size', None)
                self._log(f"Exporting Bubble {bubble.id} (index {i})... Text: '{str(bubble.text_content)[:20]}...' Coords: ({bubble.x}, {bubble.y}) Size: ({bubble.w}x{bubble.h}) computed_font_size={computed_fs}")
                self._log(f"  > Detected Styles: Stroke={bubble.stroke_enabled} (w={bubble.stroke_width}), Glow={bubble.glow_enabled} (sz={bubble.glow_size})")
                
                style = None
                if preset and hasattr(preset, 'get_style_merged'):
                    try:
                        style = preset.get_style_merged(getattr(bubble, 'class_name', 'speech'))
                        if style:
                             st_stroke = style.stroke.enabled if style.stroke else False
                             st_glow = style.glow.enabled if style.glow else False
                             self._log(f"  > Preset Style: Stroke={st_stroke}, Glow={st_glow}")
                    except Exception as e:
                        self._log(f"Error getting preset style: {e}")
                        style = None
                
                self._ps_bridge.create_text_layer(bubble, style)
                self._log(f"Bubble {bubble.id} exported SUCCESS.")
                count += 1
                try:
                    from PyQt6.QtCore import QCoreApplication
                    QCoreApplication.processEvents()
                except Exception:
                    pass
            except Exception as e:
                self._log(f"ERROR exporting bubble {bubble.id}: {e}")
                print(f"[ExportService] Failed to export bubble {bubble.id} (index {i}): {e}")
                import traceback
                traceback.print_exc()
        
        self._log(f"=== FINISHED EXPORT. Success: {count}/{len(bubbles)} ===")
        print(f"[ExportService] Successfully exported {count}/{len(bubbles)} layers")
        
        return count
    
    def export_selected(self, bubble_ids: List[int]) -> int:
        """
        Экспортировать только выбранные bubbles
        
        Args:
            bubble_ids: Список ID для экспорта
            
        Returns:
            Количество успешно экспортированных bubbles
        """
        self._log(f"=== STARTED EXPORT SELECTED: {bubble_ids} ===")
        
        bubbles = [
            self._repository.get_by_id(bid)
            for bid in bubble_ids
            if self._repository.get_by_id(bid) is not None
        ]
        
        if not bubbles:
            self._log("No selected bubbles found")
            return 0
        
        if not self._ps_bridge.is_connected():
            if not self._ps_bridge.connect():
               self._log("ERROR: Cannot connect to Photoshop")
               return 0

        self._log(f"Found {len(bubbles)} bubbles to export.")
        
        count = 0
        for bubble in bubbles:
            try:
                self._log(f"Exporting Bubble {bubble.id}... Text: '{str(bubble.text_content)[:20]}...'")
                self._ps_bridge.create_text_layer(bubble)
                self._log(f"Bubble {bubble.id} exported SUCCESS.")
                count += 1
            except Exception as e:
                self._log(f"ERROR exporting bubble {bubble.id}: {e}")
                print(f"[ExportService] Failed to export bubble {bubble.id}: {e}")
        
        self._log(f"=== FINISHED EXPORT SELECTED. Success: {count}/{len(bubbles)} ===")
        return count
    
    def is_photoshop_available(self) -> bool:
        """Проверка доступности Photoshop"""
        try:
            return self._ps_bridge.is_connected() or self._ps_bridge.connect()
        except:
            return False
