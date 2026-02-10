# -*- coding: utf-8 -*-
"""
Export Service (Application Layer)
Координирует экспорт bubbles в Photoshop
Принцип: Single Responsibility - координация экспорта
"""

from typing import List, Optional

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
    
    def export_all(self, preset_name: Optional[str] = None) -> int:
        """
        Экспортировать все bubbles из репозитория в Photoshop
        
        Args:
            preset_name: Имя пресета для применения стилей (опционально)
        
        Returns:
            Количество успешно экспортированных bubbles
            
        Raises:
            PhotoshopException: При ошибке подключения к Photoshop
        """
        # Проверка подключения
        if not self._ps_bridge.is_connected():
            if not self._ps_bridge.connect():
                raise PhotoshopException("Cannot connect to Photoshop")

        # Получаем все bubbles
        bubbles = self._repository.get_all()
        if not bubbles:
            print("[ExportService] No bubbles to export")
            return 0
        
        # Получаем пресет
        preset = None
        if preset_name:
            preset = self._preset_manager.get_preset(preset_name)
            if preset:
                print(f"[ExportService] Using preset: {preset_name}")
            else:
                print(f"[ExportService] ⚠️ Preset '{preset_name}' not found, using default")
        
        print(f"[ExportService] Exporting {len(bubbles)} bubbles to Photoshop...")
        count = 0
        for i, bubble in enumerate(bubbles):
            try:
                style = None
                if preset and hasattr(preset, 'get_style_merged'):
                    try:
                        style = preset.get_style_merged(getattr(bubble, 'class_name', 'speech'))
                    except Exception:
                        style = None
                
                self._ps_bridge.create_text_layer(bubble, style)
                count += 1
                try:
                    from PyQt6.QtCore import QCoreApplication
                    QCoreApplication.processEvents()
                except Exception:
                    pass
            except Exception as e:
                print(f"[ExportService] Failed to export bubble {bubble.id} (index {i}): {e}")
                import traceback
                traceback.print_exc()
        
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
        bubbles = [
            self._repository.get_by_id(bid)
            for bid in bubble_ids
            if self._repository.get_by_id(bid) is not None
        ]
        
        if not bubbles:
            return 0
        
        count = 0
        for bubble in bubbles:
            try:
                self._ps_bridge.create_text_layer(bubble)
                count += 1
            except Exception as e:
                print(f"[ExportService] Failed to export bubble {bubble.id}: {e}")
        
        return count
    
    def is_photoshop_available(self) -> bool:
        """Проверка доступности Photoshop"""
        try:
            return self._ps_bridge.is_connected() or self._ps_bridge.connect()
        except:
            return False
