# -*- coding: utf-8 -*-
"""
Mock Photoshop Bridge для тестирования
Реализует интерфейс IPhotoshopBridge без реального Photoshop
"""

from typing import Optional, List
from utils.types_struct import BubbleData


class MockPhotoshopBridge:
    """Mock реализация IPhotoshopBridge для unit тестов"""
    
    def __init__(self, is_connected: bool = True):
        """
        Args:
            is_connected: Симулировать подключение к PS
        """
        self._is_connected = is_connected
        self._doc_count = 1
        self._active_doc_name = "test_document.psd"
        self._created_layers: List[BubbleData] = []
        self._screenshot_saved = False
    
    # === CONNECTION ===
    
    def connect(self) -> bool:
        """Mock подключение"""
        self._is_connected = True
        return True
    
    def is_connected(self) -> bool:
        """Проверка подключения"""
        return self._is_connected
    
    # === DOCUMENT OPERATIONS ===
    
    def get_active_document_name(self) -> Optional[str]:
        """Получить имя документа"""
        return self._active_doc_name if self._is_connected else None
    
    def get_document_count(self) -> int:
        """Количество документов"""
        return self._doc_count if self._is_connected else 0
    
    def activate_document_by_index(self, index: int) -> bool:
        """Активировать документ"""
        return self._is_connected and 1 <= index <= self._doc_count
    
    # === IMAGE CAPTURE ===
    
    def save_screenshot(self, output_path: str) -> str:
        """Mock сохранение скриншота"""
        if not self._is_connected:
            raise Exception("Not connected")
        self._screenshot_saved = True
        return output_path
    
    # === TEXT LAYER CREATION ===
    
    def create_text_layer(self, bubble: BubbleData, style=None) -> None:
        """Mock создание текстового слоя"""
        if not self._is_connected:
            raise Exception("Not connected")
        self._created_layers.append(bubble)
    
    def create_text_layers_batch(self, bubbles: List[BubbleData]) -> int:
        """Mock batch создание слоев"""
        if not self._is_connected:
            return 0
        self._created_layers.extend(bubbles)
        return len(bubbles)
    
    # === UTILITY ===
    
    def execute_jsx(self, script: str) -> any:
        """Mock выполнение JSX"""
        return "mock_result"
    
    # === TEST HELPERS ===
    
    def get_created_layers(self) -> List[BubbleData]:
        """Получить список созданных слоев"""
        return self._created_layers.copy()
    
    def get_created_layer_count(self) -> int:
        """Количество созданных слоев"""
        return len(self._created_layers)
    
    def was_screenshot_saved(self) -> bool:
        """Проверка что скриншот был сохранен"""
        return self._screenshot_saved
    
    def set_document_name(self, name: str) -> None:
        """Установить имя документа (для тестов)"""
        self._active_doc_name = name
    
    def disconnect(self) -> None:
        """Отключиться (для тестов)"""
        self._is_connected = False
