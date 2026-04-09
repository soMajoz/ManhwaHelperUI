# -*- coding: utf-8 -*-
"""
Photoshop Client Adapter (REFACTORED)
Использует модульную архитектуру вместо монолитного PhotoshopClient
Принцип: Adapter Pattern + Composition over Inheritance
"""

from typing import Optional, List
from utils.types_struct import BubbleData
from core.interfaces import IPhotoshopBridge, PhotoshopException

# Новые модульные компоненты (для скриншотов, навигации и JSX)
from .connection_manager import PhotoshopConnectionManager
from .jsx_generator import JSXScriptGenerator
from .screenshot_service import ScreenshotService
from .dpi_converter import DPIConverter


class PhotoshopClientAdapter(IPhotoshopBridge):
    """
    REFACTORED: Адаптер теперь использует композицию модулей.
    Каждый модуль имеет одну ответственность (SRP).
    """
    
    def __init__(self):
        try:
            # Новый стек для скриншотов, навигации и JSX-скриптов
            self._connection = PhotoshopConnectionManager()
            self._dpi_converter = DPIConverter()
            self._jsx_generator = JSXScriptGenerator(self._dpi_converter)
            self._screenshot_service = ScreenshotService(self._connection)

            # НЕ подключаемся при инициализации (lazy connection)
            print("[PhotoshopAdapter] Initialized (connection will be established on first use)")
            
        except Exception as e:
            raise PhotoshopException(f"Failed to initialize Photoshop client: {e}")
    
    # === CONNECTION ===
    
    def connect(self) -> bool:
        """Подключиться к Photoshop"""
        result = self._connection.connect()
        if result:
            self._connection.prepare_environment()
        return result
    
    def is_connected(self) -> bool:
        """Проверка активного соединения"""
        return self._connection.is_connected
    
    # === DOCUMENT OPERATIONS ===
    
    def get_active_document_name(self) -> Optional[str]:
        """Получить имя активного документа"""
        return self._connection.get_active_document_name()
    
    def get_document_count(self) -> int:
        """Получить количество открытых документов"""
        return self._connection.get_document_count()
    
    def activate_document_by_index(self, index: int) -> bool:
        """Активировать документ по индексу"""
        return self._connection.activate_document_by_index(index)

    def get_active_document_index(self) -> int:
        """
        Получить индекс активного документа (1-based).
        Не является частью IPhotoshopBridge, но доступен для более точной навигации.
        """
        return self._connection.get_active_document_index()
        
    def get_open_documents(self) -> list[dict]:
        """Получить список открытых документов"""
        return self._connection.get_open_documents()
        
    def get_active_document(self) -> Optional[dict]:
        """Получить активный документ"""
        return self._connection.get_active_document()
        
    def activate_document_by_id(self, doc_id: int) -> bool:
        """Активировать документ по ID"""
        return self._connection.activate_document_by_id(doc_id)
    
    # === IMAGE CAPTURE ===
    
    def save_screenshot(self, output_path: str) -> str:
        """Сохранить скриншот активного документа"""
        # Проверяем подключение (lazy connection)
        if not self.is_connected():
            if not self.connect():
                raise PhotoshopException("Not connected to Photoshop")
        
        result = self._screenshot_service.save_screenshot(output_path)
        if not result:
            raise PhotoshopException("Failed to save screenshot")
        return result

    def get_active_document_preview(self, max_size: int = 800) -> Optional[str]:
        """
        Получить быстрый превью активного документа (путь к временному файлу).
        """
        if not self.is_connected():
            if not self.connect():
                return None
        
        return self._screenshot_service.get_active_document_preview(max_size)
    
    # === TEXT LAYER CREATION ===
    
    def create_text_layer(self, bubble: BubbleData, style=None) -> None:
        """
        Создать текстовый слой в Photoshop через JSX-скрипт.
        Учитывает PPI документа: при 350 PPI рамка и шрифт масштабируются корректно.
        """
        try:
            if not self.is_connected():
                if not self.connect():
                    raise PhotoshopException("Not connected to Photoshop")

            document_dpi = self._screenshot_service.get_document_resolution()
            script = self._jsx_generator.generate_text_layer_script(
                bubble, style, document_dpi=document_dpi
            )
            if not script or len(script.strip()) < 50:
                raise PhotoshopException("Generated script is empty or invalid")
            if len(script) > 500000:
                raise PhotoshopException("Generated script too large")
            self._connection.execute_jsx(script)

        except PhotoshopException:
            raise
        except Exception as e:
            raise PhotoshopException(f"Failed to create text layer: {e}")
    
    def create_text_layers_batch(self, bubbles: List[BubbleData]) -> int:
        """Создать несколько текстовых слоев"""
        count = 0
        for bubble in bubbles:
            try:
                self.create_text_layer(bubble)
                count += 1
            except Exception as e:
                print(f"[PhotoshopAdapter] Failed to create layer for bubble {bubble.id}: {e}")
        return count
    
    # === UTILITY ===
    
    def execute_jsx(self, script: str) -> any:
        """Выполнить JSX скрипт"""
        try:
            return self._connection.execute_jsx(script)
        except Exception as e:
            raise PhotoshopException(f"Failed to execute JSX: {e}")
