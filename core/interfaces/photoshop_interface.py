# -*- coding: utf-8 -*-
"""
Photoshop Bridge Interface (Protocol)
Определяет контракт для взаимодействия с Photoshop
Принцип: Interface Segregation (ISP) - клиенты не должны зависеть от неиспользуемых методов
"""

from typing import Any, Protocol, runtime_checkable, Optional
from utils.types_struct import BubbleData


@runtime_checkable
class IPhotoshopBridge(Protocol):
    """
    Интерфейс для взаимодействия с Photoshop.
    Разделен на логические группы методов.
    """
    
    # === CONNECTION ===
    
    def connect(self) -> bool:
        """
        Подключиться к Photoshop
        
        Returns:
            True если подключение успешно
        """
        ...
    
    def is_connected(self) -> bool:
        """Проверка активного соединения"""
        ...
    
    # === DOCUMENT OPERATIONS ===
    
    def get_active_document_name(self) -> Optional[str]:
        """
        Получить имя активного документа
        
        Returns:
            Имя документа или None если нет активного документа
        """
        ...
    
    def get_document_count(self) -> int:
        """Получить количество открытых документов"""
        ...
    
    def activate_document_by_index(self, index: int) -> bool:
        """
        Активировать документ по индексу (1-based)
        
        Args:
            index: Номер документа (начиная с 1)
            
        Returns:
            True если документ активирован
        """
        ...
        
    def get_open_documents(self) -> list[dict]:
        """
        Получить список открытых документов
        
        Returns:
            Список словарей [{'id': int, 'name': str, 'title': str}]
        """
        ...
        
    def get_active_document(self) -> Optional[dict]:
        """
        Получить параметры активного документа
        
        Returns:
            Словарь {'id': int, 'name': str} или None
        """
        ...
    
    def activate_document_by_id(self, doc_id: int) -> bool:
        """
        Активировать документ по ID
        
        Args:
            doc_id: ID документа
            
        Returns:
            True если успешно
        """
        ...
    
    # === IMAGE CAPTURE ===
    
    def save_screenshot(self, output_path: str) -> str:
        """
        Сохранить скриншот активного документа
        
        Args:
            output_path: Путь для сохранения
            
        Returns:
            Путь к сохраненному файлу
            
        Raises:
            PhotoshopException: При ошибке сохранения
        """
        ...
    
    # === TEXT LAYER CREATION ===
    
    def create_text_layer(self, bubble: BubbleData, style: Any = None) -> None:
        """
        Создать текстовый слой в Photoshop
        
        Args:
            bubble: Данные пузыря с текстом и стилями
            style: Слитый пресет типографики (опционально)
            
        Raises:
            PhotoshopException: При ошибке создания слоя
        """
        ...
    
    def create_text_layers_batch(self, bubbles: list[BubbleData]) -> int:
        """
        Создать несколько текстовых слоев (batch операция)
        
        Args:
            bubbles: Список пузырей
            
        Returns:
            Количество успешно созданных слоев
        """
        ...
    
    # === UTILITY ===
    
    def execute_jsx(self, script: str) -> any:
        """
        Выполнить JSX скрипт в Photoshop
        
        Args:
            script: JSX код
            
        Returns:
            Результат выполнения скрипта
        """
        ...


class PhotoshopException(Exception):
    """Базовое исключение для ошибок Photoshop"""
    pass
