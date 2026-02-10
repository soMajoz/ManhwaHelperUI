# -*- coding: utf-8 -*-
"""
Repository Interface (Protocol)
Определяет контракт для работы с хранилищем данных
Принцип: Dependency Inversion (DIP) + Repository Pattern
"""

from typing import Protocol, runtime_checkable, List, Optional
from utils.types_struct import BubbleData


@runtime_checkable
class IBubbleRepository(Protocol):
    """
    Интерфейс репозитория для управления BubbleData.
    Абстрагирует источник данных (память, файл, база данных).
    """
    
    # === QUERY OPERATIONS ===
    
    def get_all(self) -> List[BubbleData]:
        """
        Получить все пузыри
        
        Returns:
            Список всех BubbleData объектов
        """
        ...
    
    def get_by_id(self, bubble_id: int) -> Optional[BubbleData]:
        """
        Получить пузырь по ID
        
        Args:
            bubble_id: Уникальный идентификатор
            
        Returns:
            BubbleData или None если не найден
        """
        ...
    
    def find_by_class(self, class_id: int) -> List[BubbleData]:
        """
        Найти все пузыри определенного класса
        
        Args:
            class_id: ID класса (0-9)
            
        Returns:
            Список пузырей данного класса
        """
        ...
    
    # === COMMAND OPERATIONS ===
    
    def add(self, bubble: BubbleData) -> None:
        """
        Добавить новый пузырь
        
        Args:
            bubble: Объект BubbleData
            
        Raises:
            RepositoryException: Если пузырь с таким ID уже существует
        """
        ...
    
    def update(self, bubble: BubbleData) -> None:
        """
        Обновить существующий пузырь
        
        Args:
            bubble: Объект BubbleData с обновленными данными
            
        Raises:
            RepositoryException: Если пузырь не найден
        """
        ...
    
    def remove(self, bubble_id: int) -> None:
        """
        Удалить пузырь по ID
        
        Args:
            bubble_id: Уникальный идентификатор
            
        Raises:
            RepositoryException: Если пузырь не найден
        """
        ...
    
    def clear(self) -> None:
        """Очистить все данные"""
        ...
    
    # === BATCH OPERATIONS ===
    
    def add_batch(self, bubbles: List[BubbleData]) -> int:
        """
        Добавить несколько пузырей
        
        Args:
            bubbles: Список BubbleData объектов
            
        Returns:
            Количество успешно добавленных пузырей
        """
        ...
    
    def count(self) -> int:
        """
        Получить общее количество пузырей
        
        Returns:
            Количество пузырей в репозитории
        """
        ...


class RepositoryException(Exception):
    """Базовое исключение для ошибок репозитория"""
    pass
