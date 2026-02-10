# -*- coding: utf-8 -*-
"""
In-Memory Repository Implementation
Хранит BubbleData в памяти (подходит для текущей сессии редактирования)
Принцип: Single Responsibility - только управление коллекцией данных
"""

from typing import List, Optional, Dict
from utils.types_struct import BubbleData
from core.interfaces import IBubbleRepository, RepositoryException


class InMemoryBubbleRepository:
    """
    Реализация репозитория в памяти.
    Реализует интерфейс IBubbleRepository.
    """
    
    def __init__(self):
        self._bubbles: Dict[int, BubbleData] = {}
        self._next_id = 1
    
    # === QUERY OPERATIONS ===
    
    def get_all(self) -> List[BubbleData]:
        """Получить все пузыри (отсортированные по ID)"""
        return sorted(self._bubbles.values(), key=lambda b: b.id)
    
    def get_by_id(self, bubble_id: int) -> Optional[BubbleData]:
        """Получить пузырь по ID"""
        return self._bubbles.get(bubble_id)
    
    def find_by_class(self, class_id: int) -> List[BubbleData]:
        """Найти все пузыри определенного класса"""
        return [b for b in self._bubbles.values() if b.class_id == class_id]
    
    # === COMMAND OPERATIONS ===
    
    def add(self, bubble: BubbleData) -> None:
        """Добавить новый пузырь"""
        if bubble.id in self._bubbles:
            raise RepositoryException(f"Bubble with ID {bubble.id} already exists")
        
        self._bubbles[bubble.id] = bubble
        self._next_id = max(self._next_id, bubble.id + 1)
    
    def update(self, bubble: BubbleData) -> None:
        """Обновить существующий пузырь"""
        if bubble.id not in self._bubbles:
            raise RepositoryException(f"Bubble with ID {bubble.id} not found")
        
        self._bubbles[bubble.id] = bubble
    
    def remove(self, bubble_id: int) -> None:
        """Удалить пузырь по ID"""
        if bubble_id not in self._bubbles:
            raise RepositoryException(f"Bubble with ID {bubble_id} not found")
        
        del self._bubbles[bubble_id]
    
    def clear(self) -> None:
        """Очистить все данные"""
        self._bubbles.clear()
        self._next_id = 1
    
    # === BATCH OPERATIONS ===
    
    def add_batch(self, bubbles: List[BubbleData]) -> int:
        """Добавить несколько пузырей"""
        count = 0
        for bubble in bubbles:
            try:
                self.add(bubble)
                count += 1
            except RepositoryException:
                # Пропускаем дубликаты
                pass
        return count
    
    def count(self) -> int:
        """Получить общее количество пузырей"""
        return len(self._bubbles)
    
    # === UTILITY ===
    
    def generate_next_id(self) -> int:
        """Сгенерировать следующий доступный ID"""
        next_id = self._next_id
        self._next_id += 1
        return next_id
