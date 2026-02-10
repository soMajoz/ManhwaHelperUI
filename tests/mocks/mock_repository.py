# -*- coding: utf-8 -*-
"""
Mock Repository для тестирования
Реализует интерфейс IBubbleRepository
"""

from typing import List, Optional, Dict
from utils.types_struct import BubbleData
from core.interfaces import RepositoryException


class MockBubbleRepository:
    """
    Mock реализация IBubbleRepository для unit тестов.
    Идентична InMemoryBubbleRepository, но с дополнительными методами для тестов.
    """
    
    def __init__(self, initial_bubbles: List[BubbleData] = None):
        """
        Args:
            initial_bubbles: Начальные bubbles для тестов
        """
        self._bubbles: Dict[int, BubbleData] = {}
        if initial_bubbles:
            for bubble in initial_bubbles:
                self._bubbles[bubble.id] = bubble
        
        # Test tracking
        self._add_count = 0
        self._remove_count = 0
        self._update_count = 0
    
    # === QUERY OPERATIONS ===
    
    def get_all(self) -> List[BubbleData]:
        """Получить все bubbles"""
        return sorted(self._bubbles.values(), key=lambda b: b.id)
    
    def get_by_id(self, bubble_id: int) -> Optional[BubbleData]:
        """Получить bubble по ID"""
        return self._bubbles.get(bubble_id)
    
    def find_by_class(self, class_id: int) -> List[BubbleData]:
        """Найти bubbles по классу"""
        return [b for b in self._bubbles.values() if b.class_id == class_id]
    
    # === COMMAND OPERATIONS ===
    
    def add(self, bubble: BubbleData) -> None:
        """Добавить bubble"""
        if bubble.id in self._bubbles:
            raise RepositoryException(f"Bubble {bubble.id} already exists")
        self._bubbles[bubble.id] = bubble
        self._add_count += 1
    
    def update(self, bubble: BubbleData) -> None:
        """Обновить bubble"""
        if bubble.id not in self._bubbles:
            raise RepositoryException(f"Bubble {bubble.id} not found")
        self._bubbles[bubble.id] = bubble
        self._update_count += 1
    
    def remove(self, bubble_id: int) -> None:
        """Удалить bubble"""
        if bubble_id not in self._bubbles:
            raise RepositoryException(f"Bubble {bubble_id} not found")
        del self._bubbles[bubble_id]
        self._remove_count += 1
    
    def clear(self) -> None:
        """Очистить все"""
        self._bubbles.clear()
    
    # === BATCH OPERATIONS ===
    
    def add_batch(self, bubbles: List[BubbleData]) -> int:
        """Добавить несколько bubbles"""
        count = 0
        for bubble in bubbles:
            try:
                self.add(bubble)
                count += 1
            except RepositoryException:
                pass
        return count
    
    def count(self) -> int:
        """Количество bubbles"""
        return len(self._bubbles)
    
    # === TEST HELPERS ===
    
    def get_add_count(self) -> int:
        """Количество вызовов add()"""
        return self._add_count
    
    def get_remove_count(self) -> int:
        """Количество вызовов remove()"""
        return self._remove_count
    
    def get_update_count(self) -> int:
        """Количество вызовов update()"""
        return self._update_count
    
    def reset_counters(self) -> None:
        """Сбросить счетчики (для тестов)"""
        self._add_count = 0
        self._remove_count = 0
        self._update_count = 0
