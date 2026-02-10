# -*- coding: utf-8 -*-
"""
Resize Bubble Command - изменение размера баббла
Принцип: Command Pattern + SRP
"""

from .base_command import BaseBubbleCommand
from typing import Any, Tuple


class ResizeBubbleCommand(BaseBubbleCommand):
    """
    Команда изменения размера баббла.
    
    Ответственность:
    - Изменение размеров BubbleItem
    - Обновление размеров в BubbleData
    - Сохранение старых размеров для undo
    """
    
    def __init__(
        self, 
        canvas, 
        bubble_item: Any,
        old_size: Tuple[int, int],
        new_size: Tuple[int, int],
        description: str = "Resize Bubble"
    ):
        """
        Args:
            canvas: EditorCanvas instance
            bubble_item: BubbleItem для изменения размера
            old_size: Старый размер (width, height)
            new_size: Новый размер (width, height)
            description: Описание команды
        """
        super().__init__(canvas, description)
        self.bubble_item = bubble_item
        self.old_size = old_size
        self.new_size = new_size
    
    def execute(self):
        """Первоначальное изменение размера"""
        self._resize_to(self.new_size)
        self._log(f"Resized from {self.old_size} to {self.new_size}")
    
    def redo_operation(self):
        """Повторное изменение после undo"""
        self._resize_to(self.new_size)
        self._log("Re-resized to new size")
    
    def undo_operation(self):
        """Возврат к старому размеру"""
        self._resize_to(self.old_size)
        self._log("Resized back to old size")
    
    def _resize_to(self, size: Tuple[int, int]):
        """
        Изменить размер баббла
        
        Args:
            size: Целевой размер (width, height)
        """
        width, height = size
        
        # Обновить данные
        if hasattr(self.bubble_item, 'data'):
            self.bubble_item.data.width = width
            self.bubble_item.data.height = height
        
        # Обновить визуальное представление
        if hasattr(self.bubble_item, 'update_from_data'):
            self.bubble_item.update_from_data()
        
        # Обновить bounding rect
        if hasattr(self.bubble_item, 'prepareGeometryChange'):
            self.bubble_item.prepareGeometryChange()
        
        # Обновить сцену
        self.bubble_item.update()
