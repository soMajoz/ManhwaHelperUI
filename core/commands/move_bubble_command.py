# -*- coding: utf-8 -*-
"""
Move Bubble Command - перемещение баббла
Принцип: Command Pattern + SRP
"""

from .base_command import BaseBubbleCommand
from typing import Any
from PyQt6.QtCore import QPointF


class MoveBubbleCommand(BaseBubbleCommand):
    """
    Команда перемещения баббла.
    
    Ответственность:
    - Перемещение BubbleItem
    - Обновление координат в BubbleData
    - Сохранение старой позиции для undo
    """
    
    def __init__(
        self, 
        canvas, 
        bubble_item: Any,
        old_pos: QPointF,
        new_pos: QPointF,
        description: str = "Move Bubble"
    ):
        """
        Args:
            canvas: EditorCanvas instance
            bubble_item: BubbleItem для перемещения
            old_pos: Старая позиция
            new_pos: Новая позиция
            description: Описание команды
        """
        super().__init__(canvas, description)
        self.bubble_item = bubble_item
        self.old_pos = old_pos
        self.new_pos = new_pos
    
    def execute(self):
        """Первоначальное перемещение"""
        self._move_to(self.new_pos)
        self._log(f"Moved from ({self.old_pos.x()}, {self.old_pos.y()}) to ({self.new_pos.x()}, {self.new_pos.y()})")
    
    def redo_operation(self):
        """Повторное перемещение после undo"""
        self._move_to(self.new_pos)
        self._log("Re-moved to new position")
    
    def undo_operation(self):
        """Возврат на старую позицию"""
        self._move_to(self.old_pos)
        self._log("Moved back to old position")
    
    def _move_to(self, pos: QPointF):
        """
        Переместить баббл в указанную позицию
        
        Args:
            pos: Целевая позиция
        """
        # Обновить позицию итема
        self.bubble_item.setPos(pos)
        
        # Обновить данные
        if hasattr(self.bubble_item, 'data'):
            self.bubble_item.data.x = int(pos.x())
            self.bubble_item.data.y = int(pos.y())
        
        # Обновить сцену
        self.bubble_item.update()
