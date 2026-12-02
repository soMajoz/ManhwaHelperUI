# -*- coding: utf-8 -*-
"""
Create Bubble Command - создание нового баббла
Принцип: Command Pattern + SRP
"""

from .base_command import BaseBubbleCommand
from utils.types_struct import BubbleData
from typing import Optional


class CreateBubbleCommand(BaseBubbleCommand):
    """
    Команда создания нового баббла.
    
    Ответственность:
    - Создание BubbleData
    - Добавление в canvas
    - Сохранение в repository (опционально)
    """
    
    def __init__(
        self, 
        canvas, 
        bubble_data: BubbleData,
        description: str = "Create Bubble"
    ):
        """
        Args:
            canvas: EditorCanvas instance
            bubble_data: Данные нового баббла
            description: Описание команды
        """
        super().__init__(canvas, description)
        self.bubble_data = bubble_data
        self.bubble_item = None
    
    def execute(self):
        """Первоначальное создание баббла"""
        from UI.canvas.items import BubbleItem
        
        # Создать графический элемент
        self.bubble_item = BubbleItem(self.bubble_data, self.canvas)
        
        # Добавить на сцену
        self.canvas.scene.addItem(self.bubble_item)
        
        # Обновить список баблов
        if not hasattr(self.canvas, 'bubble_items'):
            self.canvas.bubble_items = []
        self.canvas.bubble_items.append(self.bubble_item)
        
        self._log(f"Created bubble at ({self.bubble_data.x}, {self.bubble_data.y})")
    
    def redo_operation(self):
        """Повторное создание после undo"""
        if self.bubble_item:
            # Вернуть на сцену
            self.canvas.scene.addItem(self.bubble_item)
            
            # Добавить в список
            if self.bubble_item not in self.canvas.bubble_items:
                self.canvas.bubble_items.append(self.bubble_item)
            
            self._log("Re-created bubble")
    
    def undo_operation(self):
        """Удаление созданного баббла"""
        if self.bubble_item:
            # Убрать со сцены
            self.canvas.scene.removeItem(self.bubble_item)
            
            # Убрать из списка
            if self.bubble_item in self.canvas.bubble_items:
                self.canvas.bubble_items.remove(self.bubble_item)
            
            self._log("Removed created bubble")
