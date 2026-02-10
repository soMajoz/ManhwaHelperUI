# -*- coding: utf-8 -*-
"""
Update Bubble Command - обновление свойств баббла
Принцип: Command Pattern + Memento Pattern
"""

from .base_command import BaseBubbleCommand
from typing import Any, Dict, Optional


class UpdateBubbleCommand(BaseBubbleCommand):
    """
    Команда обновления свойств баббла.
    
    Ответственность:
    - Обновление свойств BubbleData
    - Сохранение старых значений для undo
    - Уведомление canvas об изменениях
    
    Применяет Memento Pattern для сохранения состояния.
    """
    
    def __init__(
        self, 
        canvas, 
        bubble_item: Any,
        new_properties: Dict[str, Any],
        description: str = "Update Bubble"
    ):
        """
        Args:
            canvas: EditorCanvas instance
            bubble_item: BubbleItem для обновления
            new_properties: Словарь с новыми свойствами
            description: Описание команды
        """
        super().__init__(canvas, description)
        self.bubble_item = bubble_item
        self.new_properties = new_properties
        self.old_properties = {}
    
    def execute(self):
        """Первоначальное обновление свойств"""
        # Сохранить старые значения (Memento Pattern)
        for key in self.new_properties:
            if hasattr(self.bubble_item.data, key):
                self.old_properties[key] = getattr(self.bubble_item.data, key)
        
        # Применить новые значения
        self._apply_properties(self.new_properties)
        
        self._log(f"Updated properties: {list(self.new_properties.keys())}")
    
    def redo_operation(self):
        """Повторное применение новых свойств"""
        self._apply_properties(self.new_properties)
        self._log("Re-applied new properties")
    
    def undo_operation(self):
        """Восстановление старых свойств"""
        self._apply_properties(self.old_properties)
        self._log("Restored old properties")
    
    def _apply_properties(self, properties: Dict[str, Any]):
        """
        Применить свойства к баббл итему
        
        Args:
            properties: Словарь свойств для применения
        """
        for key, value in properties.items():
            if hasattr(self.bubble_item.data, key):
                setattr(self.bubble_item.data, key, value)
        
        # Обновить визуальное представление
        if hasattr(self.bubble_item, 'update_from_data'):
            self.bubble_item.update_from_data()
        
        # Обновить сцену
        self.bubble_item.update()
