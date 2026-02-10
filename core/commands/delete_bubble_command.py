# -*- coding: utf-8 -*-
"""
Delete Bubble Command - удаление баббла
Принцип: Command Pattern + SRP
"""

from .base_command import BaseBubbleCommand
from typing import Any


class DeleteBubbleCommand(BaseBubbleCommand):
    """
    Команда удаления баббла.
    
    Ответственность:
    - Удаление BubbleItem из canvas
    - Сохранение состояния для undo
    - Опционально: сохранение в dataset
    """
    
    def __init__(
        self, 
        canvas, 
        bubble_item: Any,
        save_to_dataset: bool = False,
        description: str = "Delete Bubble"
    ):
        """
        Args:
            canvas: EditorCanvas instance
            bubble_item: BubbleItem для удаления
            save_to_dataset: Сохранить в dataset при удалении
            description: Описание команды
        """
        super().__init__(canvas, description)
        self.bubble_item = bubble_item
        self.save_to_dataset = save_to_dataset
        self.was_in_list = False
    
    def execute(self):
        """Первоначальное удаление баббла"""
        # Проверить, был ли в списке
        if hasattr(self.canvas, 'bubble_items'):
            self.was_in_list = self.bubble_item in self.canvas.bubble_items
        
        # Сохранить в dataset если нужно
        if self.save_to_dataset:
            self._save_to_dataset()
        
        # Удалить со сцены
        self.canvas.scene.removeItem(self.bubble_item)
        
        # Удалить из списка
        if self.was_in_list:
            self.canvas.bubble_items.remove(self.bubble_item)
        
        self._log(f"Deleted bubble (save_to_dataset={self.save_to_dataset})")
    
    def redo_operation(self):
        """Повторное удаление после undo"""
        # Убрать со сцены
        self.canvas.scene.removeItem(self.bubble_item)
        
        # Убрать из списка
        if self.was_in_list and self.bubble_item in self.canvas.bubble_items:
            self.canvas.bubble_items.remove(self.bubble_item)
        
        self._log("Re-deleted bubble")
    
    def undo_operation(self):
        """Восстановление удаленного баббла"""
        # Вернуть на сцену
        self.canvas.scene.addItem(self.bubble_item)
        
        # Вернуть в список
        if self.was_in_list and self.bubble_item not in self.canvas.bubble_items:
            self.canvas.bubble_items.append(self.bubble_item)
        
        self._log("Restored deleted bubble")
    
    def _save_to_dataset(self):
        """Сохранить удаленный баббл в dataset (опционально)"""
        try:
            from utils.dataset_utils import get_dataset_saver
            
            saver = get_dataset_saver()
            if saver and hasattr(self.bubble_item, 'data'):
                saver.save_detection(
                    image_path=self.canvas.current_image_path,
                    detection=self.bubble_item.data
                )
                self._log("Saved to dataset")
        except Exception as e:
            self._log(f"Failed to save to dataset: {e}")
