# -*- coding: utf-8 -*-
"""
Batch Command - групповая операция
Принцип: Command Pattern + Composite Pattern
"""

from .base_command import BaseBubbleCommand
from typing import List


class BatchBubbleCommand(BaseBubbleCommand):
    """
    Команда для выполнения нескольких операций как единой транзакции.
    
    Применяет Composite Pattern для группировки команд.
    
    Ответственность:
    - Выполнение множества команд атомарно
    - Поддержка undo/redo для всей группы
    - Логирование групповых операций
    
    Пример использования:
        # Создать batch команду
        batch = BatchBubbleCommand(canvas, "Delete Multiple Bubbles")
        
        # Добавить команды
        for bubble in selected_bubbles:
            batch.add_command(DeleteBubbleCommand(canvas, bubble))
        
        # Выполнить все сразу
        undo_stack.push(batch)
    """
    
    def __init__(
        self, 
        canvas, 
        description: str = "Batch Operation"
    ):
        """
        Args:
            canvas: EditorCanvas instance
            description: Описание групповой операции
        """
        super().__init__(canvas, description)
        self.commands: List[BaseBubbleCommand] = []
    
    def add_command(self, command: BaseBubbleCommand):
        """
        Добавить команду в batch
        
        Args:
            command: Команда для добавления
        """
        self.commands.append(command)
    
    def execute(self):
        """Выполнить все команды в порядке добавления"""
        for command in self.commands:
            command.execute()
        
        self._log(f"Executed {len(self.commands)} commands")
    
    def redo_operation(self):
        """Повторить все команды"""
        for command in self.commands:
            command.redo_operation()
        
        self._log(f"Re-executed {len(self.commands)} commands")
    
    def undo_operation(self):
        """Отменить все команды в обратном порядке"""
        for command in reversed(self.commands):
            command.undo_operation()
        
        self._log(f"Undone {len(self.commands)} commands")
    
    def is_empty(self) -> bool:
        """Проверить, есть ли команды в batch"""
        return len(self.commands) == 0
