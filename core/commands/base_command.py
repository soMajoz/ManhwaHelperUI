# -*- coding: utf-8 -*-
"""
Base Command для операций с бабблами
Принцип: Command Pattern + Template Method
"""

from PyQt6.QtGui import QUndoCommand
from typing import Optional, Any
from abc import abstractmethod


class BaseBubbleCommand(QUndoCommand):
    """
    Базовый класс для всех команд работы с бабблами.
    
    Применяет Command Pattern для:
    - Undo/Redo функциональности
    - Логирования операций
    - Макро-команд (batch operations)
    
    Принципы:
    - Single Responsibility (каждая команда - одна операция)
    - Open/Closed (новые команды без изменения базового)
    """
    
    def __init__(self, canvas, description: str = "Bubble Operation"):
        """
        Args:
            canvas: EditorCanvas instance
            description: Описание команды для UI
        """
        super().__init__(description)
        self.canvas = canvas
        self._executed = False
    
    def redo(self):
        """
        Выполнить команду (или повторить после undo)
        """
        if not self._executed:
            # Первое выполнение
            self.execute()
            self._executed = True
        else:
            # Повтор после undo
            self.redo_operation()
    
    def undo(self):
        """
        Отменить команду
        """
        self.undo_operation()
    
    @abstractmethod
    def execute(self):
        """
        Первоначальное выполнение команды
        Должно быть переопределено в подклассах
        """
        pass
    
    @abstractmethod
    def redo_operation(self):
        """
        Повторное выполнение после undo
        Должно быть переопределено в подклассах
        """
        pass
    
    @abstractmethod
    def undo_operation(self):
        """
        Отмена выполненной операции
        Должно быть переопределено в подклассах
        """
        pass
    
    def _log(self, message: str):
        """Логирование операции"""
        print(f"[Command] {self.text()}: {message}")
