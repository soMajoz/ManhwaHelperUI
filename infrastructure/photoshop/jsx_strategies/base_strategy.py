# -*- coding: utf-8 -*-
"""
Base Strategy для генерации JSX блоков
Принцип: Strategy Pattern - определяет интерфейс для всех стратегий
"""

from typing import Protocol, runtime_checkable, Any


@runtime_checkable
class IJSXBlockStrategy(Protocol):
    """
    Интерфейс для генерации JSX блока.
    Каждая стратегия отвечает за свой эффект (Stroke, Glow, Gradient).
    """
    
    def generate(self, data: Any, dpi_ratio: float = 1.0) -> str:
        """
        Генерирует JSX код для конкретного эффекта.
        Код должен предполагать наличие переменной `layerEffects` (ActionDescriptor)
        и добавлять в нее настройки эффекта.
        
        Args:
            data: Данные для генерации (BubbleData или TextStyle)
            dpi_ratio: Коэффициент DPI для конвертации
            
        Returns:
            JSX код блока (без executeAction)
        """
        ...
    
    def is_applicable(self, data: Any) -> bool:
        """
        Проверяет применим ли данный блок
        
        Args:
            data: Данные для проверки
            
        Returns:
            True если блок должен быть включен в итоговый скрипт
        """
        ...
