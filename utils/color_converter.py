# -*- coding: utf-8 -*-
"""
Color Converter Utility (DRY Principle)
Единое место для всех конвертаций цветов
Устраняет дублирование кода в ps_bridge.py, style_detection.py
"""

from typing import Tuple, Union
import re


class ColorConverter:
    """
    Утилита для конвертации цветов между форматами.
    Следует принципу DRY - Don't Repeat Yourself.
    """
    
    @staticmethod
    def hex_to_rgb(hex_str: str) -> Tuple[int, int, int]:
        """
        Конвертировать HEX цвет в RGB
        
        Args:
            hex_str: Цвет в формате "#RRGGBB" или "RRGGBB"
            
        Returns:
            Кортеж (R, G, B) где каждое значение 0-255
            
        Example:
            >>> ColorConverter.hex_to_rgb("#FF5733")
            (255, 87, 51)
        """
        # Удаляем # если есть
        hex_str = hex_str.lstrip('#')
        
        # Валидация
        if len(hex_str) != 6:
            raise ValueError(f"Invalid hex color: {hex_str}. Expected format: RRGGBB")
        
        if not re.match(r'^[0-9A-Fa-f]{6}$', hex_str):
            raise ValueError(f"Invalid hex color: {hex_str}. Contains invalid characters")
        
        # Конвертация
        r = int(hex_str[0:2], 16)
        g = int(hex_str[2:4], 16)
        b = int(hex_str[4:6], 16)
        
        return (r, g, b)
    
    @staticmethod
    def rgb_to_hex(r: int, g: int, b: int) -> str:
        """
        Конвертировать RGB в HEX
        
        Args:
            r: Red (0-255)
            g: Green (0-255)
            b: Blue (0-255)
            
        Returns:
            Цвет в формате "#RRGGBB"
            
        Example:
            >>> ColorConverter.rgb_to_hex(255, 87, 51)
            "#FF5733"
        """
        # Валидация
        if not (0 <= r <= 255 and 0 <= g <= 255 and 0 <= b <= 255):
            raise ValueError(f"RGB values must be in range 0-255, got: ({r}, {g}, {b})")
        
        return f"#{r:02X}{g:02X}{b:02X}"
    
    @staticmethod
    def hex_to_photoshop_rgb(hex_str: str) -> dict:
        """
        Конвертировать HEX в формат Photoshop RGB Descriptor
        
        Args:
            hex_str: Цвет в формате "#RRGGBB" или "RRGGBB"
            
        Returns:
            Словарь с ключами 'red', 'green', 'blue' для Photoshop API
            
        Example:
            >>> ColorConverter.hex_to_photoshop_rgb("#FF5733")
            {'red': 255, 'green': 87, 'blue': 51}
        """
        r, g, b = ColorConverter.hex_to_rgb(hex_str)
        return {'red': r, 'green': g, 'blue': b}
    
    @staticmethod
    def normalize_hex(hex_str: str) -> str:
        """
        Нормализовать HEX строку к формату #RRGGBB
        
        Args:
            hex_str: Любой валидный hex формат
            
        Returns:
            Нормализованный HEX с #
            
        Example:
            >>> ColorConverter.normalize_hex("ff5733")
            "#FF5733"
        """
        hex_str = hex_str.lstrip('#').upper()
        
        if len(hex_str) == 3:
            # Расширяем короткий формат: #F53 -> #FF5533
            hex_str = ''.join([c*2 for c in hex_str])
        
        # Валидация
        if len(hex_str) != 6:
            raise ValueError(f"Invalid hex color: {hex_str}")
        
        return f"#{hex_str}"
    
    @staticmethod
    def rgba_to_opacity(alpha: int) -> float:
        """
        Конвертировать RGBA alpha в процент прозрачности
        
        Args:
            alpha: Значение alpha канала (0-255)
            
        Returns:
            Процент прозрачности (0.0-100.0)
        """
        if not (0 <= alpha <= 255):
            raise ValueError(f"Alpha must be in range 0-255, got: {alpha}")
        
        return (alpha / 255.0) * 100.0
    
    @staticmethod
    def opacity_to_alpha(opacity: float) -> int:
        """
        Конвертировать процент прозрачности в RGBA alpha
        
        Args:
            opacity: Процент (0.0-100.0)
            
        Returns:
            Alpha значение (0-255)
        """
        if not (0.0 <= opacity <= 100.0):
            raise ValueError(f"Opacity must be in range 0.0-100.0, got: {opacity}")
        
        return int((opacity / 100.0) * 255)
