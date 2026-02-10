# -*- coding: utf-8 -*-
"""
Common Validators (DRY Principle)
Переиспользуемые валидаторы для всего приложения
"""

import os
import re
from typing import Optional


class Validators:
    """Коллекция переиспользуемых валидаторов"""
    
    @staticmethod
    def is_valid_path(path: str) -> bool:
        """Проверка существования пути"""
        return bool(path) and os.path.exists(path)
    
    @staticmethod
    def is_valid_image_path(path: str) -> bool:
        """Проверка что путь указывает на изображение"""
        if not Validators.is_valid_path(path):
            return False
        
        valid_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp'}
        _, ext = os.path.splitext(path)
        return ext.lower() in valid_extensions
    
    @staticmethod
    def is_valid_hex_color(hex_str: str) -> bool:
        """Проверка валидности HEX цвета"""
        hex_str = hex_str.lstrip('#')
        return bool(re.match(r'^[0-9A-Fa-f]{6}$', hex_str))
    
    @staticmethod
    def is_in_range(value: float, min_val: float, max_val: float) -> bool:
        """Проверка что значение в диапазоне"""
        return min_val <= value <= max_val
    
    @staticmethod
    def is_non_empty_string(text: Optional[str]) -> bool:
        """Проверка что строка не пустая"""
        return bool(text and text.strip())
    
    @staticmethod
    def validate_confidence(confidence: float) -> bool:
        """Проверка валидности confidence score"""
        return 0.0 <= confidence <= 1.0
    
    @staticmethod
    def validate_language_code(lang: str) -> bool:
        """Проверка валидности кода языка"""
        valid_codes = {'korean', 'ch', 'en', 'ru', 'japan', 'ko', 'ja'}
        return lang.lower() in valid_codes
