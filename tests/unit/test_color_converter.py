# -*- coding: utf-8 -*-
"""
Unit тесты для ColorConverter
Демонстрирует тестирование утилит (DRY)
"""

import pytest
from utils.color_converter import ColorConverter


class TestColorConverter:
    """Тесты для ColorConverter"""
    
    def test_hex_to_rgb(self):
        """Тест конвертации HEX в RGB"""
        # Arrange & Act
        r, g, b = ColorConverter.hex_to_rgb("#FF5733")
        
        # Assert
        assert r == 255
        assert g == 87
        assert b == 51
    
    def test_hex_to_rgb_without_hash(self):
        """Тест конвертации HEX без #"""
        # Arrange & Act
        r, g, b = ColorConverter.hex_to_rgb("00FF00")
        
        # Assert
        assert r == 0
        assert g == 255
        assert b == 0
    
    def test_rgb_to_hex(self):
        """Тест конвертации RGB в HEX"""
        # Arrange & Act
        hex_color = ColorConverter.rgb_to_hex(255, 87, 51)
        
        # Assert
        assert hex_color == "#FF5733"
    
    def test_hex_to_photoshop_rgb(self):
        """Тест конвертации в формат Photoshop"""
        # Arrange & Act
        ps_color = ColorConverter.hex_to_photoshop_rgb("#FF5733")
        
        # Assert
        assert ps_color == {'red': 255, 'green': 87, 'blue': 51}
    
    def test_normalize_hex(self):
        """Тест нормализации HEX"""
        # Arrange & Act
        normalized = ColorConverter.normalize_hex("ff5733")
        
        # Assert
        assert normalized == "#FF5733"
    
    def test_normalize_hex_short_format(self):
        """Тест нормализации короткого HEX формата"""
        # Arrange & Act
        normalized = ColorConverter.normalize_hex("F53")
        
        # Assert
        assert normalized == "#FF5533"
    
    def test_invalid_hex_raises_error(self):
        """Тест что невалидный HEX вызывает ошибку"""
        # Act & Assert
        with pytest.raises(ValueError):
            ColorConverter.hex_to_rgb("GGGGGG")
    
    def test_rgba_to_opacity(self):
        """Тест конвертации alpha в opacity"""
        # Arrange & Act
        opacity = ColorConverter.rgba_to_opacity(255)
        
        # Assert
        assert opacity == 100.0
    
    def test_opacity_to_alpha(self):
        """Тест конвертации opacity в alpha"""
        # Arrange & Act
        alpha = ColorConverter.opacity_to_alpha(50.0)
        
        # Assert
        assert alpha == 127  # 50% от 255


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
