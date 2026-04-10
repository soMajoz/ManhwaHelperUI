# -*- coding: utf-8 -*-
"""
Verification tests for PSD text export formatting fix.
Uses standard unittest library to ensure it runs even without pytest.
"""

import unittest
from unittest.mock import MagicMock, patch
import os
import sys

# Добавляем корень проекта в путь
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from utils.types_struct import BubbleData
from infrastructure.photoshop.jsx_generator import JSXScriptGenerator
from application.services.export_psd_folder_service import ExportPSDFolderService

class TestExportFormatting(unittest.TestCase):
    """Тесты форматирования экспорта в PSD"""

    @patch('infrastructure.photoshop.jsx_generator.ColorConverter.hex_to_rgb')
    def test_jsx_generator_replaces_newlines_with_carriage_return(self, mock_hex):
        """Проверка что JSX генератор заменяет \n на \r для Photoshop"""
        # Arrange
        mock_hex.return_value = (0, 0, 0)
        gen = JSXScriptGenerator()
        bubble = BubbleData(
            id=1,
            class_id=0,
            class_name="speech",
            x=10.0, y=10.0, w=100.0, h=100.0,
            text_content="Line 1\nLine 2"
        )
        style = MagicMock()
        style.font_size = 12
        style.font_name = "ArialMT"
        style.color_hex = "#000000"
        style.justification = "center"
        # Mock style.stroke for the internal _generate_stroke_from_style call
        style.stroke = MagicMock()
        style.stroke.color_hex = "#FFFFFF"
        
        # Act
        script = gen.generate_text_layer_script(bubble, style)
        
        # Assert
        # В JSX коде должно быть textItem.contents = "Line 1\rLine 2";
        self.assertIn('textItem.contents = "Line 1\\rLine 2";', script)
        self.assertNotIn('Line 1\\nLine 2', script)

    @patch('infrastructure.photoshop.jsx_generator.ColorConverter.hex_to_rgb')
    def test_escaping_special_characters_with_carriage_return(self, mock_hex):
        """Проверка экранирования кавычек и обратных слешей вместе с переносами"""
        # Arrange
        mock_hex.return_value = (0, 0, 0)
        gen = JSXScriptGenerator()
        bubble = BubbleData(
            id=1,
            class_id=0,
            class_name="speech",
            x=10.0, y=10.0, w=100.0, h=100.0,
            text_content='He said "Hello"\nBackslash \\ here'
        )
        style = MagicMock()
        style.font_size = 12
        style.font_name = "ArialMT"
        style.color_hex = "#000000"
        style.justification = "center"
        style.stroke = MagicMock()
        style.stroke.color_hex = "#FFFFFF"
        
        # Act
        script = gen.generate_text_layer_script(bubble, style)
        
        # Assert
        # Ожидаем textItem.contents = "He said \"Hello\"\rBackslash \\ here";
        self.assertIn(r'textItem.contents = "He said \"Hello\"\rBackslash \\ here";', script)

    @patch('infrastructure.photoshop.jsx_generator.ColorConverter.hex_to_rgb')
    @patch('application.services.export_psd_folder_service.ExportPSDFolderService._typeset_bubble')
    def test_export_service_calls_typesetter_logic(self, mock_typeset, mock_hex):
        """Проверка что сервис экспорта вызывает формовщик"""
        # Arrange
        mock_hex.return_value = (0, 0, 0)
        mock_folder_service = MagicMock()
        service = ExportPSDFolderService(mock_folder_service)
        
        bubble = BubbleData(
            id=1, class_id=0, class_name="speech",
            x=10.0, y=50.0, w=100.0, h=100.0,
            text_content="Some text"
        )
        page_info = MagicMock()
        page_info.psd_path = r"C:\test\page1.psd"
        page_info.y_start = 0
        page_info.scale = 1.0
        
        mock_folder_service.pages = [page_info]
        mock_folder_service.get_page_for_y.return_value = page_info
        
        # Мокаем Photoshop окружение
        with patch.object(service, '_init_ps_stack') as mock_ps, \
             patch.object(service, '_load_preset') as mock_preset:
            
            mock_conn = MagicMock()
            mock_screenshot = MagicMock()
            mock_jsx = MagicMock()
            mock_ps.return_value = (mock_conn, mock_screenshot, mock_jsx)
            mock_preset.return_value = MagicMock()
            
            # Act
            service.export_all([bubble])
            
            # Assert
            self.assertTrue(mock_typeset.called)

    @patch('infrastructure.photoshop.jsx_generator.ColorConverter.hex_to_rgb')
    def test_typeset_bubble_updates_content_with_newlines(self, mock_hex):
        """Проверка что _typeset_bubble реально вставляет переносы (MOCKED)"""
        # Arrange
        mock_hex.return_value = (0, 0, 0)
        mock_folder_svc = MagicMock()
        service = ExportPSDFolderService(mock_folder_svc)
        
        bubble = BubbleData(
            id=1, class_id=0, class_name="speech",
            x=10.0, y=10.0, w=100.0, h=100.0,
            text_content="Line1 Line2 Line3"
        )
        style = MagicMock()
        style.font_name = "Arial"
        style.font_size = 12
        
        # Мокаем внутренности _typeset_bubble
        with patch('application.services.text_form_service._fit_text_to_bubble') as mock_fit, \
             patch('application.services.text_form_service._resolve_font_path') as mock_font:
            
            mock_font.return_value = "fake_font.ttf"
            # Возвращаем кортеж (size, lines, success, placed, formatted)
            mock_fit.return_value = (12.0, 2, True, [], "Line1\nLine2\nLine3")
            
            # Act
            service._typeset_bubble(bubble, style, dpi=72.0)
            
            # Assert
            self.assertIn("\n", bubble.text_content)
            self.assertEqual(bubble.text_content, "Line1\nLine2\nLine3")

if __name__ == "__main__":
    unittest.main()
