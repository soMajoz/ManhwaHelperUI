# -*- coding: utf-8 -*-
"""
Verification tests for PSD text export formatting fix.
Uses standard unittest library to ensure it runs even without pytest.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import os
import sys

# Добавляем корень проекта в путь
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from utils.types_struct import BubbleData
from infrastructure.photoshop.jsx_generator import JSXScriptGenerator
from application.services.export_psd_folder_service import ExportPSDFolderService
from application.services.text_form_service import (
    calculate_auto_centering,
    centering_strategy_for_class,
)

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
    def test_jsx_generator_does_not_double_escape_crlf_newlines(self, mock_hex):
        mock_hex.return_value = (0, 0, 0)
        gen = JSXScriptGenerator()
        bubble = BubbleData(
            id=2,
            class_id=0,
            class_name="speech",
            x=10.0, y=10.0, w=100.0, h=100.0,
            text_content="Line 1\r\nLine 2"
        )
        style = MagicMock()
        style.font_size = 12
        style.font_name = "ArialMT"
        style.color_hex = "#000000"
        style.justification = "center"
        style.stroke = MagicMock()
        style.stroke.color_hex = "#FFFFFF"

        script = gen.generate_text_layer_script(bubble, style)

        self.assertIn('textItem.contents = "Line 1\\rLine 2";', script)
        self.assertNotIn('textItem.contents = "Line 1\\r\\rLine 2";', script)

    @patch('infrastructure.photoshop.jsx_generator.ColorConverter.hex_to_rgb')
    def test_jsx_generator_keeps_position_in_pixels_but_converts_frame_size_for_high_ppi_documents(self, mock_hex):
        """Paragraph frame sizes must be converted to points at non-72 PPI."""
        mock_hex.return_value = (0, 0, 0)
        gen = JSXScriptGenerator()
        bubble = BubbleData(
            id=350,
            class_id=0,
            class_name="speech",
            x=100.0, y=120.0, w=300.0, h=160.0,
            text_content="PPI check",
            computed_font_size=30.0,
        )

        script = gen.generate_text_layer_script(bubble, style=None, document_dpi=350.0)

        self.assertIn("textItem.position = [new UnitValue(x, 'px'), new UnitValue(y, 'px')];", script)
        self.assertIn("textItem.width = new UnitValue(w * coordRatio, 'pt');", script)
        self.assertIn("textItem.height = new UnitValue(h * coordRatio, 'pt');", script)
        self.assertNotIn("new UnitValue(x, 'pt')", script)
        self.assertNotIn("new UnitValue(y, 'pt')", script)

    @patch('infrastructure.photoshop.jsx_generator.ColorConverter.hex_to_rgb')
    def test_jsx_generator_keeps_font_and_leading_as_typography_points(self, mock_hex):
        """Font size and leading are already typography points; only frame size is PPI-converted."""
        mock_hex.return_value = (0, 0, 0)
        gen = JSXScriptGenerator()
        bubble = BubbleData(
            id=351,
            class_id=0,
            class_name="speech",
            x=100.0, y=120.0, w=300.0, h=160.0,
            text_content="PPI check",
            computed_font_size=30.0,
            computed_leading=36.0,
        )

        script = gen.generate_text_layer_script(bubble, style=None, document_dpi=350.0)

        self.assertIn("textItem.size = new UnitValue(font_px, 'pt');", script)
        self.assertIn("textItem.leading = new UnitValue(compLeading, 'pt');", script)
        self.assertNotIn("font_px * coordRatio", script)
        self.assertNotIn("compLeading * coordRatio", script)

    @patch('infrastructure.photoshop.jsx_generator.ColorConverter.hex_to_rgb')
    def test_auto_leading_centering_reapplies_position_in_pixels_and_frame_size_in_points(self, mock_hex):
        """Auto-leading recentering keeps pixel top but converts paragraph frame height."""
        mock_hex.return_value = (0, 0, 0)
        gen = JSXScriptGenerator()
        bubble = BubbleData(
            id=352,
            class_id=0,
            class_name="speech",
            x=100.0, y=120.0, w=300.0, h=160.0,
            text_content="Auto\nPPI",
            computed_font_size=30.0,
        )
        bubble.auto_centered_coords = {"x": 100.0, "w": 300.0}

        script = gen.generate_text_layer_script(bubble, style=None, document_dpi=350.0)

        self.assertIn("var bubbleTopPx = 120.0000;", script)
        self.assertIn("var bubbleHeightPx = 160.0000;", script)
        self.assertIn("new UnitValue(topPx, 'px')", script)
        self.assertIn("textItem.height = new UnitValue(heightPx * coordRatio, 'pt');", script)
        self.assertNotIn("new UnitValue(x, 'pt')", script)
        self.assertNotIn("topPx * coordRatio", script)

    def test_fast_scratch_measurement_converts_frame_size_for_high_ppi_documents(self):
        service = ExportPSDFolderService(MagicMock())
        bubble = BubbleData(
            id=360,
            class_id=0,
            class_name="speech",
            x=100.0,
            y=120.0,
            w=300.0,
            h=160.0,
            text_content="Scratch",
            computed_font_size=30.0,
        )

        script = service._build_fast_scratch_alt_shrink_jsx(
            [(bubble, None, "fast_alt")],
            document_dpi=350.0,
        )

        self.assertIn("var coordRatio = 72.0 / scratch.resolution;", script)
        self.assertIn('ti.width = new UnitValue(spec.w * coordRatio, "pt");', script)
        self.assertIn('ti.height = new UnitValue(h * coordRatio, "pt");', script)
        self.assertIn('ti.size = new UnitValue(spec.fontSize, "pt");', script)
        self.assertNotIn("spec.fontSize * coordRatio", script)

    def test_fast_scratch_measurement_refines_gap_after_final_paragraph_height(self):
        service = ExportPSDFolderService(MagicMock())
        bubble = BubbleData(
            id=361,
            class_id=0,
            class_name="speech",
            x=50.0,
            y=42.0,
            w=600.0,
            h=153.0,
            text_content="Я - ИДЕАЛЬНЫЙ\rСОСУД ДЛЯ ЛОРДА\rАЗАЗЕЛЯ.",
            computed_font_size=42.0,
        )

        script = service._build_fast_scratch_alt_shrink_jsx(
            [(bubble, None, "fast_alt")],
            document_dpi=72.0,
        )

        self.assertIn("refineLayer = makeTextLayer(spec, scratchFrameY, newH);", script)
        self.assertIn("extraShrink / 2.0", script)
        self.assertIn('"refinedH=" + newH', script)

    @patch('infrastructure.photoshop.jsx_generator.ColorConverter.hex_to_rgb')
    def test_action_manager_leading_override_keeps_typography_points(self, mock_hex):
        """Forced AM leading keeps the computed typography point value at non-72 PPI."""
        mock_hex.return_value = (0, 0, 0)
        gen = JSXScriptGenerator()
        bubble = BubbleData(
            id=353,
            class_id=0,
            class_name="speech",
            x=100.0, y=120.0, w=300.0, h=160.0,
            text_content="Forced leading",
            computed_font_size=30.0,
            computed_leading=36.0,
        )
        style = MagicMock()
        style.font_size = 30.0
        style.font_name = "ArialMT"
        style.color_hex = "#000000"
        style.justification = "center"
        style.leading = 36.0
        style.stroke = None
        style.glow = None
        style.gradient = None

        script = gen.generate_text_layer_script(bubble, style=style, document_dpi=350.0)

        self.assertIn('stringIDToTypeID("leading")', script)
        self.assertIn("36.0000", script)
        self.assertNotIn("36.0000 * coordRatio", script)

    @patch('infrastructure.photoshop.jsx_generator.ColorConverter.hex_to_rgb')
    def test_fast_alt_frame_coords_apply_y_h_without_auto_leading_recenter(self, mock_hex):
        """Scratch Alt-shrink coords are final frame coords, not a trigger for old recentering."""
        mock_hex.return_value = (0, 0, 0)
        gen = JSXScriptGenerator()
        bubble = BubbleData(
            id=354,
            class_id=0,
            class_name="speech",
            x=100.0, y=120.0, w=300.0, h=160.0,
            text_content="Fast alt",
            computed_font_size=30.0,
        )
        bubble.auto_centered_coords = {
            "mode": "fast_alt_frame",
            "y": 145.0,
            "h": 110.0,
        }

        script = gen.generate_text_layer_script(bubble, style=None, document_dpi=72.0)

        self.assertIn("var y = 145.0000;", script)
        self.assertIn("var h = 110.0000;", script)
        self.assertNotIn("Auto Leading Centering", script)
        self.assertNotIn("fixedBaseline", script)

    @patch('infrastructure.photoshop.jsx_generator.ColorConverter.hex_to_rgb')
    def test_mask_center_coords_apply_y_h_without_auto_leading_recenter(self, mock_hex):
        """Mask-centered screams already have final frame placement; Photoshop should not recenter them."""
        mock_hex.return_value = (0, 0, 0)
        gen = JSXScriptGenerator()
        bubble = BubbleData(
            id=355,
            class_id=0,
            class_name="screams",
            x=100.0, y=120.0, w=300.0, h=160.0,
            text_content="Mask center",
            computed_font_size=30.0,
        )
        bubble.auto_centered_coords = {
            "mode": "mask_center",
            "y": 138.0,
            "h": 160.0,
        }

        script = gen.generate_text_layer_script(bubble, style=None, document_dpi=72.0)

        self.assertIn("var y = 138.0000;", script)
        self.assertIn("var h = 160.0000;", script)
        self.assertNotIn("Auto Leading Centering", script)
        self.assertNotIn("fixedBaseline", script)

    @patch('infrastructure.photoshop.jsx_generator.ColorConverter.hex_to_rgb')
    def test_detection_center_coords_apply_y_h_without_auto_leading_recenter(self, mock_hex):
        """Special punctuation coords are final detection-center placement, not Alt-shrink input."""
        mock_hex.return_value = (0, 0, 0)
        gen = JSXScriptGenerator()
        bubble = BubbleData(
            id=356,
            class_id=0,
            class_name="speech",
            x=100.0, y=120.0, w=300.0, h=160.0,
            text_content="...",
            computed_font_size=30.0,
        )
        bubble.auto_centered_coords = {
            "mode": "detection_center",
            "y": 138.0,
            "h": 160.0,
        }

        script = gen.generate_text_layer_script(bubble, style=None, document_dpi=72.0)

        self.assertIn("var y = 138.0000;", script)
        self.assertIn("var h = 160.0000;", script)
        self.assertNotIn("Auto Leading Centering", script)
        self.assertNotIn("fixedBaseline", script)

    def test_fast_alt_frame_math_preserves_center_and_never_expands(self):
        """Alt-frame shrink keeps center fixed and refuses to enlarge overflowing frames."""
        shrunk = ExportPSDFolderService._compute_fast_alt_frame_y_h(
            y=100.0,
            h=200.0,
            ink_h=120.0,
            margin_px=2.0,
        )
        self.assertEqual(shrunk, (139.0, 122.0))
        self.assertAlmostEqual(100.0 + 200.0 / 2.0, shrunk[0] + shrunk[1] / 2.0)

        overflowing = ExportPSDFolderService._compute_fast_alt_frame_y_h(
            y=100.0,
            h=80.0,
            ink_h=120.0,
            margin_px=2.0,
        )
        self.assertEqual(overflowing, (100.0, 80.0))

    def test_export_folder_applies_fast_alt_shrink_once_per_page_before_layer_generation(self):
        """Folder export batches one local exact-mask pass before text layers."""
        mock_folder_service = MagicMock()
        service = ExportPSDFolderService(mock_folder_service)
        bubbles = [
            BubbleData(id=1, class_id=0, class_name="speech", x=10, y=50, w=100, h=100, text_content="One"),
            BubbleData(id=2, class_id=0, class_name="speech", x=30, y=80, w=120, h=90, text_content="Two"),
        ]
        page_info = MagicMock()
        page_info.psd_path = r"C:\test\page1.psd"
        page_info.y_start = 0
        page_info.original_width = 2300
        page_info.original_height = 2400
        mock_folder_service.pages = [page_info]
        mock_folder_service.get_page_for_y.return_value = page_info
        mock_folder_service.tile_manager = SimpleNamespace(width=2300, height=30000)

        mock_conn = MagicMock()
        mock_screenshot = MagicMock()
        mock_screenshot.get_document_resolution.return_value = 72.0
        jsx_gen = JSXScriptGenerator()

        def fake_shrink(local_bubbles, styles, document_dpi, page, progress):
            self.assertEqual([b.id for b in local_bubbles], [1, 2])
            self.assertIs(page, page_info)
            local_bubbles[0].auto_centered_coords = {
                "mode": "fast_alt_frame",
                "y": 60.0,
                "h": 80.0,
            }
            return {"processed": 2, "applied": 1, "fallback": 1, "queued": 1}

        with patch.object(service, "_init_ps_stack", return_value=(mock_conn, mock_screenshot, jsx_gen)), \
             patch.object(service, "_load_preset", return_value=None), \
             patch.object(service, "_typeset_bubble") as mock_typeset, \
             patch.object(service, "_apply_local_exact_alt_shrink", side_effect=fake_shrink) as mock_shrink:
            result = service.export_all(bubbles)

        self.assertEqual(result, {page_info.psd_path: 2})
        self.assertEqual(mock_typeset.call_count, 2)
        for call in mock_typeset.call_args_list:
            self.assertEqual(call.kwargs.get("document_size"), (2300, 30000))
        mock_shrink.assert_called_once()
        generated = "\n".join(str(call.args[0]) for call in mock_conn.execute_jsx.call_args_list)
        self.assertIn("var y = 60.0000;", generated)
        self.assertIn("var h = 80.0000;", generated)

    def test_scratch_measurement_overrides_detection_center_with_photoshop_bounds(self):
        """Special punctuation uses Photoshop raster bounds from scratch, not layout approximation."""
        service = ExportPSDFolderService(MagicMock())
        bubble = BubbleData(
            id=20,
            class_id=0,
            class_name="speech",
            x=100.0,
            y=120.0,
            w=300.0,
            h=160.0,
            text_content="...",
            computed_font_size=30.0,
        )
        bubble.auto_centered_coords = {
            "mode": "detection_center",
            "y": 187.5,
            "h": 160.0,
        }
        conn = MagicMock()
        conn.execute_jsx.return_value = (
            "type=detection_center|id=20|newY=180.5|newH=160|centerRel=19.5|valid=1"
        )

        stats = service._apply_fast_scratch_alt_shrink(
            conn,
            [bubble],
            [None],
            72.0,
            progress=None,
        )

        self.assertEqual(stats, {"processed": 1, "applied": 1, "fallback": 0})
        self.assertEqual(bubble.auto_centered_coords["mode"], "detection_center")
        self.assertEqual(bubble.auto_centered_coords["y"], 180.5)
        self.assertEqual(bubble.auto_centered_coords["h"], 160.0)
        self.assertEqual(bubble.auto_centered_coords["center_rel_px"], 19.5)
        generated = conn.execute_jsx.call_args.args[0]
        self.assertIn('"strategy":"detection_center"', generated)
        self.assertIn("type=detection_center", generated)

    def test_scratch_measurement_overrides_legacy_auto_centering_for_fast_alt(self):
        """Form Text legacy y/h coords must not block scratch Alt measurement."""
        service = ExportPSDFolderService(MagicMock())
        bubble = BubbleData(
            id=21,
            class_id=0,
            class_name="speech",
            x=100.0,
            y=120.0,
            w=300.0,
            h=160.0,
            text_content="Regular speech",
            computed_font_size=30.0,
        )
        bubble.auto_centered_coords = {
            "y": 145.0,
            "h": 80.0,
        }
        conn = MagicMock()
        conn.execute_jsx.return_value = (
            "type=fast_alt|id=21|newY=142|newH=116|inkH=114|shrink=44|valid=1"
        )

        stats = service._apply_fast_scratch_alt_shrink(
            conn,
            [bubble],
            [None],
            72.0,
            progress=None,
        )

        self.assertEqual(stats, {"processed": 1, "applied": 1, "fallback": 0})
        self.assertEqual(bubble.auto_centered_coords["mode"], "fast_alt_frame")
        self.assertEqual(bubble.auto_centered_coords["y"], 142.0)
        self.assertEqual(bubble.auto_centered_coords["h"], 116.0)
        generated = conn.execute_jsx.call_args.args[0]
        self.assertIn('"strategy":"fast_alt"', generated)
        self.assertIn("type=fast_alt", generated)

    def test_fast_alt_scratch_allows_stroke_and_glow_styles(self):
        """Effects are applied after centering, so they should not force slow main-document centering."""
        bubble = BubbleData(
            id=22,
            class_id=0,
            class_name="speech",
            x=100.0,
            y=120.0,
            w=300.0,
            h=160.0,
            text_content="Outlined speech",
            computed_font_size=30.0,
        )
        style = SimpleNamespace(
            stroke=SimpleNamespace(enabled=True),
            glow=SimpleNamespace(enabled=True),
        )

        self.assertTrue(ExportPSDFolderService._can_fast_alt_shrink(bubble, style=style))

    def test_centering_policy_routes_special_classes_away_from_fast_alt(self):
        """Only regular bubbles should enter the fast Alt-shrink Photoshop path."""
        for class_name in ("background", "speech_background", "system"):
            self.assertEqual(centering_strategy_for_class(class_name), "none")
            bubble = BubbleData(
                id=10,
                class_id=0,
                class_name=class_name,
                x=0,
                y=0,
                w=100,
                h=100,
                text_content="Text",
            )
            self.assertFalse(ExportPSDFolderService._can_fast_alt_shrink(bubble, style=None))

        screams = BubbleData(
            id=11,
            class_id=0,
            class_name="screams",
            x=0,
            y=0,
            w=100,
            h=100,
            text_content="Text",
        )
        self.assertEqual(centering_strategy_for_class("screams"), "mask_center")
        self.assertFalse(ExportPSDFolderService._can_fast_alt_shrink(screams, style=None))

        speech = BubbleData(
            id=12,
            class_id=0,
            class_name="speech",
            x=0,
            y=0,
            w=100,
            h=100,
            text_content="Text",
        )
        self.assertEqual(centering_strategy_for_class("speech"), "fast_alt")
        self.assertTrue(ExportPSDFolderService._can_fast_alt_shrink(speech, style=None))

    def test_special_punctuation_routes_to_detection_center_instead_of_fast_alt(self):
        """Small sign-only bubbles should be visually centered in the detection box."""
        for punctuation in ("...", "!..", "?..", "!!!", "???", "?!"):
            self.assertEqual(
                centering_strategy_for_class("speech", punctuation),
                "detection_center",
            )
            bubble = BubbleData(
                id=15,
                class_id=0,
                class_name="speech",
                x=0,
                y=0,
                w=100,
                h=100,
                text_content=punctuation,
            )
            self.assertFalse(ExportPSDFolderService._can_fast_alt_shrink(bubble, style=None))

    def test_screams_centering_moves_frame_without_shrinking_height(self):
        """Screams use mask-center y correction but keep the original frame height."""
        atom = SimpleNamespace(is_space=False, vertical_extents=(20.0, -5.0))
        placed_line = SimpleNamespace(baseline_y=60.0, atoms=[atom])
        bubble = BubbleData(
            id=13,
            class_id=0,
            class_name="screams",
            x=10.0,
            y=100.0,
            w=120.0,
            h=200.0,
            text_content="AAAA",
            computed_font_size=24.0,
            text_safe_polygon=[
                [10.0, 100.0],
                [130.0, 100.0],
                [130.0, 300.0],
                [10.0, 300.0],
            ],
        )
        bubble._placed_lines = [placed_line]
        bubble._layout_asc_px = 20.0
        bubble._layout_desc_px = -5.0
        bubble._layout_metric_asc_px = 20.0

        processed = calculate_auto_centering([bubble], preset_manager=None, current_preset_name="", dpi=72.0)

        self.assertEqual(processed, 1)
        self.assertEqual(bubble.auto_centered_coords["mode"], "mask_center")
        self.assertEqual(bubble.auto_centered_coords["h"], 200)
        self.assertEqual(bubble.auto_centered_coords["y"], 188)

    def test_special_punctuation_centering_moves_frame_without_shrinking_height(self):
        """Special punctuation uses geometric detection center and keeps the original frame height."""
        atom = SimpleNamespace(is_space=False, vertical_extents=(20.0, -5.0))
        placed_line = SimpleNamespace(baseline_y=60.0, atoms=[atom])
        bubble = BubbleData(
            id=16,
            class_id=0,
            class_name="speech",
            x=10.0,
            y=100.0,
            w=120.0,
            h=200.0,
            text_content="...",
            computed_font_size=24.0,
            text_safe_polygon=[
                [10.0, 100.0],
                [130.0, 100.0],
                [130.0, 300.0],
                [10.0, 300.0],
            ],
        )
        bubble._placed_lines = [placed_line]
        bubble._layout_asc_px = 20.0
        bubble._layout_desc_px = -5.0
        bubble._layout_metric_asc_px = 20.0

        processed = calculate_auto_centering([bubble], preset_manager=None, current_preset_name="", dpi=72.0)

        self.assertEqual(processed, 1)
        self.assertEqual(bubble.auto_centered_coords["mode"], "detection_center")
        self.assertEqual(bubble.auto_centered_coords["h"], 200)
        self.assertEqual(bubble.auto_centered_coords["y"], 188)

    def test_background_centering_clears_stale_auto_coords_without_relayout(self):
        """Background-like classes keep form-text layout and skip post-centering overrides."""
        bubble = BubbleData(
            id=14,
            class_id=0,
            class_name="background",
            x=0,
            y=0,
            w=120,
            h=80,
            text_content="Background",
            computed_font_size=30.0,
        )
        bubble.auto_centered_coords = {"mode": "fast_alt_frame", "y": 10, "h": 20}

        processed = calculate_auto_centering([bubble], preset_manager=None, current_preset_name="", dpi=72.0)

        self.assertEqual(processed, 0)
        self.assertIsNone(bubble.auto_centered_coords)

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
