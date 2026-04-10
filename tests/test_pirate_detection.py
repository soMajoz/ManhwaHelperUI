import unittest
from unittest.mock import MagicMock, patch
import sys
from PIL import Image

# Mock UI and other problematic dependencies before they are imported via application.services.__init__
for mod in [
    'PyQt6', 'PyQt6.QtWidgets', 'PyQt6.QtCore', 'PyQt6.QtGui',
    'application.services.detection_service',
    'application.services.ocr_service',
    'application.services.export_service',
    'application.services.export_psd_folder_service',
    'natsort', 'psd_tools'
]:
    sys.modules[mod] = MagicMock()

from application.services.psd_folder_service import PSDFolderService

class TestPirateDetection(unittest.TestCase):
    def setUp(self):
        # We need to mock _to_rgb to avoid PIL issues in mock environment
        self.patcher_rgb = patch('application.services.psd_folder_service._to_rgb', side_effect=lambda x: x.convert("RGB"))
        self.patcher_rgb.start()

    def tearDown(self):
        self.patcher_rgb.stop()

    def test_pirate_detection_exact_match(self):
        """Verify that exact match IS detected as pirate."""
        mock_psd = MagicMock()
        mock_psd.width = 2300
        mock_psd.height = 29999
        
        mock_layer = MagicMock()
        mock_layer.kind = "pixel"
        mock_layer.is_visible.return_value = True
        mock_layer.width = 2300
        mock_layer.height = 29999
        mock_layer.composite.return_value = Image.new("RGB", (2300, 29999))
        
        mock_psd.descendants.return_value = [mock_layer]
        
        with patch('psd_tools.PSDImage.open', return_value=mock_psd):
            # We use a context manager to capture stdout to verify the print message
            with patch('builtins.print') as mock_print:
                PSDFolderService._extract_base_image("dummy.psd")
                
                # Check if "Pirate scan detected" was printed
                found = any("Pirate scan detected" in str(call) for call in mock_print.call_args_list)
                self.assertTrue(found, "Should have detected pirate scan for exact match")

    def test_pirate_detection_mismatch_high_coverage(self):
        """Verify that nearly-matching size is NOT detected as pirate (user's specific case)."""
        mock_psd = MagicMock()
        mock_psd.width = 2300
        mock_psd.height = 29999
        
        mock_layer = MagicMock()
        mock_layer.kind = "pixel"
        mock_layer.is_visible.return_value = True
        mock_layer.width = 2257
        mock_layer.height = 27605
        # composite() for licensed scans might be called on psd, not layer
        mock_psd.composite.return_value = Image.new("RGB", (2257, 27605)) 
        mock_psd.viewbox.x1 = 0
        mock_psd.viewbox.y1 = 0
        
        mock_psd.descendants.return_value = [mock_layer]
        
        with patch('psd_tools.PSDImage.open', return_value=mock_psd):
            with patch('builtins.print') as mock_print:
                PSDFolderService._extract_base_image("dummy.psd")
                
                # Check if "Licensed scan detected" was printed instead of Pirate
                is_pirate = any("Pirate scan detected" in str(call) for call in mock_print.call_args_list)
                is_licensed = any("Licensed scan detected" in str(call) for call in mock_print.call_args_list)
                
                self.assertFalse(is_pirate, "Should NOT have detected pirate scan for mismatched size")
                self.assertTrue(is_licensed, "Should have detected licensed scan for mismatched size")

if __name__ == '__main__':
    unittest.main()
