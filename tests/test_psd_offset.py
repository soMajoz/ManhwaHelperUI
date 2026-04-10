import unittest
from unittest.mock import MagicMock, patch
import sys
from PIL import Image

# Mock psd_tools BEFORE importing anything that might use it
mock_psd_tools = MagicMock()
sys.modules['psd_tools'] = mock_psd_tools

from application.services.psd_folder_service import PSDFolderService

class TestPSDOffset(unittest.TestCase):
    def test_extract_base_image_offset_compensation(self):
        """
        Verify that _extract_base_image correctly pastes a cropped composite
        onto a full-sized canvas using psd.viewbox.
        """
        mock_psd = MagicMock()
        mock_psd.width = 1000
        mock_psd.height = 2000
        mock_psd.descendants.return_value = [] # Force fallback path
        
        # Mock viewbox (Box(x1, y1, x2, y2))
        mock_psd.viewbox.x1 = 100
        mock_psd.viewbox.y1 = 200
        
        # Mock composite image (smaller than document)
        comp_w, comp_h = 800, 1500
        mock_composite = Image.new("RGBA", (comp_w, comp_h), (255, 0, 0, 255)) # Red
        mock_psd.composite.return_value = mock_composite
        
        with patch('psd_tools.PSDImage.open', return_value=mock_psd):
            # Patch _to_rgb to just return the image
            with patch('application.services.psd_folder_service._to_rgb', side_effect=lambda x: x.convert("RGB")):
                img, w, h = PSDFolderService._extract_base_image("dummy.psd")
                
                # Check dimensions
                self.assertEqual(w, 1000)
                self.assertEqual(h, 2000)
                self.assertEqual(img.size, (1000, 2000))
                
                # Check that it's pasted at (100, 200)
                # Background should be white (from Image.new in the service)
                # Pixel at (0, 0) -> white
                pix = img.getpixel((0, 0))
                self.assertEqual(pix, (255, 255, 255)) 
                
                # Pixel at (100, 200) -> red
                pix_center = img.getpixel((100, 200))
                self.assertEqual(pix_center, (255, 0, 0))

    def test_extract_base_image_negative_offset_guard(self):
        """Verify that negative offsets are clamped to 0."""
        mock_psd = MagicMock()
        mock_psd.width = 1000
        mock_psd.height = 2000
        mock_psd.descendants.return_value = []
        
        mock_psd.viewbox.x1 = -50
        mock_psd.viewbox.y1 = -50
        
        # Composite might be larger than doc if layers extend outside
        mock_composite = Image.new("RGBA", (1100, 2100), (255, 0, 0, 255))
        mock_psd.composite.return_value = mock_composite
        
        with patch('psd_tools.PSDImage.open', return_value=mock_psd):
            with patch('application.services.psd_folder_service._to_rgb', side_effect=lambda x: x.convert("RGB")):
                img, w, h = PSDFolderService._extract_base_image("dummy.psd")
                
                # Check that it's pasted at (0, 0)
                pix_corner = img.getpixel((0, 0))
                self.assertEqual(pix_corner, (255, 0, 0))

if __name__ == '__main__':
    unittest.main()
