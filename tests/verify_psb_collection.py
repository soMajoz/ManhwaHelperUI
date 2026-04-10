import sys
import os
# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import shutil
import tempfile
import unittest
from application.services.psd_folder_service import PSDFolderService

class TestPSBCollection(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        # Create some dummy files
        self.psd_file = os.path.join(self.test_dir, "test1.psd")
        self.psb_file = os.path.join(self.test_dir, "test2.psb")
        self.txt_file = os.path.join(self.test_dir, "test3.txt")
        self.uppercase_psd = os.path.join(self.test_dir, "TEST4.PSD")
        self.uppercase_psb = os.path.join(self.test_dir, "TEST5.PSB")
        
        for f in [self.psd_file, self.psb_file, self.txt_file, self.uppercase_psd, self.uppercase_psb]:
            with open(f, 'w') as fh:
                fh.write('dummy')

    def tearDown(self):
        shutil.rmtree(self.test_dir)

    def test_collect_psd_and_psb(self):
        service = PSDFolderService()
        files = service._collect_psd_files(self.test_dir)
        
        # Should find 4 files: test1.psd, test2.psb, TEST4.PSD, TEST5.PSB
        self.assertEqual(len(files), 4)
        
        filenames = [os.path.basename(f) for f in files]
        self.assertIn("test1.psd", filenames)
        self.assertIn("test2.psb", filenames)
        self.assertIn("TEST4.PSD", filenames)
        self.assertIn("TEST5.PSB", filenames)
        self.assertNotIn("test3.txt", filenames)

if __name__ == '__main__':
    unittest.main()
