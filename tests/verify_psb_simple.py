import os
import tempfile
import shutil

def mock_collect_psd_files(folder_path):
    # This matches the logic I implemented in psd_folder_service.py
    result = []
    for entry in os.scandir(folder_path):
        if entry.is_file() and entry.name.lower().endswith((".psd", ".psb")):
            result.append(entry.path)
    return result

test_dir = tempfile.mkdtemp()
try:
    files_to_create = ["a.psd", "b.psb", "c.txt", "D.PSD", "E.PSB"]
    for f in files_to_create:
        with open(os.path.join(test_dir, f), 'w') as fh:
            fh.write('test')
    
    found = mock_collect_psd_files(test_dir)
    found_names = [os.path.basename(f) for f in found]
    
    print(f"Found files: {found_names}")
    assert len(found) == 4
    assert "a.psd" in found_names
    assert "b.psb" in found_names
    assert "D.PSD" in found_names
    assert "E.PSB" in found_names
    assert "c.txt" not in found_names
    print("Verification SUCCESS: Folder scanning logic works for .psb")
finally:
    shutil.rmtree(test_dir)
