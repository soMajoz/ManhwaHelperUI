import ast
from pathlib import Path


def test_runtime_alt_frame_module_has_no_top_level_photoshop_probe_import():
    path = Path("experiments/exact_alt_frame_atlas.py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imports = [node.module for node in tree.body if isinstance(node, ast.ImportFrom)]
    assert "experiments.photoshop_alt_frame_probe" not in imports
