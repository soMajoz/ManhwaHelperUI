import numpy as np
from PIL import Image

from experiments.exact_document_run_capture import _valid_chunk
from experiments.exact_document_run_atlas import ExactDocumentRunSpec
from experiments.local_cooltype_api import FontFaceIdentity
from utils.font_registry import get_font_path


def test_valid_chunk_requires_original_height_all_slots_and_ink(tmp_path):
    spec = ExactDocumentRunSpec(FontFaceIdentity.from_file(get_font_path("ArialMT")), "strong", 30.0, 72.0, "AB", 8, 6, 1, 2, phase_count=2)
    path = tmp_path / "chunk.png"
    rgba = np.zeros((6, 16, 4), dtype=np.uint8); rgba[1, 1, 3] = 1
    Image.fromarray(rgba).save(path)
    assert _valid_chunk(path, spec, 2)
    assert not _valid_chunk(path, spec, 1)
