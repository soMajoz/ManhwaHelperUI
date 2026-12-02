from dataclasses import replace

from experiments.exact_document_run_atlas import ExactDocumentRunSpec
from experiments.local_cooltype_api import FontFaceIdentity
from utils.font_registry import get_font_path


def test_similar_exact_run_has_a_different_runtime_key():
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    measured = ExactDocumentRunSpec(identity, "strong", 30.0, 72.0, "ABCDABCD", 400, 260, 80, 150)
    assert replace(measured, text="ABCDABCD?").runtime_key != measured.runtime_key
