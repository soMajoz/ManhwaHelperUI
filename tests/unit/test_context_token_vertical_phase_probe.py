import json

import pytest

from experiments.context_token_vertical_phase_probe import freeze, spec_from_payload
from experiments.local_cooltype_api import FontFaceIdentity
from utils.font_registry import get_font_path


def _payload():
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    return {"font_identity": {"path": identity.path, "face_index": identity.face_index, "postscript_name": identity.postscript_name, "sha256": identity.sha256, "units_per_em": identity.units_per_em}, "anti_alias": "smooth", "font_size_pt": 20, "dpi": 72, "phase_count": 4, "phase_tie_policy": "half_up", "anchor_x": 20, "anchor_y": 40, "vertical_phase_y": 0.2, "stroke_px": 3.0, "tile_width": 80, "tile_height": 70, "crop": {"left": 0, "top": 0, "width": 80, "height": 70}}


def test_probe_freeze_binds_vertical_phase_and_rejects_multiline_input(tmp_path):
    path = tmp_path / "spec.json"; path.write_text(json.dumps(_payload()), encoding="utf-8")
    assert spec_from_payload(_payload()).vertical_phase_y == 0.2
    assert spec_from_payload(_payload()).stroke_px == 3.0
    with pytest.raises(ValueError, match="one non-empty line"):
        freeze(tmp_path / "probe", path, "A\rB", phase_rows=2, verification_phase=1)
    data = freeze(tmp_path / "probe", path, "AB", phase_rows=2, verification_phase=1)
    assert data["tokens"][0] == {"left": "", "token": "A", "right": "B"}
