import json

import numpy as np
import pytest
from PIL import Image

from experiments.exact_alt_frame_atlas import ExactAltFrameAtlas, ExactAltFrameSpec, build_manifest as build_frame_manifest
from experiments.exact_cooltype_engine import ExactCoolTypeEngine
from experiments.exact_document_horizontal_collision_policy import ExactDocumentHorizontalCollisionPolicy, build_collision_policy
from experiments.exact_document_horizontal_phase_atlas import ExactDocumentHorizontalPhaseAtlas, ExactDocumentHorizontalPhaseAtlasCatalog, build_manifest as build_horizontal_manifest
from experiments.exact_document_run_atlas import ExactDocumentRunSpec
from experiments.exact_document_run_backend import ExactDocumentRunBackend
from experiments.local_cooltype_api import FontFaceIdentity
from utils.font_registry import get_font_path


def test_exact_engine_assembles_only_matching_measured_artifacts(tmp_path):
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    run = ExactDocumentRunSpec(identity, "strong", 30.0, 72.0, "BCDB", 4, 3, 1, 2, phase_count=1)
    image = np.zeros((3, 4, 4), dtype=np.uint8); image[1, 2, 3] = 99
    strip = tmp_path / "strip.png"; Image.fromarray(image).save(strip)
    visual_manifest = tmp_path / "visual.json"; build_horizontal_manifest(run, ((0, strip),), visual_manifest)
    collision_manifest = tmp_path / "collision.json"; build_collision_policy(run, visual_manifest, collision_manifest)
    visual = ExactDocumentHorizontalPhaseAtlas.from_manifest(run, visual_manifest)
    collision = ExactDocumentHorizontalCollisionPolicy.from_manifest(run, collision_manifest)
    frame = ExactAltFrameSpec(identity, "BCDB", 30.0, 36.0, 4.0, 3.0, anti_alias="strong")
    record = {"schema": "cooltype-exact-alt-frame-measurement-v1", "measurement_contract": "Photoshop disposable paragraph-text document; rasterize duplicate layer for bounds; 15-pass binary search; minH quantized up to 1/64 px", "spec": {"font_identity": {"path": identity.path, "face_index": identity.face_index, "postscript_name": identity.postscript_name, "sha256": identity.sha256, "units_per_em": identity.units_per_em}, "text": "BCDB", "font_size_pt": 30.0, "leading_pt": 36.0, "width_px": 4.0, "search_height_px": 3.0, "dpi": 72.0, "horizontal_scale": 100.0, "vertical_scale": 100.0, "faux_bold": False, "faux_italic": False, "tracking": 0.0, "anti_alias": "strong", "baseline_shift": 0.0}, "runtime_key": list(frame.runtime_key), "measurement": {"id": "exact_alt_frame", "minH": 22.0}}
    record_path = tmp_path / "frame.json"; record_path.write_text(json.dumps(record), encoding="utf-8")
    frame_manifest = tmp_path / "frames.json"; build_frame_manifest((record_path,), frame_manifest)
    with pytest.raises(ValueError, match="repeats"):
        build_frame_manifest((record_path, record_path), tmp_path / "duplicate_frames.json")
    engine = ExactCoolTypeEngine(ExactDocumentRunBackend(ExactDocumentHorizontalPhaseAtlasCatalog((visual,)), (collision,)), ExactAltFrameAtlas.from_manifest(frame_manifest))
    result = engine.evaluate(run, 0, frame)
    assert result.frame_height_px == 22.0
    assert int(result.visual_alpha[1, 2]) == 99
    assert result.logical_collision_mask[1, 2]
    with pytest.raises(LookupError, match="different typography"):
        engine.evaluate(run, 0, ExactAltFrameSpec(identity, "CDB", 30.0, 36.0, 4.0, 260.0, anti_alias="strong"))
    with pytest.raises(LookupError, match="different typography"):
        engine.evaluate(run, 0, ExactAltFrameSpec(identity, "BCDB", 30.0, 36.0, 4.0, 260.0, anti_alias="crisp"))
    with pytest.raises(LookupError, match="different typography"):
        engine.evaluate(run, 0, ExactAltFrameSpec(identity, "BCDB", 30.0, 36.0, 3.0, 260.0, anti_alias="strong"))
