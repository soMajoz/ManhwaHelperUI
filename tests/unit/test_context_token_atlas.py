import json

import numpy as np
import pytest
from PIL import Image

import experiments.context_token_atlas_capture as capture_module
from experiments.context_token_atlas import (
    ContextTokenKey,
    ContextWindowPolicy,
    ContextTokenAtlasSpec,
    ContextTokenCropPlacement,
    ContextTokenPhaseAtlas,
    ContextTokenPlacement,
    TokenCrop,
    build_context_token_manifest,
    diagnose_context_residuals,
    required_context_tokens,
)
from experiments.context_token_atlas_capture import (
    ContextTokenCaptureRequest,
    build_capture_manifest,
    build_runtime_manifest,
    complete,
)
from experiments.context_token_residual_diagnostics import placements_from_shaper, run_diagnostic
from experiments.context_token_reference_probe import compare_context_crop
from experiments.context_token_whole_reference_probe import compare_whole_reference
from experiments.context_token_parity_gate import context_visual_holdout_status
from experiments.exact_document_run_atlas import ExactDocumentRunAtlas, ExactDocumentRunAtlasCatalog, ExactDocumentRunSpec, build_catalog_manifest, build_manifest as build_run_manifest
from experiments.exact_document_run_backend import ExactDocumentRunBackend
from experiments.exact_document_collision_policy import (
    ExactDocumentCollisionPolicy,
    ExactDocumentCollisionPolicyCatalog,
    build_collision_catalog_manifest,
    build_collision_policy,
)
from experiments.exact_alt_frame_atlas import ExactAltFrameAtlas, ExactAltFrameSpec, build_manifest as build_alt_frame_manifest
from experiments.local_cooltype_api import FontFaceIdentity
from utils.font_registry import get_font_path


def test_context_tokens_are_ordered_unique_and_boundary_aware():
    keys = required_context_tokens("ABCDABCD")
    assert [item.serialized for item in keys][:4] == ["\u241fA\u241fB", "A\u241fB\u241fC", "B\u241fC\u241fD", "C\u241fD\u241fA"]
    assert len(keys) == len(set(keys))


def test_context_atlas_vertical_phase_is_checksum_runtime_identity():
    base = _atlas_spec()
    shifted = ContextTokenAtlasSpec(
        base.font_identity, base.anti_alias, base.font_size_pt, base.dpi, base.phase_count,
        base.phase_tie_policy, base.anchor_x, base.anchor_y, base.tile_width, base.tile_height,
        base.crop, base.document_geometry_verified, 0.2, 3.0,
    )
    assert shifted.runtime_key != base.runtime_key
    with pytest.raises(ValueError, match="vertical phase"):
        ContextTokenAtlasSpec(
            base.font_identity, base.anti_alias, base.font_size_pt, base.dpi, base.phase_count,
            base.phase_tie_policy, base.anchor_x, base.anchor_y, base.tile_width, base.tile_height,
            base.crop, base.document_geometry_verified, 1.0,
        )


def test_context_token_rejects_empty_token_and_negative_radius():
    with pytest.raises(ValueError):
        ContextTokenKey("", "", "")
    with pytest.raises(ValueError):
        required_context_tokens("A", radius=-1)
    with pytest.raises(ValueError):
        ContextWindowPolicy(-1)


def test_frozen_context_window_requires_full_long_context_coverage():
    policy = ContextWindowPolicy(radius=3)
    keys = policy.required("BCDB")
    assert keys[0] == ContextTokenKey("", "B", "CDB")
    policy.require_coverage("BCDB", set(keys))
    with pytest.raises(LookupError, match="no calibrated"):
        policy.require_coverage("BCDB", set(keys[1:]))


def test_residual_diagnostics_map_abcdabcd_pixel_to_its_d_context():
    text = "ABCDABCD"
    keys = required_context_tokens(text)
    placements = tuple(
        ContextTokenPlacement(key, anchor_x=index * 10, anchor_y=20, crop=TokenCrop(0, 0, 10, 8))
        for index, key in enumerate(keys)
    )
    reference = np.zeros((40, 80), dtype=np.uint8)
    candidate = reference.copy()
    # The fourth unique key is the problematic D between C and A.
    reference[23, 34] = 127

    report = diagnose_context_residuals(text, reference, candidate, placements)

    assert len(report.residuals) == 1
    assert report.residuals[0].contexts == (ContextTokenKey("C", "D", "A"),)
    assert report.required_tokens == (ContextTokenKey("C", "D", "A"),)
    assert report.require_resolved() is report


def test_residual_diagnostics_allows_repeated_context_tile_at_distinct_anchors():
    text = "ABCABC"
    keys = [ContextTokenKey(text[max(0, index - 1):index], char, text[index + 1:index + 2]) for index, char in enumerate(text)]
    placements = tuple(ContextTokenPlacement(key, anchor_x=index * 10, anchor_y=20, crop=TokenCrop(0, 0, 10, 8)) for index, key in enumerate(keys))
    reference = np.zeros((40, 80), dtype=np.uint8); candidate = reference.copy(); reference[23, 42] = 127
    report = diagnose_context_residuals(text, reference, candidate, placements)
    assert report.residuals[0].contexts == (keys[4],)
    assert keys[1] == keys[4]


def test_shaper_placements_preserve_repeated_context_occurrences():
    font_path = get_font_path("ArialMT")
    placements = placements_from_shaper("ABCABC", font_path=font_path, font_size_pt=30.0, dpi=72.0, anchor_x=80.0, anchor_y=150.0, crop=TokenCrop(0, 0, 80, 70))
    assert len(placements) == 6
    assert placements[0].anchor_x == 80.0
    assert placements[1].anchor_x > placements[0].anchor_x
    assert placements[1].key == placements[4].key


def test_residual_diagnostics_fail_closed_for_missing_context_and_unresolved_pixels():
    reference = np.zeros((5, 5), dtype=np.uint8)
    candidate = reference.copy()
    reference[4, 4] = 1
    key = ContextTokenKey("", "A", "")
    placement = ContextTokenPlacement(key, anchor_x=0, anchor_y=0, crop=TokenCrop(0, 0, 2, 2))

    report = diagnose_context_residuals("A", reference, candidate, (placement,))
    assert len(report.unresolved_pixels) == 1
    with pytest.raises(LookupError, match="outside"):
        report.require_resolved()
    with pytest.raises(LookupError, match="exactly cover"):
        diagnose_context_residuals("AB", reference, candidate, (placement,))
    with pytest.raises(ValueError, match="same shape"):
        diagnose_context_residuals("A", reference, candidate[:, :4], (placement,))


def test_local_diagnostic_writes_only_auditable_context_keys(tmp_path):
    reference = np.zeros((5, 5, 4), dtype=np.uint8)
    candidate = reference.copy()
    reference[1, 1, 3] = 200
    reference_path, candidate_path = tmp_path / "reference.png", tmp_path / "candidate.png"
    Image.fromarray(reference).save(reference_path)
    Image.fromarray(candidate).save(candidate_path)

    result = run_diagnostic("A", reference_path, candidate_path, {
        "placements": [{
            "left": "", "token": "A", "right": "",
            "anchor_x": 0, "anchor_y": 0,
            "crop_left": 0, "crop_top": 0, "crop_width": 3, "crop_height": 3,
        }],
    })

    assert result["runtime_policy"] == "offline_alpha_inputs_only; unresolved_context_is_error"
    assert result["required_context_tokens"] == ["\u241fA\u241f"]
    assert result["residuals"] == [{
        "x": 1, "y": 1, "reference_alpha": 200, "candidate_alpha": 0,
        "contexts": ["\u241fA\u241f"],
    }]


def _atlas_spec() -> ContextTokenAtlasSpec:
    return ContextTokenAtlasSpec(
        FontFaceIdentity.from_file(get_font_path("ArialMT")), "strong", 30.0, 72.0,
        2, "half_up", 3.0, 4.0, 6, 4, TokenCrop(1, 1, 3, 2), True,
    )


def test_context_token_manifest_enforces_exact_identity_checksum_phase_and_crop(tmp_path):
    spec = _atlas_spec()
    key = ContextTokenKey("C", "D", "A")
    path = tmp_path / "d_between_c_a.png"
    alpha = np.arange(48, dtype=np.uint8).reshape(8, 6)
    rgba = np.zeros((8, 6, 4), dtype=np.uint8); rgba[:, :, 3] = alpha
    Image.fromarray(rgba).save(path)
    manifest_path = tmp_path / "runtime.json"

    manifest = build_context_token_manifest(spec, {key: path}, manifest_path)
    atlas = ContextTokenPhaseAtlas.from_manifest(spec, manifest_path)

    assert manifest["runtime_key"] == list(spec.runtime_key)
    assert atlas.crop_tile(key, 1).tolist() == alpha[5:7, 1:4].tolist()
    with pytest.raises(LookupError, match="not calibrated"):
        atlas.alpha_tile(ContextTokenKey("", "A", ""), 0)
    path.write_bytes(b"corrupt")
    with pytest.raises(LookupError, match="checksum"):
        ContextTokenPhaseAtlas.from_manifest(spec, manifest_path)


def test_context_crop_composition_requires_explicit_phase_and_rejects_conflicts():
    spec = _atlas_spec()
    key_a, key_b = ContextTokenKey("", "A", ""), ContextTokenKey("", "B", "")
    a = np.zeros((8, 6), dtype=np.uint8); a[5:7, 1:4] = 90
    b = a.copy(); b[5:7, 1:4] = 120
    atlas = ContextTokenPhaseAtlas(spec, {key_a: a, key_b: b})
    placement = ContextTokenCropPlacement(key_a, phase=1, anchor_x=10, anchor_y=12)

    output = atlas.compose_crops((placement,), width=20, height=20)

    assert output[9:11, 8:11].tolist() == [[90, 90, 90], [90, 90, 90]]
    assert np.array_equal(output, atlas.compose_crops((placement, placement), width=20, height=20))
    with pytest.raises(LookupError, match="incompatible"):
        atlas.compose_crops((placement, ContextTokenCropPlacement(key_b, 1, 10, 12)), width=20, height=20)
    with pytest.raises(ValueError, match="integer"):
        atlas.compose_crops((ContextTokenCropPlacement(key_a, 1, 10.0, 12),), width=20, height=20)


def test_unverified_context_geometry_cannot_compose_runtime_crops():
    verified = _atlas_spec()
    spec = ContextTokenAtlasSpec(
        verified.font_identity, verified.anti_alias, verified.font_size_pt, verified.dpi,
        verified.phase_count, verified.phase_tie_policy, verified.anchor_x, verified.anchor_y,
        verified.tile_width, verified.tile_height, verified.crop,
    )
    key = ContextTokenKey("", "A", "")
    atlas = ContextTokenPhaseAtlas(spec, {key: np.zeros((8, 6), dtype=np.uint8)})
    with pytest.raises(LookupError, match="geometry"):
        atlas.compose_crops((ContextTokenCropPlacement(key, 0, 3, 4),), width=8, height=8)


def test_context_reference_probe_requires_full_crop_and_reports_exact_alpha():
    spec = _atlas_spec()
    key = ContextTokenKey("C", "D", "A")
    alpha = np.zeros((8, 6), dtype=np.uint8); alpha[5:7, 1:4] = 55
    atlas = ContextTokenPhaseAtlas(spec, {key: alpha})
    placement = ContextTokenCropPlacement(key, phase=1, anchor_x=10, anchor_y=12)
    reference = atlas.compose_crops((placement,), width=20, height=20)

    report = compare_context_crop(reference, atlas, placement)

    assert report["pixels"] == 6
    assert report["mismatches"] == 0
    assert report["exact_alpha_ratio"] == 1.0
    with pytest.raises(LookupError, match="outside"):
        compare_context_crop(reference, atlas, ContextTokenCropPlacement(key, 1, -2, 12))


def test_whole_reference_probe_replaces_zero_and_nonzero_crop_pixels_without_blending():
    spec = _atlas_spec()
    key = ContextTokenKey("C", "D", "")
    alpha = np.zeros((8, 6), dtype=np.uint8); alpha[5, 1:4] = [0, 80, 0]; alpha[6, 1:4] = [0, 80, 0]
    atlas = ContextTokenPhaseAtlas(spec, {key: alpha})
    placement = ContextTokenCropPlacement(key, phase=1, anchor_x=10, anchor_y=12)
    reference = atlas.compose_crops((placement,), width=20, height=20)
    baseline = reference.copy(); baseline[9:11, 8:11] = 99

    report = compare_whole_reference(reference, baseline, atlas, placement)

    assert report["baseline_mismatches"] == 6
    assert report["mismatches_after_patch"] == 0
    assert report["exact_alpha_ratio_after_patch"] == 1.0


def test_context_visual_gate_requires_checksum_bound_truly_fresh_holdout(tmp_path):
    assert not context_visual_holdout_status(tmp_path)["passed"]
    root = tmp_path / "context_token_atlas"; root.mkdir()
    reference, manifest = tmp_path / "reference.png", tmp_path / "atlas.json"
    reference.write_bytes(b"immutable-reference"); manifest.write_bytes(b"atlas-manifest")
    import hashlib, json
    (root / "context_token_holdout_report.json").write_text(json.dumps({
        "schema": "cooltype-context-token-holdout-v1",
        "holdouts": [{
            "kind": "truly_fresh_holdout", "route_frozen_before_holdout": True,
            "reference_path": str(reference), "reference_sha256": hashlib.sha256(reference.read_bytes()).hexdigest(),
            "atlas_manifest_path": str(manifest), "atlas_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "mismatches": 0, "exact_alpha_ratio": 1.0,
        }],
    }), encoding="utf-8")
    assert context_visual_holdout_status(tmp_path)["passed"]
    reference.write_bytes(b"changed")
    assert not context_visual_holdout_status(tmp_path)["passed"]


def test_exact_document_run_atlas_requires_every_checksum_bound_full_canvas_phase(tmp_path):
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    spec = ExactDocumentRunSpec(identity, "strong", 30.0, 72.0, "BCDB", 12, 8, 3, 5, phase_count=2)
    paths = {}
    for phase in range(2):
        image = np.zeros((8, 12, 4), dtype=np.uint8); image[:, :, 3] = phase + 1
        path = tmp_path / f"phase_{phase}.png"; Image.fromarray(image).save(path); paths[phase] = path
    manifest_path = tmp_path / "run.json"
    build_run_manifest(spec, paths, manifest_path)
    atlas = ExactDocumentRunAtlas.from_manifest(spec, manifest_path)
    assert int(atlas.alpha_phase(1)[0, 0]) == 2
    with pytest.raises(LookupError, match="phase"):
        atlas.alpha_phase(2)
    paths[0].write_bytes(b"corrupt")
    with pytest.raises(LookupError, match="checksum"):
        ExactDocumentRunAtlas.from_manifest(spec, manifest_path)


def test_exact_document_catalog_refuses_similar_but_uncalibrated_text(tmp_path):
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    spec = ExactDocumentRunSpec(identity, "strong", 30.0, 72.0, "BCDB", 4, 3, 1, 2, phase_count=1)
    image = np.zeros((3, 4, 4), dtype=np.uint8); image[:, :, 3] = 1
    path = tmp_path / "phase.png"; Image.fromarray(image).save(path)
    manifest = tmp_path / "manifest.json"; build_run_manifest(spec, {0: path}, manifest)
    catalog = ExactDocumentRunAtlasCatalog((ExactDocumentRunAtlas.from_manifest(spec, manifest),))
    assert catalog.require(spec).alpha_phase(0).shape == (3, 4)
    fresh = ExactDocumentRunSpec(identity, "strong", 30.0, 72.0, "CDB", 4, 3, 1, 2, phase_count=1)
    with pytest.raises(LookupError, match="no exact-document"):
        catalog.require(fresh)


def test_exact_document_backend_requires_measured_collision_policy(tmp_path):
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    spec = ExactDocumentRunSpec(identity, "strong", 30.0, 72.0, "BCDB", 4, 3, 1, 2, phase_count=1)
    image = np.zeros((3, 4, 4), dtype=np.uint8); image[1, 2, 3] = 91
    path = tmp_path / "phase.png"; Image.fromarray(image).save(path)
    manifest = tmp_path / "manifest.json"; build_run_manifest(spec, {0: path}, manifest)
    backend = ExactDocumentRunBackend(ExactDocumentRunAtlasCatalog((ExactDocumentRunAtlas.from_manifest(spec, manifest),)))
    assert int(backend.visual_alpha(spec, 0)[1, 2]) == 91
    assert backend.base_ink_mask(spec, 0).tolist() == [[False, False, False, False], [False, False, True, False], [False, False, False, False]]
    with pytest.raises(LookupError, match="collision-mask"):
        backend.collision_mask(spec, 0)


def test_exact_document_collision_policy_is_binary_checksum_bound_and_run_specific(tmp_path):
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    spec = ExactDocumentRunSpec(identity, "strong", 30.0, 72.0, "BCDB", 4, 3, 1, 2, phase_count=2)
    paths = {}
    for phase, alpha in enumerate((np.array([[0, 1, 255, 0], [0, 0, 20, 0], [0, 0, 0, 0]], dtype=np.uint8), np.zeros((3, 4), dtype=np.uint8))):
        image = np.zeros((3, 4, 4), dtype=np.uint8); image[:, :, 3] = alpha
        path = tmp_path / f"phase_{phase}.png"; Image.fromarray(image).save(path); paths[phase] = path
    visual_manifest = tmp_path / "visual.json"; build_run_manifest(spec, paths, visual_manifest)
    policy_manifest = tmp_path / "collision.json"; build_collision_policy(spec, visual_manifest, policy_manifest)
    policy = ExactDocumentCollisionPolicy.from_manifest(spec, policy_manifest)
    assert policy.mask_phase(0).tolist() == [[False, True, True, False], [False, False, True, False], [False, False, False, False]]
    backend = ExactDocumentRunBackend(ExactDocumentRunAtlasCatalog((ExactDocumentRunAtlas.from_manifest(spec, visual_manifest),)), (policy,))
    assert backend.collision_mask(spec, 0).tolist() == policy.mask_phase(0).tolist()
    fresh = ExactDocumentRunSpec(identity, "strong", 30.0, 72.0, "CDB", 4, 3, 1, 2, phase_count=2)
    with pytest.raises(LookupError, match="collision-mask"):
        backend.collision_mask(fresh, 0)
    (tmp_path / "collision_masks" / "phase_0000.png").write_bytes(b"corrupt")
    with pytest.raises(LookupError, match="checksum"):
        ExactDocumentCollisionPolicy.from_manifest(spec, policy_manifest)


def test_exact_document_collision_catalog_is_checksum_bound(tmp_path):
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    spec = ExactDocumentRunSpec(identity, "strong", 30.0, 72.0, "BCDB", 4, 3, 1, 2, phase_count=1)
    image = np.zeros((3, 4, 4), dtype=np.uint8); image[1, 2, 3] = 1
    phase = tmp_path / "phase.png"; Image.fromarray(image).save(phase)
    visual_manifest = tmp_path / "visual.json"; build_run_manifest(spec, {0: phase}, visual_manifest)
    policy_manifest = tmp_path / "collision.json"; build_collision_policy(spec, visual_manifest, policy_manifest)
    catalog_manifest = tmp_path / "collision_catalog.json"
    build_collision_catalog_manifest(((spec, policy_manifest),), catalog_manifest)
    catalog = ExactDocumentCollisionPolicyCatalog.from_catalog_manifest(catalog_manifest)
    assert catalog.require(spec).mask_phase(0)[1, 2]
    policy_manifest.write_text("{}", encoding="utf-8")
    with pytest.raises(LookupError, match="checksum"):
        ExactDocumentCollisionPolicyCatalog.from_catalog_manifest(catalog_manifest)


def test_exact_alt_frame_atlas_is_checksum_bound_and_rejects_fresh_spec(tmp_path):
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    spec = ExactAltFrameSpec(identity, "BCDB", 30.0, 36.0, 400.0, 260.0, anti_alias="strong")
    record = {
        "schema": "cooltype-exact-alt-frame-measurement-v1", "measurement_contract": "Photoshop disposable paragraph-text document; rasterize duplicate layer for bounds; 15-pass binary search; minH quantized up to 1/64 px", "spec": {
            "font_identity": {"path": identity.path, "face_index": identity.face_index, "postscript_name": identity.postscript_name, "sha256": identity.sha256, "units_per_em": identity.units_per_em},
            "text": "BCDB", "font_size_pt": 30.0, "leading_pt": 36.0, "width_px": 400.0, "search_height_px": 260.0, "dpi": 72.0,
            "horizontal_scale": 100.0, "vertical_scale": 100.0, "faux_bold": False, "faux_italic": False, "tracking": 0.0, "anti_alias": "strong", "baseline_shift": 0.0,
        }, "runtime_key": list(spec.runtime_key), "measurement": {"id": "exact_alt_frame", "minH": 22.0},
    }
    source = tmp_path / "measurement.json"; source.write_text(json.dumps(record), encoding="utf-8")
    manifest = tmp_path / "atlas.json"; build_alt_frame_manifest((source,), manifest)
    atlas = ExactAltFrameAtlas.from_manifest(manifest)
    assert atlas.require(spec) == 22.0
    with pytest.raises(LookupError, match="no exact"):
        atlas.require(ExactAltFrameSpec(identity, "CDB", 30.0, 36.0, 400.0, 260.0, anti_alias="strong"))
    source.write_text("{}", encoding="utf-8")
    with pytest.raises(LookupError, match="checksum"):
        ExactAltFrameAtlas.from_manifest(manifest)


def test_exact_document_catalog_manifest_is_checksum_bound(tmp_path):
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    spec = ExactDocumentRunSpec(identity, "strong", 30.0, 72.0, "BCDB", 4, 3, 1, 2, phase_count=1)
    image = np.zeros((3, 4, 4), dtype=np.uint8); path = tmp_path / "phase.png"; Image.fromarray(image).save(path)
    run_manifest = tmp_path / "run.json"; build_run_manifest(spec, {0: path}, run_manifest)
    catalog_manifest = tmp_path / "catalog.json"; build_catalog_manifest(((spec, run_manifest),), catalog_manifest)
    assert ExactDocumentRunAtlasCatalog.from_catalog_manifest(catalog_manifest).require(spec).alpha_phase(0).shape == (3, 4)
    run_manifest.write_text("{}", encoding="utf-8")
    with pytest.raises(LookupError, match="checksum"):
        ExactDocumentRunAtlasCatalog.from_catalog_manifest(catalog_manifest)


def test_context_capture_resume_is_checksum_bound_and_builds_runtime_manifest(monkeypatch, tmp_path):
    base = _atlas_spec()
    spec = ContextTokenAtlasSpec(
        base.font_identity, base.anti_alias, base.font_size_pt, base.dpi, base.phase_count,
        base.phase_tie_policy, base.anchor_x, base.anchor_y, base.tile_width, base.tile_height,
        base.crop, base.document_geometry_verified, 0.2,
    )
    keys = (ContextTokenKey("", "A", "B"), ContextTokenKey("C", "D", "A"))
    request = ContextTokenCaptureRequest(spec, keys, phase_rows=1)
    calls, anchors, strokes = [], [], []

    def fake_capture(path, _font, _size, _dpi, _aa, samples, **kwargs):
        calls.append(samples)
        anchors.append(kwargs["anchor_y"])
        strokes.append(kwargs["stroke_px"])
        height = kwargs["phase_rows"] * kwargs["tile_height"]
        width = kwargs["tile_width"]
        Image.fromarray(np.zeros((height, width, 4), dtype=np.uint8)).save(path)

    monkeypatch.setattr(capture_module, "capture_context_token_phase_grid", fake_capture)
    assert not complete(build_capture_manifest(request), tmp_path)
    manifest = capture_module.capture_or_resume(request, tmp_path)
    assert calls == [("AB",), ("AB",), ("CDA",), ("CDA",)]
    assert anchors == [spec.anchor_y + 0.2] * 4
    assert strokes == [spec.stroke_px] * 4
    assert complete(manifest, tmp_path)
    capture_module.capture_or_resume(request, tmp_path)
    assert calls == [("AB",), ("AB",), ("CDA",), ("CDA",)]

    runtime_path = tmp_path / "runtime.json"
    build_runtime_manifest(tmp_path, runtime_path)
    atlas = ContextTokenPhaseAtlas.from_manifest(spec, runtime_path)
    assert atlas.tokens == frozenset(keys)
    (tmp_path / "token_0000_phase_0000.png").write_bytes(b"changed")
    with pytest.raises(LookupError, match="incomplete or corrupted"):
        build_runtime_manifest(tmp_path, runtime_path)


def test_context_capture_recovers_once_then_resumes_the_failed_chunk(monkeypatch, tmp_path):
    spec = _atlas_spec(); request = ContextTokenCaptureRequest(spec, (ContextTokenKey("", "A", ""),), phase_rows=2)
    attempts, restarts = [], []

    def flaky(path, _font, _size, _dpi, _aa, _samples, **kwargs):
        attempts.append(kwargs["phase_start"])
        if len(attempts) == 1:
            raise RuntimeError("COM unavailable")
        Image.fromarray(np.zeros((kwargs["phase_rows"] * kwargs["tile_height"], kwargs["tile_width"], 4), dtype=np.uint8)).save(path)

    monkeypatch.setattr(capture_module, "capture_context_token_phase_grid", flaky)
    monkeypatch.setattr(capture_module, "restart_photoshop", lambda: restarts.append(True))
    assert capture_module.complete(capture_module.capture_or_resume(request, tmp_path), tmp_path)
    assert attempts == [0, 0]
    assert restarts == [True]
