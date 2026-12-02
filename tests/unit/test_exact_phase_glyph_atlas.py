import json
from types import SimpleNamespace
import numpy as np
import pytest
from PIL import Image

from experiments.chunked_glyph_atlas_capture import AtlasCaptureRequest, build_manifest
from experiments.exact_phase_glyph_atlas import ChunkedExactPhaseGlyphAtlas, ExactGlyphAtlasSpec, ExactPhaseGlyphAtlas, ExactPhaseGlyphAtlasCatalog, PhaseRangeGlyphAtlas, build_catalog_manifest, build_phase_range_manifest, compose_simple_shaped_text, require_complete_catalog
from experiments.local_cooltype_api import FontFaceIdentity
from utils.font_registry import get_font_path


def _atlas() -> ExactPhaseGlyphAtlas:
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    spec = ExactGlyphAtlasSpec(identity, "strong", 30.0, 72.0, "fixture.png", "AB", phase_count=2, tile_width=2, tile_height=2)
    image = np.arange(16, dtype=np.uint8).reshape(4, 4)
    return ExactPhaseGlyphAtlas(spec, image)


def test_exact_phase_atlas_returns_the_addressed_alpha_tile():
    atlas = _atlas()
    assert atlas.alpha_tile("B", 1).tolist() == [[10, 11], [14, 15]]
    assert atlas.recompose_grid().tolist() == np.arange(16, dtype=np.uint8).reshape(4, 4).tolist()


def test_exact_phase_atlas_refuses_missing_glyph_and_phase():
    atlas = _atlas()
    with pytest.raises(LookupError, match="not calibrated"):
        atlas.alpha_tile("C", 0)
    with pytest.raises(LookupError, match="Phase"):
        atlas.alpha_tile("A", 2)


def test_phase_range_atlas_requires_contiguous_full_coverage(tmp_path):
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    spec = ExactGlyphAtlasSpec(identity, "strong", 30.0, 72.0, "ranges", "A", phase_count=4, tile_width=2, tile_height=2, phase_tie_policy="half_up")
    first = np.arange(8, dtype=np.uint8).reshape(4, 2)
    second = np.arange(8, 16, dtype=np.uint8).reshape(4, 2)
    atlas = PhaseRangeGlyphAtlas(spec, ((0, first), (2, second)))
    assert atlas.runtime_key[-4:] == ("horizontal_phase_count", "4", "phase_tie_policy", "half_up")
    assert atlas.alpha_tile("A", 3).tolist() == [[12, 13], [14, 15]]
    assert atlas.compose_point_glyphs([("A", 20.25, 50.0)], 4, 4).tolist() == [[4, 5, 0, 0], [6, 7, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    assert atlas.compose_point_glyphs([("A", 20.125, 50.0)], 4, 4).tolist() == [[4, 5, 0, 0], [6, 7, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    with pytest.raises(LookupError, match="incomplete"):
        PhaseRangeGlyphAtlas(spec, ((0, first),))

    first_path, second_path = tmp_path / "first.png", tmp_path / "second.png"
    first_rgba = np.zeros((4, 2, 4), dtype=np.uint8); first_rgba[:, :, 3] = first
    second_rgba = np.zeros((4, 2, 4), dtype=np.uint8); second_rgba[:, :, 3] = second
    Image.fromarray(first_rgba).save(first_path); Image.fromarray(second_rgba).save(second_path)
    assert PhaseRangeGlyphAtlas.from_png_ranges(spec, ((0, first_path), (2, second_path))).alpha_tile("A", 3).tolist() == [[12, 13], [14, 15]]
    report = build_phase_range_manifest(spec, ((0, first_path), (2, second_path)), tmp_path / "range.json")
    assert report["runtime_key"][-4:] == ["horizontal_phase_count", "4", "phase_tie_policy", "half_up"]
    assert PhaseRangeGlyphAtlas.from_manifest(spec, tmp_path / "range.json").alpha_tile("A", 3).tolist() == [[12, 13], [14, 15]]
    atom = SimpleNamespace(start_idx=0, end_idx=1, glyphs=[object()], advance_px=2.0)
    assert compose_simple_shaped_text("A", [atom], {"A": atlas}, start_x=20.0, baseline_y=50.0, width=4, height=4)[0, 0] == 0
    space = SimpleNamespace(start_idx=0, end_idx=1, glyphs=[object()], advance_px=2.0)
    assert not np.any(compose_simple_shaped_text(" ", [space], {}, start_x=20.0, baseline_y=50.0, width=4, height=4))
    complex_atom = SimpleNamespace(start_idx=0, end_idx=2, glyphs=[object()], advance_px=2.0)
    with pytest.raises(LookupError, match="complex"):
        compose_simple_shaped_text("AA", [complex_atom], {"A": atlas}, start_x=20.0, baseline_y=50.0, width=4, height=4)
    offset_atom = SimpleNamespace(start_idx=0, end_idx=1, glyphs=[SimpleNamespace(x_offset=1.0, y_offset=0.0)], advance_px=2.0)
    with pytest.raises(LookupError, match="positioned"):
        compose_simple_shaped_text("A", [offset_atom], {"A": atlas}, start_x=20.0, baseline_y=50.0, width=4, height=4)
    b_spec = ExactGlyphAtlasSpec(identity, "sharp", 30.0, 72.0, "ranges", "B", phase_count=4, tile_width=2, tile_height=2)
    b_atlas = PhaseRangeGlyphAtlas(b_spec, ((0, first), (2, second)))
    atoms = [SimpleNamespace(start_idx=0, end_idx=1, glyphs=[object()], advance_px=2.0), SimpleNamespace(start_idx=1, end_idx=2, glyphs=[object()], advance_px=2.0)]
    with pytest.raises(LookupError, match="incompatible"):
        compose_simple_shaped_text("AB", atoms, {"A": atlas, "B": b_atlas}, start_x=20.0, baseline_y=50.0, width=4, height=4)


def test_chunked_exact_atlas_loads_complete_chunks_without_renderer_fallback(tmp_path):
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    manifest = build_manifest(AtlasCaptureRequest(identity, "strong", 30.0, 72.0, "ABC", 2))
    for chunk in manifest["chunks"]:
        width = chunk["expected_shape"][1]
        image = np.zeros((4480, width, 4), dtype=np.uint8)
        image[0, :, 3] = chunk["index"] + 1
        Image.fromarray(image).save(tmp_path / chunk["image_file"])
        chunk["status"] = "complete"
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    atlas = ChunkedExactPhaseGlyphAtlas.from_directory(tmp_path)
    assert atlas.glyphs == frozenset("ABC")
    assert int(atlas.alpha_tile("C", 0)[0, 0]) == 2
    with pytest.raises(LookupError, match="not calibrated"):
        atlas.alpha_tile("Z", 0)


def test_atlas_catalog_combines_disjoint_sessions_with_same_exact_key(tmp_path):
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    roots = []
    for name, glyphs, marker in (("first", "A", 41), ("second", "B", 99)):
        root = tmp_path / name
        root.mkdir()
        manifest = build_manifest(AtlasCaptureRequest(identity, "strong", 30.0, 72.0, glyphs, 1))
        chunk = manifest["chunks"][0]
        image = np.zeros((4480, 80, 4), dtype=np.uint8)
        image[0, :, 3] = marker
        Image.fromarray(image).save(root / chunk["image_file"])
        chunk["status"] = "complete"
        (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        roots.append(root)
    catalog = ExactPhaseGlyphAtlasCatalog.from_directories(roots)
    assert catalog.glyphs == frozenset("AB")
    assert int(catalog.alpha_tile("A", 0)[0, 0]) == 41
    assert int(catalog.alpha_tile("B", 0)[0, 0]) == 99
    catalog.require_text_coverage("ABBA")
    with pytest.raises(LookupError, match="no calibrated"):
        catalog.require_text_coverage("AZ")
    composed = catalog.compose_point_glyphs([("A", 20.0, 50.0)], 80, 70)
    assert int(composed[0, 0]) == 41
    with pytest.raises(LookupError, match="vertical phase"):
        catalog.compose_point_glyphs([("A", 20.0, 50.5)], 80, 70)


def test_catalog_manifest_reports_missing_required_glyphs(tmp_path):
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    root = tmp_path / "atlas"
    root.mkdir()
    manifest = build_manifest(AtlasCaptureRequest(identity, "strong", 30.0, 72.0, "A", 1))
    chunk = manifest["chunks"][0]
    image = np.zeros((4480, 80, 4), dtype=np.uint8)
    Image.fromarray(image).save(root / chunk["image_file"])
    chunk["status"] = "complete"
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    report = build_catalog_manifest([root], tmp_path / "catalog.json", required_glyphs="ABC")
    assert report["glyph_count"] == 1
    assert report["missing_required_glyphs"] == "BC"
    assert not report["complete_for_required_glyphs"]
    with pytest.raises(LookupError, match="incomplete"):
        require_complete_catalog(tmp_path / "catalog.json")


def test_complete_catalog_gate_rebuilds_sources_and_rejects_stale_inventory(tmp_path):
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    root = tmp_path / "atlas"
    root.mkdir()
    manifest = build_manifest(AtlasCaptureRequest(identity, "strong", 30.0, 72.0, "AB", 2))
    chunk = manifest["chunks"][0]
    Image.fromarray(np.zeros((4480, 160, 4), dtype=np.uint8)).save(root / chunk["image_file"])
    chunk["status"] = "complete"
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    catalog_path = tmp_path / "catalog.json"
    build_catalog_manifest([root], catalog_path, required_glyphs="AB")

    loaded = require_complete_catalog(catalog_path)
    assert loaded.glyphs == frozenset("AB")

    report = json.loads(catalog_path.read_text(encoding="utf-8"))
    assert report["source_directories"] == ["atlas"]
    report["glyph_count"] = 999
    catalog_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="inventory"):
        require_complete_catalog(catalog_path)
