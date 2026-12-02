import json

import pytest

from experiments.exact_paragraph_run_atlas import ExactParagraphRunSpec
from experiments.exact_text_constraint_runtime import collision_key
from experiments.local_cooltype_api import FontFaceIdentity
from experiments import text_collision_profile_catalog as catalog
from utils.font_registry import get_font_path


def _spec():
    return ExactParagraphRunSpec(FontFaceIdentity.from_file(get_font_path("ArialMT")), "smooth", 20, 72, "A", 100, 100, 20, 20, 60, 60, 24, "left", phase_count=2)


def test_catalog_binds_promotion_checksum_and_loads_only_matching_base(tmp_path, monkeypatch):
    promotion = tmp_path / "promotion.json"; promotion.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(catalog, "_base_spec", lambda _: _spec())
    manifest_path = tmp_path / "catalog.json"
    manifest = catalog.build_catalog_manifest((promotion,), manifest_path)
    assert manifest["profiles"][0]["collision_key"] == collision_key(_spec())
    received = []
    monkeypatch.setattr(catalog.ExactTextConstraintRuntime, "from_promotions", classmethod(lambda cls, paths: received.append(paths) or "runtime"))
    assert catalog.load_runtime(manifest_path) == "runtime"
    assert received == [(promotion.resolve(),)]
    promotion.write_text('{"changed": true}', encoding="utf-8")
    with pytest.raises(LookupError, match="checksum"):
        catalog.load_runtime(manifest_path)


def test_catalog_rejects_a_stroked_base_profile(tmp_path, monkeypatch):
    promotion = tmp_path / "promotion.json"; promotion.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(catalog, "_base_spec", lambda _: ExactParagraphRunSpec(FontFaceIdentity.from_file(get_font_path("ArialMT")), "smooth", 20, 72, "A", 100, 100, 20, 20, 60, 60, 24, "left", stroke_px=1, phase_count=2))
    # _base_spec is the validation boundary.  Simulate its production result.
    with pytest.raises(LookupError, match="no-stroke"):
        catalog.build_catalog_manifest((promotion,), tmp_path / "catalog.json")
