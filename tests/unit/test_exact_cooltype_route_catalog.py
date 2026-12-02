from dataclasses import replace

import pytest

from experiments.exact_alt_frame_atlas import ExactAltFrameSpec
from experiments.exact_cooltype_route_catalog import ExactCoolTypeRoute, ExactCoolTypeRouteCatalog
from experiments.exact_document_run_atlas import ExactDocumentRunSpec
from experiments.local_cooltype_api import FontFaceIdentity
from utils.font_registry import get_font_path


class _Engine:
    def evaluate(self, run, phase, frame):
        return (run.text, phase, frame.text)


def test_complete_route_catalog_routes_only_exact_known_run():
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    run = ExactDocumentRunSpec(identity, "strong", 30.0, 72.0, "AB", 400, 260, 80, 150)
    frame = ExactAltFrameSpec(identity, "AB", 30.0, 36.0, 400.0, 260.0, anti_alias="strong")
    catalog = ExactCoolTypeRouteCatalog(_Engine(), (ExactCoolTypeRoute(run, frame),))
    assert catalog.evaluate(run, 17) == ("AB", 17, "AB")
    with pytest.raises(LookupError, match="no complete"):
        catalog.evaluate(replace(run, text="ABA"), 17)


def test_complete_route_catalog_rejects_mismatched_frame():
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    run = ExactDocumentRunSpec(identity, "strong", 30.0, 72.0, "AB", 400, 260, 80, 150)
    frame = ExactAltFrameSpec(identity, "AB", 30.0, 36.0, 400.0, 260.0, anti_alias="crisp")
    with pytest.raises(LookupError, match="different typography"):
        ExactCoolTypeRouteCatalog(_Engine(), (ExactCoolTypeRoute(run, frame),))


def test_complete_route_catalog_lifecycle_lookup_requires_the_measured_frame():
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    run = ExactDocumentRunSpec(identity, "strong", 30.0, 72.0, "AB", 400, 260, 80, 150)
    frame = ExactAltFrameSpec(identity, "AB", 30.0, 36.0, 400.0, 260.0, anti_alias="strong")
    catalog = ExactCoolTypeRouteCatalog(_Engine(), (ExactCoolTypeRoute(run, frame),))
    assert catalog.require_route(run, frame).run == run
    other_frame = ExactAltFrameSpec(identity, "AB", 30.0, 36.0, 400.0, 261.0, anti_alias="strong")
    with pytest.raises(LookupError, match="different typography"):
        catalog.require_route(run, other_frame)
