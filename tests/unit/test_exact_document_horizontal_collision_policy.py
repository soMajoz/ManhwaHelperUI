import numpy as np
import pytest
from PIL import Image

from experiments.exact_document_horizontal_collision_catalog import ExactDocumentHorizontalCollisionPolicyCatalog, build_collision_catalog_manifest
from experiments.exact_document_horizontal_collision_policy import ExactDocumentHorizontalCollisionPolicy, build_collision_policy
from experiments.exact_document_horizontal_phase_atlas import ExactDocumentHorizontalPhaseAtlas, ExactDocumentHorizontalPhaseAtlasCatalog, build_manifest as build_horizontal_manifest
from experiments.exact_document_run_atlas import ExactDocumentRunSpec
from experiments.exact_document_run_backend import ExactDocumentRunBackend
from experiments.local_cooltype_api import FontFaceIdentity
from utils.font_registry import get_font_path


def test_horizontal_collision_policy_is_binary_and_checksum_bound(tmp_path):
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    spec = ExactDocumentRunSpec(identity, "strong", 30.0, 72.0, "BCDB", 4, 3, 1, 2, phase_count=2)
    image = np.zeros((3, 8, 4), dtype=np.uint8); image[1, 2, 3] = 1; image[2, 6, 3] = 9
    strip = tmp_path / "strip.png"; Image.fromarray(image).save(strip)
    visual = tmp_path / "visual.json"; build_horizontal_manifest(spec, ((0, strip),), visual)
    policy_manifest = tmp_path / "collision.json"; build_collision_policy(spec, visual, policy_manifest)
    policy = ExactDocumentHorizontalCollisionPolicy.from_manifest(spec, policy_manifest)
    assert policy.mask_phase(0)[1, 2] and policy.mask_phase(1)[2, 2]
    visual_atlas = ExactDocumentHorizontalPhaseAtlas.from_manifest(spec, visual)
    backend = ExactDocumentRunBackend(ExactDocumentHorizontalPhaseAtlasCatalog((visual_atlas,)), (policy,))
    assert backend.collision_mask(spec, 1)[2, 2]
    (tmp_path / "collision_chunks" / "chunk_0000.png").write_bytes(b"corrupt")
    with pytest.raises(LookupError, match="checksum"):
        ExactDocumentHorizontalCollisionPolicy.from_manifest(spec, policy_manifest)


def test_horizontal_collision_catalog_is_checksum_bound_and_fail_closed(tmp_path):
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    spec = ExactDocumentRunSpec(identity, "strong", 30.0, 72.0, "BCDB", 4, 3, 1, 2, phase_count=1)
    image = np.zeros((3, 4, 4), dtype=np.uint8); image[1, 2, 3] = 255
    strip = tmp_path / "strip.png"; Image.fromarray(image).save(strip)
    visual = tmp_path / "visual.json"; build_horizontal_manifest(spec, ((0, strip),), visual)
    policy = tmp_path / "collision.json"; build_collision_policy(spec, visual, policy)
    catalog_path = tmp_path / "catalog.json"; build_collision_catalog_manifest(((spec, policy),), catalog_path)
    catalog = ExactDocumentHorizontalCollisionPolicyCatalog.from_catalog_manifest(catalog_path)
    assert catalog.require(spec).mask_phase(0)[1, 2]
    backend = ExactDocumentRunBackend(ExactDocumentHorizontalPhaseAtlasCatalog((ExactDocumentHorizontalPhaseAtlas.from_manifest(spec, visual),)), catalog)
    assert backend.collision_mask(spec, 0)[1, 2]
    unknown = ExactDocumentRunSpec(identity, "strong", 30.0, 72.0, "CDB", 4, 3, 1, 2, phase_count=1)
    with pytest.raises(LookupError, match="no measured"):
        backend.collision_mask(unknown, 0)
    policy.write_bytes(b"corrupt")
    with pytest.raises(LookupError, match="checksum"):
        ExactDocumentHorizontalCollisionPolicyCatalog.from_catalog_manifest(catalog_path)
