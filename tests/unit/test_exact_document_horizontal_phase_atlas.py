import numpy as np
import pytest
from PIL import Image

from experiments.exact_document_horizontal_phase_atlas import ExactDocumentHorizontalPhaseAtlas, ExactDocumentHorizontalPhaseAtlasCatalog, build_catalog_manifest, build_manifest, compare_independent_phase
from experiments.exact_document_run_atlas import ExactDocumentRunSpec
from experiments.exact_document_run_atlas import ExactDocumentRunAtlas, ExactDocumentRunAtlasCatalog, build_manifest as build_run_manifest
from experiments.exact_document_run_backend import ExactDocumentRunBackend
from experiments.local_cooltype_api import FontFaceIdentity
from utils.font_registry import get_font_path


def test_horizontal_phase_atlas_requires_complete_checksum_bound_slots(tmp_path):
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    spec = ExactDocumentRunSpec(identity, "strong", 30.0, 72.0, "BCDB", 4, 3, 1, 2, phase_count=4)
    paths = []
    for start in (0, 2):
        image = np.zeros((3, 8, 4), dtype=np.uint8)
        image[:, :4, 3] = start + 1; image[:, 4:, 3] = start + 2
        path = tmp_path / f"chunk_{start}.png"; Image.fromarray(image).save(path); paths.append((start, path))
    manifest = tmp_path / "atlas.json"; build_manifest(spec, tuple(paths), manifest)
    atlas = ExactDocumentHorizontalPhaseAtlas.from_manifest(spec, manifest)
    assert int(atlas.alpha_phase(3)[0, 0]) == 4
    reference = tmp_path / "reference.png"; Image.fromarray(np.dstack([np.zeros((3, 4), dtype=np.uint8)] * 3 + [atlas.alpha_phase(3)])).save(reference)
    assert compare_independent_phase(reference, atlas, 3)["mismatches"] == 0
    paths[0][1].write_bytes(b"corrupt")
    with pytest.raises(LookupError, match="checksum"):
        ExactDocumentHorizontalPhaseAtlas.from_manifest(spec, manifest)


def test_horizontal_phase_atlas_rejects_missing_phase(tmp_path):
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    spec = ExactDocumentRunSpec(identity, "strong", 30.0, 72.0, "BCDB", 4, 3, 1, 2, phase_count=3)
    with pytest.raises(LookupError, match="cover"):
        ExactDocumentHorizontalPhaseAtlas(spec, ((0, np.zeros((3, 8), dtype=np.uint8)),))


def test_horizontal_phase_atlas_keeps_one_strip_per_chunk_in_memory(tmp_path):
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    spec = ExactDocumentRunSpec(identity, "strong", 30.0, 72.0, "BCDB", 4, 3, 1, 2, phase_count=2)
    atlas = ExactDocumentHorizontalPhaseAtlas(spec, ((0, np.zeros((3, 8), dtype=np.uint8)),))
    assert atlas._owners[0][0] is atlas._owners[1][0]


def test_horizontal_manifest_with_declared_fallback_requires_chain_record(tmp_path):
    base = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    fallback = FontFaceIdentity.from_file("experiments/assets/fonts/KozGoPr6N-Regular.otf")
    spec = ExactDocumentRunSpec(base, "strong", 30.0, 72.0, "A漢B", 4, 3, 1, 2, phase_count=1, fallback_identities=(fallback,))
    image = np.zeros((3, 4, 4), dtype=np.uint8); phase = tmp_path / "phase.png"; Image.fromarray(image).save(phase)
    with pytest.raises(LookupError, match="fallback-chain"):
        build_manifest(spec, ((0, phase),), tmp_path / "run.json")


def test_horizontal_phase_catalog_works_with_exact_run_backend(tmp_path):
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    spec = ExactDocumentRunSpec(identity, "strong", 30.0, 72.0, "BCDB", 4, 3, 1, 2, phase_count=2)
    image = np.zeros((3, 8, 4), dtype=np.uint8); image[:, :4, 3] = 11; image[:, 4:, 3] = 12
    path = tmp_path / "chunk.png"; Image.fromarray(image).save(path)
    manifest = tmp_path / "horizontal.json"; build_manifest(spec, ((0, path),), manifest)
    backend = ExactDocumentRunBackend(ExactDocumentHorizontalPhaseAtlasCatalog((ExactDocumentHorizontalPhaseAtlas.from_manifest(spec, manifest),)))
    assert int(backend.visual_alpha(spec, 1)[0, 0]) == 12


def test_horizontal_phase_catalog_manifest_is_checksum_bound(tmp_path):
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    spec = ExactDocumentRunSpec(identity, "strong", 30.0, 72.0, "BCDB", 4, 3, 1, 2, phase_count=1)
    image = np.zeros((3, 4, 4), dtype=np.uint8); phase = tmp_path / "phase.png"; Image.fromarray(image).save(phase)
    run_manifest = tmp_path / "run.json"; build_manifest(spec, ((0, phase),), run_manifest)
    catalog_manifest = tmp_path / "catalog.json"; build_catalog_manifest(((spec, run_manifest),), catalog_manifest)
    assert ExactDocumentHorizontalPhaseAtlasCatalog.from_catalog_manifest(catalog_manifest).require(spec).alpha_phase(0).shape == (3, 4)
    run_manifest.write_text("{}", encoding="utf-8")
    with pytest.raises(LookupError, match="checksum"):
        ExactDocumentHorizontalPhaseAtlasCatalog.from_catalog_manifest(catalog_manifest)
