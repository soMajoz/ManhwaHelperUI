import numpy as np
import pytest
from PIL import Image

from experiments.exact_glyph_phase_atlas import ExactGlyphPhaseAtlas, ExactGlyphPhaseAtlasCatalog, ExactGlyphPhaseAtlasSpec, build_manifest, compare_independent_phase_grid
from experiments.local_cooltype_api import FontFaceIdentity
from utils.font_registry import get_font_path


def _spec():
    return ExactGlyphPhaseAtlasSpec(FontFaceIdentity.from_file(get_font_path("ArialMT")), "smooth", 20.0, 72.0, 85.0, 100.0, False, True, 0.0, (7, 9), phase_count=4, tile_width=3, tile_height=2, tile_left=1, tile_baseline=1)


def _grid(spec):
    image = np.zeros((spec.tile_height * spec.phase_count, spec.tile_width * len(spec.glyph_ids), 4), dtype=np.uint8)
    for phase in range(spec.phase_count):
        for column, glyph_id in enumerate(spec.glyph_ids):
            image[phase * spec.tile_height:(phase + 1) * spec.tile_height, column * spec.tile_width:(column + 1) * spec.tile_width, 3] = phase * 10 + glyph_id
    return image


def test_exact_glyph_atlas_is_checksum_bound_complete_and_fail_closed(tmp_path):
    spec = _spec(); image = tmp_path / "grid.png"; Image.fromarray(_grid(spec)).save(image)
    manifest = tmp_path / "atlas.json"; build_manifest(spec, image, manifest)
    atlas = ExactGlyphPhaseAtlas.from_manifest(spec, manifest)
    assert np.all(atlas.alpha_tile(9, 3) == 39)
    reference = tmp_path / "independent.png"; Image.fromarray(_grid(spec)[4:6]).save(reference)
    assert compare_independent_phase_grid(reference, atlas, 2)["mismatches"] == 0
    with pytest.raises(LookupError, match="glyph ID"):
        atlas.alpha_tile(8, 0)
    with pytest.raises(LookupError, match="phase"):
        atlas.alpha_tile(7, 4)
    image.write_bytes(b"corrupt")
    with pytest.raises(LookupError, match="checksum"):
        ExactGlyphPhaseAtlas.from_manifest(spec, manifest)


def test_exact_glyph_atlas_catalog_requires_profile_and_every_requested_glyph(tmp_path):
    spec = _spec(); image = tmp_path / "grid.png"; Image.fromarray(_grid(spec)).save(image)
    manifest = tmp_path / "atlas.json"; build_manifest(spec, image, manifest)
    catalog = ExactGlyphPhaseAtlasCatalog((ExactGlyphPhaseAtlas.from_manifest(spec, manifest),))
    assert catalog.require(spec, (7, 9)).alpha_tile(7, 0).shape == (2, 3)
    with pytest.raises(LookupError, match="incomplete"):
        catalog.require(spec, (7, 8))
    other = ExactGlyphPhaseAtlasSpec(spec.font_identity, "strong", 20.0, 72.0, 85.0, 100.0, False, True, 0.0, (7,), phase_count=4, tile_width=3, tile_height=2, tile_left=1, tile_baseline=1)
    with pytest.raises(LookupError, match="no glyph atlas"):
        catalog.require(other, (7,))


def test_exact_glyph_atlas_catalog_composes_disjoint_incremental_parts(tmp_path):
    first = _spec()
    second = ExactGlyphPhaseAtlasSpec(first.font_identity, "smooth", 20.0, 72.0, 85.0, 100.0, False, True, 0.0, (11,), phase_count=4, tile_width=3, tile_height=2, tile_left=1, tile_baseline=1)
    paths = []
    for name, spec in (("first", first), ("second", second)):
        image = tmp_path / f"{name}.png"; Image.fromarray(_grid(spec)).save(image)
        manifest = tmp_path / f"{name}.json"; build_manifest(spec, image, manifest)
        paths.append((spec, manifest))
    catalog = ExactGlyphPhaseAtlasCatalog(tuple(ExactGlyphPhaseAtlas.from_manifest(spec, manifest) for spec, manifest in paths))
    merged = catalog.require(first, (7, 9, 11))
    assert int(merged.alpha_tile(11, 2)[0, 0]) == 31
    with pytest.raises(LookupError, match="incomplete"):
        catalog.require(first, (12,))


def test_exact_glyph_atlas_catalog_rejects_conflicting_incremental_parts(tmp_path):
    spec = _spec(); image = tmp_path / "grid.png"; Image.fromarray(_grid(spec)).save(image)
    manifest = tmp_path / "atlas.json"; build_manifest(spec, image, manifest)
    atlas = ExactGlyphPhaseAtlas.from_manifest(spec, manifest)
    with pytest.raises(ValueError, match="repeats a measured glyph"):
        ExactGlyphPhaseAtlasCatalog((atlas, atlas))
