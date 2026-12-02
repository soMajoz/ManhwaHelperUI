import numpy as np
import pytest
from PIL import Image
from fontTools.ttLib import TTFont

from experiments.exact_glyph_atlas_renderer import ExactGlyphAtlasRenderer
from experiments.exact_glyph_phase_atlas import ExactGlyphPhaseAtlas, ExactGlyphPhaseAtlasCatalog, ExactGlyphPhaseAtlasSpec, build_manifest
from experiments.local_cooltype_api import LocalTextSpec
from experiments.midas_style_aware_holdout import COEFFICIENTS
from experiments.preset_font_profile_catalog import engine_from_catalog


def test_exact_glyph_atlas_renderer_refuses_unknown_glyph_or_profile(tmp_path):
    engine = engine_from_catalog("tmp/preset_font_calibration/profile_catalog.json", COEFFICIENTS)
    identity = engine.font_manifest.get("ADomIno")
    font = TTFont(identity.path, lazy=True)
    try:
        cmap = font.getBestCmap() or {}; glyph_a, glyph_b = int(font.getGlyphID(cmap[ord("A")])), int(font.getGlyphID(cmap[ord("B")]))
    finally:
        font.close()
    profile = ExactGlyphPhaseAtlasSpec(identity, "smooth", 20.0, 72.0, 100.0, 100.0, False, False, 0.0, (glyph_a,))
    image = np.zeros((70 * 64, 80, 4), dtype=np.uint8); image[:, :, 3] = 1
    path = tmp_path / "grid.png"; Image.fromarray(image).save(path)
    manifest = tmp_path / "atlas.json"; build_manifest(profile, path, manifest)
    renderer = ExactGlyphAtlasRenderer(engine, ExactGlyphPhaseAtlasCatalog((ExactGlyphPhaseAtlas.from_manifest(profile, manifest),)), profile)
    assert renderer.evaluate(LocalTextSpec("A", "ADomIno", 20.0, 260.0, 24.0, anti_alias="smooth")).visual_alpha.any()
    with pytest.raises(LookupError, match="incomplete"):
        renderer.evaluate(LocalTextSpec("B", "ADomIno", 20.0, 260.0, 24.0, anti_alias="smooth"))
    with pytest.raises(LookupError, match="exact raster profile"):
        renderer.evaluate(LocalTextSpec("A", "ADomIno", 21.0, 260.0, 24.0, anti_alias="smooth"))
