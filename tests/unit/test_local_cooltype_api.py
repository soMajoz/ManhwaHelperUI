import numpy as np
import pytest
import json
from dataclasses import replace
from pathlib import Path

from experiments.local_cooltype_api import EffectSpec, FontFaceIdentity, FontIdentityManifest, LocalCoolTypeEngine, LocalTextSpec, MixedTextSpec, TextRunSpec, _effects, _photoshop_effect_blur_size, _verify_font_identity_cached, phase_profile_runtime_key, split_fallback_runs
from utils.font_registry import get_font_path


COEFFICIENTS = [0.0, 0.0, 0.0, 0.0, 0.75]


def test_unified_api_returns_frame_lines_and_separate_masks():
    result = LocalCoolTypeEngine(COEFFICIENTS).evaluate(
        LocalTextSpec("руки руки", "ArialMT", 30.0, 90.0, 36.0)
    )
    assert result.line_count >= 1
    assert result.frame_height > 0
    assert np.count_nonzero(result.visual_mask) > 0
    assert np.count_nonzero(result.logical_text_mask) < np.count_nonzero(result.visual_mask)


def test_centered_paragraph_ignores_terminal_horizontal_whitespace():
    engine = LocalCoolTypeEngine(COEFFICIENTS)
    trimmed = engine.evaluate(LocalTextSpec("A\rB", "ArialMT", 30.0, 200.0, 36.0))
    padded = engine.evaluate(LocalTextSpec("A \rB\t", "ArialMT", 30.0, 200.0, 36.0))
    assert padded.line_count == trimmed.line_count == 2
    assert np.array_equal(padded.visual_mask, trimmed.visual_mask)


def test_layer_effects_expand_visual_and_collision_masks_not_frame():
    engine = LocalCoolTypeEngine(COEFFICIENTS)
    plain = engine.evaluate(LocalTextSpec("СТРОКА", "ArialMT", 30.0, 240.0, 36.0))
    stroked = engine.evaluate(
        LocalTextSpec("СТРОКА", "ArialMT", 30.0, 240.0, 36.0, effects=EffectSpec(stroke_px=8.0))
    )
    assert stroked.frame_height == plain.frame_height
    assert np.count_nonzero(stroked.effects_mask) > 0
    assert np.count_nonzero(stroked.visual_mask) > np.count_nonzero(plain.visual_mask)
    assert np.count_nonzero(stroked.collision_mask) >= np.count_nonzero(stroked.logical_text_mask)


def test_shadow_and_glow_have_independent_effect_masks():
    engine = LocalCoolTypeEngine(COEFFICIENTS)
    shadow = engine.evaluate(
        LocalTextSpec(
            "СТРОКА", "ArialMT", 30.0, 240.0, 36.0,
            effects=EffectSpec(shadow_distance_px=12, shadow_angle_deg=45, shadow_size_px=4, shadow_opacity=0.8),
        )
    )
    glow = engine.evaluate(
        LocalTextSpec(
            "СТРОКА", "ArialMT", 30.0, 240.0, 36.0,
            effects=EffectSpec(glow_size_px=8, glow_spread=0.25, glow_opacity=0.7),
        )
    )
    assert np.count_nonzero(shadow.effects_mask) > 0
    assert np.count_nonzero(glow.effects_mask) > 0
    assert not np.array_equal(shadow.effects_mask, glow.effects_mask)


def test_shadow_angle_is_clipped_like_photoshop_not_wrapped():
    base = np.zeros((40, 40), dtype=np.uint8)
    base[20, 20] = 255
    common = dict(shadow_distance_px=7, shadow_size_px=0, shadow_opacity=1)
    at_negative_limit = _effects(base, EffectSpec(shadow_angle_deg=-180, **common))
    at_positive_limit = _effects(base, EffectSpec(shadow_angle_deg=180, **common))
    assert np.array_equal(_effects(base, EffectSpec(shadow_angle_deg=-270, **common)), at_negative_limit)
    assert np.array_equal(_effects(base, EffectSpec(shadow_angle_deg=270, **common)), at_positive_limit)
    assert np.array_equal(_effects(base, EffectSpec(shadow_angle_deg=359, **common)), at_positive_limit)


def test_effect_blur_radius_uses_measured_discrete_photoshop_rules():
    assert _photoshop_effect_blur_size(2, effect="shadow") == pytest.approx(0.8)
    assert _photoshop_effect_blur_size(3, effect="shadow") == pytest.approx(1.5)
    assert _photoshop_effect_blur_size(1, effect="glow") == pytest.approx(0.71)
    assert _photoshop_effect_blur_size(5, effect="glow") == pytest.approx(3.5)
    assert _photoshop_effect_blur_size(5, effect="glow", opacity=0.25) == pytest.approx(3.55)
    assert _photoshop_effect_blur_size(5, effect="glow", opacity=0.50) == pytest.approx(3.9)
    assert _photoshop_effect_blur_size(8, effect="shadow") == pytest.approx(5.92)
    assert _photoshop_effect_blur_size(10, effect="glow") == pytest.approx(7.4)


def test_mixed_style_runs_share_wrapping_and_masks():
    result = LocalCoolTypeEngine(COEFFICIENTS).evaluate_mixed(
        MixedTextSpec(
            runs=(
                TextRunSpec("БОЛЬШОЙ ", "ArialMT", 36.0, faux_bold=True),
                TextRunSpec("маленький текст", "TimesNewRomanPSMT", 20.0, faux_italic=True),
            ),
            width_px=150.0,
            leading=40.0,
            effects=EffectSpec(stroke_px=2.0),
        )
    )
    assert result.line_count >= 2
    assert result.frame_height > 40.0
    assert np.count_nonzero(result.visual_mask) > np.count_nonzero(result.logical_text_mask)


def test_fallback_is_split_by_font_cmap():
    spec = LocalTextSpec("A😀B", "ArialMT", 30.0, 200.0, 36.0, fallback_fonts=("SegoeUIEmoji",))
    runs = split_fallback_runs(spec)
    assert [run.postscript_name for run in runs] == ["ArialMT", "SegoeUIEmoji", "ArialMT"]


def test_fallback_split_preserves_exact_font_identities():
    primary = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    fallback = FontFaceIdentity.from_file(get_font_path("SegoeUIEmoji"))
    spec = LocalTextSpec(
        "A😀B", primary.postscript_name, 30.0, 200.0, 36.0,
        font_identity=primary,
        fallback_fonts=(fallback.postscript_name,),
        fallback_identities=(fallback,),
    )
    runs = split_fallback_runs(spec)
    assert [run.postscript_name for run in runs] == ["ArialMT", "SegoeUIEmoji", "ArialMT"]
    assert [run.font_identity for run in runs] == [primary, fallback, primary]


def test_fallback_identity_count_must_match_font_count():
    primary = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    with pytest.raises(ValueError):
        split_fallback_runs(
            LocalTextSpec(
                "A😀B", primary.postscript_name, 30.0, 200.0, 36.0,
                font_identity=primary,
                fallback_fonts=("SegoeUIEmoji",),
                fallback_identities=(primary, primary),
            )
        )


def test_calibrated_ratio_overrides_generic_model_for_known_font():
    engine = LocalCoolTypeEngine(COEFFICIENTS, {"ArialMT": 0.5})
    result = engine.evaluate(LocalTextSpec("A", "ArialMT", 30.0, 200.0, 36.0))
    assert result.frame_height == 15.0


def test_report_loader_exposes_measured_aa_phase_profiles():
    engine = LocalCoolTypeEngine.from_reports()
    assert len(engine.phase_profiles[("ArialMT", "strong")]) == 64
    result = engine.evaluate(LocalTextSpec("A", "ArialMT", 30.0, 200.0, 36.0, anti_alias="strong"))
    assert np.count_nonzero(result.visual_mask) > 0


def test_report_loader_uses_phase_profile_identity_sidecar():
    engine = LocalCoolTypeEngine.from_reports()
    identity = engine.font_manifest.get("Verdana")
    assert len(engine.phase_profiles[(identity.sha256, str(identity.face_index), "strong")]) == 64
    exact_key = phase_profile_runtime_key(identity, "strong", 30.0, 72.0)
    assert len(engine.phase_profiles[exact_key]) == 64


def test_font_face_identity_is_file_face_checksum_based():
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    assert identity.postscript_name == "ArialMT"
    assert identity.face_index == 0
    assert len(identity.sha256) == 64
    identity.verify_current_file()
    with pytest.raises(RuntimeError):
        replace(identity, sha256="0" * 64).verify_current_file()


def test_font_face_identity_verification_is_cached():
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    _verify_font_identity_cached.cache_clear()
    identity.verify_current_file()
    first = _verify_font_identity_cached.cache_info()
    identity.verify_current_file()
    second = _verify_font_identity_cached.cache_info()
    assert second.hits == first.hits + 1


def test_unified_api_can_use_exact_font_face_identity():
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    result = LocalCoolTypeEngine(COEFFICIENTS).evaluate(
        LocalTextSpec("A", identity.postscript_name, 30.0, 200.0, 36.0, font_identity=identity)
    )
    assert result.line_count == 1
    assert np.count_nonzero(result.visual_mask) > 0


def test_font_face_identity_rejects_mismatched_postscript_name():
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    with pytest.raises(ValueError):
        LocalCoolTypeEngine(COEFFICIENTS).evaluate(
            LocalTextSpec("A", "TimesNewRomanPSMT", 30.0, 200.0, 36.0, font_identity=identity)
        )


def test_font_face_identity_distinguishes_ttc_faces():
    cambria_ttc = Path.home() / "AppData" / "Local" / "Microsoft" / "Windows" / "Fonts" / "cambria.ttc"
    regular = FontFaceIdentity.from_file(cambria_ttc, 0)
    math = FontFaceIdentity.from_file(cambria_ttc, 1)
    assert regular.postscript_name == "Cambria"
    assert math.postscript_name == "CambriaMath"
    assert regular.cache_key != math.cache_key


def test_font_identity_manifest_loads_exact_faces(tmp_path):
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    manifest_path = tmp_path / "font_identity_manifest.json"
    manifest_path.write_text(json.dumps({"schema": "cooltype-font-identity-manifest-v1", "fonts": [{
        "label": "PrimaryArial",
        "path": identity.path,
        "face_index": identity.face_index,
        "postscript_name": identity.postscript_name,
        "sha256": identity.sha256,
        "units_per_em": identity.units_per_em,
        "font_revision": identity.font_revision,
    }]}), encoding="utf-8")
    manifest = FontIdentityManifest.from_file(manifest_path)
    assert manifest.get("PrimaryArial") == identity
    assert manifest.get("ArialMT") == identity


def test_engine_manifest_supplies_exact_identity_automatically():
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    engine = LocalCoolTypeEngine(COEFFICIENTS, font_manifest=FontIdentityManifest({"ArialMT": identity}))
    result = engine.evaluate(LocalTextSpec("A", "ArialMT", 30.0, 200.0, 36.0))
    assert result.line_count == 1
    assert np.count_nonzero(result.visual_mask) > 0


def test_engine_manifest_supplies_exact_identities_for_mixed_runs():
    arial = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    times = FontFaceIdentity.from_file(get_font_path("TimesNewRomanPSMT"))
    engine = LocalCoolTypeEngine(
        COEFFICIENTS,
        font_manifest=FontIdentityManifest({"ArialMT": arial, "TimesNewRomanPSMT": times}),
    )
    result = engine.evaluate_mixed(
        MixedTextSpec(
            runs=(TextRunSpec("A ", "ArialMT", 30.0), TextRunSpec("B", "TimesNewRomanPSMT", 30.0)),
            width_px=200.0,
            leading=36.0,
        )
    )
    assert result.line_count == 1
    assert np.count_nonzero(result.visual_mask) > 0


def test_exact_phase_profile_key_takes_priority_over_postscript_key():
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    exact_filters = [{"alpha_threshold": 7}]
    legacy_filters = [{"alpha_threshold": 3}]
    engine = LocalCoolTypeEngine(
        COEFFICIENTS,
        phase_profiles={
            ("ArialMT", "strong"): legacy_filters,
            (identity.sha256, str(identity.face_index), "strong"): exact_filters,
        },
    )
    assert engine._phase_filters("ArialMT", "strong", identity) is exact_filters
    assert engine._phase_filters("ArialMT", "strong", None) is legacy_filters


def test_strict_phase_profile_requires_exact_raster_configuration():
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    filters = [{"alpha_threshold": 7}]
    key = phase_profile_runtime_key(identity, "strong", 30.0, 72.0)
    engine = LocalCoolTypeEngine(COEFFICIENTS, phase_profiles={key: filters}, strict_phase_profiles=True)
    assert engine._phase_filters(
        "ArialMT", "strong", identity, font_size_pt=30.0, dpi=72.0,
    ) is filters
    with pytest.raises(LookupError, match="No exact CoolType phase profile"):
        engine._phase_filters(
            "ArialMT", "strong", identity, font_size_pt=31.0, dpi=72.0,
        )


def test_font_identity_manifest_rejects_duplicate_key(tmp_path):
    arial = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    times = FontFaceIdentity.from_file(get_font_path("TimesNewRomanPSMT"))
    manifest_path = tmp_path / "font_identity_manifest.json"
    manifest_path.write_text(json.dumps({"schema": "cooltype-font-identity-manifest-v1", "fonts": [
        {
            "label": "Shared",
            "path": arial.path,
            "face_index": arial.face_index,
            "postscript_name": arial.postscript_name,
            "sha256": arial.sha256,
            "units_per_em": arial.units_per_em,
        },
        {
            "label": "Shared",
            "path": times.path,
            "face_index": times.face_index,
            "postscript_name": times.postscript_name,
            "sha256": times.sha256,
            "units_per_em": times.units_per_em,
        },
    ]}), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate manifest key"):
        FontIdentityManifest.from_file(manifest_path)
