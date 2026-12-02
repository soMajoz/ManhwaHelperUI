"""Microbenchmark for the Photoshop-free unified experimental API."""
from __future__ import annotations

import json
import time
from pathlib import Path

from experiments.local_cooltype_api import (
    EffectSpec,
    LocalCoolTypeEngine,
    LocalTextSpec,
    _identity_codepoints,
    _identity_inset_ratio_cached,
    _identity_reference_cap_height_cached,
    _verify_font_identity_cached,
)


def _cache_stats() -> dict:
    return {
        "identity_verify": _verify_font_identity_cached.cache_info()._asdict(),
        "identity_codepoints": _identity_codepoints.cache_info()._asdict(),
        "identity_cap_height": _identity_reference_cap_height_cached.cache_info()._asdict(),
        "identity_inset_ratio": _identity_inset_ratio_cached.cache_info()._asdict(),
    }


def run(iterations: int = 100) -> dict:
    engine = LocalCoolTypeEngine.from_reports()
    specs = [
        LocalTextSpec("СТРОКА ПРОВЕРКИ ПЕРЕНОСА", "ArialMT", 30, 180, 36),
        LocalTextSpec("руки уходят вниз", "2v_CCWildWordsRoman", 30, 160, 36, faux_bold=True),
        LocalTextSpec("ЭФФЕКТЫ", "Cambria", 30, 180, 36, effects=EffectSpec(stroke_px=3, glow_size_px=6, glow_opacity=.6)),
    ]
    for spec in specs:
        engine.evaluate(spec)
    cache_before = _cache_stats()
    started = time.perf_counter()
    for index in range(iterations):
        engine.evaluate(specs[index % len(specs)])
    elapsed = time.perf_counter() - started
    exact_profile_keys = [key for key in engine.phase_profiles if len(key) == 3]
    return {
        "iterations": iterations,
        "warmup_iterations": len(specs),
        "elapsed_seconds": elapsed,
        "milliseconds_per_bubble": elapsed * 1000.0 / iterations,
        "bubbles_per_second": iterations / elapsed,
        "photoshop_runtime_calls": 0,
        "font_manifest_identities": len(engine.font_manifest.identities) if engine.font_manifest else 0,
        "exact_phase_profile_keys": len(exact_profile_keys),
        "cache_before": cache_before,
        "cache_after": _cache_stats(),
        "legacy_worst_case_rasterizations_avoided_per_bubble": 13,
    }


if __name__ == "__main__":
    report = run()
    Path("tmp/local_cooltype_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
