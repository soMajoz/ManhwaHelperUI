from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional


MODEL_VERSION = 2
MODEL_PATH = Path(__file__).resolve().parent / "data" / "text_form_candidate_ranker_v2_wide.json"
MODEL_CANDIDATE_PATHS = [
    MODEL_PATH,
    Path(__file__).resolve().parent / "data" / "text_form_candidate_ranker_v1.json",
]

_MODEL_CACHE: Optional[Dict[str, Any]] = None
_MODEL_CACHE_MTIME: Optional[tuple[str, float]] = None


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        value = float(value)
    except Exception:
        return default
    if not math.isfinite(value):
        return default
    return value


def _dot(weights: List[float], values: List[float]) -> float:
    total = 0.0
    for weight, value in zip(weights, values):
        total += float(weight) * float(value)
    return total


def load_ranker_model() -> Optional[Dict[str, Any]]:
    global _MODEL_CACHE, _MODEL_CACHE_MTIME

    for path in MODEL_CANDIDATE_PATHS:
        if not path.exists():
            continue

        try:
            mtime = path.stat().st_mtime
        except Exception:
            continue

        cache_key = (str(path), float(mtime))
        if _MODEL_CACHE is not None and _MODEL_CACHE_MTIME == cache_key:
            return _MODEL_CACHE

        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue

        version = int(data.get("version", -1))
        if version not in (1, 2):
            continue

        _MODEL_CACHE = data
        _MODEL_CACHE_MTIME = cache_key
        return data

    _MODEL_CACHE = None
    _MODEL_CACHE_MTIME = None
    return None


def score_candidate(model_bundle: Optional[Dict[str, Any]], class_name: str, features: Dict[str, Any]) -> Optional[float]:
    if not model_bundle:
        return None

    class_models = model_bundle.get("class_models", {})
    model = class_models.get(class_name)
    if not isinstance(model, dict):
        model = class_models.get("_default")
        if not isinstance(model, dict):
            return None

    feature_names = list(model.get("feature_names", []))
    means = list(model.get("feature_means", []))
    scales = list(model.get("feature_scales", []))
    weights = list(model.get("weights", []))
    bias = _safe_float(model.get("bias", 0.0))

    if not feature_names or len(feature_names) != len(weights):
        return None

    values: List[float] = []
    for idx, name in enumerate(feature_names):
        raw = _safe_float(features.get(name, 0.0))
        mean = _safe_float(means[idx] if idx < len(means) else 0.0)
        scale = _safe_float(scales[idx] if idx < len(scales) else 1.0, default=1.0)
        if abs(scale) < 1e-8:
            scale = 1.0
        values.append((raw - mean) / scale)

    return bias + _dot(weights, values)
