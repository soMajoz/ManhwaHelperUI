# -*- coding: utf-8 -*-
"""Classify discrete support-edge corrections with validation confidence gating."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from experiments.support_function_holdout import load_font


def _label(delta: float) -> int:
    return -1 if delta < -0.25 else 1 if delta > 0.25 else 0


def predict(model, features: np.ndarray, confidence: float) -> np.ndarray:
    probabilities = model.predict_proba(features)
    indices = np.argmax(probabilities, axis=1)
    labels = model.classes_[indices].astype(np.float64)
    labels[np.max(probabilities, axis=1) < confidence] = 0.0
    return labels


def evaluate(rows, low_model=None, high_model=None, confidence: float = 1.0) -> dict:
    if low_model is None:
        low_corrections = high_corrections = np.zeros(len(rows))
    else:
        features = np.asarray([row[0] for row in rows])
        low_corrections = predict(low_model, features, confidence)
        high_corrections = predict(high_model, features, confidence)
    matches = tests = 0
    applied = 0
    for row, low_correction, high_correction in zip(rows, low_corrections, high_corrections):
        _, _, _, ref_low, ref_high, local_low, local_high = row
        predicted_low = local_low + float(low_correction)
        predicted_high = local_high + float(high_correction)
        applied += int(low_correction != 0) + int(high_correction != 0)
        for delta in (-3, -2, -1, 0, 1, 2, 3):
            low_boundary = ref_low + delta
            high_boundary = ref_high - delta
            matches += int((ref_low < low_boundary) == (predicted_low < low_boundary)); tests += 1
            matches += int((ref_high > high_boundary) == (predicted_high > high_boundary)); tests += 1
    return {"probe_agreement": matches / tests, "probe_mismatches": tests - matches, "applied_edges": applied}


def main() -> int:
    root = Path("tmp/cooltype_glyph_grid")
    train_specs = (
        ("ArialMT", "arial"),
        ("Georgia", "georgia"),
        ("Impact", "impact"),
        ("ComicSansMS", "comic"),
        ("TrebuchetMS", "trebuchet"),
    )
    train = sum((load_font(root, font, slug) for font, slug in train_specs), [])
    validation = load_font(root, "TimesNewRomanPSMT", "times")
    heldout = load_font(root, "Verdana", "verdana")
    x = np.asarray([row[0] for row in train])
    low_y = np.asarray([_label(row[1]) for row in train])
    high_y = np.asarray([_label(row[2]) for row in train])
    settings = dict(n_estimators=400, min_samples_leaf=3, max_features=0.7, class_weight="balanced", n_jobs=-1)
    low_model = ExtraTreesClassifier(**settings, random_state=2033).fit(x, low_y)
    high_model = ExtraTreesClassifier(**settings, random_state=2034).fit(x, high_y)
    confidences = tuple(np.linspace(0.5, 1.0, 21))
    selected = max(confidences, key=lambda value: (evaluate(validation, low_model, high_model, value)["probe_agreement"], value))
    report = {
        "train_fonts": [font for font, _ in train_specs],
        "validation_font": "TimesNewRomanPSMT",
        "heldout_font": "Verdana",
        "selected_confidence": selected,
        "validation_baseline": evaluate(validation),
        "validation_model": evaluate(validation, low_model, high_model, selected),
        "heldout_baseline": evaluate(heldout),
        "heldout_model": evaluate(heldout, low_model, high_model, selected),
    }
    (root / "support_direction_holdout.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
