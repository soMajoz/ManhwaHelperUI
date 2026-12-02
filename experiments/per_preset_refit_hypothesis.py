"""Test whether offline per-preset re-fit helps an unknown font profile.

This is not a Photoshop-at-runtime implementation.  It is an evidence-first
simulation of the only version that could have labels: an offline calibration
job after a preset is saved, followed by local use of its frozen artifact.
Each case keeps calibration phases and evaluation phases disjoint.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.binary_fine_grid_edge_holdout import DISCOVERY, SPARSE_DISCOVERY, load_font, load_sparse_font, predict, score
from experiments.cooltype_compat_lab import GLYPH_GRID_TEXT, PHASE_COUNT, SPARSE_GLYPH_GRID_TEXT, SPARSE_PHASES
from experiments.geometry_coverage_v2 import _pixel_features
from experiments.local_cooltype_api import FontFaceIdentity
from experiments.scan_converter_ablation import render_grid
from experiments.support_function_holdout import estimate_standard_stems
from utils.font_registry import get_font_path


ROOT = Path("tmp/per_preset_refit_hypothesis_v2")
PROTOCOL_PATH = ROOT / "protocol.json"
REPORT_PATH = ROOT / "report.json"
BASE_THRESHOLD = 0.94  # Frozen before reading any target-case labels.


@dataclass(frozen=True)
class Case:
    name: str
    font_name: str
    reference: str
    kind: str  # sparse or full
    profile: str


# Fourteen target faces are absent from DISCOVERY/SPARSE_DISCOVERY.  The
# fifteenth is a distinct, previously untrained ArialMT/Smooth preset (the
# base corpus contains only ArialMT/Strong labels), so it still tests the
# trigger condition attached to a new preset.  A historical Cambria reference
# is excluded: the local registry resolves its family name to BoldItalic while
# the measurement did not record a matching exact face.
CASES = (
    Case("calibri_strong", "Calibri", "tmp/cooltype_sparse/photoshop_calibri_strong.png", "sparse", "strong"),
    Case("arial_smooth", "ArialMT", "tmp/cooltype_glyph_grid/photoshop_arial_smooth.png", "full", "smooth"),
    Case("consolas_strong", "Consolas", "tmp/cooltype_sparse/photoshop_consolas.png", "sparse", "strong"),
    Case("courier_strong", "CourierNewPSMT", "tmp/cooltype_sparse/photoshop_courier.png", "sparse", "strong"),
    Case("garamond_strong", "Garamond", "tmp/cooltype_sparse/photoshop_garamond.png", "sparse", "strong"),
    Case("century_gothic_strong", "CenturyGothic", "tmp/cooltype_sparse/photoshop_gothic.png", "sparse", "strong"),
    Case("segoe_ui_strong", "SegoeUI", "tmp/cooltype_sparse/photoshop_segoe.png", "sparse", "strong"),
    Case("tahoma_strong", "Tahoma", "tmp/cooltype_sparse/photoshop_tahoma.png", "sparse", "strong"),
    Case("times_strong", "TimesNewRomanPSMT", "tmp/cooltype_sparse/photoshop_times_strong.png", "sparse", "strong"),
    Case("verdana_strong", "Verdana", "tmp/cooltype_sparse/photoshop_verdana_strong.png", "sparse", "strong"),
    Case("bookman_smooth", "BookmanOldStyle", "tmp/cooltype_glyph_grid/photoshop_bookman_smooth.png", "full", "smooth"),
    Case("century_schoolbook_smooth", "CenturySchoolbook", "tmp/cooltype_glyph_grid/photoshop_century_schoolbook_smooth.png", "full", "smooth"),
    Case("palatino_smooth", "Palatino", "tmp/cooltype_glyph_grid/photoshop_palatino_smooth.png", "full", "smooth"),
    Case("wildwords_smooth", "2v_CCWildWordsRoman", "tmp/cooltype_glyph_grid/photoshop_smooth.png", "full", "smooth"),
    Case("arial_narrow", "ArialNarrow", "tmp/cooltype_sparse/photoshop_arialn.png", "sparse", "smooth"),
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _case_payload(case: Case) -> dict[str, Any]:
    path = Path(case.reference)
    identity = FontFaceIdentity.from_file(get_font_path(case.font_name))
    return {
        "name": case.name, "font_name": case.font_name, "font_sha256": identity.sha256,
        "postscript_name": identity.postscript_name, "reference": case.reference,
        "reference_sha256": _sha256(path), "kind": case.kind, "profile": case.profile,
    }


def freeze_protocol(root: Path = ROOT) -> dict[str, Any]:
    """Seal 15 cases and their data partition before fitting any adapters."""
    path = root / PROTOCOL_PATH.name
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    if len(CASES) < 15 or len({case.font_name for case in CASES}) < 14:
        raise RuntimeError("protocol requires at least fifteen cases across fourteen distinct font faces")
    payload = {
        "schema": "cooltype-per-preset-refit-protocol-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "hypothesis": "offline calibration labels from an unknown preset improve unseen phases after local re-fit",
        "runtime_constraint": "Photoshop is prohibited at runtime; this measures only an offline calibration worker",
        "base_model": {
            "training": "existing DISCOVERY plus SPARSE_DISCOVERY only; 14 target faces are absent and ArialMT/Smooth target labels are absent",
            "threshold": BASE_THRESHOLD,
        },
        "partition": {
            "sparse": "rows 0,2,4,...,14 calibration; rows 1,3,5,...,15 holdout",
            "full": "phase % 4 == 0 calibration; all remaining phases holdout",
            "adapter": "fixed StandardScaler + LogisticRegression(C=0.25, class_weight=balanced), threshold=0.5",
        },
        "cases": [_case_payload(case) for case in CASES],
    }
    root.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _verify_protocol(root: Path) -> dict[str, Any]:
    path = root / PROTOCOL_PATH.name
    if not path.exists():
        raise RuntimeError("protocol must be frozen before experiment")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "cooltype-per-preset-refit-protocol-v1" or len(payload.get("cases", [])) < 15:
        raise RuntimeError("invalid per-preset re-fit protocol")
    for item in payload["cases"]:
        if _sha256(Path(item["reference"])) != item["reference_sha256"]:
            raise RuntimeError(f"reference changed after protocol freeze: {item['name']}")
        current = FontFaceIdentity.from_file(get_font_path(item["font_name"]))
        if current.sha256 != item["font_sha256"] or current.postscript_name != item["postscript_name"]:
            raise RuntimeError(f"font identity changed after protocol freeze: {item['name']}")
    return payload


def _load_full(case: Case) -> list:
    font_path = get_font_path(case.font_name)
    reference = np.asarray(Image.open(case.reference).convert("RGBA"))[:, :, 3]
    if reference.shape != (PHASE_COUNT * 70, len(GLYPH_GRID_TEXT) * 80):
        raise RuntimeError(f"unexpected full reference geometry: {case.name}")
    local = render_grid(font_path, 16, binarize_fine_grid=True, font_size_pt=30.0)
    stem_x, stem_y = estimate_standard_stems(font_path, 30.0)
    rows = []
    for phase in range(PHASE_COUNT):
        for glyph_index in range(len(GLYPH_GRID_TEXT)):
            y1, y2 = phase * 70, (phase + 1) * 70
            x1, x2 = glyph_index * 80, (glyph_index + 1) * 80
            source, target = local[y1:y2, x1:x2], reference[y1:y2, x1:x2] > 0
            features, coords = _pixel_features(source, phase)
            globals_ = np.tile([stem_x, stem_y, 30.0, 1 / 30.0, stem_x / 30.0, stem_y / 30.0], (len(features), 1))
            rows.append((np.column_stack((features, globals_)), target[coords[:, 0], coords[:, 1]], coords, target, source >= 1))
    return rows


def _load_case(case: Case) -> list:
    if case.kind == "sparse":
        return load_sparse_font(Path("tmp/cooltype_glyph_grid"), case.font_name, case.name, Path(case.reference).name, get_font_path(case.font_name))
    if case.kind == "full":
        return _load_full(case)
    raise ValueError(f"unknown case kind: {case.kind}")


def _partition(rows: list, case: Case) -> tuple[list, list]:
    glyph_count = len(SPARSE_GLYPH_GRID_TEXT) if case.kind == "sparse" else len(GLYPH_GRID_TEXT)
    calibration, holdout = [], []
    for index, row in enumerate(rows):
        phase_index = index // glyph_count
        is_calibration = phase_index % 2 == 0 if case.kind == "sparse" else phase_index % 4 == 0
        (calibration if is_calibration else holdout).append(row)
    if not calibration or not holdout:
        raise RuntimeError("invalid empty calibration or holdout partition")
    return calibration, holdout


def _make_base_model() -> HistGradientBoostingClassifier:
    train = sum((load_font(Path("tmp/cooltype_glyph_grid"), font, slug) for font, slug in DISCOVERY), [])
    train += sum((load_sparse_font(Path("tmp/cooltype_glyph_grid"), font, slug) for font, slug in SPARSE_DISCOVERY), [])
    return HistGradientBoostingClassifier(
        max_iter=180, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=40,
        l2_regularization=1.5, class_weight="balanced", random_state=2071,
    ).fit(np.concatenate([row[0] for row in train]), np.concatenate([row[1] for row in train]))


def _rows_from_probabilities(rows: list, probabilities: list[np.ndarray], threshold: float) -> list:
    output = []
    for (_, _, coords, target, baseline), values in zip(rows, probabilities):
        candidate = np.zeros_like(target)
        selected = coords[values >= threshold]
        candidate[selected[:, 0], selected[:, 1]] = True
        output.append((target, candidate, baseline))
    return output


def _adapt(base: HistGradientBoostingClassifier, calibration: list, holdout: list) -> tuple[list, list]:
    # The adapter only consumes the preset's calibration labels.  Concatenating
    # base probability with local features lets it learn an additive/removal
    # residual without accessing other target phases.
    calibration_probabilities = [base.predict_proba(row[0])[:, 1] for row in calibration]
    x_calibration = np.concatenate([np.column_stack((probabilities, row[0])) for probabilities, row in zip(calibration_probabilities, calibration)])
    y_calibration = np.concatenate([row[1] for row in calibration])
    adapter = make_pipeline(StandardScaler(), LogisticRegression(C=0.25, class_weight="balanced", max_iter=300, solver="liblinear", random_state=2071))
    adapter.fit(x_calibration, y_calibration)
    base_holdout = [base.predict_proba(row[0])[:, 1] for row in holdout]
    adapted_holdout = [adapter.predict_proba(np.column_stack((probabilities, row[0])))[:, 1] for probabilities, row in zip(base_holdout, holdout)]
    return _rows_from_probabilities(holdout, base_holdout, BASE_THRESHOLD), _rows_from_probabilities(holdout, adapted_holdout, 0.5)


def run_experiment(root: Path = ROOT, output_path: Path = REPORT_PATH) -> dict[str, Any]:
    protocol = _verify_protocol(root)
    base = _make_base_model()
    results = []
    for raw_case in protocol["cases"]:
        case = Case(raw_case["name"], raw_case["font_name"], raw_case["reference"], raw_case["kind"], raw_case["profile"])
        rows = _load_case(case)
        calibration, holdout = _partition(rows, case)
        baseline_rows, adapted_rows = _adapt(base, calibration, holdout)
        baseline, adapted = score(baseline_rows, 0), score(adapted_rows, 0)
        results.append({
            "name": case.name, "font_name": case.font_name, "kind": case.kind,
            "calibration_tiles": len(calibration), "holdout_tiles": len(holdout),
            "baseline": baseline, "refit": adapted,
            "mismatch_delta": int(adapted["probe_mismatches"]) - int(baseline["probe_mismatches"]),
            "refit_zero_mismatch": int(adapted["probe_mismatches"]) == 0,
        })
    baseline_total = sum(int(item["baseline"]["probe_mismatches"]) for item in results)
    refit_total = sum(int(item["refit"]["probe_mismatches"]) for item in results)
    report = {
        "schema": "cooltype-per-preset-refit-report-v1",
        "protocol_sha256": _sha256(root / PROTOCOL_PATH.name),
        "case_count": len(results), "results": results,
        "baseline_total_mismatches": baseline_total,
        "refit_total_mismatches": refit_total,
        "improved_cases": sum(item["mismatch_delta"] < 0 for item in results),
        "zero_mismatch_cases": sum(item["refit_zero_mismatch"] for item in results),
        "decision": "supported_for_offline_calibration_only" if refit_total < baseline_total else "not_supported",
        "runtime_action": "none; labels require offline Photoshop measurement and every new artifact must be independently verified",
    }
    output_path = root / output_path.name if output_path.parent == ROOT else output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    freeze_protocol()
    print(json.dumps(run_experiment(), ensure_ascii=False, indent=2))
