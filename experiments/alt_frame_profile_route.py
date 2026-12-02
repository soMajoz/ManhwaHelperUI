"""Measured, fail-closed Alt-frame profiles and post-freeze holdouts.

This is not a replacement for an unknown-font predictor.  It admits only a
checksum-bound font/configuration profile measured in Photoshop and reports a
new holdout captured after that profile file was frozen.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from experiments.local_alt_frame_predictor import font_index
from experiments.local_cooltype_api import FontFaceIdentity
from experiments.photoshop_alt_frame_probe import AltFrameCase, run


FONTS = ("Constantia", "Corbel", "Candara", "FranklinGothic-Book", "Garamond", "Consolas")
CONFIGS = ((23.5, 28.2), (37.25, 44.75))
PROFILE_SCHEMA = "cooltype-alt-frame-profile-route-v1"
CALIBRATION_SCHEMA = "cooltype-alt-frame-profile-calibration-v1"
HOLDOUT_SCHEMA = "cooltype-alt-frame-profile-holdout-v1"
CONTRACT = "Photoshop disposable paragraph-text document; rasterized duplicate bounds; 15-pass binary search; minH ceil-quantized to 1/64 px"


def _identity(font: str) -> FontFaceIdentity:
    path, face_index = font_index()[font]
    return FontFaceIdentity.from_file(path, face_index)


def _valid_height(value: object) -> bool:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return False
    return value > 0 and abs(value * 64.0 - round(value * 64.0)) < 1e-9


def _key(identity: FontFaceIdentity, font_size: float, leading: float, width: float, dpi: float, anti_alias: str) -> tuple[str, ...]:
    return identity.sha256, str(identity.face_index), identity.postscript_name, f"{font_size:.6f}", f"{leading:.6f}", f"{width:.6f}", f"{dpi:.6f}", anti_alias


def calibration_cases() -> tuple[AltFrameCase, ...]:
    return tuple(
        AltFrameCase(f"calibration_{font}_{size:g}", "PROFILE CALIBRATION", font, size, leading, anti_alias="crisp")
        for font in FONTS for size, leading in CONFIGS
    )


def fresh_cases() -> tuple[AltFrameCase, ...]:
    return tuple(
        case
        for font in FONTS
        for size, leading in CONFIGS
        for case in (
            AltFrameCase(f"fresh_v3_{font}_{size:g}_single", "FRESH HOLDOUT", font, size, leading, anti_alias="crisp"),
            AltFrameCase(f"fresh_v3_{font}_{size:g}_double", "FRESH HOLDOUT\rSECOND LINE", font, size, leading, anti_alias="crisp"),
        )
    )


def collect_calibration(output_path: str | Path, cases: tuple[AltFrameCase, ...] | None = None) -> dict:
    """Capture calibration-only single-line cases; resumable by case id."""
    output_path = Path(output_path)
    data = json.loads(output_path.read_text(encoding="utf-8")) if output_path.exists() else {"schema": CALIBRATION_SCHEMA, "measurement_contract": CONTRACT, "cases": []}
    if data.get("schema") != CALIBRATION_SCHEMA or data.get("measurement_contract") != CONTRACT:
        raise ValueError("existing Alt-frame calibration has a different contract")
    rows = data.get("cases")
    if not isinstance(rows, list):
        raise ValueError("existing Alt-frame calibration is invalid")
    done = {row.get("case", {}).get("case_id") for row in rows if isinstance(row, dict)}
    for case in cases or calibration_cases():
        if case.case_id not in {item.case_id for item in calibration_cases()}:
            raise ValueError("Alt-frame profile calibration case is not declared")
        if case.case_id in done:
            continue
        measurement = run([case])
        if len(measurement) != 1 or measurement[0].get("id") != case.case_id or not _valid_height(measurement[0].get("minH")):
            raise RuntimeError("Photoshop returned an invalid Alt-frame profile calibration")
        identity = _identity(case.font_name)
        rows.append({"case": asdict(case), "font_identity": asdict(identity), "measurement": measurement[0]})
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        done.add(case.case_id)
    return data


def freeze_profiles(calibration_path: str | Path, output_path: str | Path) -> dict:
    """Freeze exact single-line bases before any v3 fresh measurements occur."""
    calibration_path = Path(calibration_path).resolve()
    data = json.loads(calibration_path.read_text(encoding="utf-8"))
    if data.get("schema") != CALIBRATION_SCHEMA or data.get("measurement_contract") != CONTRACT:
        raise LookupError("Alt-frame profile calibration has an unsupported contract")
    expected = {case.case_id: case for case in calibration_cases()}
    profiles = []
    for row in data.get("cases", []):
        case_data, font_data, measurement = row.get("case"), row.get("font_identity"), row.get("measurement")
        if not isinstance(case_data, dict) or case_data.get("case_id") not in expected or not isinstance(font_data, dict) or not isinstance(measurement, dict):
            raise LookupError("Alt-frame profile calibration has an unexpected row")
        case = expected[case_data["case_id"]]
        if case_data != asdict(case) or measurement.get("id") != case.case_id or not _valid_height(measurement.get("minH")):
            raise LookupError("Alt-frame profile calibration row is invalid")
        identity = FontFaceIdentity(**font_data); identity.verify_current_file()
        if identity.postscript_name != case.font_name:
            raise LookupError("Alt-frame profile identity does not match calibration font")
        profiles.append({"runtime_key": list(_key(identity, case.font_size, case.leading, case.width, case.dpi, case.anti_alias)), "base_height_px": float(measurement["minH"]), "line_count": 1})
    if len(profiles) != len(expected) or len({tuple(item["runtime_key"]) for item in profiles}) != len(expected):
        raise LookupError("Alt-frame profile calibration is incomplete or repeated")
    output_path = Path(output_path); parent = output_path.parent.resolve()
    result = {"schema": PROFILE_SCHEMA, "measurement_contract": CONTRACT, "calibration_file": str(calibration_path.relative_to(parent) if calibration_path.is_relative_to(parent) else calibration_path), "calibration_sha256": hashlib.sha256(calibration_path.read_bytes()).hexdigest(), "runtime_policy": "exact_font_config_profile_only; text_independence_is_limited_to_measured_paragraph_frame_contract; unknown_profile_is_error", "profiles": sorted(profiles, key=lambda item: item["runtime_key"])}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _load_profiles(path: str | Path) -> dict[tuple[str, ...], float]:
    path = Path(path); data = json.loads(path.read_text(encoding="utf-8"))
    source = path.parent / str(data.get("calibration_file", ""))
    if data.get("schema") != PROFILE_SCHEMA or data.get("measurement_contract") != CONTRACT or not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != data.get("calibration_sha256"):
        raise LookupError("Alt-frame profile file or calibration checksum is invalid")
    result = {}
    for profile in data.get("profiles", []):
        key, base = tuple(profile.get("runtime_key", [])), profile.get("base_height_px")
        if len(key) != 8 or not _valid_height(base) or key in result:
            raise LookupError("Alt-frame profile is invalid")
        result[key] = float(base)
    if len(result) != len(FONTS) * len(CONFIGS):
        raise LookupError("Alt-frame profile coverage is incomplete")
    return result


def predict(profile_path: str | Path, font: str, font_size: float, leading: float, line_count: int, *, width: float = 420.0, dpi: float = 72.0, anti_alias: str = "crisp") -> float:
    if line_count < 1:
        raise ValueError("Alt-frame line count must be positive")
    identity = _identity(font)
    try:
        base = _load_profiles(profile_path)[_key(identity, font_size, leading, width, dpi, anti_alias)]
    except KeyError as error:
        raise LookupError("no exact Alt-frame profile for this font/configuration") from error
    return base + leading * (line_count - 1)


def collect_fresh_holdout(profile_path: str | Path, output_path: str | Path, cases: tuple[AltFrameCase, ...] | None = None) -> dict:
    """Capture only after the profile checksum is frozen; never train on rows."""
    profile_path = Path(profile_path).resolve(); profiles = _load_profiles(profile_path)
    output_path = Path(output_path)
    data = json.loads(output_path.read_text(encoding="utf-8")) if output_path.exists() else {"schema": HOLDOUT_SCHEMA, "measurement_contract": CONTRACT, "profile_file": str(profile_path), "profile_sha256": hashlib.sha256(profile_path.read_bytes()).hexdigest(), "route_frozen_before_holdout": True, "cases": []}
    if data.get("schema") != HOLDOUT_SCHEMA or data.get("measurement_contract") != CONTRACT or data.get("profile_sha256") != hashlib.sha256(profile_path.read_bytes()).hexdigest() or not data.get("route_frozen_before_holdout"):
        raise ValueError("existing fresh Alt-frame holdout has an invalid frozen route")
    rows = data.get("cases"); done = {row.get("case", {}).get("case_id") for row in rows if isinstance(row, dict)}
    declared = fresh_cases()
    declared_ids = {item.case_id for item in declared}
    for case in cases or declared:
        if case.case_id not in declared_ids:
            raise ValueError("fresh Alt-frame holdout case is not declared")
        if case.case_id in done:
            continue
        measurement = run([case])
        if len(measurement) != 1 or measurement[0].get("id") != case.case_id or not _valid_height(measurement[0].get("minH")):
            raise RuntimeError("Photoshop returned an invalid fresh Alt-frame measurement")
        line_count = case.text.count("\r") + 1
        base_key = _key(_identity(case.font_name), case.font_size, case.leading, case.width, case.dpi, case.anti_alias)
        if base_key not in profiles:
            raise LookupError("fresh Alt-frame case has no frozen profile")
        predicted = profiles[base_key] + case.leading * (line_count - 1)
        rows.append({"case": asdict(case), "measurement": measurement[0], "predicted": predicted, "error_px": abs(predicted - float(measurement[0]["minH"]))})
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        done.add(case.case_id)
    return data


def holdout_status(path: str | Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = data.get("cases", [])
    errors = [float(row.get("error_px", float("inf"))) for row in rows if isinstance(row, dict)]
    passed = bool(data.get("schema") == HOLDOUT_SCHEMA and data.get("route_frozen_before_holdout") and len(errors) == len(fresh_cases()) and errors and max(errors) <= 1.0 / 64.0)
    return {"source": str(path), "kind": "truly_fresh_holdout", "route_frozen_before_holdout": bool(data.get("route_frozen_before_holdout")), "cases": len(errors), "max_error_px": max(errors, default=float("inf")), "passed": passed}
