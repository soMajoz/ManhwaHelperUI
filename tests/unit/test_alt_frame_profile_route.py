import hashlib
import json
from dataclasses import asdict

import pytest

from experiments.alt_frame_profile_route import (
    CALIBRATION_SCHEMA,
    CONTRACT,
    FONTS,
    PROFILE_SCHEMA,
    _identity,
    calibration_cases,
    freeze_profiles,
    holdout_status,
    predict,
)


def test_frozen_alt_frame_profiles_require_exact_config_and_checksum(tmp_path):
    rows = []
    for case in calibration_cases():
        rows.append({"case": asdict(case), "font_identity": asdict(_identity(case.font_name)), "measurement": {"id": case.case_id, "minH": 20.0}})
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps({"schema": CALIBRATION_SCHEMA, "measurement_contract": CONTRACT, "cases": rows}), encoding="utf-8")
    profiles = tmp_path / "profiles.json"; freeze_profiles(calibration, profiles)
    assert json.loads(profiles.read_text(encoding="utf-8"))["schema"] == PROFILE_SCHEMA
    assert predict(profiles, FONTS[0], 23.5, 28.2, 2) == 48.2
    with pytest.raises(LookupError, match="no exact"):
        predict(profiles, FONTS[0], 24.0, 28.2, 1)
    calibration.write_text("{}", encoding="utf-8")
    with pytest.raises(LookupError, match="checksum"):
        predict(profiles, FONTS[0], 23.5, 28.2, 1)


def test_alt_frame_holdout_status_requires_full_post_freeze_coverage(tmp_path):
    path = tmp_path / "holdout.json"
    path.write_text(json.dumps({"schema": "cooltype-alt-frame-profile-holdout-v1", "route_frozen_before_holdout": True, "cases": []}), encoding="utf-8")
    assert not holdout_status(path)["passed"]
