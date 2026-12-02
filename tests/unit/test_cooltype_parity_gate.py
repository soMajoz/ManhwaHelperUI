import pytest

from experiments.cooltype_compat_lab import CoolTypeParityGate, CoolTypeProfile, PhaseFilter, PROFILE_NAMES


def _profile(name: str, score: float) -> CoolTypeProfile:
    phase = PhaseFilter(1, 1.0, 1.0, score, score, 0, 0, 0)
    return CoolTypeProfile(1, name, "font", 30.0, 72.0, 64, (phase,) * 64, score, score, score)


def test_gate_blocks_any_non_exact_profile():
    profiles = [_profile(name, 1.0) for name in PROFILE_NAMES]
    profiles[0] = _profile("smooth", 0.999999)
    with pytest.raises(RuntimeError, match="not 1:1"):
        CoolTypeParityGate.require_ready(profiles)


def test_gate_requires_all_four_exact_profiles():
    CoolTypeParityGate.require_ready([_profile(name, 1.0) for name in PROFILE_NAMES])
