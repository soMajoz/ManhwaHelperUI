"""Immutable offline evidence for Photoshop's resolved fallback face chain."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.local_cooltype_api import FontFaceIdentity
from experiments.photoshop_text_descriptor_probe import jsx


SCHEMA = "cooltype-photoshop-fallback-chain-v1"


def _identity_payload(identity: FontFaceIdentity) -> dict:
    return {
        "path": identity.path,
        "face_index": identity.face_index,
        "postscript_name": identity.postscript_name,
        "sha256": identity.sha256,
        "units_per_em": identity.units_per_em,
    }


def _mapping(base_font: str, size_pt: float, leading_pt: float, text: str) -> list[str]:
    import win32com.client

    descriptor = json.loads(str(win32com.client.Dispatch("Photoshop.Application").DoJavaScript(
        jsx(base_font, size_pt, leading_pt, text)
    )))
    ranges = descriptor.get("textKey", {}).get("textStyleRange", [])
    mapping = [item.get("textStyle", {}).get("fontPostScriptName") for item in ranges]
    if not mapping or any(not isinstance(name, str) or not name for name in mapping):
        raise RuntimeError("Photoshop did not report a complete fallback face chain")
    return mapping


def capture(
    output_path: str | Path,
    *,
    base_identity: FontFaceIdentity,
    fallback_identities: tuple[FontFaceIdentity, ...],
    text: str,
    size_pt: float,
    leading_pt: float,
    expected_mapping: tuple[str, ...],
) -> dict:
    """Record the exact resolved faces before an offline Photoshop capture."""
    if not fallback_identities or not expected_mapping:
        raise ValueError("a fallback-chain record requires fallbacks and an expected mapping")
    base_identity.verify_current_file()
    for identity in fallback_identities:
        identity.verify_current_file()
    actual = _mapping(base_identity.postscript_name, size_pt, leading_pt, text)
    if tuple(actual) != expected_mapping:
        raise RuntimeError(f"Photoshop fallback chain mismatch: expected {expected_mapping}, got {tuple(actual)}")
    if any(identity.postscript_name not in actual for identity in fallback_identities):
        raise RuntimeError("Photoshop fallback chain did not use every declared fallback identity")
    result = {
        "schema": SCHEMA,
        "base_identity": _identity_payload(base_identity),
        "fallback_identities": [_identity_payload(item) for item in fallback_identities],
        "text": text,
        "size_pt": size_pt,
        "leading_pt": leading_pt,
        "expected_mapping": list(expected_mapping),
        "actual_mapping": actual,
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def verify_record(
    path: str | Path,
    *,
    base_identity: FontFaceIdentity,
    fallback_identities: tuple[FontFaceIdentity, ...],
    text: str,
    size_pt: float,
) -> dict:
    """Verify recorded descriptor data and every local font checksum offline."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != SCHEMA or data.get("text") != text or float(data.get("size_pt", 0.0)) != size_pt:
        raise LookupError("fallback-chain record does not match the exact run")
    identities = [data.get("base_identity"), *data.get("fallback_identities", [])]
    expected = [_identity_payload(base_identity), *[_identity_payload(item) for item in fallback_identities]]
    if identities != expected or data.get("actual_mapping") != data.get("expected_mapping"):
        raise LookupError("fallback-chain record identity or resolved mapping is invalid")
    if any(identity.postscript_name not in data["actual_mapping"] for identity in fallback_identities):
        raise LookupError("fallback-chain record omits a declared fallback")
    base_identity.verify_current_file()
    for identity in fallback_identities:
        identity.verify_current_file()
    return data
