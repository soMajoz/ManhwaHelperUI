"""Fail-closed offline queue for context-sensitive CoolType token measurements.

This is deliberately a planner, not a renderer.  A caller may use a context
atlas only when every required token inside the selected finite window has
already been calibrated for the exact raster profile.  Missing context never
falls back to the glyph atlas and never starts Photoshop at runtime.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from experiments.context_token_atlas import (
    ContextTokenAtlasSpec,
    ContextTokenKey,
    ContextWindowPolicy,
)


REQUEST_SCHEMA = "cooltype-offline-context-token-calibration-request-v1"


def required_text_tokens(policy: ContextWindowPolicy, text: str) -> tuple[ContextTokenKey, ...]:
    """Return unique token contexts per visual line; line breaks are not glyphs."""
    output: list[ContextTokenKey] = []
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        for token in policy.required(line):
            if token not in output:
                output.append(token)
    return tuple(output)


def _payload(spec: ContextTokenAtlasSpec, policy: ContextWindowPolicy, tokens: tuple[ContextTokenKey, ...]) -> dict:
    return {
        "runtime_key": list(spec.runtime_key),
        "radius": policy.radius,
        "tokens": [
            {"left": token.left, "token": token.token, "right": token.right}
            for token in tokens
        ],
    }


def request_key(spec: ContextTokenAtlasSpec, policy: ContextWindowPolicy, tokens: tuple[ContextTokenKey, ...]) -> str:
    raw = json.dumps(_payload(spec, policy, tokens), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def write_request(
    spec: ContextTokenAtlasSpec, policy: ContextWindowPolicy, text: str, output_path: str | Path,
) -> dict:
    """Persist one immutable offline request for every missing text context."""
    spec.font_identity.verify_current_file()
    tokens = required_text_tokens(policy, text)
    if not tokens:
        raise ValueError("context calibration requires non-empty text")
    result = {
        "schema": REQUEST_SCHEMA,
        "request_key": request_key(spec, policy, tokens),
        "text": text,
        "request": _payload(spec, policy, tokens),
        "runtime_policy": (
            "unknown_context_is_queue_offline_calibration; "
            "Photoshop_prohibited_at_runtime; unpromoted_context_is_error"
        ),
        "required_evidence": [
            "complete_checksum_bound_all_phase_context_token_grid",
            "verified_document_geometry",
            "truly_fresh_context_holdout_exact_alpha",
        ],
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def action_for_text(
    spec: ContextTokenAtlasSpec,
    policy: ContextWindowPolicy,
    text: str,
    calibrated: set[ContextTokenKey] | frozenset[ContextTokenKey],
) -> str:
    """Choose a runtime action without invoking Photoshop or approximating text.

    Token coverage alone is insufficient: an atlas captured under an
    unverified canvas/paragraph geometry must remain in the offline queue.
    """
    required = required_text_tokens(policy, text)
    return (
        "use_measured_context_atlas"
        if spec.document_geometry_verified and all(token in calibrated for token in required)
        else "queue_offline_context_token_calibration"
    )
