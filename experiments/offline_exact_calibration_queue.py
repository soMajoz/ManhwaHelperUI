"""Fail-closed queue and promotion record for a new exact CoolType preset.

This is the operational form of offline "retraining" that can actually meet
the 1:1 contract: request a measurement when a preset is unknown, capture its
complete run outside runtime, and promote it only after the visual, collision,
and Alt-frame artifacts have independent evidence.  It never starts Photoshop
and it never provides a heuristic answer for an unmeasured preset.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from experiments.exact_alt_frame_atlas import (
    MEASUREMENT_CONTRACT,
    RECORD_SCHEMA,
    ExactAltFrameSpec,
    _spec_from_payload as frame_spec_from_payload,
    _valid_height,
)
from experiments.exact_document_horizontal_collision_policy import ExactDocumentHorizontalCollisionPolicy
from experiments.exact_document_horizontal_phase_atlas import ExactDocumentHorizontalPhaseAtlas
from experiments.exact_document_run_atlas import ExactDocumentRunSpec, _spec_from_payload as run_spec_from_payload, _spec_payload as run_spec_payload
from experiments.exact_document_run_capture import _read_freeze
from experiments.exact_typography_contract import require_matching_typography


REQUEST_SCHEMA = "cooltype-offline-exact-calibration-request-v1"
PROMOTION_SCHEMA = "cooltype-offline-exact-calibration-promotion-v1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _frame_payload(spec: ExactAltFrameSpec) -> dict:
    identity = spec.font_identity
    return {
        "font_identity": {"path": identity.path, "face_index": identity.face_index, "postscript_name": identity.postscript_name, "sha256": identity.sha256, "units_per_em": identity.units_per_em},
        "fallback_identities": [{"path": item.path, "face_index": item.face_index, "postscript_name": item.postscript_name, "sha256": item.sha256, "units_per_em": item.units_per_em} for item in spec.fallback_identities],
        "text": spec.text, "font_size_pt": spec.font_size_pt, "leading_pt": spec.leading_pt,
        "width_px": spec.width_px, "search_height_px": spec.search_height_px, "dpi": spec.dpi,
        "horizontal_scale": spec.horizontal_scale, "vertical_scale": spec.vertical_scale,
        "faux_bold": spec.faux_bold, "faux_italic": spec.faux_italic, "tracking": spec.tracking,
        "anti_alias": spec.anti_alias, "baseline_shift": spec.baseline_shift,
    }


def request_key(run: ExactDocumentRunSpec, frame: ExactAltFrameSpec) -> str:
    require_matching_typography(run, frame)
    raw = json.dumps({"run": list(run.runtime_key), "frame": list(frame.runtime_key)}, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def write_request(run: ExactDocumentRunSpec, frame: ExactAltFrameSpec, output_path: str | Path) -> dict:
    """Create a local pending request; unknown is queued, never predicted."""
    require_matching_typography(run, frame)
    run.verify_current_fonts(); frame.verify_current_fonts()
    result = {
        "schema": REQUEST_SCHEMA,
        "request_key": request_key(run, frame),
        "runtime_policy": "unknown_preset_is_queue_offline_calibration; Photoshop_prohibited_at_runtime; unpromoted_request_is_error",
        "run_spec": run_spec_payload(run),
        "frame_spec": _frame_payload(frame),
        "required_evidence": [
            "frozen_full_512_phase_visual_run",
            "independent_visual_phase_exact_alpha_match",
            "checksum_bound_logical_collision_policy",
            "independent_exact_alt_frame_measurement_match",
        ],
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _read_request(path: Path) -> tuple[dict, ExactDocumentRunSpec, ExactAltFrameSpec]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != REQUEST_SCHEMA:
        raise ValueError("unsupported exact calibration request")
    run, frame = run_spec_from_payload(data.get("run_spec")), frame_spec_from_payload(data.get("frame_spec"))
    require_matching_typography(run, frame)
    if data.get("request_key") != request_key(run, frame):
        raise LookupError("exact calibration request has a stale key")
    return data, run, frame


def _read_exact_frame_record(path: Path, expected: ExactAltFrameSpec) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    actual = frame_spec_from_payload(data.get("spec"))
    if (
        data.get("schema") != RECORD_SCHEMA
        or data.get("measurement_contract") != MEASUREMENT_CONTRACT
        or data.get("runtime_key") != list(expected.runtime_key)
        or actual.runtime_key != expected.runtime_key
        or data.get("measurement", {}).get("id") != "exact_alt_frame"
        or not _valid_height(data.get("measurement", {}).get("minH"))
    ):
        raise LookupError("exact Alt-frame evidence does not match calibration request")
    if expected.fallback_identities:
        # Keep the runtime resolver free of even an import-time dependency on
        # the Photoshop fallback probe.  This branch belongs exclusively to
        # offline promotion, where a previously captured record is checked.
        from experiments.photoshop_fallback_chain import verify_record
        chain = Path(str(data.get("fallback_chain_record_file", "")))
        if not chain.is_file() or data.get("fallback_chain_record_sha256") != _sha256(chain):
            raise LookupError("exact Alt-frame fallback-chain evidence is invalid")
        verify_record(chain, base_identity=expected.font_identity, fallback_identities=expected.fallback_identities, text=expected.text, size_pt=expected.font_size_pt)
    elif "fallback_chain_record_file" in data or "fallback_chain_record_sha256" in data:
        raise LookupError("exact Alt-frame has unexpected fallback-chain evidence")
    return data


def _read_capture_route(root: Path) -> tuple[dict, ExactDocumentRunSpec]:
    """Read either frozen route schema; fallback routes retain their own hashes."""
    raw = json.loads((root / "route_freeze.json").read_text(encoding="utf-8"))
    if raw.get("schema") == "cooltype-exact-document-horizontal-capture-route-v1":
        _, spec = _read_freeze(root)
        return raw, spec
    if raw.get("schema") == "cooltype-exact-document-horizontal-fallback-capture-route-v1":
        from experiments.exact_document_fallback_run_capture import read_freeze
        freeze, spec, _ = read_freeze(root)
        return freeze, spec
    raise LookupError("unsupported exact calibration capture route")


def promote_request(
    request_path: str | Path,
    run_root: str | Path,
    frame_measurement_path: str | Path,
    independent_frame_measurement_path: str | Path,
    output_path: str | Path,
) -> dict:
    """Promote only a fully measured request with independently equal evidence."""
    request_path, run_root = Path(request_path), Path(run_root)
    request, expected_run, expected_frame = _read_request(request_path)
    freeze, captured_run = _read_capture_route(run_root)
    if captured_run.runtime_key != expected_run.runtime_key:
        raise LookupError("frozen visual run does not match calibration request")
    visual_path, collision_path, verification_path = (run_root / "visual_manifest.json", run_root / "collision_manifest.json", run_root / "independent_verification.json")
    verification = json.loads(verification_path.read_text(encoding="utf-8"))
    independent = verification.get("independent", {})
    try:
        independent_phase = int(independent["phase"])
    except (KeyError, TypeError, ValueError) as error:
        raise LookupError("exact visual run has no valid independent phase") from error
    independent_visual_path = run_root / f"independent_phase_{independent_phase:04d}.png"
    if (
        verification.get("schema") != "cooltype-exact-document-horizontal-independent-verification-v1"
        or not verification.get("passed")
        or verification.get("route_freeze_sha256") != _sha256(run_root / "route_freeze.json")
        or verification.get("visual_manifest_sha256") != _sha256(visual_path)
        or independent.get("mismatches") != 0
        or not independent_visual_path.is_file()
        or independent.get("reference_sha256") != _sha256(independent_visual_path)
    ):
        raise LookupError("exact visual run lacks a valid independent verification")
    ExactDocumentHorizontalPhaseAtlas.from_manifest(expected_run, visual_path)
    ExactDocumentHorizontalCollisionPolicy.from_manifest(expected_run, collision_path)
    main_frame = _read_exact_frame_record(Path(frame_measurement_path), expected_frame)
    independent_frame = _read_exact_frame_record(Path(independent_frame_measurement_path), expected_frame)
    if main_frame["measurement"] != independent_frame["measurement"]:
        raise LookupError("independent exact Alt-frame measurement disagrees")
    result = {
        "schema": PROMOTION_SCHEMA,
        "request_file": str(request_path), "request_sha256": _sha256(request_path),
        "request_key": request["request_key"],
        "runtime_policy": "offline_artifacts_only; exact_request_key_required; unknown_or_unpromoted_preset_is_error",
        "run_root": str(run_root.resolve()),
        "route_freeze_sha256": _sha256(run_root / "route_freeze.json"),
        "visual_manifest_sha256": _sha256(visual_path),
        "collision_manifest_sha256": _sha256(collision_path),
        "independent_visual_file": str(independent_visual_path.resolve()),
        "independent_visual_sha256": _sha256(independent_visual_path),
        "frame_measurement_file": str(Path(frame_measurement_path).resolve()),
        "frame_measurement_sha256": _sha256(Path(frame_measurement_path)),
        "independent_frame_measurement_file": str(Path(independent_frame_measurement_path).resolve()),
        "independent_frame_measurement_sha256": _sha256(Path(independent_frame_measurement_path)),
        "frame_height_px": main_frame["measurement"]["minH"],
        "passed": True,
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def action_for_request(promotions: dict[str, dict], run: ExactDocumentRunSpec, frame: ExactAltFrameSpec) -> str:
    """Resolve a preset without invoking a renderer or Photoshop."""
    key = request_key(run, frame)
    record = promotions.get(key)
    if record is not None and record.get("schema") == PROMOTION_SCHEMA and record.get("passed") is True:
        return "use_promoted_exact_route"
    return "queue_offline_calibration"


def main() -> None:
    """CLI for an initialization/save hook; it never launches Photoshop."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    request_parser = commands.add_parser("request", help="write a pending local calibration request")
    request_parser.add_argument("--run-root", type=Path, required=True)
    request_parser.add_argument("--frame-measurement", type=Path, required=True)
    request_parser.add_argument("--output", type=Path, required=True)
    promote_parser = commands.add_parser("promote", help="publish already captured offline evidence")
    promote_parser.add_argument("--request", type=Path, required=True)
    promote_parser.add_argument("--run-root", type=Path, required=True)
    promote_parser.add_argument("--frame-measurement", type=Path, required=True)
    promote_parser.add_argument("--independent-frame-measurement", type=Path, required=True)
    promote_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "request":
        _, run = _read_capture_route(args.run_root)
        frame_record = json.loads(args.frame_measurement.read_text(encoding="utf-8"))
        frame = frame_spec_from_payload(frame_record.get("spec"))
        result = write_request(run, frame, args.output)
    else:
        result = promote_request(args.request, args.run_root, args.frame_measurement, args.independent_frame_measurement, args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
