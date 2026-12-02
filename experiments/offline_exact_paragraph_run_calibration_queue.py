"""Immutable offline queue for unknown full CoolType paragraph runs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from experiments.exact_paragraph_run_atlas import ExactParagraphRunAtlas, ExactParagraphRunSpec
from experiments.exact_paragraph_run_capture_worker import _spec_from_payload, _spec_payload
from experiments.exact_paragraph_run_integration_gate import route_status


REQUEST_SCHEMA = "cooltype-offline-exact-paragraph-run-calibration-request-v1"
PROMOTION_SCHEMA = "cooltype-offline-exact-paragraph-run-calibration-promotion-v1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def request_key(spec: ExactParagraphRunSpec) -> str:
    raw = json.dumps(_spec_payload(spec), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def write_request(spec: ExactParagraphRunSpec, output_path: str | Path) -> dict:
    """Queue one whole visual run; no Photoshop calls are made here."""
    if not spec.text:
        raise ValueError("paragraph calibration requires non-empty text")
    spec.verify_current_font()
    result = {
        "schema": REQUEST_SCHEMA, "request_key": request_key(spec), "spec": _spec_payload(spec),
        "runtime_policy": "unknown_exact_paragraph_run_is_queue_offline_calibration; Photoshop_prohibited_at_runtime; unpromoted_run_is_error",
        "required_evidence": [
            "complete_checksum_bound_all_phase_paragraph_atlas",
            "independent_paragraph_phase_exact_alpha_match",
            "truly_fresh_fifteen_phase_paragraph_holdout_exact_alpha",
        ],
    }
    path = Path(output_path); path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except Exception as error:
            raise LookupError("existing paragraph calibration request is unreadable") from error
        if existing != result:
            raise LookupError("paragraph calibration request path is already bound to another immutable request")
        return existing
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _read_request(path: str | Path) -> tuple[dict, ExactParagraphRunSpec]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != REQUEST_SCHEMA:
        raise LookupError("unsupported paragraph calibration request")
    spec = _spec_from_payload(data.get("spec"))
    if not spec.text:
        raise LookupError("paragraph calibration request has empty text")
    spec.verify_current_font()
    if data.get("request_key") != request_key(spec):
        raise LookupError("paragraph calibration request has a stale key")
    return data, spec


def action_for_request(promoted_request_keys: set[str] | frozenset[str], spec: ExactParagraphRunSpec) -> str:
    """Runtime decision only; caller must derive keys from validated promotions."""
    return "use_measured_exact_paragraph_run" if request_key(spec) in promoted_request_keys else "queue_offline_exact_paragraph_run_calibration"


def promotion_status(promotion_path: str | Path) -> dict:
    """Validate a promotion before exposing its request key to runtime."""
    try:
        data = json.loads(Path(promotion_path).read_text(encoding="utf-8"))
        if data.get("schema") != PROMOTION_SCHEMA or data.get("passed") is not True:
            raise LookupError("unsupported paragraph promotion")
        request_path, atlas_path = Path(data["request_file"]), Path(data["atlas_file"])
        verification_path, holdout_root = Path(data["verification_file"]), Path(data["holdout_root"])
        request, spec = _read_request(request_path)
        if (data.get("request_sha256") != _sha256(request_path) or data.get("request_key") != request["request_key"]
                or data.get("atlas_sha256") != _sha256(atlas_path) or data.get("verification_sha256") != _sha256(verification_path)
                or data.get("holdout_report_sha256") != _sha256(holdout_root / "report.json")):
            raise LookupError("paragraph promotion checksum mismatch")
        ExactParagraphRunAtlas.from_manifest(spec, atlas_path)
        verification = json.loads(verification_path.read_text(encoding="utf-8"))
        if not verification.get("passed") or verification.get("atlas_sha256") != _sha256(atlas_path) or not route_status(holdout_root).get("eligible"):
            raise LookupError("paragraph promotion evidence is no longer eligible")
        return {"eligible": True, "request_key": request["request_key"], "runtime_policy": "validated_promotion_only; unknown_run_is_queue_offline_calibration"}
    except Exception as error:
        return {"eligible": False, "reason": type(error).__name__, "runtime_policy": "validated_promotion_only; unknown_run_is_queue_offline_calibration"}


def promoted_request_keys(promotion_paths: tuple[str | Path, ...]) -> frozenset[str]:
    """Return only keys backed by intact, currently eligible promotions."""
    return frozenset(str(status["request_key"]) for status in map(promotion_status, promotion_paths) if status.get("eligible"))


def promote_request(request_path: str | Path, capture_root: str | Path, holdout_root: str | Path, output_path: str | Path) -> dict:
    request_path, capture_root, holdout_root = map(Path, (request_path, capture_root, holdout_root))
    request, spec = _read_request(request_path)
    atlas_path, verification_path = capture_root / "atlas.json", capture_root / "verification.json"
    evidence = (atlas_path, verification_path, holdout_root / "route_freeze.json", holdout_root / "report.json")
    if any(not path.is_file() or path.stat().st_mtime_ns < request_path.stat().st_mtime_ns for path in evidence):
        raise LookupError("paragraph calibration evidence is missing or predates its request")
    ExactParagraphRunAtlas.from_manifest(spec, atlas_path)
    verification = json.loads(verification_path.read_text(encoding="utf-8")); holdout = route_status(holdout_root)
    if not verification.get("passed") or verification.get("atlas_sha256") != _sha256(atlas_path) or not holdout.get("eligible"):
        raise LookupError("paragraph calibration evidence is not exact and fresh")
    result = {
        "schema": PROMOTION_SCHEMA, "passed": True,
        "request_file": str(request_path.resolve()), "request_sha256": _sha256(request_path), "request_key": request["request_key"],
        "atlas_file": str(atlas_path.resolve()), "atlas_sha256": _sha256(atlas_path),
        "verification_file": str(verification_path.resolve()), "verification_sha256": _sha256(verification_path),
        "holdout_root": str(holdout_root.resolve()), "holdout_report_sha256": _sha256(holdout_root / "report.json"),
        "runtime_policy": "offline_png_only; exact_paragraph_run_key_required; unknown_or_unpromoted_run_is_queue_offline_calibration",
    }
    path = Path(output_path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
