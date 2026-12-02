"""Freeze, capture and independently verify a vertical-phase context-token atlas."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.context_token_atlas import ContextTokenAtlasSpec, ContextTokenKey, TokenCrop, ContextTokenPhaseAtlas, required_context_tokens
from experiments.context_token_atlas_capture import ContextTokenCaptureRequest, build_runtime_manifest, capture_or_resume
from experiments.context_token_effect_capture_lab import capture_context_token_phase_grid
from experiments.local_cooltype_api import FontFaceIdentity
from experiments.offline_glyph_atlas_capture_worker import restart_photoshop


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sources() -> dict[str, str]:
    paths = (Path(__file__), Path("experiments/context_token_atlas.py"), Path("experiments/context_token_atlas_capture.py"), Path("experiments/context_token_effect_capture_lab.py"))
    return {str(path).replace("\\", "/"): _sha256(path) for path in paths}


def spec_from_payload(data: object) -> ContextTokenAtlasSpec:
    if not isinstance(data, dict) or not isinstance(data.get("font_identity"), dict) or not isinstance(data.get("crop"), dict):
        raise ValueError("context token probe spec is invalid")
    face, crop = data["font_identity"], data["crop"]
    identity = FontFaceIdentity(str(Path(face["path"]).resolve()), int(face["face_index"]), str(face["postscript_name"]), str(face["sha256"]), int(face["units_per_em"]))
    return ContextTokenAtlasSpec(identity, str(data["anti_alias"]), float(data["font_size_pt"]), float(data["dpi"]), int(data["phase_count"]), str(data["phase_tie_policy"]), float(data["anchor_x"]), float(data["anchor_y"]), int(data["tile_width"]), int(data["tile_height"]), TokenCrop(int(crop["left"]), int(crop["top"]), int(crop["width"]), int(crop["height"])), bool(data.get("document_geometry_verified", False)), float(data.get("vertical_phase_y", 0.0)), float(data.get("stroke_px", 0.0)))


def freeze(root: Path, spec_path: Path, text: str, *, phase_rows: int, verification_phase: int) -> dict:
    data = json.loads(spec_path.read_text(encoding="utf-8")); spec = spec_from_payload(data)
    tokens = required_context_tokens(text)
    if not text or "\r" in text or "\n" in text or not tokens or phase_rows < 1 or spec.phase_count % phase_rows or not 0 <= verification_phase < spec.phase_count:
        raise ValueError("context probe requires one non-empty line and valid phase geometry")
    root.mkdir(parents=True, exist_ok=True); path = root / "route_freeze.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    spec.font_identity.verify_current_file()
    result = {"schema": "cooltype-context-token-vertical-phase-probe-freeze-v1", "created_utc": datetime.now(timezone.utc).isoformat(), "spec_path": str(spec_path.resolve()), "spec_sha256": _sha256(spec_path), "text": text, "tokens": [{"left": x.left, "token": x.token, "right": x.right} for x in tokens], "phase_rows": phase_rows, "verification_phase": verification_phase, "sources_sha256": _sources(), "runtime_policy": "offline_validation_only; Photoshop_prohibited_at_runtime"}
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _read(root: Path):
    freeze_data = json.loads((root / "route_freeze.json").read_text(encoding="utf-8"))
    if freeze_data.get("schema") != "cooltype-context-token-vertical-phase-probe-freeze-v1" or freeze_data.get("sources_sha256") != _sources():
        raise LookupError("context token probe route is stale")
    spec_path = Path(freeze_data["spec_path"])
    if _sha256(spec_path) != freeze_data["spec_sha256"]:
        raise LookupError("context token probe spec changed after freeze")
    spec = spec_from_payload(json.loads(spec_path.read_text(encoding="utf-8")))
    tokens = tuple(ContextTokenKey(str(x["left"]), str(x["token"]), str(x["right"])) for x in freeze_data["tokens"])
    if tokens != required_context_tokens(str(freeze_data["text"])):
        raise LookupError("context token probe text mapping changed")
    return freeze_data, spec, tokens


def run(root: Path) -> dict:
    frozen, spec, tokens = _read(root); request = ContextTokenCaptureRequest(spec, tokens, phase_rows=int(frozen["phase_rows"]))
    capture_or_resume(request, root / "capture")
    manifest = root / "runtime.json"; build_runtime_manifest(root / "capture", manifest)
    atlas = ContextTokenPhaseAtlas.from_manifest(spec, manifest); phase = int(frozen["verification_phase"])
    independent = root / f"independent_phase_{phase:04d}.png"; samples = tuple(key.left + key.token + key.right for key in tokens)
    for attempt in range(2):
        try:
            capture_context_token_phase_grid(independent, spec.font_identity.postscript_name, spec.font_size_pt, spec.dpi, spec.anti_alias, samples, phase_count=spec.phase_count, phase_start=phase, phase_rows=1, tile_width=spec.tile_width, tile_height=spec.tile_height, anchor_x=spec.anchor_x, anchor_y=spec.anchor_y + spec.vertical_phase_y, stroke_px=spec.stroke_px)
            break
        except Exception:
            if attempt:
                raise
            restart_photoshop()
    alpha = np.asarray(Image.open(independent).convert("RGBA"))[:, :, 3]; rows = []
    for index, key in enumerate(tokens):
        reference = alpha[:, index * spec.tile_width:(index + 1) * spec.tile_width]
        candidate = atlas.alpha_tile(key, phase)
        rows.append({"token": key.serialized, "mismatches": int(np.count_nonzero(reference != candidate)), "exact_alpha_ratio": float(np.mean(reference == candidate))})
    report = {"schema": "cooltype-context-token-vertical-phase-probe-report-v1", "route_frozen": True, "route_freeze_path": str((root / "route_freeze.json").resolve()), "route_freeze_sha256": _sha256(root / "route_freeze.json"), "runtime_manifest_path": str(manifest.resolve()), "runtime_manifest_sha256": _sha256(manifest), "verification_phase": phase, "case_count": len(rows), "cases": rows, "all_exact_alpha": all(x["mismatches"] == 0 for x in rows)}
    (root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True); parser.add_argument("--spec", type=Path, required=True); parser.add_argument("--text", required=True); parser.add_argument("--phase-rows", type=int, default=16); parser.add_argument("--verification-phase", type=int, default=37)
    args = parser.parse_args(); freeze(args.root, args.spec, args.text, phase_rows=args.phase_rows, verification_phase=args.verification_phase)
    # Windows console code pages need an ASCII-safe progress payload; files
    # themselves remain UTF-8 and preserve token identities verbatim.
    print(json.dumps(run(args.root), ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
