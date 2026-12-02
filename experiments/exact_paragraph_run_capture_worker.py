"""Resumable offline worker for one full exact Photoshop paragraph-run atlas."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.exact_paragraph_run_atlas import ExactParagraphRunSpec, ExactParagraphRunAtlas, build_manifest
from experiments.local_cooltype_api import FontFaceIdentity
from experiments.offline_glyph_atlas_capture_worker import restart_photoshop
from experiments.paragraph_run_capture_lab import capture_paragraph_phase_strip


FREEZE = "route_freeze.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _spec_payload(spec: ExactParagraphRunSpec) -> dict:
    face = spec.font_identity
    return {
        "font_identity": {"path": face.path, "face_index": face.face_index, "postscript_name": face.postscript_name, "sha256": face.sha256, "units_per_em": face.units_per_em},
        "anti_alias": spec.anti_alias, "font_size_pt": spec.font_size_pt, "dpi": spec.dpi, "text": spec.text,
        "canvas_width": spec.canvas_width, "canvas_height": spec.canvas_height, "x": spec.x, "y": spec.y,
        "text_width": spec.text_width, "text_height": spec.text_height, "leading": spec.leading,
        "justification": spec.justification, "stroke_px": spec.stroke_px, "phase_count": spec.phase_count, "auto_leading": spec.auto_leading,
    }


def _spec_from_payload(data: object) -> ExactParagraphRunSpec:
    if not isinstance(data, dict) or not isinstance(data.get("font_identity"), dict):
        raise ValueError("paragraph run spec is invalid")
    face = data["font_identity"]
    identity = FontFaceIdentity(str(Path(face["path"]).resolve()), int(face["face_index"]), str(face["postscript_name"]), str(face["sha256"]), int(face["units_per_em"]))
    return ExactParagraphRunSpec(identity, str(data["anti_alias"]), float(data["font_size_pt"]), float(data["dpi"]), str(data["text"]), int(data["canvas_width"]), int(data["canvas_height"]), float(data["x"]), float(data["y"]), float(data["text_width"]), float(data["text_height"]), float(data["leading"]), str(data["justification"]), float(data.get("stroke_px", 0.0)), int(data["phase_count"]), bool(data.get("auto_leading", False)))


def _sources() -> dict[str, str]:
    paths = (Path(__file__), Path("experiments/exact_paragraph_run_atlas.py"), Path("experiments/paragraph_run_capture_lab.py"))
    return {str(path).replace("\\", "/"): _sha256(path) for path in paths}


def freeze_route(root: Path, spec: ExactParagraphRunSpec, *, phase_rows: int, verification_phase: int) -> dict:
    if phase_rows < 1 or spec.phase_count % phase_rows or not 0 <= verification_phase < spec.phase_count:
        raise ValueError("invalid paragraph phase capture geometry")
    root.mkdir(parents=True, exist_ok=True); path = root / FREEZE
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    spec.verify_current_font()
    data = {
        "schema": "cooltype-exact-paragraph-run-capture-route-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "spec": _spec_payload(spec), "phase_rows": phase_rows, "verification_phase": verification_phase,
        "sources_sha256": _sources(), "runtime_policy": "offline_worker_only; exact_paragraph_run_only; unknown_run_is_error",
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def _read_freeze(root: Path) -> tuple[dict, ExactParagraphRunSpec]:
    data = json.loads((root / FREEZE).read_text(encoding="utf-8"))
    if data.get("schema") != "cooltype-exact-paragraph-run-capture-route-v1" or data.get("sources_sha256") != _sources():
        raise LookupError("paragraph run route freeze is stale or invalid")
    spec = _spec_from_payload(data.get("spec")); spec.verify_current_font()
    return data, spec


def _valid_strip(path: Path, spec: ExactParagraphRunSpec, rows: int) -> bool:
    try:
        alpha = np.asarray(Image.open(path).convert("RGBA"))[:, :, 3]
        return alpha.shape == (spec.canvas_height, spec.canvas_width * rows) and bool(np.any(alpha))
    except Exception:
        return False


def _capture(root: Path, spec: ExactParagraphRunSpec, *, start: int, rows: int) -> Path:
    path = root / f"strip_{start:04d}.png"
    if not _valid_strip(path, spec, rows):
        for attempt in range(2):
            try:
                capture_paragraph_phase_strip(path, text=spec.text, font_name=spec.font_identity.postscript_name, font_size_pt=spec.font_size_pt, dpi=spec.dpi, anti_alias=spec.anti_alias, canvas_width=spec.canvas_width, canvas_height=spec.canvas_height, x=spec.x, y=spec.y, text_width=spec.text_width, text_height=spec.text_height, leading=spec.leading, auto_leading=spec.auto_leading, justification=spec.justification, stroke_px=spec.stroke_px, phase_count=spec.phase_count, phase_start=start, strip_count=rows)
                break
            except Exception:
                if attempt:
                    raise
                restart_photoshop()
    if not _valid_strip(path, spec, rows):
        raise RuntimeError("Photoshop paragraph phase strip is invalid")
    return path


def _split_strip(path: Path, root: Path, spec: ExactParagraphRunSpec, start: int, rows: int) -> dict[int, Path]:
    rgba = np.asarray(Image.open(path).convert("RGBA")); result = {}
    for offset in range(rows):
        phase = start + offset; target = root / f"phase_{phase:04d}.png"
        if not _valid_strip(target, spec, 1):
            Image.fromarray(rgba[:, offset * spec.canvas_width:(offset + 1) * spec.canvas_width]).save(target)
        result[phase] = target
    return result


def capture_and_verify(root: Path) -> dict:
    freeze, spec = _read_freeze(root); rows = int(freeze["phase_rows"]); paths = {}
    for start in range(0, spec.phase_count, rows):
        paths.update(_split_strip(_capture(root, spec, start=start, rows=rows), root, spec, start, rows))
    manifest = root / "atlas.json"; build_manifest(spec, paths, manifest); atlas = ExactParagraphRunAtlas.from_manifest(spec, manifest)
    phase = int(freeze["verification_phase"]); independent = root / f"independent_phase_{phase:04d}.png"
    if not _valid_strip(independent, spec, 1):
        _capture(root, spec, start=phase, rows=1).replace(independent)
    reference = np.asarray(Image.open(independent).convert("RGBA"))[:, :, 3]; candidate = atlas.alpha_phase(phase)
    proof = {"phase": phase, "reference_sha256": _sha256(independent), "mismatches": int(np.count_nonzero(reference != candidate)), "exact_alpha_ratio": float(np.mean(reference == candidate))}
    report = {"schema": "cooltype-exact-paragraph-run-verification-v1", "route_freeze_sha256": _sha256(root / FREEZE), "atlas_sha256": _sha256(manifest), "independent": proof, "passed": proof["mismatches"] == 0, "runtime_policy": "offline_png_only; exact_paragraph_key_required; Photoshop_prohibited_at_runtime"}
    (root / "verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if not report["passed"]:
        raise RuntimeError("independent paragraph phase does not match")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True); parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--phase-rows", type=int, default=16); parser.add_argument("--verification-phase", type=int, default=37)
    args = parser.parse_args(); spec = _spec_from_payload(json.loads(args.spec.read_text(encoding="utf-8")))
    freeze_route(args.root, spec, phase_rows=args.phase_rows, verification_phase=args.verification_phase)
    print(json.dumps(capture_and_verify(args.root), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
