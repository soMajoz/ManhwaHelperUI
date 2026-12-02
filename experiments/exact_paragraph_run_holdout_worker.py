"""Fresh multi-phase holdout for one checksum-bound exact paragraph-run atlas."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.exact_paragraph_run_atlas import ExactParagraphRunAtlas
from experiments.exact_paragraph_run_capture_worker import _spec_from_payload
from experiments.offline_glyph_atlas_capture_worker import restart_photoshop
from experiments.paragraph_run_capture_lab import capture_paragraph_phase_strip


FREEZE_SCHEMA = "cooltype-exact-paragraph-run-holdout-freeze-v1"
REPORT_SCHEMA = "cooltype-exact-paragraph-run-holdout-report-v1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sources() -> dict[str, str]:
    paths = (Path(__file__), Path("experiments/exact_paragraph_run_atlas.py"), Path("experiments/paragraph_run_capture_lab.py"))
    return {str(path).replace("\\", "/"): _sha256(path) for path in paths}


def freeze_holdout(root: Path, *, spec_path: Path, atlas_path: Path, phases: tuple[int, ...]) -> dict:
    if len(phases) < 15 or len(set(phases)) != len(phases):
        raise ValueError("paragraph exact holdout requires at least 15 unique phases")
    spec = _spec_from_payload(json.loads(spec_path.read_text(encoding="utf-8")))
    if any(not 0 <= phase < spec.phase_count for phase in phases):
        raise ValueError("holdout phase lies outside the frozen atlas")
    ExactParagraphRunAtlas.from_manifest(spec, atlas_path)
    root.mkdir(parents=True, exist_ok=True); path = root / "route_freeze.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    data = {
        "schema": FREEZE_SCHEMA, "created_utc": datetime.now(timezone.utc).isoformat(),
        "spec_path": str(spec_path.resolve()), "spec_sha256": _sha256(spec_path),
        "atlas_path": str(atlas_path.resolve()), "atlas_sha256": _sha256(atlas_path),
        "phases": list(phases), "sources_sha256": _sources(),
        "runtime_policy": "offline_validation_only; Photoshop_prohibited_at_runtime",
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def _read(root: Path):
    freeze = json.loads((root / "route_freeze.json").read_text(encoding="utf-8"))
    if freeze.get("schema") != FREEZE_SCHEMA or freeze.get("sources_sha256") != _sources():
        raise LookupError("paragraph holdout route is stale")
    spec_path, atlas_path = Path(freeze["spec_path"]), Path(freeze["atlas_path"])
    if _sha256(spec_path) != freeze["spec_sha256"] or _sha256(atlas_path) != freeze["atlas_sha256"]:
        raise LookupError("paragraph holdout inputs changed after freeze")
    spec = _spec_from_payload(json.loads(spec_path.read_text(encoding="utf-8")))
    return freeze, spec, ExactParagraphRunAtlas.from_manifest(spec, atlas_path)


def _capture(root: Path, spec, phase: int) -> Path:
    path = root / "photoshop" / f"phase_{phase:04d}.png"
    if path.is_file():
        try:
            alpha = np.asarray(Image.open(path).convert("RGBA"))[:, :, 3]
            if alpha.shape == (spec.canvas_height, spec.canvas_width) and np.any(alpha):
                return path
        except Exception:
            pass
    for attempt in range(2):
        try:
            capture_paragraph_phase_strip(path, text=spec.text, font_name=spec.font_identity.postscript_name, font_size_pt=spec.font_size_pt, dpi=spec.dpi, anti_alias=spec.anti_alias, canvas_width=spec.canvas_width, canvas_height=spec.canvas_height, x=spec.x, y=spec.y, text_width=spec.text_width, text_height=spec.text_height, leading=spec.leading, justification=spec.justification, stroke_px=spec.stroke_px, phase_count=spec.phase_count, phase_start=phase, strip_count=1)
            break
        except Exception:
            if attempt:
                raise
            restart_photoshop()
    return path


def run_holdout(root: Path) -> dict:
    freeze, spec, atlas = _read(root); rows = []
    for phase in freeze["phases"]:
        path = _capture(root, spec, int(phase))
        reference = np.asarray(Image.open(path).convert("RGBA"))[:, :, 3]
        candidate = atlas.alpha_phase(int(phase))
        rows.append({"phase": int(phase), "reference_path": str(path.resolve()), "reference_sha256": _sha256(path), "mismatches": int(np.count_nonzero(reference != candidate)), "exact_alpha_ratio": float(np.mean(reference == candidate))})
    report = {"schema": REPORT_SCHEMA, "holdout_route_frozen": True, "route_freeze_path": str((root / "route_freeze.json").resolve()), "route_freeze_sha256": _sha256(root / "route_freeze.json"), "case_count": len(rows), "cases": rows, "all_exact_alpha": all(row["mismatches"] == 0 and row["exact_alpha_ratio"] == 1.0 for row in rows)}
    (root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True); parser.add_argument("--spec", type=Path, required=True); parser.add_argument("--atlas", type=Path, required=True)
    parser.add_argument("--phases", default="0,4,8,12,16,20,24,28,32,36,37,40,44,48,56")
    args = parser.parse_args(); phases = tuple(int(value) for value in args.phases.split(",") if value)
    freeze_holdout(args.root, spec_path=args.spec, atlas_path=args.atlas, phases=phases)
    print(json.dumps(run_holdout(args.root), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
