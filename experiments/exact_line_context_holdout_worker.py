"""Fresh paragraph holdout for a composed, checksum-bound exact line cache."""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.exact_line_context_cache import ExactLineContextCache, ExactLineContextKey
from experiments.exact_paragraph_run_atlas import ExactParagraphRunAtlas
from experiments.exact_paragraph_run_capture_worker import _spec_from_payload
from experiments.paragraph_run_capture_lab import capture_paragraph_phase_strip
from experiments.offline_glyph_atlas_capture_worker import restart_photoshop


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sources() -> dict[str, str]:
    # Freeze every local module that participates in capture, manifest loading,
    # or cache composition.  A holdout is not reusable when any of these change.
    paths = (
        Path(__file__),
        Path("experiments/exact_line_context_cache.py"),
        Path("experiments/exact_paragraph_run_atlas.py"),
        Path("experiments/exact_paragraph_run_capture_worker.py"),
        Path("experiments/paragraph_run_capture_lab.py"),
        Path("experiments/offline_glyph_atlas_capture_worker.py"),
    )
    return {str(path).replace("\\", "/"): _sha(path) for path in paths}


def freeze(root: Path, *, target_spec: Path, source_specs: tuple[Path, ...], source_atlases: tuple[Path, ...], phases: tuple[int, ...]) -> dict:
    if len(source_specs) != len(source_atlases) or len(phases) < 15 or len(set(phases)) != len(phases):
        raise ValueError("line cache holdout requires matching source pairs and 15 unique phases")
    target = _spec_from_payload(json.loads(target_spec.read_text(encoding="utf-8")))
    lines = tuple(target.text.replace("\r\n", "\n").replace("\r", "\n").split("\n"))
    if len(lines) != len(source_specs) or any(not 0 <= phase < target.phase_count for phase in phases):
        raise ValueError("line cache holdout text/source layout is invalid")
    specs = tuple(_spec_from_payload(json.loads(path.read_text(encoding="utf-8"))) for path in source_specs)
    if tuple(spec.text for spec in specs) != lines:
        raise LookupError("canonical line texts do not match target paragraph lines")
    for spec, atlas in zip(specs, source_atlases):
        ExactParagraphRunAtlas.from_manifest(spec, atlas)
    root.mkdir(parents=True, exist_ok=True); path = root / "route_freeze.json"
    if path.exists(): return json.loads(path.read_text(encoding="utf-8"))
    data = {"schema": "cooltype-exact-line-context-holdout-freeze-v1", "created_utc": datetime.now(timezone.utc).isoformat(), "target_spec": str(target_spec.resolve()), "target_spec_sha256": _sha(target_spec), "source_specs": [str(path.resolve()) for path in source_specs], "source_spec_sha256": [_sha(path) for path in source_specs], "source_atlases": [str(path.resolve()) for path in source_atlases], "source_atlas_sha256": [_sha(path) for path in source_atlases], "phases": list(phases), "sources_sha256": _sources(), "runtime_policy": "offline_validation_only; line_cache_only; Photoshop_prohibited_at_runtime"}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"); return data


def _read(root: Path):
    frozen = json.loads((root / "route_freeze.json").read_text(encoding="utf-8"))
    if frozen.get("schema") != "cooltype-exact-line-context-holdout-freeze-v1" or frozen.get("sources_sha256") != _sources(): raise LookupError("line cache holdout is stale")
    target_path = Path(frozen["target_spec"]); specs = tuple(Path(path) for path in frozen["source_specs"]); atlases = tuple(Path(path) for path in frozen["source_atlases"])
    if _sha(target_path) != frozen["target_spec_sha256"] or [_sha(path) for path in specs] != frozen["source_spec_sha256"] or [_sha(path) for path in atlases] != frozen["source_atlas_sha256"]: raise LookupError("line cache holdout input changed")
    target = _spec_from_payload(json.loads(target_path.read_text(encoding="utf-8"))); source_specs = tuple(_spec_from_payload(json.loads(path.read_text(encoding="utf-8"))) for path in specs)
    # A repeated document line may deliberately reference the same canonical
    # spec/atlas.  Collapse only byte-identical references; equal cache keys
    # with different sources remain an ambiguity and must fail closed.
    entries = []; known: dict[ExactLineContextKey, tuple[object, Path]] = {}
    for spec, atlas_path in zip(source_specs, atlases):
        key = ExactLineContextKey.from_spec(spec); resolved_path = atlas_path.resolve()
        if key in known:
            prior_spec, prior_path = known[key]
            if spec != prior_spec or resolved_path != prior_path:
                raise LookupError("duplicate line cache key has conflicting canonical sources")
            continue
        known[key] = (spec, resolved_path)
        entries.append((spec, ExactParagraphRunAtlas.from_manifest(spec, resolved_path)))
    cache = ExactLineContextCache(tuple(entries))
    target_lines = tuple(target.text.replace("\r\n", "\n").replace("\r", "\n").split("\n")); resolved = tuple(replace(spec, x=target.x, y=target.y + index * target.leading) for index, spec in enumerate(source_specs))
    if tuple(spec.text for spec in source_specs) != target_lines: raise LookupError("line cache target line mapping is stale")
    return frozen, target, cache, resolved


def run(root: Path) -> dict:
    frozen, target, cache, lines = _read(root); rows=[]
    for phase in frozen["phases"]:
        path = root / "photoshop" / f"phase_{int(phase):04d}.png"
        for attempt in range(2):
            try:
                capture_paragraph_phase_strip(path, text=target.text, font_name=target.font_identity.postscript_name, font_size_pt=target.font_size_pt, dpi=target.dpi, anti_alias=target.anti_alias, canvas_width=target.canvas_width, canvas_height=target.canvas_height, x=target.x, y=target.y, text_width=target.text_width, text_height=target.text_height, leading=target.leading, justification=target.justification, stroke_px=target.stroke_px, phase_count=target.phase_count, phase_start=int(phase), strip_count=1); break
            except Exception:
                if attempt: raise
                restart_photoshop()
        reference=np.asarray(Image.open(path).convert("RGBA"))[:, :, 3]; candidate=cache.compose_alpha(lines, int(phase))
        rows.append({"phase":int(phase),"reference_path":str(path.resolve()),"reference_sha256":_sha(path),"mismatches":int(np.count_nonzero(reference!=candidate)),"exact_alpha_ratio":float(np.mean(reference==candidate))})
    report={"schema":"cooltype-exact-line-context-holdout-report-v1","holdout_route_frozen":True,"route_freeze_path":str((root/'route_freeze.json').resolve()),"route_freeze_sha256":_sha(root/'route_freeze.json'),"case_count":len(rows),"cases":rows,"all_exact_alpha":all(row['mismatches']==0 for row in rows)}
    (root/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8'); return report


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--root',type=Path,required=True); parser.add_argument('--target-spec',type=Path,required=True); parser.add_argument('--source-spec',type=Path,action='append',required=True); parser.add_argument('--source-atlas',type=Path,action='append',required=True); parser.add_argument('--phases',default='0,4,8,12,16,20,24,28,32,36,37,40,44,48,56')
    args=parser.parse_args(); phases=tuple(int(item) for item in args.phases.split(',') if item); freeze(args.root,target_spec=args.target_spec,source_specs=tuple(args.source_spec),source_atlases=tuple(args.source_atlas),phases=phases); print(json.dumps(run(args.root),ensure_ascii=True,indent=2))


if __name__ == '__main__': main()
