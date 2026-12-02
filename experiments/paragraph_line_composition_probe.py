"""Offline probe: can a paragraph alpha mask be composed from isolated lines?"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.exact_paragraph_run_atlas import ExactParagraphRunAtlas
from experiments.exact_paragraph_run_capture_worker import _spec_from_payload
from experiments.offline_glyph_atlas_capture_worker import restart_photoshop
from experiments.paragraph_run_capture_lab import capture_paragraph_phase_strip


def isolated_lines(text: str) -> tuple[str, ...]:
    """Keep exact hard-return geometry while exposing only one source line."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    return tuple("\r".join(line if index == selected else "" for index, line in enumerate(lines)) for selected in range(len(lines)))


def _capture(path: Path, spec, text: str, phase: int) -> np.ndarray:
    for attempt in range(2):
        try:
            capture_paragraph_phase_strip(path, text=text, font_name=spec.font_identity.postscript_name, font_size_pt=spec.font_size_pt, dpi=spec.dpi, anti_alias=spec.anti_alias, canvas_width=spec.canvas_width, canvas_height=spec.canvas_height, x=spec.x, y=spec.y, text_width=spec.text_width, text_height=spec.text_height, leading=spec.leading, justification=spec.justification, stroke_px=spec.stroke_px, phase_count=spec.phase_count, phase_start=phase, strip_count=1)
            break
        except Exception:
            if attempt:
                raise
            restart_photoshop()
    return np.asarray(Image.open(path).convert("RGBA"))[:, :, 3]


def run(spec_path: str | Path, root: str | Path, *, phase: int = 0) -> dict:
    spec = _spec_from_payload(json.loads(Path(spec_path).read_text(encoding="utf-8")))
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    full = _capture(root / "full.png", spec, spec.text, phase)
    parts = [_capture(root / f"line_{index + 1}.png", spec, text, phase) for index, text in enumerate(isolated_lines(spec.text))]
    composed = np.maximum.reduce(parts) if parts else np.zeros_like(full)
    result = {"schema": "cooltype-paragraph-line-composition-probe-v1", "line_count": len(parts), "mismatches": int(np.count_nonzero(full != composed)), "exact_alpha_ratio": float(np.mean(full == composed)), "composable_exact": bool(np.array_equal(full, composed)), "runtime_policy": "discovery_only; no_runtime_claim_without_fresh_holdout"}
    (root / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def run_against_atlas(spec_path: str | Path, atlas_path: str | Path, root: str | Path, *, phases: tuple[int, ...]) -> dict:
    """Test line composition against pre-measured full paragraph phases."""
    if len(phases) < 15 or len(set(phases)) != len(phases):
        raise ValueError("line composition holdout requires at least 15 distinct phases")
    spec = _spec_from_payload(json.loads(Path(spec_path).read_text(encoding="utf-8")))
    atlas = ExactParagraphRunAtlas.from_manifest(spec, atlas_path)
    root = Path(root); rows = []
    for phase in phases:
        parts = [_capture(root / f"phase_{phase:04d}_line_{index + 1}.png", spec, text, phase) for index, text in enumerate(isolated_lines(spec.text))]
        composed = np.maximum.reduce(parts)
        reference = atlas.alpha_phase(phase)
        rows.append({"phase": phase, "mismatches": int(np.count_nonzero(reference != composed)), "exact_alpha_ratio": float(np.mean(reference == composed))})
    result = {"schema": "cooltype-paragraph-line-composition-multiphase-probe-v1", "case_count": len(rows), "cases": rows, "all_exact_alpha": all(row["mismatches"] == 0 for row in rows), "runtime_policy": "discovery_only; no_runtime_claim_without_fresh_holdout"}
    root.mkdir(parents=True, exist_ok=True); (root / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _crop(alpha: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(alpha)
    if not len(ys):
        raise LookupError("line probe has no ink")
    return alpha[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def run_anchored_line_reuse(
    spec_path: str | Path, source_root: str | Path, root: str | Path, *, source_line_index: int, phases: tuple[int, ...],
    canonical_anchor_x: float | None = None, canonical_anchor_y: float | None = None,
) -> dict:
    """Test reuse of a line only after preserving its exact vertical anchor."""
    if len(phases) < 15 or len(set(phases)) != len(phases):
        raise ValueError("anchored line reuse requires at least 15 distinct phases")
    spec = _spec_from_payload(json.loads(Path(spec_path).read_text(encoding="utf-8")))
    lines = isolated_lines(spec.text)
    if not 0 <= source_line_index < len(lines):
        raise ValueError("source line index is outside the paragraph")
    text = spec.text.replace("\r\n", "\n").replace("\r", "\n").split("\n")[source_line_index]
    anchored = replace(
        spec, text=text,
        x=spec.x if canonical_anchor_x is None else canonical_anchor_x,
        y=spec.y + source_line_index * spec.leading if canonical_anchor_y is None else canonical_anchor_y,
    )
    source_root, root = Path(source_root), Path(root); rows = []
    for phase in phases:
        reference = _crop(np.asarray(Image.open(source_root / f"phase_{phase:04d}_line_{source_line_index + 1}.png").convert("RGBA"))[:, :, 3])
        candidate = _crop(_capture(root / f"phase_{phase:04d}.png", anchored, text, phase))
        rows.append({"phase": phase, "reference_shape": list(reference.shape), "candidate_shape": list(candidate.shape), "mismatches": int(np.count_nonzero(reference != candidate)) if reference.shape == candidate.shape else None})
    result = {"schema": "cooltype-paragraph-anchored-line-reuse-probe-v1", "line": text, "source_line_index": source_line_index, "canonical_anchor_x": anchored.x, "canonical_anchor_y": anchored.y, "case_count": len(rows), "cases": rows, "all_exact_alpha": all(row["mismatches"] == 0 for row in rows), "runtime_policy": "discovery_only; vertical_anchor_phase_and_integer_translation_require_separate_proof"}
    root.mkdir(parents=True, exist_ok=True); (root / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True); parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--atlas", type=Path); parser.add_argument("--source-probe", type=Path); parser.add_argument("--source-line-index", type=int, default=0); parser.add_argument("--canonical-anchor-x", type=float); parser.add_argument("--canonical-anchor-y", type=float); parser.add_argument("--phases", default="0,4,8,12,16,20,24,28,32,36,37,40,44,48,56")
    args = parser.parse_args()
    phases = tuple(int(value) for value in args.phases.split(",") if value)
    result = run_anchored_line_reuse(args.spec, args.source_probe, args.root, source_line_index=args.source_line_index, phases=phases, canonical_anchor_x=args.canonical_anchor_x, canonical_anchor_y=args.canonical_anchor_y) if args.source_probe else run_against_atlas(args.spec, args.atlas, args.root, phases=phases) if args.atlas else run(args.spec, args.root)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
