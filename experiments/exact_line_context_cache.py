"""Fail-closed reusable cache for exact one-line paragraph alpha atlases."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from experiments.exact_paragraph_run_atlas import ExactParagraphRunAtlas, ExactParagraphRunSpec


@dataclass(frozen=True)
class ExactLineContextKey:
    profile_key: tuple[str, ...]
    text: str
    canvas_width: int
    canvas_height: int
    text_width: float
    text_height: float
    leading: float
    justification: str
    stroke_px: float
    vertical_phase_y: float

    @classmethod
    def from_spec(cls, spec: ExactParagraphRunSpec) -> "ExactLineContextKey":
        if "\r" in spec.text or "\n" in spec.text:
            raise LookupError("line context cache accepts exactly one visual line")
        return cls(
            spec.font_identity.cache_key + (spec.anti_alias, f"{spec.font_size_pt:.6f}", f"{spec.dpi:.6f}"),
            spec.text, spec.canvas_width, spec.canvas_height, spec.text_width, spec.text_height, spec.leading, spec.justification, spec.stroke_px,
            round(float(spec.y) - math.floor(float(spec.y)), 6),
        )

    @property
    def serialized(self) -> tuple[str, ...]:
        return self.profile_key + ("line_text_sha256", hashlib.sha256(self.text.encode("utf-8")).hexdigest(), "canvas", f"{self.canvas_width}x{self.canvas_height}", "frame", f"{self.text_width:.6f}x{self.text_height:.6f}", "leading", f"{self.leading:.6f}", "justification", self.justification, "stroke_px", f"{self.stroke_px:.6f}", "vertical_phase_y", f"{self.vertical_phase_y:.6f}")


def _translate(alpha: np.ndarray, *, dx: int, dy: int, width: int, height: int) -> np.ndarray:
    output = np.zeros((height, width), dtype=np.uint8)
    sx1, sy1, sx2, sy2 = max(0, -dx), max(0, -dy), min(alpha.shape[1], width - dx), min(alpha.shape[0], height - dy)
    if sx1 < sx2 and sy1 < sy2:
        output[sy1 + dy:sy2 + dy, sx1 + dx:sx2 + dx] = alpha[sy1:sy2, sx1:sx2]
    return output


class ExactLineContextCache:
    """Read-only cache; any profile/text/Y-phase mismatch is an error."""
    def __init__(self, entries: tuple[tuple[ExactParagraphRunSpec, ExactParagraphRunAtlas], ...]) -> None:
        self._entries = {ExactLineContextKey.from_spec(spec): (spec, atlas) for spec, atlas in entries}
        if len(self._entries) != len(entries):
            raise ValueError("line context cache repeats a key")

    def alpha_phase(self, target: ExactParagraphRunSpec, phase: int) -> np.ndarray:
        key = ExactLineContextKey.from_spec(target)
        try:
            source, atlas = self._entries[key]
        except KeyError as error:
            raise LookupError("no exact reusable line context for this text/layout/vertical phase") from error
        dx, dy = float(target.x) - float(source.x), float(target.y) - float(source.y)
        dx_int, dy_int = round(dx), round(dy)
        if abs(dx - dx_int) > 1e-6 or abs(dy - dy_int) > 1e-6:
            raise LookupError("line context requires integer translation after vertical-phase match")
        return _translate(atlas.alpha_phase(phase), dx=dx_int, dy=dy_int, width=target.canvas_width, height=target.canvas_height)

    def collision_phase(self, target: ExactParagraphRunSpec, phase: int) -> np.ndarray:
        return self.alpha_phase(target, phase) > 0

    def compose_alpha(self, targets: tuple[ExactParagraphRunSpec, ...], phase: int) -> np.ndarray:
        """Compose only already-resolved lines on one exact canvas."""
        if not targets:
            raise ValueError("line composition needs at least one resolved line")
        width, height = targets[0].canvas_width, targets[0].canvas_height
        if any(item.canvas_width != width or item.canvas_height != height for item in targets):
            raise LookupError("line composition requires one exact canvas")
        output = np.zeros((height, width), dtype=np.uint8)
        for target in targets:
            np.maximum(output, self.alpha_phase(target, phase), out=output)
        return output


def build_catalog_manifest(entries: tuple[tuple[ExactParagraphRunSpec, str | Path], ...], output_path: str | Path) -> dict:
    if not entries:
        raise ValueError("line context cache needs at least one atlas")
    output = Path(output_path); parent = output.parent.resolve(); rows = []
    for spec, raw in entries:
        source = Path(raw).resolve(); ExactParagraphRunAtlas.from_manifest(spec, source)
        rows.append({"key": list(ExactLineContextKey.from_spec(spec).serialized), "source_manifest": str(source.relative_to(parent) if source.is_relative_to(parent) else source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()})
    result = {"schema": "cooltype-exact-line-context-cache-v1", "runtime_policy": "offline_png_only; exact_line_layout_vertical_phase_required; integer_translation_only; unknown_line_is_error", "entries": rows}
    output.parent.mkdir(parents=True, exist_ok=True); output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
