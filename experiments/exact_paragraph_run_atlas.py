"""Fail-closed, complete-phase atlas for one full Photoshop paragraph run."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.local_cooltype_api import FontFaceIdentity, phase_profile_runtime_key


SCHEMA = "cooltype-exact-paragraph-run-atlas-v1"
SUPPORTED_ANTI_ALIAS = frozenset({"sharp", "crisp", "strong", "smooth", "none"})


@dataclass(frozen=True)
class ExactParagraphRunSpec:
    font_identity: FontFaceIdentity
    anti_alias: str
    font_size_pt: float
    dpi: float
    text: str
    canvas_width: int
    canvas_height: int
    x: float
    y: float
    text_width: float
    text_height: float
    leading: float
    justification: str
    stroke_px: float = 0.0
    phase_count: int = 64
    auto_leading: bool = False

    def __post_init__(self) -> None:
        if (
            not self.text or self.anti_alias not in SUPPORTED_ANTI_ALIAS or self.justification not in {"left", "center", "right"}
            or min(self.canvas_width, self.canvas_height, self.text_width, self.text_height, self.phase_count) <= 0
            or (not self.auto_leading and self.leading <= 0)
            or self.stroke_px < 0
        ):
            raise ValueError("invalid exact paragraph run specification")

    @property
    def runtime_key(self) -> tuple[str, ...]:
        return phase_profile_runtime_key(self.font_identity, self.anti_alias, self.font_size_pt, self.dpi) + (
            "exact_paragraph_run", hashlib.sha256(self.text.encode("utf-8")).hexdigest(),
            "canvas", f"{self.canvas_width}x{self.canvas_height}",
            "position", f"{self.x:.6f},{self.y:.6f}",
            "text_box", f"{self.text_width:.6f}x{self.text_height:.6f}",
            "leading", "auto" if self.auto_leading else f"{self.leading:.6f}", "justification", self.justification,
            "stroke_px", f"{self.stroke_px:.6f}", "phase_count", str(self.phase_count),
        )

    def verify_current_font(self) -> None:
        self.font_identity.verify_current_file()


class ExactParagraphRunAtlas:
    def __init__(self, spec: ExactParagraphRunSpec, phases: dict[int, np.ndarray]) -> None:
        if set(phases) != set(range(spec.phase_count)):
            raise LookupError("exact paragraph run needs every horizontal phase")
        expected = (spec.canvas_height, spec.canvas_width)
        if any(value.ndim != 2 or value.shape != expected for value in phases.values()):
            raise ValueError(f"paragraph phase image must be {expected}")
        self.spec = spec
        self._phases = {phase: alpha.copy() for phase, alpha in phases.items()}

    def alpha_phase(self, phase: int) -> np.ndarray:
        if phase not in self._phases:
            raise LookupError("paragraph horizontal phase is not calibrated")
        return self._phases[phase].copy()

    def collision_phase(self, phase: int) -> np.ndarray:
        return self.alpha_phase(phase) > 0

    @classmethod
    def from_manifest(cls, spec: ExactParagraphRunSpec, manifest_path: str | Path) -> "ExactParagraphRunAtlas":
        spec.verify_current_font(); path = Path(manifest_path)
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema") != SCHEMA or data.get("runtime_key") != list(spec.runtime_key):
            raise LookupError("paragraph atlas does not match the exact run key")
        phases = {}
        for item in data.get("phases", []):
            phase = int(item.get("phase", -1)); image = path.parent / str(item.get("image_file", ""))
            if phase in phases or not image.is_file() or hashlib.sha256(image.read_bytes()).hexdigest() != item.get("sha256"):
                raise LookupError("paragraph phase checksum is invalid")
            phases[phase] = np.asarray(Image.open(image).convert("RGBA"))[:, :, 3]
        return cls(spec, phases)


def build_manifest(spec: ExactParagraphRunSpec, phase_paths: dict[int, str | Path], output_path: str | Path) -> dict:
    spec.verify_current_font()
    paths = {int(phase): Path(raw).resolve() for phase, raw in phase_paths.items()}
    ExactParagraphRunAtlas(spec, {phase: np.asarray(Image.open(path).convert("RGBA"))[:, :, 3] for phase, path in paths.items()})
    output = Path(output_path); parent = output.parent.resolve()
    result = {
        "schema": SCHEMA, "runtime_key": list(spec.runtime_key),
        "runtime_policy": "offline_png_only; complete_phase_coverage; exact_paragraph_geometry_and_effect_key_required; unknown_run_is_error",
        "phases": [
            {"phase": phase, "image_file": str(path.relative_to(parent) if path.is_relative_to(parent) else path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for phase, path in sorted(paths.items())
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
