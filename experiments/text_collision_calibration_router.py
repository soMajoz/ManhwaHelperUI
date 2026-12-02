"""UI-facing fail-closed route for known and newly saved text presets."""
from __future__ import annotations

from pathlib import Path

from experiments.exact_paragraph_run_atlas import ExactParagraphRunSpec
from experiments.exact_text_constraint_runtime import ExactTextConstraintRuntime, collision_key, text_collision_spec
from experiments.offline_exact_paragraph_run_calibration_queue import write_request


class TextCollisionCalibrationRouter:
    """Route a visual preset without rendering or starting Photoshop at runtime."""

    def __init__(self, runtime: ExactTextConstraintRuntime, request_root: str | Path) -> None:
        self._runtime = runtime
        self._request_root = Path(request_root)

    def route(self, visual_spec: ExactParagraphRunSpec) -> dict:
        """Return a local mask route or persist one idempotent base-profile request.

        It is safe to call on application initialization and after every preset
        save.  `write_request` refuses to overwrite a different job, therefore
        concurrent or repeated saves never replace calibration intent.
        """
        key = collision_key(visual_spec)
        if self._runtime.action_for(visual_spec) == "use_exact_text_mask":
            return {"action": "use_exact_text_mask", "collision_key": key}
        request_path = self._request_root / f"{key}.json"
        request = write_request(text_collision_spec(visual_spec), request_path)
        return {
            "action": "queue_offline_exact_paragraph_run_calibration",
            "collision_key": key,
            "request_key": request["request_key"],
            "request_file": str(request_path.resolve()),
        }
