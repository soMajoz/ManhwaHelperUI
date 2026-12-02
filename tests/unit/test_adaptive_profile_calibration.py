import hashlib
import json

from experiments.adaptive_profile_calibration import process_queue
from experiments.adaptive_profile_family import queue_unknown_profile


def test_unknown_queue_is_dry_run_calibrated_only_outside_runtime(tmp_path):
    font = tmp_path / "face.ttf"; font.write_bytes(b"font")
    identity = {"path": str(font), "face_index": 0, "postscript_name": "Face", "sha256": hashlib.sha256(font.read_bytes()).hexdigest(), "units_per_em": 1000}
    queue = tmp_path / "queue.json"
    queue_unknown_profile(queue, "Face", identity, 101, "smooth")

    result = process_queue(queue, tmp_path / "profiles", dry_run=True)

    assert result["results"][0]["action"] == "would_capture_and_fit"
    assert "completed_request_keys" not in json.loads(queue.read_text(encoding="utf-8"))
