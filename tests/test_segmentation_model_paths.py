from pathlib import Path

from core.text_detector.detector import DEFAULT_SEGMENT_MODEL
from utils.yolo_style_detector import YOLOSegmentStyleDetector


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_MODEL_PATH = (
    PROJECT_ROOT / "manhwa_models" / "manhwa_segment_v1_large.pt"
).resolve()


def test_segmentation_model_paths_are_resolved_from_project_root(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    assert Path(DEFAULT_SEGMENT_MODEL).resolve() == EXPECTED_MODEL_PATH
    assert Path(YOLOSegmentStyleDetector.DEFAULT_MODEL_PATH).resolve() == EXPECTED_MODEL_PATH
