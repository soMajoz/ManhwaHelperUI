from UI.workers.style_detection_worker import _create_style_detector


class Candidate:
    def __init__(self, available: bool, reason: str = ""):
        self.is_available = available
        self.unavailable_reason = reason


def test_semantic_backend_is_preferred_over_yolo_and_cv():
    calls = []
    semantic = Candidate(True)

    detector, backend, warning = _create_style_detector(
        None,
        semantic_factory=lambda **_kwargs: semantic,
        yolo_factory=lambda **_kwargs: calls.append("yolo"),
        fallback_factory=lambda: calls.append("cv"),
    )

    assert detector is semantic
    assert backend == "semantic ensemble"
    assert warning == ""
    assert calls == []


def test_backend_falls_back_to_yolo_then_cv_without_losing_functionality():
    yolo = Candidate(True)
    detector, backend, warning = _create_style_detector(
        None,
        semantic_factory=lambda **_kwargs: Candidate(False, "ensemble missing"),
        yolo_factory=lambda **_kwargs: yolo,
        fallback_factory=lambda: Candidate(True),
    )
    assert detector is yolo
    assert backend == "YOLO-seg"
    assert "ensemble missing" in warning

    cv = Candidate(True)
    detector, backend, warning = _create_style_detector(
        None,
        semantic_factory=lambda **_kwargs: Candidate(False, "ensemble missing"),
        yolo_factory=lambda **_kwargs: Candidate(False, "YOLO missing"),
        fallback_factory=lambda: cv,
    )
    assert detector is cv
    assert backend == "fallback CV"
    assert "YOLO missing" in warning

