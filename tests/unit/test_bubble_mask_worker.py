from UI.workers.bubble_mask_worker import BubbleMaskWorker


class _DummyService:
    pass


class _RecordingService:
    def __init__(self):
        self.seen_bubbles = []
        self.load_calls = 0
        self.seen_tile_manager = None

    def load_image_bgr(self, image_path):
        self.load_calls += 1
        return None

    def build_mask_for_bubble(self, image_path, bubble, settings, image_bgr=None, tile_manager=None):
        self.seen_bubbles.append(bubble)
        self.seen_tile_manager = tile_manager
        return {
            "id": bubble.id,
            "outer_polygon": [],
            "text_safe_polygon": [],
            "confidence": 0.0,
            "status": "fallback",
            "source": "geometry_fallback",
            "centroid": {"x": 0.0, "y": 0.0},
        }


def _own_signal_signatures(qobject):
    meta = qobject.metaObject()
    signatures = []
    for index in range(meta.methodOffset(), meta.methodCount()):
        method = meta.method(index)
        if method.methodType().name == "Signal":
            signatures.append(bytes(method.methodSignature()).decode())
    return signatures


def test_bubble_mask_worker_does_not_shadow_qthread_finished_signal():
    worker = BubbleMaskWorker(_DummyService(), "", [], None)

    own_signals = _own_signal_signatures(worker)

    assert "finished(int,int)" not in own_signals
    assert "mask_build_finished(int,int,PyQt_PyObject)" in own_signals


def test_bubble_mask_worker_uses_snapshots_instead_of_live_bubble_objects():
    bubble = type(
        "Bubble",
        (),
        {
            "id": 7,
            "class_id": 0,
            "class_name": "speech",
            "x": 10,
            "y": 20,
            "w": 30,
            "h": 40,
        },
    )()
    service = _RecordingService()
    worker = BubbleMaskWorker(service, "", [bubble], None)

    bubble.x = 999
    worker.run()

    assert service.seen_bubbles[0] is not bubble
    assert service.seen_bubbles[0].x == 10


def test_bubble_mask_worker_skips_full_decode_when_tile_manager_available():
    bubble = type(
        "Bubble",
        (),
        {
            "id": 8,
            "class_id": 0,
            "class_name": "speech",
            "x": 10,
            "y": 20,
            "w": 30,
            "h": 40,
        },
    )()
    service = _RecordingService()
    tile_manager = object()
    worker = BubbleMaskWorker(service, "huge_combined.png", [bubble], None, tile_manager=tile_manager)

    worker.run()

    assert service.load_calls == 0
    assert service.seen_tile_manager is tile_manager
