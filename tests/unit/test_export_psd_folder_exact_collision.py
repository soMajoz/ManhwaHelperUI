from types import SimpleNamespace

from application.services.export_psd_folder_service import ExportPSDFolderService
from utils.types_struct import BubbleData


def _bubble():
    return BubbleData(id=7, class_id=1, class_name="speech", x=10, y=20, w=100, h=40, text_content="Text")


def _service(result):
    service = object.__new__(ExportPSDFolderService)
    service._exact_collision_service = lambda: SimpleNamespace(
        route_and_shrink=lambda *args, **kwargs: result,
        route_and_center_detection=lambda *args, **kwargs: result,
    )
    service._build_exact_collision_spec = lambda *args, **kwargs: object()
    service._debug_log_only = lambda *args, **kwargs: None
    return service


def test_export_uses_exact_local_alt_result_without_scratch_photoshop():
    bubble = _bubble()
    service = _service({"applied": True, "y": 35.0, "h": 10.0})
    stats = service._apply_local_exact_alt_shrink([bubble], [SimpleNamespace()], 72, SimpleNamespace(), None)
    assert stats == {"processed": 1, "applied": 1, "fallback": 0, "queued": 0}
    assert bubble.auto_centered_coords == {
        "mode": "fast_alt_frame", "y": 35.0, "h": 10.0,
        "shrink_px": 30.0, "collision_source": "exact_local_mask",
    }


def test_export_queues_unknown_profile_and_never_calls_scratch_measurement():
    bubble = _bubble()
    service = _service({"applied": False, "action": "queue_offline_exact_paragraph_run_calibration"})
    stats = service._apply_local_exact_alt_shrink([bubble], [SimpleNamespace()], 72, SimpleNamespace(), None)
    assert stats == {"processed": 1, "applied": 0, "fallback": 1, "queued": 1}
    assert bubble.auto_centered_coords is None


def test_export_centers_ellipsis_from_exact_detection_mask_without_shrinking():
    bubble = _bubble()
    bubble.text_content = "..."
    service = _service({"applied": True, "y": 25.5, "h": 40.0, "center_rel_px": 14.5})

    stats = service._apply_local_exact_alt_shrink([bubble], [SimpleNamespace()], 72, SimpleNamespace(), None)

    assert stats == {"processed": 1, "applied": 1, "fallback": 0, "queued": 0}
    assert bubble.auto_centered_coords == {
        "mode": "detection_center", "y": 25.5, "h": 40.0,
        "shrink_px": 0.0, "collision_source": "exact_local_mask", "center_rel_px": 14.5,
    }
