from pathlib import Path


def test_queue_cli_is_declared_without_a_photoshop_launch_path():
    source = Path("experiments/offline_exact_calibration_queue.py").read_text(encoding="utf-8")
    assert 'commands.add_parser("request"' in source
    assert 'commands.add_parser("promote"' in source
    assert "capture_measurement(" not in source
    assert "capture_and_verify(" not in source


def test_runtime_registry_only_reads_local_catalog_or_writes_a_pending_request():
    source = Path("experiments/exact_calibration_registry.py").read_text(encoding="utf-8")
    assert "Photoshop.Application" not in source
    assert "win32com" not in source
    assert "capture_" not in source
    assert '"use_promoted_exact_route"' in source
    assert '"queue_offline_calibration"' in source
