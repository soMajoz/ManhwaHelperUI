from pathlib import Path

from experiments.offline_glyph_atlas_pipeline import run_pipeline


def test_pipeline_composes_frozen_capture_promotion_and_holdout(tmp_path):
    events = []
    root = tmp_path / "route"; request = tmp_path / "request.json"; catalog = tmp_path / "catalog.json"

    def freeze_capture(request_path, capture_root, **kwargs):
        events.append(("capture_freeze", Path(request_path), Path(capture_root), kwargs)); return {}

    def capture_promote(capture_root):
        events.append(("promote", Path(capture_root)))
        Path(capture_root).mkdir(parents=True, exist_ok=True)
        (Path(capture_root) / "promotion.json").write_text("{}", encoding="utf-8")
        return {"passed": True}

    def freeze_evidence(promotions, evidence_root, config):
        events.append(("holdout_freeze", promotions, Path(evidence_root), config)); return {}

    def run_evidence(evidence_root, catalog_path):
        events.append(("holdout_run", Path(evidence_root), Path(catalog_path)))
        return {"all_mutual_support_within_1px": True}

    def route_gate(promotion_path, report_path):
        events.append(("gate", Path(promotion_path), Path(report_path)))
        return {"eligible": True}

    result = run_pipeline(
        request, root, catalog, {"texts": ["A"] * 15}, glyphs_per_chunk=7, phase_rows=16,
        freeze_capture=freeze_capture, capture_promote=capture_promote,
        freeze_evidence=freeze_evidence, run_evidence=run_evidence, route_gate=route_gate,
    )
    assert [event[0] for event in events] == ["capture_freeze", "promote", "holdout_freeze", "holdout_run", "gate"]
    assert events[0][3]["glyphs_per_chunk"] == 7
    assert events[2][1] == (root / "promotion.json",)
    assert result["eligible_candidate"] is True


def test_pipeline_refuses_a_passing_report_when_the_strict_gate_rejects_it(tmp_path):
    root = tmp_path / "route"

    def capture_promote(capture_root):
        Path(capture_root).mkdir(parents=True, exist_ok=True)
        (Path(capture_root) / "promotion.json").write_text("{}", encoding="utf-8")
        return {"passed": True}

    import pytest
    with pytest.raises(LookupError, match="not eligible"):
        run_pipeline(
            tmp_path / "request", root, tmp_path / "catalog", {"texts": ["A"] * 15},
            freeze_capture=lambda *args, **kwargs: {}, capture_promote=capture_promote,
            freeze_evidence=lambda *args, **kwargs: {}, run_evidence=lambda *args, **kwargs: {"all_mutual_support_within_1px": True},
            route_gate=lambda *args, **kwargs: {"eligible": False},
        )
