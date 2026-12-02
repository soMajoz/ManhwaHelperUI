from pathlib import Path

from experiments import offline_exact_paragraph_run_calibration_batch_worker as batch


def test_batch_runs_in_name_order_and_advances_only_after_eligible_promotion(tmp_path, monkeypatch):
    first, second = tmp_path / "b.json", tmp_path / "a.json"
    first.write_text("{}", encoding="utf-8"); second.write_text("{}", encoding="utf-8")
    successful: set[Path] = set(); calls = []

    def fake_status(path):
        return {"eligible": True, "request_key": path.parent.name} if path in successful else {"eligible": False}

    def fake_worker(request, root):
        calls.append(request.name); successful.add(root / "promotion.json"); return {"passed": True}

    monkeypatch.setattr(batch, "promotion_status", fake_status)
    report = batch.run_batch((first, second), tmp_path / "runs", worker=fake_worker)
    assert calls == ["a.json", "b.json"]
    assert [entry["action"] for entry in report] == ["promoted", "promoted"]


def test_batch_skips_an_already_valid_promotion(tmp_path, monkeypatch):
    request = tmp_path / "a.json"; request.write_text("{}", encoding="utf-8")

    def fake_status(path):
        return {"eligible": True, "request_key": "known"}

    monkeypatch.setattr(batch, "promotion_status", fake_status)
    report = batch.run_batch((request,), tmp_path / "runs", worker=lambda *_: (_ for _ in ()).throw(AssertionError("must not run")))
    assert report == [{"request_file": str(request.resolve()), "action": "already_promoted", "request_key": "known"}]
