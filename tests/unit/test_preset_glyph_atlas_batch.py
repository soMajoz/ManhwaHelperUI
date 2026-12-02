import json

from experiments.preset_glyph_atlas_batch import current_jobs, run_batch


def test_current_jobs_deduplicates_exact_style_signature(tmp_path):
    style = {"font_name": "A", "font_size": 20, "stroke": {"enabled": False}, "glow": {"enabled": False}}
    path = tmp_path / "presets.json"
    path.write_text(json.dumps({"one": {"styles": {"a": style}}, "two": {"styles": {"same": style, "other": {**style, "font_name": "B"}}}}), encoding="utf-8")
    assert current_jobs(path) == [("one", "a"), ("two", "other")]


def test_batch_runs_jobs_sequentially_and_records_a_failure(tmp_path):
    presets = tmp_path / "presets.json"; presets.write_text("{}", encoding="utf-8")
    events = []

    def build(_presets, preset, style, root):
        events.append(("build", preset, style))
        root.mkdir(parents=True, exist_ok=True)
        config = root / "config.json"; config.write_text(json.dumps({"texts": ["A"] * 15}), encoding="utf-8")
        return {"request_path": str(root / "request.json"), "holdout_config_path": str(config)}

    def pipeline(request, root, catalog, config, **kwargs):
        events.append(("pipeline", request, config))
        if "bad" in str(request):
            raise RuntimeError("expected")
        return {"gate": {"eligible": True}}

    report = run_batch(presets, tmp_path / "catalog", tmp_path / "out", jobs=[("p", "good"), ("p", "bad")], build=build, pipeline=pipeline)
    assert [row["status"] for row in report["jobs"]] == ["eligible", "failed"]
    assert report["all_eligible"] is False
    assert [item[0] for item in events] == ["build", "pipeline", "build", "pipeline"]
