"""Assemble evidence for every integer blur Size from 1 through 10."""
from __future__ import annotations

import json
from pathlib import Path


SOURCES = {
    "default": Path("tmp/preset_font_effect_collision_holdout.json"),
    "parameter": Path("tmp/preset_font_effect_parameter_holdout.json"),
    "intermediate": Path("tmp/preset_font_effect_intermediate_holdout.json"),
    "missing": Path("tmp/preset_font_effect_missing_integer_holdout.json"),
}
EVIDENCE = {
    "glow": {1: ("parameter", "glow1"), 2: ("intermediate", "glow2"), 3: ("missing", "glow3"),
             4: ("intermediate", "glow4"), 5: ("default", "glow"), 6: ("intermediate", "glow6"),
             7: ("missing", "glow7"), 8: ("intermediate", "glow8"), 9: ("intermediate", "glow9"),
             10: ("parameter", "glow10")},
    "shadow": {1: ("parameter", "shadow_near"), 2: ("intermediate", "shadow2"), 3: ("missing", "shadow3"),
               4: ("default", "shadow"), 5: ("missing", "shadow5"), 6: ("intermediate", "shadow6"),
               7: ("missing", "shadow7"), 8: ("intermediate", "shadow8"), 9: ("intermediate", "shadow9"),
               10: ("parameter", "shadow_far")},
}


def run(output: str | Path) -> dict:
    reports = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in SOURCES.items()}
    entries = []
    for effect_kind, sizes in EVIDENCE.items():
        for size, (source, effect_name) in sizes.items():
            rows = [row for row in reports[source]["cases"] if row["effect"] == effect_name]
            entries.append({
                "effect": effect_kind, "size_px": size, "source": str(SOURCES[source]),
                "cases": len(rows), "passed_cases": sum(row["mutual_support_within_1px"] for row in rows),
                "all_mutual_support_within_1px": len(rows) == 12 and all(row["mutual_support_within_1px"] for row in rows),
            })
    report = {
        "kind": "post_freeze_effect_size_1_to_10_coverage",
        "entries": entries,
        "all_sizes_covered": len(entries) == 20 and all(entry["all_mutual_support_within_1px"] for entry in entries),
    }
    Path(output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run("tmp/effect_size_1_to_10_coverage.json"), ensure_ascii=False, indent=2))
