"""Resumable offline queue for one Alt-drag base per exact preset profile."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.profiled_alt_drag_frame import capture_base_profile


def run_all(profile_catalog: str | Path, output: str | Path) -> dict:
    catalog_path = Path(profile_catalog)
    data = json.loads(catalog_path.read_text(encoding="utf-8"))
    completed = 0
    for index, item in enumerate(data.get("profiles", []), start=1):
        job = item.get("job", {})
        capture_base_profile(catalog_path, output, font_name=str(job["font_name"]),
                             font_size_pt=float(job["font_size_pt"]), anti_alias=str(job["anti_alias"]))
        completed += 1
        print(f"base-frame {completed}/{len(data['profiles'])}: {job['font_name']} {job['font_size_pt']}", flush=True)
    return json.loads(Path(output).read_text(encoding="utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-catalog", type=Path, default=Path("tmp/preset_font_calibration/profile_catalog.json"))
    parser.add_argument("--output", type=Path, default=Path("tmp/profiled_alt_drag_frames.json"))
    args = parser.parse_args()
    print(json.dumps(run_all(args.profile_catalog, args.output), ensure_ascii=False, indent=2))
