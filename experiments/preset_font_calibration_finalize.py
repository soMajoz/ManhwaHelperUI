"""Produce immutable completion diagnostics after the preset calibration batch."""
from __future__ import annotations

import json
from pathlib import Path

from experiments.preset_font_boundary_audit import build_boundary_audit
from experiments.preset_font_calibration_gate import build_gate
from experiments.preset_font_profile_catalog import publish_catalog


def finalize(scope: str | Path, output_root: str | Path, output_dir: str | Path) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    gate = build_gate(scope, output_root)
    visual_dir = output_dir / "preset_font_visual_audit"
    boundary = build_boundary_audit(scope, output_root, visual_dir)
    catalog = None
    if gate["all_artifacts_verified"]:
        catalog = publish_catalog(scope, output_root, Path(output_root) / "profile_catalog.json")
    (output_dir / "preset_font_calibration_gate.json").write_text(json.dumps(gate, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "preset_font_boundary_audit.json").write_text(json.dumps(boundary, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"gate": gate, "boundary": boundary, "profile_catalog": catalog}


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", type=Path, default=Path("tmp/preset_font_training_scope.json"))
    parser.add_argument("--output-root", type=Path, default=Path("tmp/preset_font_calibration"))
    parser.add_argument("--output-dir", type=Path, default=Path("tmp"))
    args = parser.parse_args()
    print(json.dumps(finalize(args.scope, args.output_root, args.output_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
