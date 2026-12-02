"""Measure a larger Photoshop capture chunk against an existing reference."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.cooltype_compat_lab import capture_glyph_phase_grid


def capture_and_compare(job: dict, baseline: Path, output_dir: Path, rows: int) -> dict:
    if 64 % rows:
        raise ValueError("rows must divide 64")
    output_dir.mkdir(parents=True, exist_ok=True)
    chunks = []
    started = time.perf_counter()
    for start in range(0, 64, rows):
        path = output_dir / f"phase_{start:04d}.png"
        capture_glyph_phase_grid(path, str(job["font_name"]), float(job["font_size_pt"]), 72.0, str(job["anti_alias"]), phase_count=64, phase_start=start, phase_rows=rows)
        chunks.append((start, Image.open(path).convert("RGBA").copy()))
    elapsed = time.perf_counter() - started
    stitched = Image.new("RGBA", (320, 4480), (0, 0, 0, 0))
    for start, image in chunks:
        stitched.paste(image, (0, start * 70))
    output = output_dir / "stitched.png"; stitched.save(output)
    expected = np.asarray(Image.open(baseline).convert("RGBA"))[:, :, 3]
    actual = np.asarray(stitched)[:, :, 3]
    return {"rows": rows, "elapsed_seconds": elapsed, "pixel_identical_alpha": bool(np.array_equal(expected, actual)), "different_alpha_pixels": int(np.count_nonzero(expected != actual)), "output": str(output)}


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", type=Path, default=Path("tmp/preset_font_training_scope.json"))
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("tmp/preset_font_capture_benchmark"))
    parser.add_argument("--rows", type=int, default=32)
    args = parser.parse_args()
    scope = json.loads(args.scope.read_text(encoding="utf-8"))
    job = next(item for item in scope["calibration_jobs"] if item["font_name"] == "2v_CCWildWordsRoman" and item["font_size_pt"] == 30.0)
    print(json.dumps(capture_and_compare(job, args.baseline, args.output_dir, args.rows), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
