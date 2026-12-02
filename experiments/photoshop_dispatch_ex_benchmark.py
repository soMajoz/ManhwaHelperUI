"""Check whether DispatchEx creates independent Photoshop capture servers."""
from __future__ import annotations

import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image


def _capture_with_fresh_server(output: str, font_name: str, font_size_pt: float) -> dict:
    """Launch a distinct COM local server and run one 16-phase capture in it."""
    import pythoncom
    import win32com.client  # type: ignore
    from experiments.cooltype_compat_lab import capture_glyph_phase_grid

    pythoncom.CoInitialize()
    app = None
    original = win32com.client.Dispatch
    started = time.perf_counter()
    try:
        app = win32com.client.DispatchEx("Photoshop.Application")
        # Bind the existing canonical capture implementation to this particular
        # server rather than to the active ROT application.
        win32com.client.Dispatch = lambda _name: app
        capture_glyph_phase_grid(Path(output), font_name, font_size_pt, 72.0, "smooth", phase_count=64, phase_start=0, phase_rows=16)
        return {"capture_seconds": time.perf_counter() - started, "version": str(app.Version), "output": output}
    finally:
        win32com.client.Dispatch = original
        if app is not None:
            try:
                app.Quit()
            except Exception:
                pass
        pythoncom.CoUninitialize()


def run_benchmark(font_name: str, font_size_pt: float, baseline: Path, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    serial = _capture_with_fresh_server(str(output_dir / "serial.png"), font_name, font_size_pt)
    started = time.perf_counter()
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=2, mp_context=context) as pool:
        futures = [pool.submit(_capture_with_fresh_server, str(output_dir / f"parallel_{index}.png"), font_name, font_size_pt) for index in range(2)]
        parallel = [future.result() for future in futures]
    wall = time.perf_counter() - started
    expected = np.asarray(Image.open(baseline).convert("RGBA"))[:16 * 70, :, 3]
    checks = []
    for item in [serial, *parallel]:
        alpha = np.asarray(Image.open(item["output"]).convert("RGBA"))[:, :, 3]
        checks.append({"output": item["output"], "identical_alpha": bool(np.array_equal(expected, alpha)), "different_alpha_pixels": int(np.count_nonzero(expected != alpha))})
    return {"serial_capture_seconds": serial["capture_seconds"], "parallel_wall_seconds": wall, "parallel_capture_seconds": [item["capture_seconds"] for item in parallel], "alpha_checks": checks}


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("tmp/photoshop_dispatch_ex_benchmark"))
    args = parser.parse_args()
    print(json.dumps(run_benchmark("2v_CCWildWordsRoman", 30.0, args.baseline, args.output_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
