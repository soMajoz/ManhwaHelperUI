"""Resumable, bounded Photoshop worker for a frozen glyph-atlas request."""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image

from experiments.exact_glyph_phase_atlas import build_manifest
from experiments.offline_glyph_atlas_calibration_queue import _read_request, promote_request


FREEZE_SCHEMA = "cooltype-offline-glyph-atlas-capture-route-v1"
PHOTOSHOP_EXE = r"C:\Program Files\Adobe\Adobe Photoshop 2026\Photoshop.exe"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sources() -> dict[str, str]:
    paths = (Path(__file__), Path("experiments/offline_glyph_atlas_calibration_queue.py"), Path("experiments/exact_glyph_phase_atlas.py"), Path("experiments/styled_glyph_phase_calibration.py"))
    return {str(path).replace("\\", "/"): _sha256(path) for path in paths}


def freeze_route(request_path: str | Path, root: str | Path, *, glyphs_per_chunk: int = 4, phase_rows: int = 4, verification_phase: int = 37) -> dict:
    request_path, root = Path(request_path), Path(root); request, spec = _read_request(request_path)
    if glyphs_per_chunk < 1 or phase_rows < 1 or spec.phase_count % phase_rows or not 0 <= verification_phase < spec.phase_count:
        raise ValueError("invalid glyph capture chunk geometry")
    path = root / "route_freeze.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    result = {"schema": FREEZE_SCHEMA, "request_file": str(request_path.resolve()), "request_sha256": _sha256(request_path), "request_key": request["request_key"], "glyphs_per_chunk": glyphs_per_chunk, "phase_rows": phase_rows, "verification_phase": verification_phase, "capture_sources_sha256": _sources(), "runtime_policy": "offline_worker_only; resumable_checksum_bound_chunks; unknown_is_error_until_promoted"}
    root.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _read_freeze(root: Path):
    path = root / "route_freeze.json"; data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != FREEZE_SCHEMA or data.get("capture_sources_sha256") != _sources():
        raise LookupError("glyph capture route is stale or unsupported")
    request_path = Path(str(data.get("request_file", "")))
    if not request_path.is_file() or data.get("request_sha256") != _sha256(request_path):
        raise LookupError("glyph capture request checksum is invalid")
    request, spec = _read_request(request_path)
    if data.get("request_key") != request["request_key"]:
        raise LookupError("glyph capture route has a stale request key")
    return data, request_path, request, spec


def _valid_chunk(path: Path, chars: str, rows: int, spec) -> bool:
    try:
        alpha = np.asarray(Image.open(path).convert("RGBA"))[:, :, 3]
        return alpha.shape == (spec.tile_height * rows, spec.tile_width * len(chars))
    except Exception:
        return False


def _capture_child(kwargs: dict, queue) -> None:
    try:
        from experiments.styled_glyph_phase_calibration import capture_styled_glyph_phase_grid
        capture_styled_glyph_phase_grid(**kwargs); queue.put(None)
    except BaseException as error:  # serialized to parent, never swallowed
        queue.put(f"{type(error).__name__}: {error}")


def _capture_with_timeout(kwargs: dict, timeout_s: float) -> None:
    context = mp.get_context("spawn"); queue = context.Queue(); process = context.Process(target=_capture_child, args=(kwargs, queue)); process.start(); process.join(timeout_s)
    if process.is_alive():
        process.terminate(); process.join(); raise TimeoutError("Photoshop glyph capture timed out")
    result = queue.get() if not queue.empty() else f"child exited with {process.exitcode}"
    if result is not None:
        raise RuntimeError(result)


def restart_photoshop() -> None:
    """Best-effort local recovery explicitly allowed for this worker."""
    subprocess.run(["taskkill", "/F", "/IM", "Photoshop.exe"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    executable = Path(PHOTOSHOP_EXE)
    if not executable.is_file():
        raise LookupError("Photoshop executable is unavailable for automatic recovery")
    subprocess.Popen([str(executable)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(5)


def _capture_one(path: Path, chars: str, phase_start: int, rows: int, spec, *, timeout_s: float, capture_fn, restart_fn) -> None:
    kwargs = {"output_path": path, "font_name": spec.font_identity.postscript_name, "font_size_pt": spec.font_size_pt, "dpi": spec.dpi, "profile_name": spec.anti_alias, "horizontal_scale": spec.horizontal_scale, "vertical_scale": spec.vertical_scale, "faux_bold": spec.faux_bold, "faux_italic": spec.faux_italic, "baseline_shift": spec.baseline_shift, "glyphs": chars, "phase_count": spec.phase_count, "phase_start": phase_start, "phase_rows": rows}
    for attempt in range(2):
        try:
            if capture_fn is None: _capture_with_timeout(kwargs, timeout_s)
            else: capture_fn(**kwargs)
            if _valid_chunk(path, chars, rows, spec): return
            raise RuntimeError("Photoshop glyph capture wrote an invalid PNG")
        except Exception:
            if attempt:
                raise
            restart_fn()


def _assemble(root: Path, chars: str, spec, glyphs_per_chunk: int, phase_rows: int) -> Path:
    canvas = np.zeros((spec.tile_height * spec.phase_count, spec.tile_width * len(chars), 4), dtype=np.uint8)
    for glyph_start in range(0, len(chars), glyphs_per_chunk):
        group = chars[glyph_start:glyph_start + glyphs_per_chunk]
        for phase_start in range(0, spec.phase_count, phase_rows):
            part = np.asarray(Image.open(root / f"g{glyph_start:04d}_p{phase_start:04d}.png").convert("RGBA"))
            y, x = phase_start * spec.tile_height, glyph_start * spec.tile_width
            canvas[y:y + part.shape[0], x:x + part.shape[1]] = part
    output = root / "photoshop_glyph_grid.png"; Image.fromarray(canvas).save(output); return output


def capture_and_promote(root: str | Path, *, timeout_s: float = 120.0, capture_fn=None, restart_fn=restart_photoshop) -> dict:
    """Resume chunks, independently verify one row, and promote the request."""
    root = Path(root); freeze, request_path, request, spec = _read_freeze(root); chars = str(request["capture_glyphs"])
    for glyph_start in range(0, len(chars), int(freeze["glyphs_per_chunk"])):
        group = chars[glyph_start:glyph_start + int(freeze["glyphs_per_chunk"])]
        for phase_start in range(0, spec.phase_count, int(freeze["phase_rows"])):
            path = root / f"g{glyph_start:04d}_p{phase_start:04d}.png"
            if not _valid_chunk(path, group, int(freeze["phase_rows"]), spec):
                _capture_one(path, group, phase_start, int(freeze["phase_rows"]), spec, timeout_s=timeout_s, capture_fn=capture_fn, restart_fn=restart_fn)
    grid = _assemble(root, chars, spec, int(freeze["glyphs_per_chunk"]), int(freeze["phase_rows"]))
    independent = root / f"independent_phase_{int(freeze['verification_phase']):04d}.png"
    if not _valid_chunk(independent, chars, 1, spec):
        _capture_one(independent, chars, int(freeze["verification_phase"]), 1, spec, timeout_s=timeout_s, capture_fn=capture_fn, restart_fn=restart_fn)
    manifest = root / "atlas.json"; build_manifest(spec, grid, manifest)
    return promote_request(request_path, manifest, independent, int(freeze["verification_phase"]), root / "promotion.json")


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--glyphs-per-chunk", type=int, default=2)
    parser.add_argument("--phase-rows", type=int, default=8)
    parser.add_argument("--verification-phase", type=int, default=37)
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()
    freeze_route(args.request, args.root, glyphs_per_chunk=args.glyphs_per_chunk, phase_rows=args.phase_rows, verification_phase=args.verification_phase)
    print(json.dumps(capture_and_promote(args.root, timeout_s=args.timeout), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
