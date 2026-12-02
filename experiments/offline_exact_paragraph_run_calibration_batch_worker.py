"""Sequential autonomous worker for no-stroke exact paragraph calibration queues."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, Iterable

from experiments.offline_exact_paragraph_run_calibration_queue import promotion_status
from experiments.offline_exact_paragraph_run_calibration_worker import run_request


def run_batch(
    request_paths: Iterable[str | Path], root: str | Path, *, worker: Callable[[Path, Path], dict] = run_request,
) -> list[dict]:
    """Process requests one at a time; fail instead of advancing past bad evidence."""
    root = Path(root)
    report: list[dict] = []
    for request_path in sorted({Path(path).resolve() for path in request_paths}, key=lambda path: path.name):
        job_root = root / request_path.stem
        previous = promotion_status(job_root / "promotion.json")
        if previous.get("eligible"):
            report.append({"request_file": str(request_path), "action": "already_promoted", "request_key": previous["request_key"]})
            continue
        result = worker(request_path, job_root)
        status = promotion_status(job_root / "promotion.json")
        if not status.get("eligible"):
            raise RuntimeError(f"batch item did not produce an eligible promotion: {request_path}")
        report.append({"request_file": str(request_path), "action": "promoted", "request_key": status["request_key"], "result": result})
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request-root", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    requests = tuple(args.request_root.glob("*.json"))
    if not requests:
        raise ValueError("batch request directory is empty")
    print(json.dumps(run_batch(requests, args.root), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
