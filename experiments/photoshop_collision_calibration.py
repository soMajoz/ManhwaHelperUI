# -*- coding: utf-8 -*-
"""Fit an offline collision profile from already collected Photoshop data.

This command does not connect to Photoshop. The input JSON is the measurement
artifact produced during a separate, explicitly requested laboratory session.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.offline_photoshop_collision_engine import fit_calibration


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("measurements", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    records = json.loads(args.measurements.read_text(encoding="utf-8"))
    profile = fit_calibration(records)
    profile.save(args.output)
    print(json.dumps(profile.__dict__, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
