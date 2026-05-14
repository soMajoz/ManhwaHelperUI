from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


MODULE_PATH = Path(r"C:\Users\1\PycharmProjects\ManhwaHelperUI\tmp\train_wide_pool_ranker_v2.py")


def load_module():
    spec = importlib.util.spec_from_file_location("train_wide_pool_ranker_v2", MODULE_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    original_stdout = sys.stdout
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.stdout = original_stdout
    return module


def test_build_training_rows_skips_excluded_train_indices():
    module = load_module()

    dataset = [
        {
            "index": 10,
            "split": "train",
            "norm_class": "speech",
            "class_name": "speech",
            "candidates": [
                {
                    "features": {"lines_count": 2.0},
                    "target_loss": 1.0,
                }
            ],
        },
        {
            "index": 11,
            "split": "train",
            "norm_class": "speech",
            "class_name": "speech",
            "candidates": [
                {
                    "features": {"lines_count": 3.0},
                    "target_loss": 2.0,
                }
            ],
        },
        {
            "index": 12,
            "split": "val",
            "norm_class": "speech",
            "class_name": "speech",
            "candidates": [
                {
                    "features": {"lines_count": 4.0},
                    "target_loss": 3.0,
                }
            ],
        },
    ]

    train_rows, feature_names = module.build_training_rows(dataset, excluded_indices={11})

    assert set(train_rows.keys()) == {"speech"}
    assert len(train_rows["speech"]) == 1
    assert train_rows["speech"][0][0]["lines_count"] == 2.0
    assert feature_names["speech"] == ["lines_count"]
