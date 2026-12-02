from experiments.scan_converter_global_holdout import aggregate_metrics


def test_aggregate_metrics_uses_exact_mismatch_sum_not_rounded_agreement():
    result = aggregate_metrics([
        {"collision_agreement": 0.9999, "probe_mismatches": 2, "binary_iou": 0.9},
        {"collision_agreement": 1.0, "probe_mismatches": 0, "binary_iou": 1.0},
    ])
    assert result["total_mismatches"] == 2
    assert result["mean_collision_agreement"] == 0.99995
    assert result["mean_binary_iou"] == 0.95
