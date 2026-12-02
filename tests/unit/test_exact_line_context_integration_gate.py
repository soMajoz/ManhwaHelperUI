from experiments.exact_line_context_integration_gate import route_status


def test_line_context_gate_fails_closed_without_a_frozen_holdout(tmp_path):
    status = route_status(tmp_path)
    assert not status["eligible"]
    assert status["runtime_policy"].endswith("unknown_line_is_error")
