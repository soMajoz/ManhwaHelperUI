from application.services.text_form_service import (
    _build_valid_breaks_for_generator,
    _bp_chain_to_ranges_for_generator,
    _ranges_to_bp_chain_for_generator,
    _should_use_generator_topk,
)


def test_should_use_generator_topk_only_for_target_oval_classes():
    assert _should_use_generator_topk("speech", "oval") is True
    assert _should_use_generator_topk("thought", "oval") is True
    assert _should_use_generator_topk("screams", "oval") is True
    assert _should_use_generator_topk("background", "oval") is False
    assert _should_use_generator_topk("square", "oval") is False
    assert _should_use_generator_topk("speech_background", "oval") is False
    assert _should_use_generator_topk("speech", "box") is False


def test_break_chain_roundtrip_for_generator_helpers():
    valid = _build_valid_breaks_for_generator(
        8,
        [
            (2, False),
            (4, False),
            (4, True),
            (6, False),
        ],
    )
    assert valid == [(2, False), (4, False), (4, True), (6, False), (8, False)]

    ranges = [(0, 2), (2, 4), (4, 8)]
    hyphen_flags = [False, True, False]
    chain = _ranges_to_bp_chain_for_generator(valid, ranges, hyphen_flags)
    assert chain == [0, 2, 4]

    atoms = [
        type("A", (), {"is_space": False})(),
        type("A", (), {"is_space": False})(),
        type("A", (), {"is_space": True})(),
        type("A", (), {"is_space": False})(),
        type("A", (), {"is_space": False})(),
        type("A", (), {"is_space": True})(),
        type("A", (), {"is_space": False})(),
        type("A", (), {"is_space": False})(),
    ]
    rebuilt_ranges, rebuilt_hyphen_flags = _bp_chain_to_ranges_for_generator(atoms, 8, valid, chain)
    assert rebuilt_ranges == [(0, 2), (3, 4), (4, 8)]
    assert rebuilt_hyphen_flags == hyphen_flags
