from tests.experimental_ps_text_bounds_probe import (
    ProbeBubble,
    build_page_probe_jsx,
    compute_scratch_size,
    group_bubbles_by_page,
)


def test_group_bubbles_by_page_preserves_page_order():
    bubbles = [
        ProbeBubble(id=1, page_key="page_b", x=0, y=0, w=200, h=80, text="B"),
        ProbeBubble(id=2, page_key="page_a", x=0, y=0, w=120, h=40, text="A"),
        ProbeBubble(id=3, page_key="page_b", x=0, y=0, w=150, h=70, text="B2"),
    ]

    grouped = group_bubbles_by_page(bubbles)

    assert list(grouped.keys()) == ["page_b", "page_a"]
    assert [bubble.id for bubble in grouped["page_b"]] == [1, 3]
    assert [bubble.id for bubble in grouped["page_a"]] == [2]


def test_compute_scratch_size_uses_largest_bubble_plus_padding():
    bubbles = [
        ProbeBubble(id=1, page_key="page", x=0, y=0, w=200.2, h=80.1, text="A"),
        ProbeBubble(id=2, page_key="page", x=0, y=0, w=120.0, h=300.6, text="B"),
    ]

    assert compute_scratch_size(bubbles, padding=64) == (265, 365)


def test_build_page_probe_jsx_uses_one_scratch_document_and_both_measurements():
    bubbles = [
        ProbeBubble(
            id=10,
            page_key="page_001",
            x=0,
            y=0,
            w=180,
            h=90,
            text='Line "one"\nLine two',
            font_name="ArialMT",
            font_size=24,
            leading=28,
        ),
        ProbeBubble(id=11, page_key="page_001", x=0, y=0, w=240, h=120, text="Auto"),
    ]

    jsx = build_page_probe_jsx("page_001", bubbles, padding=32)

    assert jsx.count("app.documents.add(") == 1
    assert "measureDomBounds(textLayer)" in jsx
    assert "measureRasterBounds(textLayer)" in jsx
    assert '"id":10' in jsx
    assert '"id":11' in jsx
    assert "Line \\\"one\\\"\\rLine two" in jsx
    assert "scratch.close(SaveOptions.DONOTSAVECHANGES)" in jsx
