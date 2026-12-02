from experiments.cooltype_expert_router import FontGeometry, route_expert


def test_small_sans_is_selected_from_geometry_and_ppem():
    route = route_expert(FontGeometry(family_kind=2, serif_style=11), 12.0)
    assert route.expert == "small_sans"
    assert route.calibrated


def test_large_sans_uses_display_expert():
    route = route_expert(FontGeometry(family_kind=2, serif_style=11), 30.0)
    assert route.expert == "sans_display"


def test_rounded_sans_panose_is_not_misclassified_as_decorative():
    route = route_expert(FontGeometry(family_kind=2, serif_style=15), 12.0)
    assert route.expert == "small_sans"


def test_serif_and_decorative_fonts_fail_closed_to_baseline():
    assert route_expert(FontGeometry(family_kind=2, serif_style=2), 12.0).expert == "binary_fine_grid"
    assert route_expert(FontGeometry(family_kind=4, serif_style=0), 30.0).expert == "binary_fine_grid"


def test_uncalibrated_aa_profile_never_uses_learned_expert():
    route = route_expert(FontGeometry(family_kind=2, serif_style=11), 12.0, "smooth")
    assert route.expert == "binary_fine_grid"
    assert not route.calibrated
