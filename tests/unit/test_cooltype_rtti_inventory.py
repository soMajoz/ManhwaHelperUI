from experiments.cooltype_rtti_inventory import extract_msvc_type_names


def test_extract_msvc_type_names_keeps_targeted_decorated_names():
    data = b"x.?AVCFFHinter@@\x00y.?AVUnrelated@@\x00z.?AVGlyphCache@@\x00"
    assert extract_msvc_type_names(data) == [(1, ".?AVCFFHinter@@"), (35, ".?AVGlyphCache@@")]
