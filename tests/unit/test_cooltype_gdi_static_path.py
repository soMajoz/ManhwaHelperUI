from experiments.cooltype_gdi_static_path import direct_gdi_xref_counts


def test_direct_gdi_xref_counts_keeps_zero_count_raster_imports():
    imports = {
        1: "GDI32.dll!GetFontData",
        2: "GDI32.dll!ExtTextOutW",
        3: "USER32.dll!MessageBoxW",
    }
    xrefs = [{"target": "GDI32.dll!GetFontData"}, {"target": "GDI32.dll!GetFontData"}]
    assert direct_gdi_xref_counts(imports, xrefs) == {
        "GDI32.dll!ExtTextOutW": 0,
        "GDI32.dll!GetFontData": 2,
    }
