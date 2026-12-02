"""Read-only inventory of direct CoolType-to-GDI IAT references.

This narrows reverse-engineering hypotheses without loading CoolType.dll.  A
missing direct IAT xref is not proof that a path is absent: calls can be
resolved indirectly or originate in another module.  It is therefore evidence
for prioritisation, never an ABI contract or a runtime integration mechanism.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from experiments.cooltype_static_xref import DEFAULT_DLL, PE64, _disassemble_xrefs


DEFAULT_OUTPUT = Path("tmp/cooltype_static_xref/gdi_path.json")
RASTER_IMPORTS = frozenset({"ExtTextOutA", "ExtTextOutW", "GetBitmapBits", "PatBlt"})


def direct_gdi_xref_counts(imports: dict[int, str], xrefs: list[dict]) -> dict[str, int]:
    """Return every GDI IAT import, including zero-count direct references."""
    gdi = sorted({name for name in imports.values() if name.lower().startswith("gdi32.dll!")})
    counts = Counter(str(item["target"]) for item in xrefs)
    return {name: int(counts[name]) for name in gdi}


def build_report(dll_path: Path = DEFAULT_DLL, output_path: Path = DEFAULT_OUTPUT) -> dict:
    dll_path = Path(dll_path)
    data = dll_path.read_bytes()
    pe = PE64(data)
    imports = pe.imports()
    gdi_targets = {address: name for address, name in imports.items() if name.lower().startswith("gdi32.dll!")}
    xrefs = _disassemble_xrefs(pe, gdi_targets)
    counts = direct_gdi_xref_counts(imports, xrefs)
    direct = {name: count for name, count in counts.items() if count}
    raster_zero_direct_xref = [
        name for name in sorted(counts)
        if name.rsplit("!", 1)[-1] in RASTER_IMPORTS and not counts[name]
    ]
    report = {
        "schema": "cooltype-gdi-static-path-v1",
        "safety": "static PE parsing and Capstone disassembly only; CoolType.dll was not loaded or called",
        "dll": {"path": str(dll_path), "sha256": hashlib.sha256(data).hexdigest()},
        "method": "direct RIP-relative executable references to normal GDI import-address-table slots",
        "gdi_import_direct_xrefs": direct,
        "gdi_import_direct_xref_counts": counts,
        "raster_imports_without_direct_iat_xref": raster_zero_direct_xref,
        "get_font_data_direct_calls": int(counts.get("GDI32.dll!GetFontData", 0)),
        "interpretation": (
            "GetFontData has direct calls and is consistent with table acquisition; "
            "this report does not establish that it is the rasterizer. Raster GDI imports "
            "without a direct IAT xref are not evidence of absence because indirection or "
            "another module may still be involved."
        ),
        "runtime_conclusion": "no callable private ABI was derived; use only offline measurements for exact artifacts",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(build_report(), ensure_ascii=False, indent=2))
