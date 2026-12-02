"""Read-only MSVC RTTI inventory for CoolType implementation families.

The inventory is intentionally structural: it records mangled class names and
the number of static references to their TypeDescriptor.  It neither loads the
DLL nor attempts to invoke private virtual methods.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from experiments.cooltype_static_xref import DEFAULT_DLL, PE64


OUTPUT = Path("tmp/cooltype_static_xref/rtti_inventory.json")
KEYWORDS = ("Font", "Glyph", "Hint", "Raster", "Gamma", "Anti", "CFF", "TrueType", "Cache")
MANGLED = re.compile(rb"\.\?A[UV][A-Za-z0-9_?$@]{2,180}@@")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_msvc_type_names(data: bytes) -> list[tuple[int, str]]:
    """Return unique raw offsets and type descriptors with readable class part."""
    result = []
    for match in MANGLED.finditer(data):
        raw = match.group().decode("ascii", "replace")
        # ``.?AVNamespace@Class@@`` is reverse-ordered in the mangled name;
        # retaining it avoids claiming a full MSVC demangling implementation.
        if any(keyword.lower() in raw.lower() for keyword in KEYWORDS):
            result.append((match.start(), raw))
    return result


def _file_offset_to_rva(pe: PE64, offset: int) -> int | None:
    for section in pe.sections:
        if section.raw_offset <= offset < section.raw_offset + section.raw_size:
            return section.rva + offset - section.raw_offset
    return None


def _count_descriptor_references(pe: PE64, type_name_offset: int) -> int:
    # In MSVC x64 RTTI the TypeDescriptor begins 16 bytes before its decorated
    # name.  CompleteObjectLocator fields refer to it by image-relative RVA.
    descriptor_rva = _file_offset_to_rva(pe, type_name_offset - 16)
    if descriptor_rva is None:
        return 0
    needle = descriptor_rva.to_bytes(4, "little")
    count = 0
    for section in pe.sections:
        if section.executable:
            continue
        blob = pe.data[section.raw_offset:section.raw_offset + section.raw_size]
        # The TypeDescriptor RVA is the fourth DWORD of a 24-byte x64 COL.
        start = 0
        while True:
            found = blob.find(needle, start)
            if found < 0:
                break
            if found >= 12:
                count += 1
            start = found + 1
    return count


def build_inventory(dll_path: Path = DEFAULT_DLL, output_path: Path = OUTPUT) -> dict:
    data = Path(dll_path).read_bytes()
    pe = PE64(data)
    types = []
    for offset, name in extract_msvc_type_names(data):
        rva = _file_offset_to_rva(pe, offset)
        if rva is None:
            continue
        types.append({
            "name": name,
            "name_va": f"0x{pe.image_base + rva:X}",
            "complete_object_locator_candidates": _count_descriptor_references(pe, offset),
        })
    types.sort(key=lambda item: item["name"])
    report = {
        "schema": "cooltype-rtti-inventory-v1",
        "safety": "static byte parsing only; private methods were not loaded or called",
        "dll_sha256": hashlib.sha256(data).hexdigest(),
        "keywords": list(KEYWORDS),
        "types": types,
        "type_count": len(types),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(build_inventory(), ensure_ascii=False, indent=2))
