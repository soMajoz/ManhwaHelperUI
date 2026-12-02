"""Read-only xref inventory for Photoshop's bundled CoolType DLL.

This tool never loads or calls the DLL.  It parses PE metadata, disassembles
executable sections with Capstone, and reports static references from code to
selected internal strings and imported font-data APIs.  The report is evidence
for offline hypotheses only, not a usable CoolType API.
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from capstone import CS_ARCH_X86, CS_MODE_64, Cs
from capstone.x86 import X86_OP_IMM, X86_OP_MEM, X86_REG_RIP


DEFAULT_DLL = Path(r"C:\Program Files\Adobe\Adobe Photoshop 2026\CoolType.dll")
DEFAULT_OUTPUT = Path("tmp/cooltype_static_xref/report.json")
TERMS = ("CFFHinter", "SetAntialiasing", "SetLinearizationGamma", "GlyphRenderingInfoCache", "GetFontData", "DWriteCreateFactory")


@dataclass(frozen=True)
class Section:
    name: str
    rva: int
    virtual_size: int
    raw_offset: int
    raw_size: int
    characteristics: int

    @property
    def executable(self) -> bool:
        return bool(self.characteristics & 0x20000000)


class PE64:
    def __init__(self, data: bytes):
        self.data = data
        if data[:2] != b"MZ":
            raise ValueError("not an MZ executable")
        self.pe_offset = struct.unpack_from("<I", data, 0x3C)[0]
        if data[self.pe_offset:self.pe_offset + 4] != b"PE\0\0":
            raise ValueError("missing PE signature")
        coff = self.pe_offset + 4
        self.number_of_sections = struct.unpack_from("<H", data, coff + 2)[0]
        optional_size = struct.unpack_from("<H", data, coff + 16)[0]
        self.optional = coff + 20
        if struct.unpack_from("<H", data, self.optional)[0] != 0x20B:
            raise ValueError("expected PE32+ executable")
        self.image_base = struct.unpack_from("<Q", data, self.optional + 24)[0]
        self.section_table = self.optional + optional_size
        self.sections = tuple(self._sections())

    def _sections(self) -> Iterator[Section]:
        for index in range(self.number_of_sections):
            offset = self.section_table + index * 40
            raw_name = self.data[offset:offset + 8].split(b"\0", 1)[0]
            yield Section(
                raw_name.decode("ascii", "replace"),
                struct.unpack_from("<I", self.data, offset + 12)[0],
                struct.unpack_from("<I", self.data, offset + 8)[0],
                struct.unpack_from("<I", self.data, offset + 20)[0],
                struct.unpack_from("<I", self.data, offset + 16)[0],
                struct.unpack_from("<I", self.data, offset + 36)[0],
            )

    def rva_to_offset(self, rva: int) -> int:
        for section in self.sections:
            span = max(section.virtual_size, section.raw_size)
            if section.rva <= rva < section.rva + span:
                return section.raw_offset + rva - section.rva
        raise ValueError(f"RVA outside sections: 0x{rva:X}")

    def directory(self, index: int) -> tuple[int, int]:
        return struct.unpack_from("<II", self.data, self.optional + 112 + index * 8)

    def c_string(self, rva: int) -> str:
        offset = self.rva_to_offset(rva)
        end = self.data.find(b"\0", offset)
        if end < 0:
            raise ValueError("unterminated PE string")
        return self.data[offset:end].decode("ascii", "replace")

    def exports(self) -> dict[str, int]:
        rva, size = self.directory(0)
        if not rva or not size:
            return {}
        offset = self.rva_to_offset(rva)
        _, _, _, _, _, _, _, number_of_names, functions, names, ordinals = struct.unpack_from("<IIHHIIIIIII", self.data, offset)
        result: dict[str, int] = {}
        for index in range(number_of_names):
            name_rva = struct.unpack_from("<I", self.data, self.rva_to_offset(names) + index * 4)[0]
            ordinal = struct.unpack_from("<H", self.data, self.rva_to_offset(ordinals) + index * 2)[0]
            function_rva = struct.unpack_from("<I", self.data, self.rva_to_offset(functions) + ordinal * 4)[0]
            result[self.c_string(name_rva)] = function_rva
        return result

    def imports(self) -> dict[int, str]:
        rva, size = self.directory(1)
        if not rva or not size:
            return {}
        result: dict[int, str] = {}
        offset = self.rva_to_offset(rva)
        while True:
            original, _, _, name_rva, first_thunk = struct.unpack_from("<IIIII", self.data, offset)
            if not any((original, name_rva, first_thunk)):
                break
            dll = self.c_string(name_rva)
            thunk_rva = original or first_thunk
            index = 0
            while True:
                value = struct.unpack_from("<Q", self.data, self.rva_to_offset(thunk_rva + index * 8))[0]
                if not value:
                    break
                if value & (1 << 63):
                    symbol = f"ordinal_{value & 0xFFFF}"
                else:
                    symbol = self.c_string(int(value) + 2)
                result[self.image_base + first_thunk + index * 8] = f"{dll}!{symbol}"
                index += 1
            offset += 20
        return result

    def delay_imports(self) -> dict[int, str]:
        """Return delay-load IAT slots (IMAGE_DELAYLOAD_DESCRIPTOR)."""
        rva, size = self.directory(13)
        if not rva or not size:
            return {}
        result: dict[int, str] = {}
        offset = self.rva_to_offset(rva)
        end = offset + size
        while offset + 32 <= min(end, len(self.data)):
            attributes, name_ref, _, iat_ref, int_ref, _, _, _ = struct.unpack_from("<IIIIIIII", self.data, offset)
            if not any((attributes, name_ref, iat_ref, int_ref)):
                break
            # Attribute bit 0 denotes RVA-based fields; older descriptors use
            # VAs, which we normalize to RVAs for this static parser.
            def normalize(value: int) -> int:
                return value if attributes & 1 else value - self.image_base
            name_rva, iat_rva, int_rva = normalize(name_ref), normalize(iat_ref), normalize(int_ref)
            dll = self.c_string(name_rva)
            index = 0
            while True:
                value = struct.unpack_from("<Q", self.data, self.rva_to_offset(int_rva + index * 8))[0]
                if not value:
                    break
                if value & (1 << 63):
                    symbol = f"ordinal_{value & 0xFFFF}"
                else:
                    symbol = self.c_string(int(normalize(int(value))) + 2)
                result[self.image_base + iat_rva + index * 8] = f"{dll}!{symbol}"
                index += 1
            offset += 32
        return result


def find_ascii_occurrences(data: bytes, term: str) -> list[int]:
    needle = term.encode("ascii")
    offsets, start = [], 0
    while True:
        found = data.find(needle, start)
        if found < 0:
            return offsets
        offsets.append(found)
        start = found + 1


def _file_offset_to_rva(pe: PE64, file_offset: int) -> int | None:
    for section in pe.sections:
        if section.raw_offset <= file_offset < section.raw_offset + section.raw_size:
            return section.rva + file_offset - section.raw_offset
    return None


def _disassemble_xrefs(pe: PE64, targets: dict[int, str]) -> list[dict]:
    engine = Cs(CS_ARCH_X86, CS_MODE_64)
    engine.detail = True
    xrefs = []
    for section in pe.sections:
        if not section.executable or not section.raw_size:
            continue
        blob = pe.data[section.raw_offset:section.raw_offset + section.raw_size]
        for instruction in engine.disasm(blob, pe.image_base + section.rva):
            referenced: set[int] = set()
            for operand in instruction.operands:
                if operand.type == X86_OP_IMM:
                    referenced.add(int(operand.imm))
                elif operand.type == X86_OP_MEM and operand.mem.base == X86_REG_RIP:
                    referenced.add(instruction.address + instruction.size + operand.mem.disp)
            for target in sorted(referenced & targets.keys()):
                xrefs.append({
                    "instruction_va": f"0x{instruction.address:X}",
                    "target": targets[target],
                    "target_va": f"0x{target:X}",
                    "mnemonic": instruction.mnemonic,
                    "op_str": instruction.op_str,
                })
    return xrefs


def build_report(dll_path: Path = DEFAULT_DLL, output_path: Path = DEFAULT_OUTPUT) -> dict:
    dll_path = Path(dll_path)
    data = dll_path.read_bytes()
    pe = PE64(data)
    imports = {**pe.imports(), **pe.delay_imports()}
    targets = {address: value for address, value in imports.items() if any(term.lower() in value.lower() for term in TERMS)}
    strings: dict[str, list[str]] = {}
    for term in TERMS:
        matches = []
        for file_offset in find_ascii_occurrences(data, term):
            rva = _file_offset_to_rva(pe, file_offset)
            if rva is not None:
                address = pe.image_base + rva
                label = f"string:{term}"
                targets[address] = label
                matches.append(f"0x{address:X}")
        strings[term] = matches
    report = {
        "schema": "cooltype-static-xref-v1",
        "safety": "static PE parsing and disassembly only; DLL was not loaded or called",
        "dll": {"path": str(dll_path), "sha256": hashlib.sha256(data).hexdigest(), "image_base": f"0x{pe.image_base:X}", "size": len(data)},
        "exports": {name: f"0x{rva:X}" for name, rva in pe.exports().items()},
        "interesting_imports": sorted(set(value for value in imports.values() if any(term.lower() in value.lower() for term in TERMS))),
        "string_locations": strings,
        "xrefs": _disassemble_xrefs(pe, targets),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(build_report(), ensure_ascii=False, indent=2))
