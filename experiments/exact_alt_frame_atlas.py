"""Fail-closed offline atlas for measured Photoshop Alt-drag frame heights.

The general frame regressor is not precise enough for a 1/64 px contract.
This bounded alternative stores a Photoshop measurement only for an exact
paragraph-frame request and rejects every unmeasured request.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from experiments.local_cooltype_api import FontFaceIdentity


SCHEMA = "cooltype-exact-alt-frame-atlas-v1"
RECORD_SCHEMA = "cooltype-exact-alt-frame-measurement-v1"
MEASUREMENT_CONTRACT = "Photoshop disposable paragraph-text document; rasterize duplicate layer for bounds; 15-pass binary search; minH quantized up to 1/64 px"


def _valid_height(value: object) -> bool:
    try:
        height = float(value)
    except (TypeError, ValueError):
        return False
    return height > 0 and abs(height * 64.0 - round(height * 64.0)) < 1e-9


@dataclass(frozen=True)
class ExactAltFrameSpec:
    font_identity: FontFaceIdentity
    text: str
    font_size_pt: float
    leading_pt: float
    width_px: float
    search_height_px: float
    dpi: float = 72.0
    horizontal_scale: float = 100.0
    vertical_scale: float = 100.0
    faux_bold: bool = False
    faux_italic: bool = False
    tracking: float = 0.0
    anti_alias: str = "crisp"
    baseline_shift: float = 0.0
    fallback_identities: tuple[FontFaceIdentity, ...] = ()

    def __post_init__(self) -> None:
        if not self.text or min(self.font_size_pt, self.leading_pt, self.width_px, self.search_height_px, self.dpi) <= 0:
            raise ValueError("exact Alt-frame request requires text and positive geometry")
        keys = tuple(identity.cache_key for identity in self.fallback_identities)
        if len(set(keys)) != len(keys):
            raise ValueError("exact Alt-frame fallbacks must not repeat a font identity")

    @property
    def runtime_key(self) -> tuple[str, ...]:
        key = (
            self.font_identity.sha256, str(self.font_identity.face_index), self.font_identity.postscript_name,
            hashlib.sha256(self.text.encode("utf-8")).hexdigest(), f"{self.font_size_pt:.6f}",
            f"{self.leading_pt:.6f}", f"{self.width_px:.6f}", f"{self.search_height_px:.6f}",
            f"{self.dpi:.6f}", f"{self.horizontal_scale:.6f}", f"{self.vertical_scale:.6f}",
            "1" if self.faux_bold else "0", "1" if self.faux_italic else "0", f"{self.tracking:.6f}",
            self.anti_alias, f"{self.baseline_shift:.6f}",
        )
        fallbacks = tuple(
            item
            for identity in self.fallback_identities
            for item in (identity.sha256, str(identity.face_index), identity.postscript_name)
        )
        return key if not self.fallback_identities else key + (
            "fallback_count", str(len(self.fallback_identities)), "fallbacks", *fallbacks,
        )

    def verify_current_fonts(self) -> None:
        self.font_identity.verify_current_file()
        for identity in self.fallback_identities:
            identity.verify_current_file()

    def to_case(self, case_id: str) -> AltFrameCase:
        # This import is intentionally local: runtime atlas loading must not
        # import the Photoshop measurement worker.
        from experiments.photoshop_alt_frame_probe import AltFrameCase
        return AltFrameCase(
            case_id, self.text, self.font_identity.postscript_name, self.font_size_pt, self.leading_pt,
            width=self.width_px, height=self.search_height_px, dpi=self.dpi,
            horizontal_scale=self.horizontal_scale, vertical_scale=self.vertical_scale,
            faux_bold=self.faux_bold, faux_italic=self.faux_italic, tracking=self.tracking,
            anti_alias=self.anti_alias, baseline_shift=self.baseline_shift,
        )


def _spec_payload(spec: ExactAltFrameSpec) -> dict:
    identity = spec.font_identity
    return {
        "font_identity": {"path": identity.path, "face_index": identity.face_index, "postscript_name": identity.postscript_name, "sha256": identity.sha256, "units_per_em": identity.units_per_em},
        "fallback_identities": [{"path": item.path, "face_index": item.face_index, "postscript_name": item.postscript_name, "sha256": item.sha256, "units_per_em": item.units_per_em} for item in spec.fallback_identities],
        "text": spec.text, "font_size_pt": spec.font_size_pt, "leading_pt": spec.leading_pt,
        "width_px": spec.width_px, "search_height_px": spec.search_height_px, "dpi": spec.dpi,
        "horizontal_scale": spec.horizontal_scale, "vertical_scale": spec.vertical_scale,
        "faux_bold": spec.faux_bold, "faux_italic": spec.faux_italic, "tracking": spec.tracking,
        "anti_alias": spec.anti_alias, "baseline_shift": spec.baseline_shift,
    }


def _spec_from_payload(data: object) -> ExactAltFrameSpec:
    if not isinstance(data, dict) or not isinstance(data.get("font_identity"), dict):
        raise ValueError("exact Alt-frame spec is invalid")
    font = data["font_identity"]
    identity = FontFaceIdentity(str(Path(font["path"]).resolve()), int(font["face_index"]), str(font["postscript_name"]), str(font["sha256"]), int(font["units_per_em"]))
    fallback_data = data.get("fallback_identities", [])
    if not isinstance(fallback_data, list) or any(not isinstance(item, dict) for item in fallback_data):
        raise ValueError("exact Alt-frame fallback identities are invalid")
    fallbacks = tuple(FontFaceIdentity(str(Path(item["path"]).resolve()), int(item["face_index"]), str(item["postscript_name"]), str(item["sha256"]), int(item["units_per_em"])) for item in fallback_data)
    return ExactAltFrameSpec(identity, str(data["text"]), float(data["font_size_pt"]), float(data["leading_pt"]), float(data["width_px"]), float(data["search_height_px"]), float(data["dpi"]), float(data["horizontal_scale"]), float(data["vertical_scale"]), bool(data["faux_bold"]), bool(data["faux_italic"]), float(data["tracking"]), str(data["anti_alias"]), float(data["baseline_shift"]), fallbacks)


def _verify_fallback_evidence(spec: ExactAltFrameSpec, record: dict) -> None:
    if spec.fallback_identities:
        from experiments.photoshop_fallback_chain import verify_record
        chain = Path(str(record.get("fallback_chain_record_file", "")))
        if not chain.is_file() or hashlib.sha256(chain.read_bytes()).hexdigest() != record.get("fallback_chain_record_sha256"):
            raise LookupError("exact Alt-frame fallback-chain record checksum is invalid")
        verify_record(chain, base_identity=spec.font_identity, fallback_identities=spec.fallback_identities, text=spec.text, size_pt=spec.font_size_pt)
    elif "fallback_chain_record_file" in record or "fallback_chain_record_sha256" in record:
        raise LookupError("exact Alt-frame record declares an unexpected fallback-chain record")


def capture_measurement(spec: ExactAltFrameSpec, output_path: str | Path, *, fallback_chain_record: str | Path | None = None) -> dict:
    """Use Photoshop only to create one immutable offline measurement record."""
    from experiments.photoshop_alt_frame_probe import run
    spec.verify_current_fonts()
    fallback_evidence = {}
    if spec.fallback_identities:
        if fallback_chain_record is None:
            raise LookupError("exact Alt-frame with fallbacks requires a Photoshop fallback-chain record")
        chain = Path(fallback_chain_record).resolve()
        fallback_evidence = {"fallback_chain_record_file": str(chain), "fallback_chain_record_sha256": hashlib.sha256(chain.read_bytes()).hexdigest()}
        _verify_fallback_evidence(spec, fallback_evidence)
    elif fallback_chain_record is not None:
        raise ValueError("fallback-chain record is forbidden for an Alt-frame without fallbacks")
    row = run([spec.to_case("exact_alt_frame")])
    if len(row) != 1 or row[0].get("id") != "exact_alt_frame" or not _valid_height(row[0].get("minH")):
        raise RuntimeError("Photoshop returned an invalid exact Alt-frame measurement")
    result = {"schema": RECORD_SCHEMA, "measurement_contract": MEASUREMENT_CONTRACT, "spec": _spec_payload(spec), "runtime_key": list(spec.runtime_key), "measurement": row[0], **fallback_evidence}
    output_path = Path(output_path); output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


class ExactAltFrameAtlas:
    """Read-only measured frame heights keyed by the complete request."""

    def __init__(self, measurements: dict[tuple[str, ...], float]) -> None:
        if not measurements or any(height <= 0 for height in measurements.values()):
            raise ValueError("exact Alt-frame atlas requires positive measurements")
        self._measurements = dict(measurements)

    def require(self, spec: ExactAltFrameSpec) -> float:
        spec.verify_current_fonts()
        try:
            return self._measurements[spec.runtime_key]
        except KeyError as error:
            raise LookupError("no exact Alt-frame measurement for this text/frame/profile") from error

    @classmethod
    def from_manifest(cls, path: str | Path) -> "ExactAltFrameAtlas":
        path = Path(path); data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema") != SCHEMA or not isinstance(data.get("entries"), list):
            raise ValueError("unsupported exact Alt-frame atlas manifest")
        measurements = {}
        for entry in data["entries"]:
            source = path.parent / str(entry.get("measurement_file", ""))
            if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != entry.get("measurement_sha256"):
                raise LookupError("exact Alt-frame measurement checksum is invalid")
            record = json.loads(source.read_text(encoding="utf-8")); spec = _spec_from_payload(record.get("spec")); spec.verify_current_fonts(); _verify_fallback_evidence(spec, record)
            if record.get("schema") != RECORD_SCHEMA or record.get("measurement_contract") != MEASUREMENT_CONTRACT or record.get("runtime_key") != list(spec.runtime_key) or entry.get("runtime_key") != list(spec.runtime_key):
                raise LookupError("exact Alt-frame measurement is stale")
            measurement = record.get("measurement", {})
            height = float(measurement.get("minH", 0.0))
            if measurement.get("id") != "exact_alt_frame" or not _valid_height(height) or spec.runtime_key in measurements:
                raise LookupError("exact Alt-frame measurement is invalid or repeated")
            measurements[spec.runtime_key] = height
        return cls(measurements)


def build_manifest(measurement_files: tuple[str | Path, ...], output_path: str | Path) -> dict:
    """Create a checksum-bound atlas from immutable measurement records."""
    if not measurement_files:
        raise ValueError("exact Alt-frame atlas requires measurement records")
    output_path = Path(output_path); parent = output_path.parent.resolve(); entries = []; seen_keys = set()
    for source in measurement_files:
        source = Path(source).resolve(); record = json.loads(source.read_text(encoding="utf-8")); spec = _spec_from_payload(record.get("spec"))
        spec.verify_current_fonts()
        measurement = record.get("measurement", {})
        _verify_fallback_evidence(spec, record)
        if record.get("schema") != RECORD_SCHEMA or record.get("measurement_contract") != MEASUREMENT_CONTRACT or record.get("runtime_key") != list(spec.runtime_key) or measurement.get("id") != "exact_alt_frame" or not _valid_height(measurement.get("minH")):
            raise LookupError("exact Alt-frame source record is invalid")
        if spec.runtime_key in seen_keys:
            raise ValueError("exact Alt-frame atlas repeats a runtime key")
        seen_keys.add(spec.runtime_key)
        entries.append({"runtime_key": list(spec.runtime_key), "measurement_file": str(source.relative_to(parent) if source.is_relative_to(parent) else source), "measurement_sha256": hashlib.sha256(source.read_bytes()).hexdigest()})
    result = {"schema": SCHEMA, "runtime_policy": "offline_measurement_only; exact_text_and_frame_key_required; unknown_request_is_error", "entries": entries}
    output_path.parent.mkdir(parents=True, exist_ok=True); output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
