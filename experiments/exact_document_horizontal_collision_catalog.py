"""Checksum-bound catalogs for immutable horizontal collision policies.

This layer is separate from the policy encoder because capture routes freeze
the encoder's source hash before Photoshop measurement.  Adding a catalog must
never retroactively invalidate a completed exact-run capture.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from experiments.exact_document_horizontal_collision_policy import ExactDocumentHorizontalCollisionPolicy
from experiments.exact_document_run_atlas import ExactDocumentRunSpec, _spec_from_payload, _spec_payload


SCHEMA = "cooltype-exact-document-horizontal-collision-catalog-v1"


class ExactDocumentHorizontalCollisionPolicyCatalog:
    """Checksum-bound collision coverage for a finite set of exact runs."""

    def __init__(self, policies: tuple[ExactDocumentHorizontalCollisionPolicy, ...]) -> None:
        if not policies:
            raise ValueError("horizontal collision catalog requires at least one policy")
        self._policies = {policy.spec.runtime_key: policy for policy in policies}
        if len(self._policies) != len(policies):
            raise ValueError("horizontal collision catalog repeats an exact run key")

    def require(self, spec: ExactDocumentRunSpec) -> ExactDocumentHorizontalCollisionPolicy:
        try:
            return self._policies[spec.runtime_key]
        except KeyError:
            source = getattr(self, "_sources", {}).get(spec.runtime_key)
            if source is None:
                raise LookupError("no horizontal collision policy for this exact text/canvas/anchor/profile")
            policy = ExactDocumentHorizontalCollisionPolicy.from_manifest(spec, source)
            self._policies[spec.runtime_key] = policy
            return policy

    @classmethod
    def from_catalog_manifest(cls, path: str | Path) -> "ExactDocumentHorizontalCollisionPolicyCatalog":
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema") != SCHEMA or not isinstance(data.get("runs"), list):
            raise ValueError("unsupported horizontal collision catalog manifest")
        sources = {}
        for entry in data["runs"]:
            source = path.parent / str(entry.get("manifest_file", ""))
            if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != entry.get("manifest_sha256"):
                raise LookupError("horizontal collision catalog source checksum is invalid")
            spec = _spec_from_payload(entry.get("spec"))
            if entry.get("runtime_key") != list(spec.runtime_key):
                raise LookupError("horizontal collision catalog source has a stale run key")
            if spec.runtime_key in sources:
                raise ValueError("horizontal collision catalog repeats an exact run key")
            sources[spec.runtime_key] = source
        result = cls.__new__(cls)
        result._policies, result._sources = {}, sources
        return result


def build_collision_catalog_manifest(
    runs: tuple[tuple[ExactDocumentRunSpec, str | Path], ...], output_path: str | Path,
) -> dict:
    """Persist a catalog only after every member policy is independently valid."""
    if not runs:
        raise ValueError("horizontal collision catalog requires exact-run policies")
    output_path = Path(output_path)
    parent = output_path.parent.resolve()
    entries = []
    for spec, source in runs:
        source = Path(source).resolve()
        ExactDocumentHorizontalCollisionPolicy.from_manifest(spec, source)
        entries.append({
            "spec": _spec_payload(spec),
            "runtime_key": list(spec.runtime_key),
            "manifest_file": str(source.relative_to(parent) if source.is_relative_to(parent) else source),
            "manifest_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        })
    result = {"schema": SCHEMA, "runtime_policy": "offline_binary_png_only; exact_run_key_required; unknown_run_is_error", "runs": entries}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
