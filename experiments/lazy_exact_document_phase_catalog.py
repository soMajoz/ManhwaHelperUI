"""Runtime-only lazy catalog over immutable exact phase manifests."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
from experiments.exact_document_horizontal_phase_atlas import ExactDocumentHorizontalPhaseAtlas
from experiments.exact_document_run_atlas import ExactDocumentRunSpec, _spec_from_payload

class LazyExactDocumentHorizontalPhaseAtlasCatalog:
    def __init__(self, sources): self._sources, self._loaded = sources, {}
    @classmethod
    def from_catalog_manifest(cls, path):
        path=Path(path); data=json.loads(path.read_text(encoding='utf-8'))
        if data.get('schema')!='cooltype-exact-document-horizontal-phase-catalog-v1' or not isinstance(data.get('runs'),list): raise ValueError('unsupported horizontal phase catalog manifest')
        sources={}
        for item in data['runs']:
            spec=_spec_from_payload(item.get('spec')); source=(path.parent/str(item.get('manifest_file',''))).resolve()
            if item.get('runtime_key')!=list(spec.runtime_key) or not source.is_file() or item.get('manifest_sha256')!=hashlib.sha256(source.read_bytes()).hexdigest() or spec.runtime_key in sources: raise LookupError('lazy horizontal phase catalog source is invalid')
            sources[spec.runtime_key]=(spec,source)
        return cls(sources)
    def require(self, spec: ExactDocumentRunSpec):
        if spec.runtime_key not in self._sources: raise LookupError('no horizontal phase atlas for this exact text/canvas/anchor/profile')
        if spec.runtime_key not in self._loaded:
            declared, source=self._sources[spec.runtime_key]
            if declared.runtime_key!=spec.runtime_key: raise LookupError('lazy horizontal phase catalog key mismatch')
            self._loaded[spec.runtime_key]=ExactDocumentHorizontalPhaseAtlas.from_manifest(spec,source)
        return self._loaded[spec.runtime_key]
