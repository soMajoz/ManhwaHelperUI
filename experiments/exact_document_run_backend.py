"""Local fail-closed renderer for exact measured full-document text runs."""

from __future__ import annotations

import numpy as np

from experiments.exact_document_collision_policy import ExactDocumentCollisionPolicy, ExactDocumentCollisionPolicyCatalog
from experiments.exact_document_horizontal_collision_catalog import ExactDocumentHorizontalCollisionPolicyCatalog
from experiments.exact_document_horizontal_collision_policy import ExactDocumentHorizontalCollisionPolicy
from experiments.exact_document_horizontal_phase_atlas import ExactDocumentHorizontalPhaseAtlasCatalog
from experiments.exact_document_run_atlas import ExactDocumentRunAtlasCatalog, ExactDocumentRunSpec


class ExactDocumentRunBackend:
    """Render visual/collision base masks solely from offline measured PNGs.

    The caller supplies an already resolved phase; this backend intentionally
    never rounds an unknown tie or substitutes a platform rasterizer.
    """

    def __init__(
        self,
        catalog: ExactDocumentRunAtlasCatalog | ExactDocumentHorizontalPhaseAtlasCatalog,
        collision_policies: tuple[ExactDocumentCollisionPolicy | ExactDocumentHorizontalCollisionPolicy, ...] | ExactDocumentCollisionPolicyCatalog | ExactDocumentHorizontalCollisionPolicyCatalog = (),
    ) -> None:
        self._catalog = catalog
        if isinstance(collision_policies, (ExactDocumentCollisionPolicyCatalog, ExactDocumentHorizontalCollisionPolicyCatalog)):
            self._collision_policies = collision_policies
            return
        policies = tuple(collision_policies)
        self._collision_policies = ExactDocumentCollisionPolicyCatalog(policies) if policies else None
        if policies and len({policy.spec.runtime_key for policy in policies}) != len(policies):
            raise ValueError("exact-document collision policies repeat a runtime key")

    def visual_alpha(self, spec: ExactDocumentRunSpec, phase: int) -> np.ndarray:
        return self._catalog.require(spec).alpha_phase(phase)

    def base_ink_mask(self, spec: ExactDocumentRunSpec, phase: int) -> np.ndarray:
        """Boolean visual-ink mask; it is not a verified logical collision mask."""
        return self.visual_alpha(spec, phase) > 0

    def collision_mask(self, spec: ExactDocumentRunSpec, phase: int) -> np.ndarray:
        try:
            if self._collision_policies is None:
                raise LookupError("no collision policies are configured")
            return self._collision_policies.require(spec).mask_phase(phase)
        except LookupError as error:
            raise LookupError("exact-document visual atlas has no measured logical collision-mask policy") from error
