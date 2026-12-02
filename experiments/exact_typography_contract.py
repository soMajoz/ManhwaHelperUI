"""Shared no-I/O compatibility contract for measured exact typography."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from experiments.exact_alt_frame_atlas import ExactAltFrameSpec
    from experiments.exact_document_run_atlas import ExactDocumentRunSpec


def require_matching_typography(run: "ExactDocumentRunSpec", frame: "ExactAltFrameSpec") -> None:
    """Reject any frame that cannot describe this fixed exact document run."""
    if (
        run.font_identity.cache_key != frame.font_identity.cache_key
        or tuple(item.cache_key for item in run.fallback_identities) != tuple(item.cache_key for item in frame.fallback_identities)
        or run.text != frame.text
        or run.font_size_pt != frame.font_size_pt
        or run.dpi != frame.dpi
        or run.anti_alias != frame.anti_alias
        or float(run.width) != frame.width_px
        or float(run.height) != frame.search_height_px
        # ExactDocumentRunSpec has no transform fields, which means its
        # measured visual artifact represents precisely these defaults.
        or frame.horizontal_scale != 100.0
        or frame.vertical_scale != 100.0
        or frame.faux_bold
        or frame.faux_italic
        or frame.tracking != 0.0
        or frame.baseline_shift != 0.0
    ):
        raise LookupError("exact run and Alt-frame request describe different typography")
