"""The mutually exclusive, visible-surface classes used by the model."""

from __future__ import annotations

BACKGROUND = 0
TEXT = 1
# A double outline is represented as two visible surfaces.  Naming these by
# the user-facing effect avoids implying that Photoshop's single stroke is an
# "inner" effect: class 2 is the first/only stroke, class 3 is its second,
# outer double-stroke contour.
STROKE = 2
DOUBLE_STROKE = 3
# Backwards-compatible names for the existing raster generation helpers.
INNER_STROKE = STROKE
OUTER_STROKE = DOUBLE_STROKE
GLOW = 4
IGNORE = 255

CLASS_NAMES = {
    BACKGROUND: "background",
    TEXT: "text",
    STROKE: "stroke",
    DOUBLE_STROKE: "double_stroke",
    GLOW: "glow",
}
NUM_CLASSES = len(CLASS_NAMES)

# The class order matters when layer masks overlap: Photoshop draws the text last.
VISIBLE_PRIORITY = (GLOW, OUTER_STROKE, INNER_STROKE, TEXT)
