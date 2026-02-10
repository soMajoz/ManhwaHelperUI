"""
Diagnostic: trace exact values through form+center pipeline.
"""
import sys, os, io, types

if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if 'application.services' not in sys.modules:
    _fake_pkg = types.ModuleType('application.services')
    _fake_pkg.__path__ = [os.path.join(os.path.dirname(__file__), 'application', 'services')]
    _fake_pkg.__package__ = 'application.services'
    sys.modules['application.services'] = _fake_pkg

import importlib
tfs = importlib.import_module("application.services.text_form_service")
from utils.types_struct import BubbleData
from core.typesetting.bubble_shapes import get_shape_for_class, build_polygon, polygon_to_shapely
from core.typesetting.layout import _slice_polygon_at_y
from utils.text_presets import PresetManager

pm = PresetManager()
dpi = 96.0

ORIGINAL_TEXT = "Наша академия уже сталкивалась..."

data = BubbleData(
    id=99, class_id=0, class_name='speech',
    x=0, y=0, w=350, h=400,
    text_content=ORIGINAL_TEXT,
)

class MockBubble:
    def __init__(self, d):
        self.bubble_data = d

bubbles = [MockBubble(data)]

# Run form text
print("=== FORM TEXT ===")
processed, _ = tfs.run_form_for_bubbles(bubbles, pm, "Default", dpi=dpi)

placed_lines = getattr(data, '_placed_lines', None)
shape_primary, _ = get_shape_for_class('speech')
poly_points = build_polygon(0.0, 0.0, float(data.w), float(data.h), shape_primary)
poly = polygon_to_shapely(poly_points)

# Use the ORIGINAL text for index lookups since atoms reference preprocessed text
# But preprocessed text might have caps applied. Let's get it from the shaping.
# Actually, text_content was modified by run_form_for_bubbles to add \r breaks.
# The atoms' start_idx/end_idx reference the PREPROCESSED text (before reconstruction).
# We need to figure out what preprocessed text was used.

# The preprocessed text is the text after _preprocess_text (caps etc).
# For Russian with no small caps, it should be the same as original.
# But we can infer it from the atoms themselves.

print(f"\nFont size: {data.computed_font_size}")
print(f"Form success: {data.form_success}")
print(f"Reconstructed text (with \\r): {repr(data.text_content)}")

if placed_lines:
    print(f"\n{'Line':>4} | {'Baseline Y':>10} | {'Width':>8} | {'Avail W':>8} | {'Fill%':>6} | Atom Count | Start/End Idx")
    print("-" * 95)
    for i, pl in enumerate(placed_lines):
        seg = _slice_polygon_at_y(poly, pl.baseline_y)
        avail_w = (seg[1] - seg[0]) if seg else 0
        fill_pct = (pl.line_width_px / avail_w * 100) if avail_w > 0 else 0
        
        # Show atom info
        if pl.atoms:
            first_idx = pl.atoms[0].start_idx
            last_idx = pl.atoms[-1].end_idx
            # Extract text from ORIGINAL text
            line_text = ORIGINAL_TEXT[first_idx:last_idx].strip()
        else:
            first_idx = last_idx = 0
            line_text = ""
        
        non_space_atoms = [a for a in pl.atoms if not a.is_space]
        
        print(f"  {i+1:>2} | {pl.baseline_y:>10.1f} | {pl.line_width_px:>8.1f} | {avail_w:>8.1f} | {fill_pct:>5.1f}% | {len(pl.atoms):>10} | [{first_idx}:{last_idx}] {line_text}")

print("\n\n=== RECONSTRUCTED (what goes to PS) ===")
lines = data.text_content.split('\r')
for i, line in enumerate(lines):
    print(f"  Line {i+1}: '{line}'")
