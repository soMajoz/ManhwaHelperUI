"""Debug: check if user's ideal 5-line layout fits at 31pt."""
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
from core.typesetting.shaper import AdvancedTextShaper
from core.typesetting.layout import _slice_polygon_at_y
from core.typesetting.bubble_shapes import get_shape_for_class, build_polygon, polygon_to_shapely
from utils.text_presets import PresetManager
from utils.font_registry import FontRegistry

pm = PresetManager()
dpi = 96.0

# Get font from preset (same as debug_trace.py)
preset = pm.get_preset("Default")
style = preset.get_style_merged("speech")
fr = FontRegistry()
font_name = getattr(style, 'font_family', '') or getattr(style, 'font_name', '')
font_path = fr.find(font_name)
print(f"Font: {font_path}")

font_size = 31.0
em_px = font_size * (dpi / 72.0)
ts = tfs._text_style_to_typeset(style, font_path, font_size)
leading_px = ts.effective_leading_px(em_px)

shaper = AdvancedTextShaper(font_path, ts, dpi=dpi)
text = 'РАЗ УЖ РЕЧЬ ИДЁТ О ГЕРОЙСКИХ МИРАХ, ОПЫТОМ СТОИТ ДЕЛИТЬСЯ.'
atoms, prep, asc, desc = shaper.shape_to_atoms(text, calc_tight_bounds=True)

cum = [0.0]
for a in atoms:
    cum.append(cum[-1] + a.advance_px)

print(f"n_atoms={len(atoms)}, total_w={cum[len(atoms)]:.1f}")
print(f"em_px={em_px:.1f}, leading={leading_px:.1f}, asc={asc:.1f}")

# Build poly
shape_primary, _ = get_shape_for_class('speech')
poly_points = build_polygon(0.0, 0.0, 350.0, 400.0, shape_primary)
poly = polygon_to_shapely(poly_points)

# Find space atom indices
spaces = [i for i, a in enumerate(atoms) if a.is_space]
print(f"Spaces at: {spaces}")

# User's ideal: "РАЗ УЖ" / "РЕЧЬ ИДЁТ О" / "ГЕРОЙСКИХ МИРАХ," / "ОПЫТОМ СТОИТ" / "ДЕЛИТЬСЯ."
# Breaks: after space[1], space[4], space[6], space[8]
breaks = [spaces[1]+1, spaces[4]+1, spaces[6]+1, spaces[8]+1, len(atoms)]
starts = [0] + breaks[:-1]

# Print word widths
print("\n=== WORD WIDTHS ===")
ws = 0
for i, a in enumerate(atoms):
    if a.is_space or i == len(atoms)-1:
        ve = i if a.is_space else i+1
        w = cum[ve] - cum[ws]
        t = prep[atoms[ws].start_idx:atoms[min(ve,len(atoms))-1].end_idx]
        print(f"  '{t}' w={w:.1f}")
        ws = i + 1

# Check ideal layout at different Y strategies
print("\n=== IDEAL 5 LINES: CENTERED (baseline mid) ===")
n_l = 5
block_h = (n_l - 1) * leading_px
_, miny, _, maxy = poly.bounds
poly_mid = miny + (maxy - miny) / 2
first_y = poly_mid - block_h / 2

for li in range(n_l):
    s, e = starts[li], breaks[li]
    y = first_y + li * leading_px
    seg = _slice_polygon_at_y(poly, y)
    avail = seg[1] - seg[0] if seg else 0
    ve = e
    while ve > s and atoms[ve-1].is_space:
        ve -= 1
    vw = cum[ve] - cum[s]
    f = vw / avail if avail > 0 else 0
    ov = max(0, vw - avail)
    t = prep[atoms[s].start_idx:atoms[ve-1].end_idx] if ve > s else ""
    print(f"  L{li+1} y={y:.1f} avail={avail:.1f} vis={vw:.1f} fill={f:.1%} {'✓' if ov==0 else f'OVF {ov:.1f}'} '{t}'")

# Try with tighter leading
print("\n=== IDEAL 5 LINES: LEADING=1.1 ===")
tight_leading = em_px * 1.1
block_h = (n_l - 1) * tight_leading
first_y = poly_mid - block_h / 2

for li in range(n_l):
    s, e = starts[li], breaks[li]
    y = first_y + li * tight_leading
    seg = _slice_polygon_at_y(poly, y)
    avail = seg[1] - seg[0] if seg else 0
    ve = e
    while ve > s and atoms[ve-1].is_space:
        ve -= 1
    vw = cum[ve] - cum[s]
    f = vw / avail if avail > 0 else 0
    ov = max(0, vw - avail)
    t = prep[atoms[s].start_idx:atoms[ve-1].end_idx] if ve > s else ""
    print(f"  L{li+1} y={y:.1f} avail={avail:.1f} vis={vw:.1f} fill={f:.1%} {'✓' if ov==0 else f'OVF {ov:.1f}'} '{t}'")
