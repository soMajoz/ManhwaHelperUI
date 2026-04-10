# -*- coding: utf-8 -*-
import sys, os, types, io
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

ROOT = r'c:\Users\1\PycharmProjects\ManhwaHelperUI'
sys.path.insert(0, ROOT)
for _pkg in ('application', 'application.services'):
    if _pkg not in sys.modules:
        _m = types.ModuleType(_pkg)
        _m.__path__ = [os.path.join(ROOT, *_pkg.split('.'))]
        _m.__package__ = _pkg
        sys.modules[_pkg] = _m

from core.typesetting.layout import ShapeTypesetter, _slice_polygon_at_y
from core.typesetting.bubble_shapes import build_polygon, polygon_to_shapely, CLASS_SHAPE_MAP
from core.typesetting.shaper import AdvancedTextShaper
from core.typesetting.style import TypesetTextStyle
from utils.font_registry import FontRegistry

reg = FontRegistry.instance()
font_path = reg.find('2v_CCWild Words Roman')

TESTS = [
    'Из-за тебя я потерял ребёнка и жену 15 лет назад!',
    'Я не очень хорошо себя чувствую...',
    'или создавать конфликт…',
    'Ты называешь себя наследником Лета?',
    'Имперский магический корпус специализируется на масштабных бомбардировках',
    'пощады не будет.',
    'Кто-либо ещё посмеет тронуть моих людей,',
]

DPI = 96.0
FONT_PX = 30.0
W, H = 300, 200

font_size_pt = FONT_PX * (72.0 / DPI)
ts = TypesetTextStyle(
    font_path=font_path, font_size_pt=font_size_pt,
    leading_px=None, leading_percent=120.0,
    tracking=0.0, horizontal_scale=100.0, vertical_scale=100.0,
    justification='center',
    faux_bold=False, faux_italic=False,
    all_caps=False, small_caps=False,
    standard_ligatures=True, contextual_alternates=False,
    kerning=True, hyphenation_enabled=True, hyphenation_lang='ru',
)

all_ok = True
MONO_TOL = 0.04  # 4% grace for display verification

for text in TESTS:
    sep = '=' * 65
    print('\n' + sep)
    print('TEXT: ' + repr(text))

    shape_name = CLASS_SHAPE_MAP['speech'][0]
    poly_pts = build_polygon(0.0, 0.0, float(W), float(H), shape_name)
    poly = polygon_to_shapely(poly_pts)

    shaper = AdvancedTextShaper(font_path, ts, dpi=DPI)
    atoms, prep, asc, desc = shaper.shape_to_atoms(text, calc_tight_bounds=True)
    em_px = ts.font_size_pt * (DPI / 72.0)
    h_atoms, _, _, _ = shaper.shape_to_atoms('-', calc_tight_bounds=False)
    hyphen_w = sum(a.advance_px for a in h_atoms) if h_atoms else 0.0

    min_x, min_y, max_x, max_y = poly.bounds
    start_y = min_y
    for _y in range(int(min_y), int(max_y), max(1, int(em_px * 0.5))):
        seg = _slice_polygon_at_y(poly, float(_y))
        if seg and (seg[1] - seg[0]) >= em_px * 2:
            start_y = float(_y)
            break
    start_baseline_y = start_y + asc if asc > 0 else start_y + em_px * 0.8

    typesetter = ShapeTypesetter(poly, ts, dpi=DPI, hyphen_width_px=hyphen_w)
    lines = typesetter.layout_proportional(
        atoms, prep, start_baseline_y,
        justify='center', max_char_width=em_px, profile='oval')

    if not lines:
        print('RESULT: *** NO LINES RETURNED (fallback!) ***')
        all_ok = False
        continue

    sorted_lines = sorted(lines, key=lambda l: l.baseline_y)
    widths = [l.line_width_px for l in sorted_lines]
    nl = len(widths)
    mid = nl // 2
    lc = (mid - 1) if nl % 2 == 0 else mid   # last line before/at center
    rc = mid                                   # first line at/after center

    print('RESULT (' + str(nl) + ' lines):')
    for li, line in enumerate(sorted_lines):
        line_txt = ''.join(prep[a.start_idx:a.end_idx] for a in line.atoms)
        hyph_sfx = '-' if getattr(line, 'ends_with_hyphen', False) else ''
        marker = ' <-- center' if (li == lc or li == rc) else ''
        print('  L' + str(li+1) + ' w=' + str(round(line.line_width_px)).rjust(4) +
              '  ' + repr(line_txt + hyph_sfx) + marker)

    inv_ok = True
    for i in range(lc):           # ascending toward center
        if widths[i] > widths[i + 1] * (1.0 + MONO_TOL):
            msg = ('  !! VIOLATION pre-center i=' + str(i) +
                   ': w[' + str(i) + ']=' + str(round(widths[i])) +
                   ' > w[' + str(i+1) + ']=' + str(round(widths[i+1])))
            print(msg)
            inv_ok = False
            all_ok = False

    for i in range(rc, nl - 1):   # descending from center
        if widths[i] < widths[i + 1] * (1.0 - MONO_TOL):
            msg = ('  !! VIOLATION post-center i=' + str(i) +
                   ': w[' + str(i) + ']=' + str(round(widths[i])) +
                   ' < w[' + str(i+1) + ']=' + str(round(widths[i+1])))
            print(msg)
            inv_ok = False
            all_ok = False

    if inv_ok:
        print('  [OK] Monotonicity invariant respected')

print('\n' + '=' * 65)
print('ALL TESTS PASSED' if all_ok else 'SOME TESTS FAILED')
