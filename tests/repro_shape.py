import sys
# adjust path if necessary to import core
sys.path.insert(0, r"c:\Users\1\PycharmProjects\ManhwaHelperUI")

from core.typesetting.layout import ShapeTypesetter
from core.typesetting.style import TypesetTextStyle
from core.typesetting.shaper import AdvancedTextShaper

# Mock or real polygon
try:
    from shapely.geometry import box
    polygon = box(0, 0, 300, 200)
except ImportError:
    polygon = None

style = TypesetTextStyle(
    font_size_pt=18.0,
    hyphenation_enabled=True,
    min_word_length_for_hyphenation=6,
    justification="center",
    font_path=r"c:\Windows\Fonts\arial.ttf"  # Assuming Arial exists for test
)

# Text to reproduce
text = "Хэдин, ты всё такой же тормоз."

print("Shaping text...")
shaper = AdvancedTextShaper(style.font_path, style, dpi=96.0)
atoms, preprocessed, asc, desc = shaper.shape_to_atoms(text)

print(f"Preprocessed text: {preprocessed}")
print(f"Atoms count: {len(atoms)}")

typesetter = ShapeTypesetter(
    polygon=polygon,
    style=style,
    dpi=96.0,
    hyphen_width_px=10.0
)

# Call the shape generation
cum_adv = [0.0]
for a in atoms:
    cum_adv.append(cum_adv[-1] + a.advance_px)

from core.typesetting.layout import ShapeTypesetter

break_candidates = typesetter._get_break_candidates(atoms, preprocessed)
space_breaks = [(i + 1, False) for i, a in enumerate(atoms) if a.is_space]
all_breaks = list(space_breaks)
for bc in break_candidates:
    end_excl = bc + 1
    if not atoms[bc].is_space:
        all_breaks.append((end_excl, True))
all_breaks.sort(key=lambda x: x[0])

cands = typesetter._get_shape_candidates(
    atoms=atoms,
    n=len(atoms),
    cum_advances=cum_adv,
    space_breaks=space_breaks,
    all_breaks=all_breaks,
    max_lines=5,
    margin=0.0,
    target_aspect_ratio=1.0,
    profile="oval",
    preprocessed_text=preprocessed
)

for c in cands:
    print(c)

print("Number of candidates found:", len(cands))
