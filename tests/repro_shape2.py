import sys
sys.path.insert(0, r"c:\Users\1\PycharmProjects\ManhwaHelperUI")
from core.typesetting.layout import ShapeTypesetter
from core.typesetting.shaper import Atom

class MockStyle:
    justification = "center"
    symmetry_tolerance = 0.15

class DummyAtom(Atom):
    def __init__(self, adv, is_space, start_idx):
        super().__init__(advance_px=adv)
        self.is_space = is_space
        self.start_idx = start_idx

text = "Хэдин, ты всё такой же тормоз."
# H(0) e(1) d(2) i(3) n(4) ,(5)  (6) t(7) y(8)  (9) v(10) s(11) e(12)  (13) t(14) a(15) k(16) o(17) y(18)  (19) j(20) e(21)  (22) t(23) o(24) r(25) m(26) o(27) z(28) .(29)
atoms = []
idx = 0
for raw_word in text.split(' '):
    # a word
    atoms.append(DummyAtom(len(raw_word)*10.0, False, idx))
    idx += len(raw_word)
    atoms.append(DummyAtom(5.0, True, idx))
    idx += 1
atoms = atoms[:-1] # remove last space

ts = ShapeTypesetter(None, MockStyle(), hyphen_width_px=10.0)
cum_adv = [0.0]
for a in atoms:
    cum_adv.append(cum_adv[-1] + a.advance_px)

space_breaks = [(i + 1, False) for i, a in enumerate(atoms) if a.is_space]
all_breaks = list(space_breaks)
cands = ts._get_shape_candidates(
    atoms=atoms,
    n=len(atoms),
    cum_advances=cum_adv,
    space_breaks=space_breaks,
    all_breaks=all_breaks,
    max_lines=5,
    margin=0.0,
    target_aspect_ratio=1.0,
    profile="oval",
    preprocessed_text=text
)
print("Candidates found:", len(cands))
if len(cands) == 0:
    print("Zero candidates! Let's trace trial_n=2 with debugger.")
else:
    for c in cands:
        print(c)
