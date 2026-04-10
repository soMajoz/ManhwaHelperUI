
import sys
import os
import math

sys.path.append(os.getcwd())

from core.typesetting.layout import ShapeTypesetter
from core.typesetting.shaper import Atom, GlyphInAtom
from core.typesetting.style import TypesetTextStyle
from shapely.geometry import Polygon

def create_atoms_from_text(text, font_size=30):
    atoms = []
    avg_char_width = font_size * 0.5
    current_idx = 0
    import re
    # Keep spaces
    tokens = re.split(r'(\s+)', text)
    for token in tokens:
        if not token: continue
        is_space = token[0].isspace()
        if is_space:
            atoms.append(Atom(
                advance_px=avg_char_width * 0.5 * len(token), 
                start_idx=current_idx,
                end_idx=current_idx + len(token),
                is_space=True
            ))
        else:
            # Word
            word_len = len(token)
            for char in token:
                 atoms.append(Atom(
                    advance_px=avg_char_width,
                    start_idx=current_idx,
                    end_idx=current_idx + 1,
                    is_space=False,
                    glyphs=[GlyphInAtom(0, avg_char_width, 0, 0)]
                ))
                 current_idx += 1
        current_idx += len(token) if is_space else 0
    return atoms

def run_test():
    if sys.stdout.encoding.lower() != 'utf-8':
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass

    print("Initializing ShapeTypesetter...")
    # Smaller polygon 150x200 to force wrapping
    poly = Polygon([(0,0), (150,0), (150,200), (0,200)])
    style = TypesetTextStyle(font_size_pt=30, hyphenation_enabled=True)
    typesetter = ShapeTypesetter(poly, style, dpi=96.0)
    
    # CASE 1
    text1 = "Ты тоже хочешь попасть на край света?"
    atoms1 = create_atoms_from_text(text1, font_size=30)
    margin_px = 30.0 # From service default 1em
    
    print(f"\n--- CASE 1: '{text1}' (Tall Bubble AR=0.5) ---")
    cum_adv1 = [sum(a.advance_px for a in atoms1[:i]) for i in range(len(atoms1)+1)]
    space_breaks1 = [(i+1, False) for i, a in enumerate(atoms1) if a.is_space]
    # Inject hyphen "по-"
    # Indices: Ты(0-2) spp(2-3) тоже(3-7) sp(7-8) хочешь(8-14) sp(14-15) по(15-17)...
    # Atom indices: 
    # T=0, y=1, s=2, t=3, o=4, z=5, e=6, s=7, k=8, h=9, o=10, c=11, e=12, s=13, s=14, p=15, o=16
    # break after 16 (index 17 in cum_adv)
    hyphen_break = (17, True)
    all_breaks1 = sorted(space_breaks1 + [hyphen_break], key=lambda x: x[0])
    
    candidates = typesetter._get_shape_candidates(
        atoms1, len(atoms1), 
        cum_adv1,
        space_breaks1,
        all_breaks1, 
        max_lines=10,
        margin=margin_px,
        target_aspect_ratio=0.5, # TALL
        profile="oval"
    )
    if candidates:
        best = candidates[0]
        print(f"Best: n={best[1]} score={best[0]:.2f}")
        print("Widths:", [round(cum_adv1[end] - cum_adv1[start], 1) for start, end in best[2]])

    # CASE 2
    text2 = "Назовём это боевым достижением."
    atoms2 = create_atoms_from_text(text2, font_size=30)
    print(f"\n--- CASE 2: '{text2}' (Square AR=1.0) ---")
    
    cum_adv2 = [sum(a.advance_px for a in atoms2[:i]) for i in range(len(atoms2)+1)]
    target_ar_square = 1.0
    
    # Use REAL break detection (including hyphens)
    # Note: break_after in _get_break_candidates returns indices in atoms.
    # _get_shape_candidates expects list of (index+1, is_hyphen).
    # Wait, _get_break_candidates returns simple list of indices?
    # Let's check layout.py source... 
    # _get_break_candidates returns list[int]. Just indices.
    # But _get_shape_candidates expects List[Tuple[int, bool]].
    # We need to construct it.
    
    # Actually, let's look at layout_proportional in layout.py to see how it calls it.
    # It constructs `all_breaks` list from `break_candidates`.
    # We will replicate that logic here or call a helper if exists.
    
    # Replicating logic mainly:
    # 1. Get break indices from _get_break_candidates
    # 2. Convert to (index, is_hyphen)
    # Check if atom[index] is space -> is_hyphen=False.
    
    break_indices = typesetter._get_break_candidates(atoms2, text2)
    all_breaks2 = []
    for idx in break_indices:
        # idx is the atom index AFTER which we break.
        # So "lines" effectively includes atoms[:idx+1].
        # In cum_adv, length is n+1. cum_adv[idx+1] is width.
        # Check if atom at idx is space.
        is_space = atoms2[idx].is_space
        # If it's a space, we break after it. is_hyphen = False.
        # If it's NOT a space, it must be a hyphenation break. is_hyphen = True.
        all_breaks2.append((idx + 1, not is_space))
            
    # space_breaks for optimization (only spaces)
    space_breaks2 = [(idx + 1, False) for idx in break_indices if atoms2[idx].is_space]
    
    # Sort just in case
    all_breaks2.sort(key=lambda x: x[0])
    
    print(f"Generated {len(all_breaks2)} breaks. Hyphens: {len([b for b in all_breaks2 if b[1]])}")
    
    candidates2 = typesetter._get_shape_candidates(
        atoms2, len(atoms2),
        cum_adv2,
        space_breaks2,
        all_breaks2, 
        max_lines=10,
        margin=margin_px,
        target_aspect_ratio=target_ar_square,
        profile="oval"
    )
    # CASE 3: User Report
    text3 = "Ты тоже хочешь попасть на край света?"
    atoms3 = create_atoms_from_text(text3, font_size=30)
    print(f"\n--- CASE 3: '{text3}' (User Report) ---")
    
    cum_adv3 = [sum(a.advance_px for a in atoms3[:i]) for i in range(len(atoms3)+1)]
    target_ar_user = 1.0 # Assuming square
    
    break_indices3 = typesetter._get_break_candidates(atoms3, text3)
    all_breaks3 = []
    for idx in break_indices3:
        is_space = atoms3[idx].is_space
        all_breaks3.append((idx + 1, not is_space))
            
    space_breaks3 = [(idx + 1, False) for idx in break_indices3 if atoms3[idx].is_space]
    all_breaks3.sort(key=lambda x: x[0])
    
    candidates3 = typesetter._get_shape_candidates(
        atoms3, len(atoms3),
        cum_adv3,
        space_breaks3,
        all_breaks3, 
        max_lines=10,
        margin=margin_px,
        target_aspect_ratio=target_ar_user,
        profile="oval"
    )
    
    # Print specific n=3 if exists
    for c in candidates3:
        if c[1] == 3:
             print(f"  [CHECK n=3] score={c[0]:.2f} width={ [round(cum_adv3[end] - cum_adv3[start], 1) for start, end in c[2]] }")

    if candidates3:
        best = candidates3[0]
        print(f"Best: n={best[1]} score={best[0]:.2f}")
        print("Widths:", [round(cum_adv3[end] - cum_adv3[start], 1) for start, end in best[2]])

    print("\n--- Pyphen Test ---")
    try:
        import pyphen
        dic = pyphen.Pyphen(lang='ru')
        words = ["боевым", "достижением", "привет"]
        for w in words:
            splits = list(dic.iterate(w))
            print(f"Hyphenation '{w}': {splits}")
    except ImportError:
        print("Pyphen not installed")

if __name__ == "__main__":
    run_test()
