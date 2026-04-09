
import sys
import os
import math
from typing import List, Tuple, Any

# Add project root to path
sys.path.append(os.getcwd())

from core.typesetting.bubble_shapes import build_polygon, polygon_to_shapely
from core.typesetting.shaper import AdvancedTextShaper
from core.typesetting.layout import ShapeTypesetter
from utils.font_registry import FontRegistry
from core.typesetting.style import TypesetTextStyle

def debug_user_case():
    print("Initializing FontRegistry...")
    registry = FontRegistry.instance()
    registry.scan()
    
    font_name = "Arial" # Fallback
    # In real app, user might be using a specific font. 
    # Let's try to find a common Cyrillic font or use the one from repro_center_text if known.
    # Text is Russian, so we need Cyrillic support.
    
    font_path = registry.find("Arial")
    if not font_path:
        print("ERROR: Arial font not found.")
        return

    print(f"Using font: {font_path}")

    # User Text
    text_content = "Ты тоже хочешь попасть на край света?"
    
    # PS Data simulation
    font_size_pt = 30.0 # Guess
    w = 510 # From repro
    h = 510 # Square
    dpi = 96.0
    
    # Style
    style = TypesetTextStyle(
        font_path=font_path,
        font_size_pt=font_size_pt,
        leading_percent=120.0,
        hyphenation_enabled=True,
        hyphenation_lang='ru'
    )
    
    # Build Polygon (Oval)
    points = build_polygon(0.0, 0.0, float(w), float(h), "oval")
    poly = polygon_to_shapely(points)
    
    # Shaping
    print("\n--- SHAPING ---")
    shaper = AdvancedTextShaper(font_path, style, dpi=dpi)
    atoms, preprocessed, asc_px, desc_px = shaper.shape_to_atoms(text_content, calc_tight_bounds=True)
    
    print(f"Total Atoms: {len(atoms)}")
    
    # Run Layout Candidates directly
    print("\n--- GENERATING CANDIDATES ---")
    typesetter = ShapeTypesetter(poly, style, dpi=dpi)
    
    # Mock data for _get_shape_candidates
    cum_advances = [sum(a.advance_px for a in atoms[:i]) for i in range(len(atoms)+1)]
    
    break_indices = typesetter._get_break_candidates(atoms, preprocessed)
    all_breaks = []
    for idx in break_indices:
        is_space = atoms[idx].is_space
        all_breaks.append((idx + 1, not is_space))
    all_breaks.sort(key=lambda x: x[0])
            
    space_breaks = [(idx + 1, False) for idx in break_indices if atoms[idx].is_space]
    
    # 1em margin
    margin = font_size_pt * (dpi/72)
    
    candidates = typesetter._get_shape_candidates(
        atoms, len(atoms),
        cum_advances,
        space_breaks=space_breaks,
        all_breaks=all_breaks,
        max_lines=6,
        margin=margin,
        target_aspect_ratio=1.0,
        profile="oval"
    )
    
    print(f"Found {len(candidates)} candidates.")
    for cand in candidates:
        score, n, ranges, hyps = cand
        print(f"\n[CAND] n={n} score={score:.2f}")
        # Calc widths
        widths = []
        for i, (start, end) in enumerate(ranges):
            w = cum_advances[end] - cum_advances[start]
            if i < len(hyps) and hyps[i]:
                w += typesetter.hyphen_width_px
            widths.append(round(w, 1))
            
            # Text
            line_text = "".join(preprocessed[atoms[a].start_idx:atoms[a].end_idx] for a in range(start, end))
            print(f"  Line {i}: width={w:.1f} text='{line_text}'")
            
        print(f"  Widths: {widths}")

    # --- CASE 2 ---
    text2 = "Назовём это боевым достижением."
    print(f"\n\n--- CASE 2: '{text2}' ---")
    atoms2, pre2, _, _ = shaper.shape_to_atoms(text2, calc_tight_bounds=True)
    cum_adv2 = [sum(a.advance_px for a in atoms2[:i]) for i in range(len(atoms2)+1)]
    
    break_indices2 = typesetter._get_break_candidates(atoms2, pre2)
    all_breaks2 = []
    for idx in break_indices2:
        is_space = atoms2[idx].is_space
        all_breaks2.append((idx + 1, not is_space))
    all_breaks2.sort(key=lambda x: x[0])
    
    space_breaks2 = [(idx + 1, False) for idx in break_indices2 if atoms2[idx].is_space]
    
    candidates2 = typesetter._get_shape_candidates(
        atoms2, len(atoms2),
        cum_adv2,
        space_breaks=space_breaks2,
        all_breaks=all_breaks2,
        max_lines=10,
        margin=margin,
        target_aspect_ratio=1.0, # Square target for round bubble
        profile="oval"
    )
    
    # Print ALL to find n=4
    for cand in candidates2:
        score, n, ranges, hyps = cand
        print(f"\n[CAND] n={n} score={score:.2f}")
        widths = []
        for i, (start, end) in enumerate(ranges):
            w = cum_adv2[end] - cum_adv2[start]
            if i < len(hyps) and hyps[i]:
                w += typesetter.hyphen_width_px
            widths.append(round(w, 1))
            try:
                line_text = "".join(pre2[atoms2[a].start_idx:atoms2[a].end_idx] for a in range(start, end))
            except:
                line_text = "???"
            print(f"  Line {i}: width={w:.1f} text='{line_text}'")
        print(f"  Widths: {widths}")

    # --- CASE 3: 'Too Elongated' ---
    text3 = "Ты тоже хочешь попасть на край света?"
    print(f"\n\n--- CASE 3: '{text3}' (n=6 issue) ---")
    atoms3, pre3, _, _ = shaper.shape_to_atoms(text3, calc_tight_bounds=True)
    cum_adv3 = [sum(a.advance_px for a in atoms3[:i]) for i in range(len(atoms3)+1)]
    
    break_indices3 = typesetter._get_break_candidates(atoms3, pre3)
    all_breaks3 = []
    for idx in break_indices3:
        is_space = atoms3[idx].is_space
        all_breaks3.append((idx + 1, not is_space))
    all_breaks3.sort(key=lambda x: x[0])
    
    space_breaks3 = [(idx + 1, False) for idx in break_indices3 if atoms3[idx].is_space]
    
    # 1.3 is typical bubble AR
    candidates3 = typesetter._get_shape_candidates(
        atoms3, len(atoms3),
        cum_adv3,
        space_breaks=space_breaks3,
        all_breaks=all_breaks3,
        max_lines=7,
        margin=margin,
        target_aspect_ratio=1.3,
        profile="oval"
    )
    
    for cand in candidates3:
        score, n, ranges, hyps = cand
        print(f"\n[CAND] n={n} score={score:.2f}")
        widths = []
        for i, (start, end) in enumerate(ranges):
            w = cum_adv3[end] - cum_adv3[start]
            if i < len(hyps) and hyps[i]:
                w += typesetter.hyphen_width_px
            widths.append(round(w, 1))
        print(f"  Widths: {widths}")

if __name__ == "__main__":
    try:
        debug_user_case()
    except Exception as e:
        import traceback
        traceback.print_exc()
