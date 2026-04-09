import sys
import io
import math
sys.path.insert(0, '.')
from core.typesetting.layout import ShapeTypesetter
from core.typesetting.style import TypesetTextStyle
from shapely.geometry import Polygon

tests = [
    {
        "id": 1,
        "text": "Из-за тебя я потерял ребёнка и жену 15 лет назад!",
        "expected": "Из-за \\nтебя я потерял \\nребёнка и жену \\n15 лет назад!"
    },
    {
        "id": 2,
        "text": "Имперский магический корпус специализируется на масштабных бомбардировках, а?",
        "expected": "Имперский \\nмагический корпус \\nспециализируется на \\nмасштабных бомбар-\\nдировках, а?"
    },
    {
        "id": 3,
        "text": "Я не очень хорошо себя чувствую...",
        "expected": "Я не очень \\nхорошо себя \\nчувствую..."
    }
]

def debug_cases():
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    style = TypesetTextStyle(font_path='C:/Windows/Fonts/arial.ttf', font_size_pt=24, hyphenation_enabled=True, hyphenation_lang='ru', symmetry_tolerance=0.15)
    
    # We use a standard speech oval, 300x200
    poly = Polygon([(0, 100), (30, 200), (150, 200), (270, 200), (300, 100), (270, 0), (150, 0), (30, 0)])
    ts = ShapeTypesetter(poly, style)
    
    for tc in tests:
        print(f"\n{'='*60}")
        print(f"CASE {tc['id']}: {tc['text']}")
        exp_clean = tc['expected'].replace('\\n', '\n')
        print(f"EXPECTED BY USER:\n{exp_clean}")
        print("-" * 60)
        
        from application.services.text_form_service import _try_layout_at_size
        success, tier, lines_count, placed, pre = _try_layout_at_size(
            tc['text'], poly, style, style.font_path, 24.0, 96.0, "oval"
        )
        print(f"\n--- Output (size=24.0, success={success}, tier={tier}) ---")
        
        from core.typesetting.shaper import AdvancedTextShaper
        shaper = AdvancedTextShaper(style.font_path, style)
        
        if not placed:
            print("ALGORITHM RETURNED NO CANDIDATES (Fallback required)")
        else:
            print("ALGORITHM CHOSE THE FOLLOWING BEST (from fallback tracking if needed):")
            for p in placed:
                line_text = "".join(pre[a.start_idx:a.end_idx] for a in p.atoms)
                if getattr(p, 'is_hyphenated', False): line_text += "-"
                print(repr(line_text))
            if hasattr(placed[0], '_shape_tier'):
                print(f"Tier: {placed[0]._shape_tier}")
    # Only print placed output
            
        print("\n--- Evaluating Expected Constraints ---")
        # Let's manually rebuild the expected candidate and evaluate it
        lines = tc['expected'].split("\\n")
        line_widths = []
        for line in lines:
            line_clean = line.strip()
            if line_clean.endswith("-"):
                line_clean = line_clean[:-1]
            if line_clean.endswith("-"):
                line_clean = line_clean[:-1]
                shape_result = shaper.shape_to_atoms(line_clean, False)
                if len(shape_result) == 2:
                    line_atoms = shape_result[0]
                else:
                    line_atoms = shape_result[0]
                w = sum(a.advance_px for a in line_atoms) + ts.hyphen_width_px
            else:
                shape_result = shaper.shape_to_atoms(line_clean, False)
                if len(shape_result) == 2:
                    line_atoms = shape_result[0]
                else:
                    line_atoms = shape_result[0]
                w = sum(a.advance_px for a in line_atoms)
            line_widths.append(w)
            print(f"'{line.strip()}' -> width: {w:.1f}")
            
        max_w = max(line_widths) if line_widths else 1.0
        trial_n = len(line_widths)
        print(f"Max width: {max_w:.1f}, Lines: {trial_n}")
        
        # Manually run the evaluate logic for the expected lines
        has_hyphens = any(line.endswith("-") for line in lines)
        mid = trial_n // 2
        
        # Monotonicity check
        left_center = mid if trial_n % 2 != 0 else mid - 1
        right_center = mid
        
        mon_viol = 0.0
        for i in range(left_center):
            if line_widths[i] > line_widths[i+1]:
                print(f"Monotonicity violation Left: line {i} ({line_widths[i]:.1f}) > line {i+1} ({line_widths[i+1]:.1f})")
                mon_viol += (line_widths[i] - line_widths[i+1]) / max_w
        for i in range(right_center, trial_n - 1):
            if line_widths[i] < line_widths[i+1]:
                print(f"Monotonicity violation Right: line {i+1} ({line_widths[i+1]:.1f}) > line {i} ({line_widths[i]:.1f})")
                mon_viol += (line_widths[i+1] - line_widths[i]) / max_w
        
        if mon_viol > 0:
            print(f"-> FAILED MONOTONICITY (penalty: {mon_viol*50000 + 10000:.1f})")
            
        if trial_n >= 3 and line_widths[mid] < line_widths[0] and line_widths[mid] < line_widths[-1]:
            print("-> FAILED HOURGLASS REJECTION (mid line shorter than both ends)")
            
if __name__ == '__main__':
    debug_cases()
