import math

def normal_short_formula(n):
    return 2.5 * n + 15.0

def punctuation_formula(n):
    # Proposed: 1.0 * N + 2.0
    return 1.0 * n + 2.0

def get_fs(area, divisor):
    return math.sqrt(area / divisor)

def reverse_area_from_normal(fs_normal, n):
    div = normal_short_formula(n)
    return (fs_normal ** 2) * div

def run_simulation():
    # Baselines based on "Ar!" (N=3) which was ~55pt with Normal Short Formula
    # Let's assume a bubble area that gives 55pt for N=3 using normal formula.
    # Div(3) = 2.5*3 + 15 = 22.5
    # Area = 55^2 * 22.5 = 3025 * 22.5 = 68062.5
    
    # Actually, the user's "!" is 143pt. The bubble area might be different, 
    # but likely these examples are from similar context or we want relativeness.
    # If we assume the SAME bubble area as "Ar!", let's see what distinct formula gives.
    
    area_baseline = (55.0 ** 2) * (2.5 * 3 + 15.0) # From "Ar!" example
    
    cases = [
        ("!", 1, 143.0),
        ("!!!", 3, 118.0),
        ("!..", 3, 118.0),
    ]
    
    print(f"Assumed Baseline Area (from 'Ar!'~55pt): {area_baseline:.0f}")
    print(f"{'Text':<10} | {'N':<3} | {'Target':<6} | {'Normal(est)':<11} | {'Punct(est)':<10} | {'Diff'}")
    print("-" * 65)
    
    for text, n, target in cases:
        # FS using Normal Short
        div_norm = normal_short_formula(n)
        fs_norm = get_fs(area_baseline, div_norm)
        
        # FS using Punctuation Formula
        div_punct = punctuation_formula(n)
        fs_punct = get_fs(area_baseline, div_punct)
        
        diff = fs_punct - target
        print(f"{text:<10} | {n:<3} | {target:<6.0f} | {fs_norm:<11.1f} | {fs_punct:<10.1f} | {diff:+.1f}")

if __name__ == "__main__":
    run_simulation()
