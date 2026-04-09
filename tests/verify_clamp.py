import math

def _safe_float_clamp(v, default=0.0, lo=0.0, hi=300000.0):
    try:
        val = float(v)
        if not math.isfinite(val):
            return default
        return max(lo, min(hi, val))
    except (TypeError, ValueError):
        return default

def test_clamp():
    # Regular float
    assert _safe_float_clamp(123.456) == 123.456
    
    # Boundary (Lo)
    assert _safe_float_clamp(-10) == 0.0
    
    # Boundary (Hi)
    assert _safe_float_clamp(400000) == 300000.0
    
    # None
    assert _safe_float_clamp(None, default=100.0) == 100.0
    
    # NaN/Inf
    assert _safe_float_clamp(float('nan'), default=50.0) == 50.0
    assert _safe_float_clamp(float('inf'), default=50.0) == 50.0
    
    # String representation
    assert _safe_float_clamp("150.5") == 150.5
    
    print("Clamping logic PASSED.")

if __name__ == "__main__":
    test_clamp()
