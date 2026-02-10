# -*- coding: utf-8 -*-
"""
Демонстрация новой стратегии SAHI
"""

def demonstrate_sahi_strategy():
    """Показывает, как работает новая стратегия для разных размеров"""
    
    test_images = [
        ("Narrow manhwa", 690, 1260),
        ("Standard manhwa", 1920, 2500),
        ("Wide manhwa", 2560, 1800),
        ("Double page", 3840, 2160),
        ("Very narrow", 480, 1600),
    ]
    
    print("=" * 100)
    print("SAHI ADAPTIVE STRATEGY DEMONSTRATION")
    print("=" * 100)
    print("\nOLD STRATEGY: slice_width = img_w (if > 1280) -> BAD for model!")
    print("NEW STRATEGY: downscale to 1280 width, then upscale coordinates back -> OPTIMAL!\n")
    
    for name, width, height in test_images:
        print("\n" + "-" * 100)
        print(f"[{name}] Original: {width}x{height}")
        print("-" * 100)
        
        if width <= 1280:
            print(f"  Strategy: STANDARD (no downscale)")
            print(f"  Slices: 1280x1280")
            print(f"  Scale factor: 1.0")
            print(f"  Temp file: NO")
            print(f"  Example detection:")
            print(f"    - Detected: x=100, y=200, w=300, h=150")
            print(f"    - Final: x=100, y=200, w=300, h=150 (no scaling)")
        else:
            scale_factor = width / 1280.0
            new_width = 1280
            new_height = int(height / scale_factor)
            
            print(f"  Strategy: DOWNSCALE")
            print(f"  Downscale to: {new_width}x{new_height}")
            print(f"  Scale factor: {scale_factor:.2f}x")
            print(f"  Slices: 1280x1280")
            print(f"  Temp file: YES (auto-deleted)")
            print(f"  Resize method: INTER_AREA (best for text/details)")
            print(f"  Example detection:")
            
            # Example detection on scaled image
            x_scaled, y_scaled, w_scaled, h_scaled = 100, 200, 300, 150
            
            # Scale back to original
            x_orig = int(x_scaled * scale_factor)
            y_orig = int(y_scaled * scale_factor)
            w_orig = int(w_scaled * scale_factor)
            h_orig = int(h_scaled * scale_factor)
            
            print(f"    - Detected (on scaled): x={x_scaled}, y={y_scaled}, w={w_scaled}, h={h_scaled}")
            print(f"    - Final (on original): x={x_orig}, y={y_orig}, w={w_orig}, h={h_orig}")
            print(f"    - Scaling: multiply by {scale_factor:.2f}")
    
    print("\n" + "=" * 100)
    print("BENEFITS:")
    print("=" * 100)
    print("""
1. YOLO always works with optimal 1280x1280 slices
   -> Better detection accuracy for small bubbles
   
2. Fast processing for wide images
   -> Fewer slices = less time
   
3. INTER_AREA preserves text details
   -> Perfect for manhwa with lots of small text
   
4. Automatic coordinate scaling
   -> Transparent for the user
   
5. Temporary files auto-deleted
   -> No disk clutter
    """)
    print("=" * 100)

if __name__ == "__main__":
    demonstrate_sahi_strategy()
