import json
import math
import statistics

def analyze_correlation():
    with open('psd_analysis_results.json', 'r', encoding='utf-8') as f:
        data = json.load(f)

    points = []
    
    for item in data:
        if item['bubble_class'] not in ['speech']:
            continue
        if item['text_len'] < 5: 
            continue
            
        area = item['bubble_area']
        length = item['text_len']
        fs = item_size']
        
        if fs <= 0: continue
        
        # X = Area / (N * FS^2)
        # This is roughly "Inverse Density". Lower X = Higher Density.
        x = area / (length * (fs ** 2))
        
        if x > 20: continue # Outlier
        
        points.append((length, x))

    # Sort by length
    points.sort(key=lambda p: p[0])
    
    # Bucketize
    buckets = {}
    for length, x in points:
        bucket = (length // 10) * 10
        if bucket not in buckets: buckets[bucket] = []
        buckets[bucket].append(x)
        
    print(f"TextLen | Avg X (InvDensity) | Count | Implied Density (0.5/X)")
    print(f"--------|--------------------|-------|------------------------")
    
    keys = sorted(buckets.keys())
    for k in keys:
        vals = buckets[k]
        avg_x = statistics.mean(vals)
        density = 0.5 / avg_x if avg_x > 0 else 0
        # Wait, my previous calc: Density = 0.5 / X
        # Actually in my formula: D = 1/X roughly. 
        # Let's just stick to X.
        
        print(f"{k:3d}-{k+10:3d} | {avg_x:6.2f}             | {len(vals):4d}  |")

if __name__ == "__main__":
    analyze_correlation()
