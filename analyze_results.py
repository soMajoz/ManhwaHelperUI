# -*- coding: utf-8 -*-
"""
Fast benchmark for ManhwaHelperUI typesetting.
Compares line counts with reference data.
"""
import os
import sys
import math
import json
import re
from shapely.geometry import box

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from application.services.text_form_service import _fit_text_to_bubble
from utils.font_registry import get_font_path, init_font_registry
from core.typesetting.style import TypesetTextStyle

def parse_line(line):
    line = line.strip()
    if not line: return None
    parts = line.split(": ", 1)
    if len(parts) < 2: return None
    bubble_id = parts[0]
    remainder = parts[1]
    
    coords_match = re.search(r"x=([\d.]+),\s*y=([\d.]+),\s*w=([\d.]+),\s*h=([\d.]+)", remainder)
    if not coords_match: return None
    x, y, w, h = map(float, coords_match.groups())
    
    match = re.search(r'\{(.*)\}', remainder)
    if not match: return None
    
    inner = match.group(1)
    quoted = re.findall(r'"([^"]*)"', inner)
    if len(quoted) < 3: return None
        
    class_name = quoted[0]
    orig_text = quoted[1]
    form_text = quoted[2]
    form_text = form_text.replace("\\n", "\n")
    
    return bubble_id, x, y, w, h, class_name, orig_text, form_text

def run_benchmark(dataset_path, max_bubbles=100):
    print(f"--- ManhwaHelperUI Typesetting Benchmark ---")
    init_font_registry()
    
    font_path = r"C:\Users\1\AppData\Local\Microsoft\Windows\Fonts\2V_CCWILDWORDSROMAN_V3.ttf"
    if not os.path.exists(font_path):
        font_path = get_font_path("Arial") or "C:\\Windows\\Fonts\\arial.ttf"
    
    print(f"Using font: {font_path}")
    os.environ["TYPESET_QUIET"] = "1"
    
    if not os.path.exists(dataset_path):
        print(f"ERROR: Path {dataset_path} not found")
        return

    files = sorted([f for f in os.listdir(dataset_path) if f.endswith(".txt")])
    print(f"Found {len(files)} txt files.")
    
    total = 0
    matches = 0
    failures = []
    
    style = TypesetTextStyle(
        font_path=font_path,
        font_size_pt=12,
        leading_percent=120.0,
        justification="center"
    )

    for filename in files:
        if total >= max_bubbles: break
        
        filepath = os.path.join(dataset_path, filename)
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                if total >= max_bubbles: break
                
                parsed = parse_line(line)
                if not parsed: continue
                
                bid, x, y, w, h, cls, orig, ref = parsed
                ref_lines = [l for l in ref.split("\n") if l.strip()]
                ref_n = len(ref_lines)
                
                poly = box(x, y, x + w, y + h)
                
                try:
                    computed_size, lines_count, success, placed_lines, formatted_text = _fit_text_to_bubble(
                        text=orig,
                        poly=poly,
                        font_path=font_path,
                        dpi=96.0,
                        style=style,
                        min_font_size=6.0,
                        max_font_size=40.0,
                        shape_class=cls
                    )
                    
                    total += 1
                    ok = (lines_count == ref_n)
                    if ok:
                        matches += 1
                    else:
                        failures.append({
                            "file": filename, "id": bid, "class": cls,
                            "ref_n": ref_n, "got_n": lines_count,
                            "orig": orig, "ref": ref, "got": formatted_text
                        })
                    
                    status = "OK" if ok else "FAIL"
                    print(f"[{status}] {filename}:{bid} | Ref: {ref_n}, Got: {lines_count} | Size: {computed_size:.1f}")
                    
                except Exception as e:
                    print(f"[RETRY_ERR] {filename}:{bid}: {e}")
                    continue

    accuracy = (matches / total * 100) if total > 0 else 0
    print(f"\nSummary: {matches}/{total} matches ({accuracy:.1f}%)")
    
    if failures:
        print("\n--- Example Failures ---")
        for f in failures[:3]:
            print(f"File: {f['file']}, ID: {f['id']}, Class: {f['class']}")
            print(f"  Ref ({f['ref_n']} lines):\n{f['ref']}")
            print(f"  Got ({f['got_n']} lines):\n{f['got']}")
            print("-" * 20)

if __name__ == "__main__":
    path = r"D:\клин\Маг талантов\134"
    run_benchmark(path, max_bubbles=50)
